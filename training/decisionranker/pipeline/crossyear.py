"""Cross-year development study of DecisionRanker variants (after the locked test; DL19/20 are never loaded).

Each fold adapts on one TREC DL year and predicts the other: DL22 -> DL23 and DL23 -> DL22. Every arm starts from
the same MS MARCO-pretrained body for its seed (the worker's own pretraining, checked against the archived states),
and its calibration anchor is refit on the training year only: off_T = A r + B + offset_T. Arms (pre-registered):

  L-log     labels-pretrained body, the paper's adaptation recipe (reproduction control)
  L-abs     same, count term |sum p - K| / 10 instead of (log(1 + sum p) - log(1 + K))^2
  L-cnt     architecture: an extra count readout c = softplus(w [pooled, log n] + b); passage logits are shifted per
            query so that sum p = c (bisection, no gradient through the shift); loss = passage BCE + ans NLL on the
            shifted logits + |c - K| / 10
  M-log     body pretrained on the Jev+Gemini count mixture instead of human counts, paper recipe
  L-log+21  paper recipe, adaptation data = training year + DL21

Outputs probabilities on dl22, dl23 and dl21 at steps 50, 100 and 300. Evaluation runs on CPU (crossyear_eval.py).
Run from the repo root:  python -m decisionranker.pipeline.crossyear [--cpu] [--smoke]
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from decisionranker.pipeline import worker as W

ARMS = ("L-log", "L-abs", "L-cnt", "M-log", "L-log+21")
FOLDS = (("dl22", "dl23"), ("dl23", "dl22"))
STOPS = (50, 100, 300)


def state_digest(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def fit_offset(ref: torch.Tensor, rel: torch.Tensor, judged: torch.Tensor) -> float:
    """One logit offset on the training year's judged passages (per-query averaged BCE), as in heads/dense.py."""
    d = torch.zeros(1, requires_grad=True, device=ref.device)
    opt = torch.optim.LBFGS([d], max_iter=100)

    def closure():
        opt.zero_grad()
        bce = F.binary_cross_entropy_with_logits(ref + d, rel.float(), reduction="none")
        tot = ((bce * judged).sum(1) / judged.sum(1).clamp(min=1)).mean()
        tot.backward()
        return tot
    opt.step(closure)
    return float(d.detach())


def match_shift(lg: torch.Tensor, m: torch.Tensor, c: torch.Tensor, iters: int = 40) -> torch.Tensor:
    """Per-query s with sum_valid sigmoid(lg + s) = c (bisection on [-30, 30]); no gradient."""
    with torch.no_grad():
        n = m.sum(1).float()
        c = torch.minimum(c.clamp(min=1e-3), n - 1e-3)
        lo = torch.full_like(c, -30.0); hi = torch.full_like(c, 30.0)
        for _ in range(iters):
            mid = (lo + hi) / 2
            s = ((lg + mid[:, None]).sigmoid() * m).sum(1)
            hi = torch.where(s > c, mid, hi); lo = torch.where(s > c, lo, mid)
        return ((lo + hi) / 2)[:, None]


class CountHead(nn.Module):
    def __init__(self, width: int, init_count: float):
        super().__init__()
        self.lin = nn.Linear(width + 1, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.constant_(self.lin.bias, float(np.log(np.expm1(max(init_count, 0.05)))))   # softplus^-1

    def forward(self, pooled, n):
        return F.softplus(self.lin(torch.cat([pooled, n.log1p()], 1))).squeeze(1)


def forward(model, cnt, b):
    """Logit adjustment (and count readout for L-cnt) on a batch b with keys x, z, m."""
    x, z, m = b["x"], b["z"], b["m"]
    h = model.inp(torch.cat([x.float(), (z * m).unsqueeze(-1)], -1))
    h = model.body(h, src_key_padding_mask=~m)
    n = m.sum(1, keepdim=True).float()
    pooled = (h * m.unsqueeze(-1)).sum(1) / n.clamp_min(1)
    delta = (model.delta(h).squeeze(-1) + model.shift(pooled)).float()
    return delta, (cnt(pooled.float(), n) if cnt is not None else None)


def loss_fn(lg, c, b, arm):
    m, j, y, k = b["m"], b["judged"], b["rel"].float(), b["n_rel"]
    if arm == "L-cnt":
        lg = lg + match_shift(lg, m, c)
    p = lg.sigmoid() * m
    loss = (F.binary_cross_entropy_with_logits(lg, y, reduction="none") * j).sum(1) / j.sum(1).clamp_min(1)
    if arm == "L-abs":
        loss = loss + (p.sum(1) - k).abs() / 10
    elif arm == "L-cnt":
        loss = loss + (c - k).abs() / 10
    else:
        loss = loss + (p.sum(1).log1p() - k.log1p()).square()
    none = (F.logsigmoid(-lg) * m).sum(1)
    loss = loss + torch.where(k > 0, -torch.log((-none.expm1()).clamp_min(1e-30)), -none)
    return loss.mean()


@torch.no_grad()
def predict(model, cnt, data, offs, arm):
    model.eval()
    out = {}
    for name in ("dl22", "dl23", "dl21"):
        b = data[name]; pr = []
        for i in range(0, len(b["x"]), 64):
            sb = {k: b[k][i:i + 64] for k in ("x", "z", "m")}
            delta, c = forward(model, cnt, sb)
            lg = offs[name][i:i + 64] + delta
            if arm == "L-cnt":
                lg = lg + match_shift(lg, sb["m"], c)
            pr.append(lg.sigmoid() * sb["m"])
        out[name] = torch.cat(pr).cpu().numpy()
    model.train()
    return out


def adapt(pre_state, arm, seed, train, data, offs, width, depth):
    torch.manual_seed(seed)
    model = W.Attention(data["qtrain"]["x"].shape[-1], width, depth).to(W.device)
    model.load_state_dict(pre_state)
    cnt = CountHead(width, float(train["n_rel"].mean())).to(W.device) if arm == "L-cnt" else None
    reps = list(model.inp.parameters()) + list(model.body.parameters())
    readout = list(model.delta.parameters()) + list(model.shift.parameters()) + (list(cnt.parameters()) if cnt else [])
    for v in reps: v.requires_grad_(False)
    opt = torch.optim.AdamW([dict(params=reps, lr=3e-6), dict(params=readout, lr=3e-5)], weight_decay=.01)
    res = {}
    for step, idx in enumerate(W.batches(len(train["m"]), 8, STOPS[-1], seed), 1):
        if step == STOPS[0] + 1:
            for v in reps: v.requires_grad_(True)
        opt.zero_grad(set_to_none=True)
        b = {k: v[idx] for k, v in train.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=W.gpu):
            delta, c = forward(model, cnt, b)
        loss = loss_fn(b["off"] + delta, c, b, arm)
        loss.backward()
        nn.utils.clip_grad_norm_(list(model.parameters()) + (list(cnt.parameters()) if cnt else []), 1.)
        opt.step()
        if step in STOPS:
            assert torch.isfinite(loss)
            for name, p in predict(model, cnt, data, offs, arm).items():
                res[f"{name}_{step}"] = p
            print("  step", step, round(loss.item(), 4), round(time.monotonic() - W.start, 1), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--arms", nargs="+", default=list(ARMS)); ap.add_argument("--seeds", nargs="+", type=int, default=[13, 14, 15, 16, 17, 18])  # crossyear_eval reads all six
    ap.add_argument("--out", default="work/crossyear/outputs")
    a = ap.parse_args()
    W.smoke, W.gpu = a.smoke, not (a.cpu or a.smoke)
    W.device = "cuda" if W.gpu else "cpu"
    if W.gpu:
        print(torch.cuda.get_device_name(), torch.__version__, flush=True)
        torch.set_float32_matmul_precision("high")
    base = Path("work/round3")
    data = torch.load(base / "numeric.pt", map_location="cpu", weights_only=True, mmap=True)
    dev = torch.load("work/crossyear/dev_inputs.pt", weights_only=True)
    for name, b in data.items():
        for k, v in b.items():
            if a.smoke: v = v[:128] if name == "qtrain" else v[:12]
            b[k] = v.to(W.device)
        if name != "qtrain" and torch.any(~b["m"]):
            b["z"] = b["z"] * b["m"]
    for k in ("rel", "judged", "n_rel"):                                   # DL21 labels (selection split, not test)
        data["dl21"][k] = dev["dl21"][k][: len(data["dl21"]["m"])].to(W.device)
    A, B = dev["A"], dev["B"]
    ref = {n: A * data[n]["r"] + B for n in ("dl22", "dl23", "dl21")}
    W.data, W.start = data, time.monotonic()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    width, depth = (32, 1) if a.smoke else (1024, 4)
    digests = {}
    for pre_arm in ("labels", "mix"):
        arms = [x for x in a.arms if (x.startswith("M-") == (pre_arm == "mix"))]
        if not arms: continue
        for seed in ([13] if a.smoke else a.seeds):
            torch.manual_seed(seed)
            model = W.Attention(data["qtrain"]["x"].shape[-1], width, depth).to(W.device)
            W.pretrain(model, pre_arm, seed, True)
            pre = {k: v.detach().clone() for k, v in model.state_dict().items()}
            digests[f"{pre_arm}-{seed}"] = state_digest(pre)
            print("pretrained", pre_arm, seed, digests[f"{pre_arm}-{seed}"], flush=True)
            for arm in arms:
                for tr_name, ev_name in FOLDS:
                    path = out / f"{arm}-{seed}-{tr_name}.npz"
                    if path.exists(): continue
                    names = [tr_name] + (["dl21"] if arm.endswith("+21") else [])
                    offset = fit_offset(torch.cat([ref[n] for n in names]), torch.cat([data[n]["rel"] for n in names]),
                                        torch.cat([data[n]["judged"] for n in names]))     # anchor: training data only
                    offs = {n: ref[n] + offset for n in ref}
                    keys = ("x", "z", "m", "rel", "judged", "n_rel")
                    train = {k: torch.cat([data[n][k] for n in names]) for k in keys}
                    train["off"] = torch.cat([offs[n] for n in names])
                    print("fit", arm, seed, tr_name, "->", ev_name, "offset", round(offset, 4), flush=True)
                    res = adapt(pre, arm, seed, train, data, offs, width, depth)
                    np.savez(path, offset=np.array(offset), **res)
    (out / f"digests-{'-'.join(map(str, a.seeds))}.json").write_text(json.dumps(digests, indent=1))
    print("done", round(time.monotonic() - W.start, 1), flush=True)


if __name__ == "__main__":
    main()
