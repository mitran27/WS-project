"""Main experiment (suggestions.md section 6): does a candidate-attention decision head earn its size once dense human
labels (TREC DL 2021-23) are available, and does a decision teacher add anything on top?

Every model outputs one probability per candidate of a natural pool (the backbone's 100 candidates, ranked by the
backbone's raw score r, which is never changed). From those: expected count = sum p, answerability = 1 - prod(1 - p),
and the cutoff k in 0..10 that maximises expected F1 (E[F1] ~ 2 sum_{i<=k} p_i / (k + sum p); k = 0 is worth
prod(1 - p)). Rows:

  platt        Platt scaling of r fitted on calib (sparse MS MARCO marks)                         reference 0
  offset       platt + one global logit offset fitted on DL22/23 (dense calibration alone)        reference 1
  scoreglm     offset + a pool-level shift from score statistics only (top r, gaps, reference count)
  ffn          matched pooled FFN: per-candidate MLP on [h, r] + the pool mean, no attention
  att-256x2 / att-512x2 / att-512x3   candidate attention (transformer blocks), width x depth
  att-512x3-nocount   the flagship without its pool-level count branch
  att-512x3+<teacher> the flagship + a teacher's expected count on its top-32 window (decision behaviour only)

Neural rows start exactly at `offset` (zero-initialised outputs), train with lr 1e-4 on DL22/23 (8 queries per
step; passage BCE on judged rows + log-count + answerability, each averaged per query), seeds 13-15, checkpoints
at steps 0/100/300/500. Selection on DL21 only: per row the checkpoint with the lowest seed-averaged count MAE
among those whose DL21 and seldev passage Brier stay within 2% of `offset`'s and whose DL21 answerability Brier is
at most 0.005 above it (ties: lower passage Brier, then earlier step); if none qualifies the row stays at step 0.
(Revised after the first run: requiring "no worse" on both Briers admitted no checkpoint on any backbone.)
Every trained row is also reported at its last step without selection (`<row>@500`), so the effect of training
is visible whatever the rule picks.
Test: DL19 and DL20 (never used for fitting or selection), paired query bootstrap vs `offset`, seeds averaged per
query first. Output work/dense/<backbone>/{results.json, tables.md, preds_<row>.npz}.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from decisionranker.config import Config
from decisionranker.data.splits import split_spec
from decisionranker.decision import expected_f1_curve
from decisionranker.core.decide import fit_platt_raw, ranking
from decisionranker.core.store import Cache

TRAIN, SELECT, TEST, GUARD = ("dl22", "dl23"), "dl21", ("dl19", "dl20"), "seldev"
SEEDS, STEPS, LR, QPS, KMAX, WINDOW = (13, 14, 15), (0, 100, 300, 500), 1e-4, 8, 10, 32
TOL_PASS, TOL_ANS = 1.02, 0.005   # selection slack vs offset: passage Brier x1.02 (DL21 judged, seldev weak-label), ans. Brier +0.005
CAPK = 9                          # API teachers answer counts 0..9, where 9 means "9 or more"
SIZES = {"att-256x2": (256, 2), "att-512x2": (512, 2), "att-512x3": (512, 3)}
W_COUNT, W_ANS, W_TEACH = 1.0, 1.0, 0.5


# ----------------------------------------------------------------------------------------------------- data
class Split:
    """One split's natural pools as padded tensors: features, raw score, labels, validity."""

    def __init__(self, cfg: Config, tag: str, split: str, depth: int = 100) -> None:
        c = Cache(cfg.work / "features" / tag / split)
        self.name, self.thr = split, split_spec(cfg, split).threshold
        self.qids = list(c.by_qid)
        rows = [c.by_qid[q] for q in self.qids]
        # ranked by r, ties by descending passage id: the report's rule (decide.ranking), so every prefix matches it
        rows = [rw[ranking(c.r[rw], np.array([c.pids[j] for j in rw]))[:depth]] for rw in rows]
        n, w = len(rows), max(len(rw) for rw in rows)
        self.feats = torch.zeros(n, w, c.dim)
        self.r = torch.zeros(n, w)
        self.g = torch.full((n, w), -1, dtype=torch.long)
        self.valid = torch.zeros(n, w, dtype=torch.bool)
        self.pids = []
        for i, rw in enumerate(rows):
            k = len(rw)
            self.feats[i, :k] = torch.from_numpy(c.rows(rw).astype(np.float32))
            self.r[i, :k] = torch.from_numpy(c.r[rw])
            self.g[i, :k] = torch.from_numpy(c.grades[rw])
            self.valid[i, :k] = True
            self.pids.append([c.pids[j] for j in rw])
        self.rel = (self.g >= self.thr) & self.valid
        self.judged = (self.g >= 0) & self.valid
        self.n_rel = self.rel.sum(1).float()
        self.dim = c.dim

    def teacher(self, cfg: Config, name: str) -> tuple:
        """One teacher's count distribution [pools, 10] (NaN where missing) and its window mask [pools, width]: the
        rows the teacher saw, matched by passage id. Raises if the file is missing (a named row must test its teacher)."""
        f = cfg.work / "teachers" / name / f"{self.name}.npz"
        if not f.exists():
            raise FileNotFoundError(f"teacher {name}: no {f}")
        z = np.load(f, allow_pickle=False)
        offs, pid, probs = z["offs"], z["pid"], z["probs"]
        by_q = {str(q): (frozenset(pid[offs[i]:offs[i + 1]].tolist()), probs[i]) for i, q in enumerate(z["qid"])}
        dist = torch.full((len(self.qids), 10), float("nan"))
        win = torch.zeros_like(self.valid)
        seen = []
        for i, q in enumerate(self.qids):
            ids, pr = by_q.get(q, (frozenset(), None))
            seen.append(ids)
            if pr is not None and not np.isnan(pr[0]):
                dist[i] = torch.from_numpy(pr.astype(np.float32))
            for j, p in enumerate(self.pids[i]):
                win[i, j] = p in ids
        return dist, win, seen


def load_teacher(cfg: Config, split: Split, spec: str) -> dict:
    """`jev`, `gemini` or a mixture `jev+gemini` (equal-weight mixture of the count distributions, only where every
    member answered, and only if every member saw the same passages)."""
    parts = [split.teacher(cfg, n) for n in spec.split("+")]
    dist, win, seen = parts[0]
    for d2, w2, s2 in parts[1:]:
        bad = sum(a != b for a, b in zip(seen, s2))
        if bad:
            raise ValueError(f"teacher mixture {spec} on {split.name}: {bad} pools with different windows")
        dist = dist + d2                                          # NaN where any member is missing
    return {"dist": dist / len(parts), "win": win}


# ----------------------------------------------------------------------------------------------------- models
class Head(nn.Module):
    """Logit correction on top of the reference: per-candidate delta (+ a pool-level count shift)."""

    def __init__(self, dim: int, kind: str, width: int = 256, depth: int = 1, count: bool = True) -> None:
        super().__init__()
        self.kind, self.count = kind, count
        self.inp = nn.Sequential(nn.LayerNorm(dim + 1), nn.Linear(dim + 1, width), nn.GELU())
        if kind == "att":
            layer = nn.TransformerEncoderLayer(width, 8, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        else:                                                    # pooled FFN: candidate + pool mean, no attention
            self.body = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width), nn.GELU())
        self.delta = nn.Linear(width, 1)
        self.shift = nn.Linear(width, 1)
        for m in (self.delta, self.shift):                       # start exactly at the reference
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, feats, r, valid):
        x = self.inp(torch.cat([feats, r.unsqueeze(-1)], -1))
        m = valid.unsqueeze(-1).float()
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1)
        if self.kind == "att":
            x = self.body(x, src_key_padding_mask=~valid)
            pooled = (x * m).sum(1) / m.sum(1).clamp(min=1)
        else:
            x = self.body(torch.cat([x, pooled.unsqueeze(1).expand_as(x)], -1))
        out = self.delta(x).squeeze(-1)
        if self.count:
            out = out + self.shift(pooled)
        return out


def pool_stats(logit: torch.Tensor, r: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Score-only pool features: top r, r1 - r2, r1 - r10, log reference count."""
    rr = r.masked_fill(~valid, -1e4)
    top = rr[:, :10]
    cnt = (torch.sigmoid(logit) * valid).sum(1)
    return torch.stack([top[:, 0], top[:, 0] - top[:, 1], top[:, 0] - top[:, 9], torch.log1p(cnt)], 1)


# ----------------------------------------------------------------------------------------------------- outputs
def outputs(logit: torch.Tensor, valid: torch.Tensor) -> dict:
    p = torch.sigmoid(logit) * valid
    log1m = torch.where(valid, torch.nn.functional.logsigmoid(-logit), torch.zeros_like(logit))
    return {"p": p, "count": p.sum(1), "ans": 1 - torch.exp(log1m.sum(1)), "log_none": log1m.sum(1)}


def losses(o: dict, logit: torch.Tensor, s: Split, idx: torch.Tensor, teach: torch.Tensor | None = None) -> dict:
    j, y = s.judged[idx], s.rel[idx].float()
    bce = nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none")
    l_pass = ((bce * j).sum(1) / j.sum(1).clamp(min=1)).mean()
    l_cnt = ((torch.log1p(o["count"]) - torch.log1p(s.n_rel[idx])) ** 2).mean()
    has = (s.n_rel[idx] > 0).float()
    L = o["log_none"]                                            # log P(no relevant), exact: no clamp, no dead gradients
    l_ans = (has * -torch.log((-torch.expm1(L)).clamp(min=1e-30)) + (1 - has) * -L).mean()
    out = {"pass": l_pass, "count": l_cnt, "ans": l_ans}
    if teach is not None:
        dist, win = teach["dist"][idx], teach["win"][idx]
        ok = ~torch.isnan(dist[:, 0])
        if ok.any():
            if teach.get("kind", "thr") == "mean":               # ablation: capped mean count on the window
                cw = tail(count_pmf(o["p"] * win)).sum(1)            # capped like the teacher's mean
                tm = dist @ torch.arange(10, dtype=dist.dtype)
                out["teach"] = ((torch.log1p(cw[ok]) - torch.log1p(tm[ok])) ** 2).mean()
            else:                                                # P(count >= k), k = 1..9, 9 = "9 or more"
                st = tail(count_pmf(o["p"] * win))
                tt = dist.flip(1).cumsum(1).flip(1)[:, 1:]
                out["teach"] = ((st[ok] - tt[ok]) ** 2).mean()
    return out


def count_pmf(p: torch.Tensor) -> torch.Tensor:
    """Distribution of the number of positives among independent Bernoullis p [b, w], on 0..CAPK (CAPK absorbs >=)."""
    pmf = torch.zeros(p.shape[0], CAPK + 1, dtype=p.dtype)
    pmf[:, 0] = 1.0
    for j in range(p.shape[1]):
        q = p[:, j:j + 1]
        up = torch.cat([torch.zeros_like(pmf[:, :1]), pmf[:, :-1]], 1)
        up[:, -1] = up[:, -1] + pmf[:, -1]                       # absorbing top bin
        pmf = pmf * (1 - q) + up * q
    return pmf


def tail(pmf: torch.Tensor) -> torch.Tensor:
    return pmf.flip(1).cumsum(1).flip(1)[:, 1:]


def cutoff(p: np.ndarray) -> int:
    """k in 0..KMAX maximising exact expected F1 of the top-k prefix in raw rank order (k = 0: abstain)."""
    return int(np.argmax(expected_f1_curve(p, max_k=KMAX)))


def metrics(p: torch.Tensor, s: Split) -> dict:
    """Per-query metrics (arrays) for probabilities p [queries, width] in rank order."""
    p = p * s.valid
    cnt = p.sum(1)
    ans = 1 - torch.prod(1 - p, 1)
    j = s.judged
    pb = (((p - s.rel.float()) ** 2) * j).sum(1) / j.sum(1).clamp(min=1)
    v = s.valid.float()                                          # weak-label Brier: unjudged rows count as negatives
    wb = (((p - s.rel.float()) ** 2) * v).sum(1) / v.sum(1).clamp(min=1)
    f1, ks = [], []
    for i in range(len(s.qids)):
        pi = p[i][s.valid[i]].double().numpy()
        k = cutoff(pi)
        ks.append(k)
        n = float(s.n_rel[i])
        hit = float(s.rel[i, :k].sum())
        f1.append((1.0 if n == 0 else 0.0) if k == 0 else 2 * hit / (k + n))
    return {"count_err": (cnt - s.n_rel).numpy(), "count_ae": (cnt - s.n_rel).abs().numpy(),
            "pass_brier": pb.numpy(), "weak_brier": wb.numpy(), "ans_brier": ((ans - (s.n_rel > 0).float()) ** 2).numpy(),
            "f1": np.array(f1), "k": np.array(ks, dtype=float), "abstain": (np.array(ks) == 0).astype(float)}


def summary(m: dict) -> dict:
    return {"count_mae": float(m["count_ae"].mean()), "count_signed": float(m["count_err"].mean()),
            "pass_brier": float(m["pass_brier"].mean()), "weak_brier": float(m["weak_brier"].mean()), "ans_brier": float(m["ans_brier"].mean()),
            "f1": float(m["f1"].mean()), "mean_k": float(m["k"].mean()), "abstain": float(m["abstain"].mean())}


def bootstrap(a: np.ndarray, b: np.ndarray, reps: int = 2000, seed: int = 13) -> dict:
    d = a - b
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (reps, len(d)))].mean(1)
    return {"diff": float(d.mean()), "lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975))}


# ----------------------------------------------------------------------------------------------------- fitting
def fit_offset(ref: dict, splits: dict) -> float:
    """One global logit offset on DL22/23 judged passages (BCE, per-query averaged)."""
    d = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([d], max_iter=100)

    def closure():
        opt.zero_grad()
        tot = 0
        for n in TRAIN:
            s = splits[n]
            bce = nn.functional.binary_cross_entropy_with_logits(ref[n] + d, s.rel.float(), reduction="none")
            tot = tot + ((bce * s.judged).sum(1) / s.judged.sum(1).clamp(min=1)).mean()
        tot.backward()
        return tot
    opt.step(closure)
    return float(d.detach())


def fit_shift3(ref: dict, splits: dict) -> float:
    """One global logit shift on DL22/23 with the heads' own three human losses (passage + count + answerability):
    the fair 'no per-query variation' baseline for every learned head."""
    d = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([d], max_iter=100)

    def closure():
        opt.zero_grad()
        tot = 0
        for n in TRAIN:
            s = splits[n]
            lg = ref[n] + d
            ls = losses(outputs(lg, s.valid), lg, s, torch.arange(len(s.qids)))
            tot = tot + (ls["pass"] + W_COUNT * ls["count"] + W_ANS * ls["ans"]) / len(TRAIN)
        tot.backward()
        return tot
    opt.step(closure)
    return float(d.detach())


def parse_row(row: str) -> tuple:
    """'att-512x3+jev+gemini~mean' -> ('att-512x3', 'jev+gemini', 'mean'); teacher None for plain rows."""
    base, _, rest = row.partition("+")
    spec, _, kind = rest.partition("~")
    return base, (spec or None), (kind or "thr")


def fit_glm(ref: dict, splits: dict) -> tuple:
    feats = {n: pool_stats(ref[n], splits[n].r, splits[n].valid) for n in ref}
    x = torch.cat([feats[n] for n in TRAIN])
    mu, sd = x.mean(0), x.std(0).clamp(min=1e-6)
    w = torch.zeros(4, requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200)

    def closure():
        opt.zero_grad()
        tot = 0
        for n in TRAIN:
            s = splits[n]
            lg = ref[n] + (((feats[n] - mu) / sd) @ w + b).unsqueeze(1)
            o = outputs(lg, s.valid)
            ls = losses(o, lg, s, torch.arange(len(s.qids)))
            tot = tot + ls["pass"] + W_COUNT * ls["count"] + W_ANS * ls["ans"]
        tot = tot + 1e-3 * (w ** 2).sum()
        tot.backward()
        return tot
    opt.step(closure)
    return {n: ref[n] + (((feats[n] - mu) / sd) @ w.detach() + b.detach()).unsqueeze(1) for n in ref}


def train_head(row: str, splits: dict, ref: dict, teach: dict | None, seed: int, log) -> dict:
    """Returns {step: {split: probabilities}} for the checkpoint steps."""
    torch.manual_seed(seed)
    dim = splits[TRAIN[0]].dim
    base = parse_row(row)[0]
    if base.startswith("ffn"):
        head = Head(dim, "ffn", 512, 1)
    else:
        width, depth = SIZES[base.replace("-nocount", "")]
        head = Head(dim, "att", width, depth, count="-nocount" not in base)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0.01)
    rng = np.random.default_rng(seed)                           # same query batches for every row of a seed
    tq = [(n, i) for n in TRAIN for i in range(len(splits[n].qids))]
    snaps = {}

    def snap(step):
        head.eval()
        with torch.no_grad():
            snaps[step] = {n: torch.sigmoid(ref[n] + _apply(head, splits[n])) * splits[n].valid for n in splits
                           if n not in TRAIN}
        head.train()
    snap(0)
    t0 = time.time()
    for step in range(1, STEPS[-1] + 1):
        pick = rng.choice(len(tq), QPS, replace=False)
        tot, parts = 0.0, {}
        for n in TRAIN:
            ids = torch.tensor([tq[k][1] for k in pick if tq[k][0] == n], dtype=torch.long)
            if not len(ids):
                continue
            s = splits[n]
            lg = ref[n][ids] + head(s.feats[ids], s.r[ids], s.valid[ids])
            o = outputs(lg, s.valid[ids])
            ls = losses(o, lg, s, ids, teach.get(n) if teach else None)
            frac = len(ids) / QPS
            loss = ls["pass"] + W_COUNT * ls["count"] + W_ANS * ls["ans"] + W_TEACH * ls.get("teach", 0.0)
            tot = tot + frac * loss
            for k, v in ls.items():
                parts[k] = parts.get(k, 0.0) + frac * float(v)
        opt.zero_grad(); tot.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        if step in STEPS:
            snap(step)
            log(f"  {row} s{seed} step {step}: " + " ".join(f"{k} {v:.4f}" for k, v in parts.items())
                + f" ({time.time() - t0:.0f}s)")
    return snaps


def _apply(head: Head, s: Split, bs: int = 64) -> torch.Tensor:
    return torch.cat([head(s.feats[i:i + bs], s.r[i:i + bs], s.valid[i:i + bs]) for i in range(0, len(s.qids), bs)])


# ----------------------------------------------------------------------------------------------------- driver
def seed_metrics(plist: list, s: Split) -> dict:
    """Per-query metrics averaged over seeds (what selection averages too); plist = one probability tensor per seed."""
    ms = [metrics(p, s) for p in plist]
    return {m: np.mean([x[m] for x in ms], 0) for m in ms[0]}


def run(cfg: Config, tag: str, teachers: tuple = (), rows: tuple | None = None) -> dict:
    out = cfg.work / "dense" / tag
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
    t0 = time.time()
    log(f"== dense decision experiment v2 on {tag} ({time.strftime('%F %T')})")
    calib = Cache(cfg.work / "features" / tag / "calib")
    cthr = split_spec(cfg, "calib").threshold
    A, B = fit_platt_raw(calib.r, (calib.grades >= cthr).astype(np.float32))   # judged positive vs the rest
    import os
    open_test = os.environ.get("RERANK_OPEN_TEST") == "1"     # DL19/20 are loaded only for the explicit test step
    splits = {n: Split(cfg, tag, n) for n in TRAIN + (SELECT,) + (TEST if open_test else ()) + (GUARD,)}
    log("pools: " + ", ".join(f"{n} {len(s.qids)}" for n, s in splits.items()))
    ref0 = {n: A * s.r + B for n, s in splits.items()}
    d = fit_offset(ref0, splits)
    ref1 = {n: v + d for n, v in ref0.items()}
    d3 = fit_shift3(ref0, splits)
    log(f"platt A={A:.4f} B={B:.4f}; DL22/23 offset (passage BCE) {d:+.4f}; shift (all three losses) {d3:+.4f}")
    glm = fit_glm(ref1, splits)
    sig = lambda ref: {n: torch.sigmoid(v) * splits[n].valid for n, v in ref.items()}
    seeds = {"platt": [sig(ref0)], "offset": [sig(ref1)], "shift3": [sig({n: v + d3 for n, v in ref0.items()})],
             "scoreglm": [sig(glm)]}
    specs = {spec for spec in teachers}
    teach = {}
    for spec in sorted(specs):
        teach[spec] = {n: load_teacher(cfg, splits[n], spec) for n in TRAIN}
        log(f"teacher {spec}: " + ", ".join(f"{n} {int((~torch.isnan(v['dist'][:, 0])).sum())}/{len(splits[n].qids)} pools"
                                           for n, v in teach[spec].items()))
    rows = rows or (("ffn",) + tuple(SIZES) + ("att-512x3-nocount",) + tuple(f"att-512x3+{t}" for t in sorted(specs))
                    + tuple(f"att-512x3+{t}~mean" for t in sorted(specs) if "+" in t))
    ref_sel = {SELECT: summary(metrics(seeds["offset"][0][SELECT], splits[SELECT])),
               GUARD: summary(metrics(seeds["offset"][0][GUARD], splits[GUARD]))}
    chosen, seldetail, sel_mae = {}, {}, {}
    for row in rows:
        _, spec, kind = parse_row(row)
        if spec and spec not in teach:
            raise ValueError(f"row {row}: teacher {spec} not loaded (pass it in teachers)")
        tch = {n: {**v, "kind": kind} for n, v in teach[spec].items()} if spec else None
        cache = out / f"snaps_v2_{row}.pt"
        if cache.exists():
            snaps = torch.load(cache)
        else:
            snaps = {sd: train_head(row, splits, ref1, tch, sd, log) for sd in SEEDS}
            torch.save(snaps, cache)
        cand = []
        for st in STEPS:
            ms = {k: [summary(metrics(snaps[sd][st][k], splits[k])) for sd in SEEDS] for k in (SELECT, GUARD)}
            avg = {k: {m: float(np.mean([x[m] for x in v])) for m in v[0]} for k, v in ms.items()}
            ok = (avg[SELECT]["pass_brier"] <= TOL_PASS * ref_sel[SELECT]["pass_brier"]
                  and avg[SELECT]["ans_brier"] <= ref_sel[SELECT]["ans_brier"] + TOL_ANS
                  and avg[GUARD]["weak_brier"] <= TOL_PASS * ref_sel[GUARD]["weak_brier"])
            cand.append((st, ok, avg[SELECT]["count_mae"], avg[SELECT]["pass_brier"], avg[GUARD]["weak_brier"]))
        # promote a later step only if strictly better DL21 count MAE than the start; ties -> earlier step
        good = [c for c in cand if c[1] and (c[0] == 0 or c[2] < cand[0][2])]
        # a warm-started head may fail every guard at step 0 too: fall back to the reference (offset) explicitly
        best = min(good, key=lambda c: (c[2], c[3], c[0])) if good else None
        if best is None:                                          # no eligible checkpoint at all: reference stands
            chosen[row], sel_mae[row] = "ref", ref_sel[SELECT]["count_mae"]
            seeds[row] = seeds["offset"] * len(SEEDS)
            seeds[f"{row}@{STEPS[-1]}"] = [snaps[sd][STEPS[-1]] for sd in SEEDS]
            chosen[f"{row}@{STEPS[-1]}"] = STEPS[-1]
            seldetail[row] = [{"step": c[0], "eligible": c[1], "dl21_count_mae": round(c[2], 4),
                               "dl21_pass_brier": round(c[3], 5), "seldev_weak_brier": round(c[4], 5)} for c in cand]
            log(f"{row}: no eligible checkpoint, reference (offset) kept")
            continue
        chosen[row], sel_mae[row] = best[0], best[2]
        seldetail[row] = [{"step": c[0], "eligible": c[1], "dl21_count_mae": round(c[2], 4),
                           "dl21_pass_brier": round(c[3], 5), "seldev_weak_brier": round(c[4], 5)} for c in cand]
        seeds[row] = [snaps[sd][best[0]] for sd in SEEDS]
        seeds[f"{row}@{STEPS[-1]}"] = [snaps[sd][STEPS[-1]] for sd in SEEDS]
        chosen[f"{row}@{STEPS[-1]}"] = STEPS[-1]
        log(f"{row}: chosen step {best[0]}" + ("" if best[0] else " (start kept: no step cleared the rule)"))
    if not open_test:                                         # selection only: no test pools, files or numbers
        (out / "selection.json").write_text(json.dumps({"backbone": tag, "offset": d, "shift3": d3, "chosen_step": chosen,
                                                        "selection": seldetail}, indent=2))
        log("== selection done; DL19/20 not loaded (set RERANK_OPEN_TEST=1 for the locked test step)")
        return {"backbone": tag, "chosen_step": chosen, "test": "not loaded"}
    # ------------------------------------------------------------- test: DL19, DL20, pooled; seeds averaged per query
    res = {"version": 2, "backbone": tag, "platt": [A, B], "offset": d, "shift3": d3, "chosen_step": chosen,
           "selection": seldetail, "selection_reference": ref_sel, "teachers": sorted(teach), "rows": {}}
    M = ("count_ae", "pass_brier", "ans_brier", "f1")
    per = {row: {k: seed_metrics([p[k] for p in pl], splits[k]) for k in TEST + (SELECT,)} for row, pl in seeds.items()}
    for row, pl in list(seeds.items()):                       # the seed ensemble, labelled separately
        if len(pl) > 1 and "@" not in row:
            per[f"{row}-ens"] = {k: metrics(torch.stack([p[k] for p in pl]).mean(0), splits[k]) for k in TEST + (SELECT,)}
            chosen[f"{row}-ens"] = chosen[row]
    pool = lambda m: {x: np.concatenate([m[k][x] for k in TEST]) for x in m[TEST[0]]}
    for row, ms in per.items():
        r = {k: summary(ms[k]) for k in TEST}
        pooled = pool(ms)
        r["pooled"], r["dl21"] = summary(pooled), summary(ms[SELECT])
        for refname in ("offset", "shift3"):
            bp = pool(per[refname])
            r[f"vs_{refname}"] = {m: {**{k: bootstrap(ms[k][m], per[refname][k][m]) for k in TEST},
                                      "pooled": bootstrap(pooled[m], bp[m])} for m in M}
        base, spec, kind = parse_row(row.split("@")[0].replace("-ens", ""))
        if spec:
            suffix = row[len(row.split("@")[0].replace("-ens", "")):] if ("@" in row or row.endswith("-ens")) else ""
            twin = base + suffix
            if twin in per:
                tp = pool(per[twin])
                r["vs_twin"] = {"twin": twin, **{m: bootstrap(pooled[m], tp[m]) for m in M}}
                if row in sel_mae and base in sel_mae:
                    r["promoted_over_twin_on_dl21"] = bool(sel_mae[row] < sel_mae[base])
        res["rows"][row] = r
        np.savez_compressed(out / f"perquery_{row}.npz", qids=np.array(sum((splits[k].qids for k in TEST), [])),
                            **{m: pooled[m] for m in pooled})
    for row, pl in seeds.items():                              # per-seed, per-query test metrics (for seed spread)
        if len(pl) > 1:
            np.savez_compressed(out / f"perseed_{row}.npz", **{f"s{sd}_{m}": np.concatenate(
                [metrics(p[k], splits[k])[m] for k in TEST]) for sd, p in zip(SEEDS, pl) for m in M})
    res["seconds"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    (out / "tables.md").write_text(tables(res))
    log(f"== done in {res['seconds']}s -> {out}/results.json, tables.md")
    return {"backbone": tag, "rows": {k: v["pooled"] for k, v in res["rows"].items()}}


def tables(res: dict) -> str:
    """Validation-only unless RERANK_OPEN_TEST=1 (review round 3: lock choices before reading DL19/20)."""
    import os
    if os.environ.get("RERANK_OPEN_TEST") != "1":
        L = [f"# Dense decision experiment v2: {res['backbone']} (validation only; test sealed)", "",
             f"offset {res['offset']:+.4f}; shift3 {res['shift3']:+.4f}. Selection on DL21 with guards.", "",
             "| row | step | DL21 count MAE | DL21 signed | DL21 passage Brier | DL21 ans. Brier | DL21 F1 | DL21 abstain |",
             "|---|---|---|---|---|---|---|---|"]
        for row, r in res["rows"].items():
            d = r["dl21"]
            L.append(f"| {row} | {res['chosen_step'].get(row, '-')} | {d['count_mae']:.3f} | {d['count_signed']:+.3f} | "
                     f"{d['pass_brier']:.4f} | {d['ans_brier']:.4f} | {d['f1']:.3f} | {d['abstain']:.2f} |")
        tw = {row: r for row, r in res["rows"].items() if "promoted_over_twin_on_dl21" in r}
        if tw:
            L += ["", "| teacher row | promoted over its human-only twin on DL21 |", "|---|---|"]
            L += [f"| {row} | {r['promoted_over_twin_on_dl21']} |" for row, r in tw.items()]
        return "\n".join(L) + "\n"
    L = [f"# Dense decision experiment v2: {res['backbone']}", "",
         f"Platt on calib A={res['platt'][0]:.4f} B={res['platt'][1]:.4f}; DL22/23 offset {res['offset']:+.4f} "
         f"(passage BCE); shift3 {res['shift3']:+.4f} (passage + count + answerability). Test = DL19 + DL20 pooled; "
         "per-query metrics averaged over seeds (`-ens` rows: seed ensemble). Count and F1 are over the full top 100 "
         "(qrel proxy: unjudged = not relevant). Differences with 95% paired bootstrap; negative ΔMAE is better.", "",
         "| row | step | count MAE | signed | passage Brier | ans. Brier | F1 | mean k | ΔMAE vs shift3 | ΔF1 vs shift3 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    ci = lambda x: f"{x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
    for row, r in res["rows"].items():
        p, v = r["pooled"], r["vs_shift3"]
        L.append(f"| {row} | {res['chosen_step'].get(row, '-')} | {p['count_mae']:.3f} | {p['count_signed']:+.3f} | "
                 f"{p['pass_brier']:.4f} | {p['ans_brier']:.4f} | {p['f1']:.3f} | {p['mean_k']:.2f} | "
                 f"{ci(v['count_ae']['pooled'])} | {ci(v['f1']['pooled'])} |")
    tw = {row: r for row, r in res["rows"].items() if "vs_twin" in r}
    if tw:
        L += ["", "Teacher vs the same head without it (pooled DL19+20):", "",
              "| row | twin | promoted on DL21 | ΔMAE [95% CI] | ΔF1 [95% CI] | Δpassage Brier [95% CI] |",
              "|---|---|---|---|---|---|"]
        ci4 = lambda x: f"{x['diff']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"
        for row, r in tw.items():
            v = r["vs_twin"]
            L.append(f"| {row} | {v['twin']} | {r.get('promoted_over_twin_on_dl21', '-')} | {ci(v['count_ae'])} | "
                     f"{ci(v['f1'])} | {ci4(v['pass_brier'])} |")
    L += ["", "Per year (count MAE / F1):", "", "| row | DL19 | DL20 | DL21 (selection) |", "|---|---|---|---|"]
    for row, r in res["rows"].items():
        L.append(f"| {row} | {r['dl19']['count_mae']:.3f} / {r['dl19']['f1']:.3f} | "
                 f"{r['dl20']['count_mae']:.3f} / {r['dl20']['f1']:.3f} | {r['dl21']['count_mae']:.3f} / {r['dl21']['f1']:.3f} |")
    return "\n".join(L) + "\n"
