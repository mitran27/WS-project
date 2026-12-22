"""Leave-one-collection-out fine-tuning: does training the head on other collections make it transfer further?
(paper Appendix E). Settings fixed before running:
    start     the validation-selected head of head_compare.py: mix@100, seed 13 (Jev + Gemini Decision pretraining,
              then 100 steps of TREC DL 2022-23 labels)
    data      for each left-out collection, the calibration + validation pools of the other 12 (labels = BEIR qrels);
              no held-out pool of any collection is trained on
    objective per-query averaged binary cross-entropy of sigmoid(A r + B + c_k + head), one learned offset c_k per
              training collection (initialised by the 14-query refit), AdamW lr 1e-5, weight decay 0.01,
              300 steps of 16 pools, seed 13
    test      the left-out collection: offset refitted on its 14 calibration queries; validation and held-out F1 and
              count error, against the start head with the same refit
Kept only if the pooled validation F1 of the left-out collections improves.
    PYTHONPATH=inference:training:baseline python -B results/unseen/loco.py > results/unseen/loco.json
Each fold reseeds (13), so folds can run on separate GPUs: LOCO_FOLDS=arguana,fiqa ... > part.json, then
    PYTHONPATH=inference:training:baseline python -B results/unseen/loco.py merge part*.json > results/unseen/loco.json
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from adapt import KMAX, f1, fit, load  # noqa: E402
from decisionranker.decision import expected_f1_curve  # noqa: E402
from decisionranker.model import DecisionRanker, Head  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STEPS, BATCH, LR = 300, 16, 1e-5
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def tensors(r, m):
    x = torch.from_numpy(np.asarray(r["H"], np.float16).astype(np.float32))[None].to(DEV)
    rr = torch.from_numpy(np.asarray(r["R"], np.float32))[None].to(DEV)
    mk = torch.ones_like(rr, dtype=torch.bool)
    return x, (rr - m.mu) / m.sd * mk, mk


def logits(head, rows, m):
    out = []
    with torch.no_grad():
        for r in rows:
            base = m.A * r["R"].astype(np.float64) + m.B
            out.append(base if len(r["R"]) == 0 else base + head(*tensors(r, m))[0].double().cpu().numpy())
    return out


def evaluate(head, d, m, trec):
    rows = d["rows"]
    zs = logits(head, rows, m)
    cal = [i for i, r in enumerate(rows) if r["split"] == "calibration"]
    c = fit([zs[i] for i in cal], [rows[i]["y"] for i in cal], False, trec)[1]
    res = {}
    for i, r in enumerate(rows):
        if r["split"] == "calibration":
            continue
        p = 1 / (1 + np.exp(-(zs[i] + c)))
        k = int(np.argmax(expected_f1_curve(p[r["order"]], max_k=KMAX)))
        res.setdefault(r["split"], {"f1": [], "mae": []})
        res[r["split"]]["f1"].append(f1([r["ids"][j] for j in r["order"][:k]], r["rel"]))
        res[r["split"]]["mae"].append(abs(p.sum() - len(r["rel"])))
    return res


def main() -> None:
    data, trec = load()
    m = DecisionRanker.load()
    hc = m.info["head"]
    start = Head(hc["dim"], hc["width"], hc["depth"], hc["heads"])
    own = start.state_dict()
    st = torch.load(ROOT / "work/round3/replay_h100/heavy-mix-13.pt", map_location="cpu", weights_only=False)["_state_100"]
    start.load_state_dict({k: v for k, v in st.items() if k in own})
    start.to(DEV).eval()
    base_z = {b: logits(start, d["rows"], m) for b, d in data.items()}
    c0 = {}
    for b, d in data.items():
        cal = [i for i, r in enumerate(d["rows"]) if r["split"] == "calibration"]
        c0[b] = fit([base_z[b][i] for i in cal], [d["rows"][i]["y"] for i in cal], False, trec)[1]
    out = {"settings": {"steps": STEPS, "batch": BATCH, "lr": LR, "start": "mix@100 seed 13", "device": str(DEV)}, "folds": {}}
    folds = os.environ.get("LOCO_FOLDS", "").split(",") if os.environ.get("LOCO_FOLDS") else list(data)
    for left in folds:
        t0 = time.time()
        torch.manual_seed(13)
        train = [(b, r) for b, d in data.items() if b != left for r in d["rows"]
                 if r["split"] in ("calibration", "validation") and len(r["R"]) > 0]
        head = copy.deepcopy(start).train()
        offs = torch.nn.ParameterDict({b.replace("-", "_"): torch.nn.Parameter(torch.tensor(c0[b], device=DEV)) for b in data if b != left})
        opt = torch.optim.AdamW([{"params": head.parameters(), "weight_decay": 0.01},
                                 {"params": offs.parameters(), "weight_decay": 0.0}], lr=LR)
        g = np.random.default_rng(13)
        for step in range(STEPS):
            batch = [train[i] for i in g.choice(len(train), BATCH, replace=False)]
            loss = 0.0
            for b, r in batch:
                lg = m.A * torch.from_numpy(r["R"].astype(np.float32)).to(DEV) + m.B + offs[b.replace("-", "_")] + head(*tensors(r, m))[0]
                loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(lg, torch.from_numpy(r["y"].astype(np.float32)).to(DEV))
            opt.zero_grad()
            (loss / BATCH).backward()
            opt.step()
        head.eval()
        before, after = evaluate(start, data[left], m, trec), evaluate(head, data[left], m, trec)
        out["folds"][left] = {"name": data[left]["name"], "train_pools": len(train),
                              "start": {s: {k: [float(x) for x in v] for k, v in r.items()} for s, r in before.items()},
                              "loco": {s: {k: [float(x) for x in v] for k, v in r.items()} for s, r in after.items()}}
        msg = " ".join(f"{s} F1 {np.mean(before[s]['f1']):.3f}->{np.mean(after[s]['f1']):.3f} "
                       f"MAE {np.mean(before[s]['mae']):.2f}->{np.mean(after[s]['mae']):.2f}" for s in after)
        print(f"{data[left]['name']:14s} {msg}  ({time.time() - t0:.0f} s)", file=sys.stderr, flush=True)
    print(json.dumps(summarise(out) if len(out["folds"]) == len(data) else out, indent=1))


def summarise(out: dict) -> dict:
    out["folds"] = dict(sorted(out["folds"].items()))

    def pooled(arm, split, key):
        xs = [x for f in out["folds"].values() if split in f[arm] for x in f[arm][split][key]]
        return float(np.mean(xs))
    out["pooled"] = {s: {a: {k: pooled(a, s, k) for k in ("f1", "mae")} for a in ("start", "loco")} for s in ("validation", "heldout")}
    rng, bs = np.random.default_rng(13), np.zeros(2000)
    diff = {b: np.array(f["loco"]["heldout"]["f1"]) - np.array(f["start"]["heldout"]["f1"]) for b, f in out["folds"].items()}
    n = sum(len(x) for x in diff.values())
    for x in diff.values():
        bs += x[rng.integers(len(x), size=(2000, len(x)))].sum(1) / n
    out["heldout_loco_minus_start_f1"] = {"mean": float(sum(x.sum() for x in diff.values()) / n),
                                          "ci95": [float(q) for q in np.quantile(bs, [0.025, 0.975])]}
    out["kept"] = out["pooled"]["validation"]["loco"]["f1"] > out["pooled"]["validation"]["start"]["f1"]
    print(json.dumps({k: out[k] for k in ("pooled", "heldout_loco_minus_start_f1", "kept")}, indent=1), file=sys.stderr)
    return out


def merge(paths: list) -> None:
    parts = [json.loads(Path(q).read_text()) for q in paths]
    out = {"settings": parts[0]["settings"], "folds": {}}
    for x in parts:
        assert x["settings"] == out["settings"], "parts ran with different settings"
        out["folds"].update(x["folds"])
    assert len(out["folds"]) == 13, sorted(out["folds"])
    print(json.dumps(summarise(out), indent=1))


if __name__ == "__main__":
    merge(sys.argv[2:]) if sys.argv[1:2] == ["merge"] else main()
