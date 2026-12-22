"""Do the teacher-trained heads transfer to unseen collections better than DecisionRanker v1? (paper Appendix E)
Same 13 BEIR collections, splits and cached GPU scores as adapt.py; no API calls. Every head below is an existing
checkpoint of the Phase 2 1024x4 study (work/round3/replay_h100/heavy-<arm>-<seed>.pt, seeds 13-15) or of the
three-year study (v2 = J58, seed 13). Arms, fixed before running:
    none          no head: logit = A r + B + c
    v1            the released head
    v2            DecisionRanker v2 (pretrained on Jev's counts for 58k pools, then human labels; step 100)
    mix@pre       pretrained on the Jev + Gemini Decision mixture only (no human labels)
    mix@100       mix@pre, then 100 steps on TREC DL 2022-23 human labels
    labels@pre    pretrained on human labels only;   labels@100: then 100 steps
    scratch@100   no pretraining, 100 steps on human labels
Seeded arms average the F1 and count error of their three seeds per query. Every arm refits its one offset by
cross-entropy on the 14 calibration queries of each collection. The arm with the best pooled validation F1 is
selected; held-out numbers are reported for all, with intervals against v1 (2,000 resamples stratified by collection).
    PYTHONPATH=inference:training:baseline python -B results/unseen/head_compare.py > results/unseen/head_compare.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from adapt import KMAX, f1, fit, load  # noqa: E402
from decisionranker.decision import expected_f1_curve  # noqa: E402
from decisionranker.model import DecisionRanker, Head  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RP = ROOT / "work" / "round3" / "replay_h100"


def heads() -> dict:
    m = DecisionRanker.load()
    hc = m.info["head"]

    def make(state):
        h = Head(hc["dim"], hc["width"], hc["depth"], hc["heads"])
        own = h.state_dict()
        h.load_state_dict({k: v for k, v in state.items() if k in own})
        return h.eval()
    out = {"v1": [m.head], "v2": [make(torch.load(ROOT / "checkpoints/decisionranker-v2/head.pt", map_location="cpu",
                                                  weights_only=True))]}
    for arm, key in (("mix@pre", "_state_pre"), ("mix@100", "_state_100"), ("labels@pre", "_state_pre"),
                     ("labels@100", "_state_100"), ("scratch@100", "_state_100")):
        out[arm] = [make(torch.load(RP / f"heavy-{arm.split('@')[0]}-{s}.pt", map_location="cpu", weights_only=False)[key])
                    for s in (13, 14, 15)]
    return m, out


def main() -> None:
    data, trec = load()
    m, H = heads()
    arms = ["none"] + list(H)
    res = {a: {"validation": {}, "heldout": {}} for a in arms}       # [beir] -> (f1 array, mae array)
    for beir, d in data.items():
        rows = d["rows"]
        for a in arms:
            per_seed = []
            for head in ([None] if a == "none" else H[a]):
                zs = []
                with torch.no_grad():
                    for r in rows:
                        base = m.A * r["R"].astype(np.float64) + m.B
                        if head is None or len(r["R"]) == 0:
                            zs.append(base)
                            continue
                        x = torch.from_numpy(np.asarray(r["H"], np.float16).astype(np.float32))[None]
                        rr = torch.from_numpy(np.asarray(r["R"], np.float32))[None]
                        mk = torch.ones_like(rr, dtype=torch.bool)
                        zs.append(base + head(x, ((rr - m.mu) / m.sd) * mk, mk)[0].double().numpy())
                cal = [i for i, r in enumerate(rows) if r["split"] == "calibration"]
                c = fit([zs[i] for i in cal], [rows[i]["y"] for i in cal], False, trec)[1]
                f, e = {}, {}
                for i, r in enumerate(rows):
                    if r["split"] == "calibration":
                        continue
                    p = 1 / (1 + np.exp(-(zs[i] + c)))
                    k = int(np.argmax(expected_f1_curve(p[r["order"]], max_k=KMAX)))
                    f.setdefault(r["split"], []).append(f1([r["ids"][j] for j in r["order"][:k]], r["rel"]))
                    e.setdefault(r["split"], []).append(abs(p.sum() - len(r["rel"])))
                per_seed.append((f, e))
            for split in ("validation", "heldout"):
                if split in per_seed[0][0]:
                    res[a][split][beir] = (np.mean([np.array(f[split]) for f, _ in per_seed], 0),
                                           np.mean([np.array(e[split]) for _, e in per_seed], 0))
        print(beir, " ".join(f"{a} {res[a]['heldout'][beir][0].mean():.3f}" for a in arms), file=sys.stderr, flush=True)

    def pooled(a, split, j):
        return float(np.concatenate([v[j] for v in res[a][split].values()]).mean())

    def interval(a, b, j):
        diff = {k: res[a]["heldout"][k][j] - res[b]["heldout"][k][j] for k in res[a]["heldout"]}
        n = sum(len(x) for x in diff.values())
        rng, bs = np.random.default_rng(13), np.zeros(2000)
        for x in diff.values():
            bs += x[rng.integers(len(x), size=(2000, len(x)))].sum(1) / n
        lo, hi = np.quantile(bs, [0.025, 0.975])
        return {"mean": float(sum(x.sum() for x in diff.values()) / n), "ci95": [float(lo), float(hi)]}

    out = {"arms": arms,
           "validation": {a: {"f1": pooled(a, "validation", 0), "count_mae": pooled(a, "validation", 1)} for a in arms},
           "heldout": {a: {"f1": pooled(a, "heldout", 0), "count_mae": pooled(a, "heldout", 1)} for a in arms}}
    out["selected_on_validation"] = max(arms, key=lambda a: out["validation"][a]["f1"])
    out["heldout_vs_v1"] = {a: {"f1": interval(a, "v1", 0), "count_mae": interval(a, "v1", 1)} for a in arms if a != "v1"}
    out["per_collection_heldout_f1"] = {b: {a: float(res[a]["heldout"][b][0].mean()) for a in arms} for b in data}
    for a in arms:
        v, h = out["validation"][a], out["heldout"][a]
        print(f"{a:12s} val F1 {v['f1']:.3f} MAE {v['count_mae']:.3f} | held-out F1 {h['f1']:.3f} MAE {h['count_mae']:.3f}",
              file=sys.stderr)
    print("selected:", out["selected_on_validation"], file=sys.stderr)
    for a, x in out["heldout_vs_v1"].items():
        print(f"{a:12s} - v1: F1 {x['f1']['mean']:+.3f} {[round(t, 3) for t in x['f1']['ci95']]}  MAE "
              f"{x['count_mae']['mean']:+.3f} {[round(t, 3) for t in x['count_mae']['ci95']]}", file=sys.stderr)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
