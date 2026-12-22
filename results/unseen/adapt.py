"""How should DecisionRanker adapt to an unseen collection? Thirteen BEIR collections (paper Section 5.8, Appendix E).

Per collection: BM25's top 30 (export_pools.py), scored by the frozen Ettin-400m on a Kaggle T4 (work/unseen13/scored/),
the released head unchanged. Three disjoint query sets per collection, drawn with seed 13 (domains.py):
14 calibration (fit), 50 validation (choose the method; TREC-COVID and Touche have none), up to 50 held-out (report).

Methods, fixed before any validation or held-out number was seen:
    trec           the released TREC DL offset, no adaptation
    offset         refit the one offset c on the calibration queries (DecisionRanker.recalibrate)
    slope          refit a slope s and the offset: logit = s * z + c, where z is the released logit without offset
    offset+fb      offset, but if the calibration-best fixed length scored higher on the calibration queries, use it
    slope+fb       slope, with the same fallback
    fixed          baseline: always return the calibration-best fixed length k (1..10) in the reranker's order
The method with the highest pooled mean F1 on the validation queries is selected; held-out numbers are reported for all.
F1: an empty return on a pool with no judged-relevant document scores 1. Intervals: 2,000 bootstrap resamples of the
held-out queries, stratified by collection, seed 13. As in BEIR's evaluator (ignore_identical_ids), a candidate whose
id equals the query id is dropped before scoring; only ArguAna has such candidates (the query argument itself).

    PYTHONPATH=inference:training:baseline python -B results/unseen/adapt.py > results/unseen/adapt.json
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

from decisionranker.core.decide import ranking as report_order
from decisionranker.decision import expected_f1_curve
from decisionranker.model import KMAX, DecisionRanker

ROOT = Path(__file__).resolve().parents[2]
POOLS, SCORED = ROOT / "work" / "unseen13", ROOT / "work" / "unseen13" / "scored"
POOLS100, SCORED100 = ROOT / "work" / "unseen13_d100", ROOT / "work" / "unseen13_d100" / "scored"
METHODS = ("trec", "offset", "slope", "offset+fb", "slope+fb", "fixed")


def f1(returned, rel: set) -> float:
    if not returned and not rel:
        return 1.0
    if not returned or not rel:
        return 0.0
    return 2 * len(set(returned) & rel) / (len(returned) + len(rel))


def fit(zs: list, ys: list, slope: bool, c0: float) -> tuple[float, float]:
    """Minimise the per-query averaged cross-entropy of sigmoid(s * z + c) (s = 1 unless slope)."""
    z = [torch.from_numpy(a) for a in zs]
    y = [torch.from_numpy(b) for b in ys]
    s = torch.tensor([1.0], dtype=torch.float64, requires_grad=slope)
    c = torch.tensor([c0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([c, s] if slope else [c], max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.stack([torch.nn.functional.binary_cross_entropy_with_logits(s * a + c, b)
                            for a, b in zip(z, y)]).mean()
        loss.backward()
        return loss
    opt.step(closure)
    return float(s.detach()), float(c.detach())


def load(depth: int = 30):
    """Per collection: rows with the released logit z (offset 0), labels and the reranker order."""
    m = DecisionRanker.load()
    trec = m.offset
    data = {}
    pools, scored = (POOLS, SCORED) if depth == 30 else (POOLS100, SCORED100)
    for f in sorted(pools.glob("*.json.gz")):
        d = json.load(gzip.open(f, "rt", encoding="utf-8"))
        sc = np.load(scored / f"{d['beir']}.npz")
        assert list(sc["qids"]) == [r["qid"] for r in d["rows"]], d["beir"]
        rows = []
        for i, r in enumerate(d["rows"]):
            H, R = sc[f"H{i}"], sc[f"R{i}"]
            ids = [str(x) for x in r["ids"]]
            keep = [j for j, x in enumerate(ids) if x != str(r["qid"])]        # BEIR's ignore_identical_ids: a query's own
            H, R, ids = H[keep], R[keep], [ids[j] for j in keep]               # document is never a candidate (ArguAna)
            z = m.logits(H, R, offset=0.0).double().numpy()
            rel = set(r["relevant"])
            rows.append({"split": r["split"], "qid": r["qid"], "ids": ids, "H": H, "R": R, "z": z, "rel": rel & set(ids), "rel_all": rel,
                         "y": np.array([1.0 if x in rel else 0.0 for x in ids]), "order": report_order(R, np.array(ids))})
        data[d["beir"]] = {"name": d["name"], "rows": rows}
    return data, trec


def main() -> None:
    m = DecisionRanker.load()
    data, trec = load()

    def decide(r, s, c):
        p = 1 / (1 + np.exp(-(s * r["z"] + c)))
        curve = expected_f1_curve(p[r["order"]], max_k=KMAX)
        k = int(np.argmax(curve))
        return [r["ids"][i] for i in r["order"][:k]], float(p.sum())

    def fixed(r, k):
        return [r["ids"][i] for i in r["order"][:k]]

    out, per = {"model": f'{m.info["name"]} {m.info["version"]}', "trec_offset": trec, "collections": {}}, []
    for beir, d in data.items():
        cal = [r for r in d["rows"] if r["split"] == "calibration"]
        s1, c1 = fit([r["z"] for r in cal], [r["y"] for r in cal], False, trec)
        s2, c2 = fit([r["z"] for r in cal], [r["y"] for r in cal], True, c1)
        kf = max(range(1, KMAX + 1), key=lambda k: np.mean([f1(fixed(r, k), r["rel"]) for r in cal]))
        cal_f1 = lambda s, c: np.mean([f1(decide(r, s, c)[0], r["rel"]) for r in cal])   # noqa: E731
        fixed_cal = np.mean([f1(fixed(r, kf), r["rel"]) for r in cal])
        fb1, fb2 = fixed_cal > cal_f1(s1, c1), fixed_cal > cal_f1(s2, c2)
        params = {"trec": (1.0, trec), "offset": (s1, c1), "slope": (s2, c2)}
        res = {sp: {mm: [] for mm in METHODS} for sp in ("validation", "heldout")}
        mae = {sp: {mm: [] for mm in ("trec", "offset", "slope")} for sp in ("validation", "heldout")}
        for r in d["rows"]:
            if r["split"] == "calibration":
                continue
            got = {mm: decide(r, *params[mm]) for mm in params}
            ret = {mm: got[mm][0] for mm in params}
            ret["fixed"] = fixed(r, kf)
            ret["offset+fb"] = ret["fixed"] if fb1 else ret["offset"]
            ret["slope+fb"] = ret["fixed"] if fb2 else ret["slope"]
            for mm in METHODS:
                res[r["split"]][mm].append(f1(ret[mm], r["rel"]))
            for mm in params:
                mae[r["split"]][mm].append(abs(got[mm][1] - len(r["rel"])))
            per.append({"beir": beir, "split": r["split"], "qid": r["qid"], "relevant_in_pool": len(r["rel"]),
                        "f1": {mm: res[r["split"]][mm][-1] for mm in METHODS},
                        "k": {mm: len(ret[mm]) for mm in METHODS}})
        held = [p for p in per if p["beir"] == beir and p["split"] == "heldout"]
        out["collections"][beir] = {
            "name": d["name"], "calibration": len(cal), "validation": len(res["validation"]["trec"]),
            "heldout": len(held), "offset": c1, "slope_fit": [s2, c2], "fixed_k": kf,
            "fallback_to_fixed": {"offset+fb": bool(fb1), "slope+fb": bool(fb2)},
            "empty_pools_heldout": sum(p["relevant_in_pool"] == 0 for p in held),
            "mean_relevant_in_pool_heldout": float(np.mean([p["relevant_in_pool"] for p in held])),
            "f1": {sp: {mm: float(np.mean(v)) if v else None for mm, v in res[sp].items()} for sp in res},
            "count_mae": {sp: {mm: float(np.mean(v)) if v else None for mm, v in mae[sp].items()} for sp in mae},
            "abstain_heldout": {mm: float(np.mean([p["k"][mm] == 0 for p in held])) for mm in METHODS},
            "best_prefix_in_hindsight_heldout": float(np.mean([
                max([1.0 if not r["rel"] else 0.0] + [f1(fixed(r, k), r["rel"]) for k in range(1, KMAX + 1)])
                for r in data[beir]["rows"] if r["split"] == "heldout"]))}
        print(f"{d['name']:14s} c {c1:6.2f}  s,c {s2:5.2f},{c2:6.2f}  k {kf}  fb {int(fb1)}{int(fb2)}  held-out F1 "
              + "  ".join(f"{mm} {np.mean(res['heldout'][mm]):.3f}" for mm in METHODS), file=sys.stderr, flush=True)

    val = {mm: float(np.mean([p["f1"][mm] for p in per if p["split"] == "validation"])) for mm in METHODS}
    chosen = max(("offset", "slope", "offset+fb", "slope+fb"), key=lambda mm: val[mm])
    rng = np.random.default_rng(13)
    held = [p for p in per if p["split"] == "heldout"]
    groups = {}
    for p in held:
        groups.setdefault(p["beir"], []).append(p)

    def interval(a: str, b: str) -> dict:
        diff = {k: np.array([p["f1"][a] - p["f1"][b] for p in g]) for k, g in groups.items()}
        n = sum(len(v) for v in diff.values())
        bs = np.zeros(2000)
        for v in diff.values():
            bs += v[rng.integers(len(v), size=(2000, len(v)))].sum(1) / n
        lo, hi = np.quantile(bs, [0.025, 0.975])
        return {"mean": float(sum(v.sum() for v in diff.values()) / n), "ci95": [float(lo), float(hi)]}

    out["validation_f1_pooled"] = val
    out["selected_on_validation"] = chosen
    out["heldout_pooled"] = {
        "queries": len(held), "collections": len(groups),
        "f1": {mm: float(np.mean([p["f1"][mm] for p in held])) for mm in METHODS},
        f"{chosen} - trec": interval(chosen, "trec"), f"{chosen} - fixed": interval(chosen, "fixed"),
        f"{chosen} - offset": interval(chosen, "offset"), "offset - trec": interval("offset", "trec")}
    out["per_query"] = per
    print("validation F1:", {k: round(v, 3) for k, v in val.items()}, "-> selected", chosen, file=sys.stderr)
    print("held-out F1:", {k: round(v, 3) for k, v in out["heldout_pooled"]["f1"].items()}, file=sys.stderr)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
