"""Second round (after adapt.py's held-out report): can the unseen-collection decisions get better? Same 13 BEIR
collections, cached GPU scores, released head. Candidates, fixed before running:
    bce14   refit the offset by cross-entropy on the 14 calibration queries (adapt.py's selected method)
    f1_14   choose the offset that maximises the mean F1 of the decisions on the 14 calibration queries
            (grid -12..16, step 0.05; ties: the value closest to the cross-entropy fit)
    bce39   as bce14 on 39 queries: the 14 calibration + validation half A (25, seed 13)
    f1_39   as f1_14 on the same 39
Selection: mean F1 on validation half B (25 queries per collection with validation; disjoint from every fit).
Held-out: each method refitted with all the labels it is allowed (14, or 14 + 50 validation = 64) and reported.
    PYTHONPATH=inference:training:baseline python -B results/unseen/adapt2.py > results/unseen/adapt2.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from adapt import KMAX, f1, fit, load  # noqa: E402

GRID = np.arange(-12, 16.0001, 0.05)


def main() -> None:
    data, trec = load()
    rng = np.random.default_rng(13)

    def decide(r, c):
        p = 1 / (1 + np.exp(-(r["z"] + c)))
        from decisionranker.decision import expected_f1_curve
        curve = expected_f1_curve(p[r["order"]], max_k=KMAX)
        return [r["ids"][i] for i in r["order"][:int(np.argmax(curve))]], float(p.sum())

    def fit_bce(rows):
        try:
            return fit([r["z"] for r in rows], [r["y"] for r in rows], False, trec)[1]
        except IndexError:      # LBFGS line search failed; the objective is convex in c: bisect its derivative
            lo, hi = -30.0, 30.0
            for _ in range(200):
                c = (lo + hi) / 2
                g = np.mean([np.mean(1 / (1 + np.exp(-(r["z"] + c))) - r["y"]) for r in rows if len(r["y"])])
                lo, hi = (c, hi) if g < 0 else (lo, c)
            return (lo + hi) / 2

    def fit_f1(rows):
        c0 = fit_bce(rows)
        score = np.array([np.mean([f1(decide(r, c)[0], r["rel"]) for r in rows]) for c in GRID])
        best = np.flatnonzero(score >= score.max() - 1e-12)
        return float(GRID[best[np.argmin(np.abs(GRID[best] - c0))]])

    out, val, held = {"collections": {}}, [], []
    for beir, d in data.items():
        cal = [r for r in d["rows"] if r["split"] == "calibration"]
        v = [r for r in d["rows"] if r["split"] == "validation"]
        h = [r for r in d["rows"] if r["split"] == "heldout"]
        perm = rng.permutation(len(v))
        va, vb = [v[i] for i in perm[:len(v) // 2]], [v[i] for i in perm[len(v) // 2:]]
        cv = {"bce14": fit_bce(cal), "f1_14": fit_f1(cal), "bce39": fit_bce(cal + va), "f1_39": fit_f1(cal + va)}
        ch = {"bce14": cv["bce14"], "f1_14": cv["f1_14"], "bce64": fit_bce(cal + v), "f1_64": fit_f1(cal + v)}
        res = {}
        for name, rows, cs in (("validation_B", vb, cv), ("heldout", h, ch)):
            res[name] = {}
            for mm, c in cs.items():
                fs = [f1(decide(r, c)[0], r["rel"]) for r in rows]
                mae = [abs(decide(r, c)[1] - len(r["rel"])) for r in rows]
                res[name][mm] = {"f1": float(np.mean(fs)) if fs else None, "count_mae": float(np.mean(mae)) if mae else None}
                (val if name == "validation_B" else held).append((beir, mm, fs))
        out["collections"][beir] = {"name": d["name"], "offsets_validation": cv, "offsets_heldout": ch, **res}
        print(f"{d['name']:14s} " + "  ".join(f"{k} {v['f1']:.3f}" for k, v in res["heldout"].items()),
              file=sys.stderr, flush=True)

    def pooled(rows, mm):
        xs = [x for b, m, fs in rows if m == mm for x in fs]
        return float(np.mean(xs))
    out["validation_B_f1"] = {mm: pooled(val, mm) for mm in ("bce14", "f1_14", "bce39", "f1_39")}
    out["heldout_f1"] = {mm: pooled(held, mm) for mm in ("bce14", "f1_14", "bce64", "f1_64")}

    def interval(a, b):
        groups = {}
        for beir, mm, fs in held:
            groups.setdefault(beir, {})[mm] = np.array(fs)
        diff = {k: g[a] - g[b] for k, g in groups.items()}
        n = sum(len(x) for x in diff.values())
        bs = np.zeros(2000)
        r2 = np.random.default_rng(13)
        for x in diff.values():
            bs += x[r2.integers(len(x), size=(2000, len(x)))].sum(1) / n
        lo, hi = np.quantile(bs, [0.025, 0.975])
        return {"mean": float(sum(x.sum() for x in diff.values()) / n), "ci95": [float(lo), float(hi)]}
    out["heldout_intervals"] = {f"{a} - bce14": interval(a, "bce14") for a in ("f1_14", "bce64", "f1_64")}
    print("validation B:", {k: round(v, 3) for k, v in out["validation_B_f1"].items()}, file=sys.stderr)
    print("held-out:", {k: round(v, 3) for k, v in out["heldout_f1"].items()}, file=sys.stderr)
    print("intervals:", {k: (round(v["mean"], 3), [round(x, 3) for x in v["ci95"]]) for k, v in out["heldout_intervals"].items()}, file=sys.stderr)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
