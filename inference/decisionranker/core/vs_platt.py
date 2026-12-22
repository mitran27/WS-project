"""What DecisionRanker's decisions gain over the reranker's standard calibration: a post-hoc analysis of the locked
DL19/20 predictions.

No model is trained or selected here. The rows are the locked predictions (Platt on MS MARCO calib, the same plus the
DL22/23 offset, i.e. DecisionRanker with its learned residual at zero, and DecisionRanker seeds 13-15 at step 100),
regenerated exactly as the locked pass and core/fixed_length.py do; the script first checks that it reproduces the
locked table. Per query: count error |sum_i p_i - n_rel|, F1 of the returned prefix at the expected-F1 cutoff (k = 0
abstains), answerability Brier and passage Brier over the judged passages, all from heads/dense.metrics as in the locked
pass. Head metrics are averaged over seeds per query. Contrasts are paired, with a year-stratified bootstrap over queries.
Run from the repo root:  PYTHONPATH=inference:training:baseline python -m decisionranker.core.vs_platt
"""
import json
from pathlib import Path

import numpy as np
import torch

from decisionranker.core.fixed_length import SEEDS, f1_at
from decisionranker.heads import dense as D
from decisionranker.pipeline import heavy_apply as H

YEARS, OUT = ("dl19", "dl20"), Path("results/tables")
LOCKED = {"platt": (14.386, 0.315, 0.1928, 0.1010, 0.278), "offset": (8.791, 0.507, 0.1306, 0.0229, 0.021),
          "head": (9.054, 0.499, 0.1340, 0.0220, 0.024)}   # pooled MAE, F1, passage Brier, answerability Brier, abstain
NAMES = {"count_ae": "count MAE", "f1": "F1", "pass_brier": "passage Brier", "ans_brier": "answerability Brier"}


def main():
    sp, inp = {}, {}
    for n in YEARS:
        sp[n], inp[n] = H.inputs(n)
    runs = {"platt": [{n: torch.sigmoid(inp[n]["off"] - H.off) * sp[n].valid for n in YEARS}],
            "offset": [{n: torch.sigmoid(inp[n]["off"]) * sp[n].valid for n in YEARS}],
            "head": [{n: H.apply("labels", sd, 100, inp[n]) for n in YEARS} for sd in SEEDS]}
    q = {}                                   # model -> year -> metric -> per-query array (seed-averaged)
    for name, rs in runs.items():
        per = [{n: D.metrics(r[n], sp[n]) for n in YEARS} for r in rs]
        q[name] = {n: {m: np.mean([x[n][m] for x in per], 0) for m in per[0][n]} for n in YEARS}
    best_k = json.loads((OUT / "fixed_length.json").read_text())["best_fixed_k_on_dl22_23"]
    q["fixed"] = {n: {"f1": f1_at(sp[n], np.full(len(sp[n].qids), best_k))} for n in YEARS}

    def pooled(name, m, idx=None):
        return float(np.concatenate([q[name][n][m] if idx is None else q[name][n][m][idx[n]] for n in YEARS]).mean())

    res = {"queries": sum(len(sp[n].qids) for n in YEARS), "best_fixed_k": best_k, "rows": {}, "contrasts": {}}
    for name in ("platt", "offset", "head"):
        got = tuple(pooled(name, m) for m in ("count_ae", "f1", "pass_brier", "ans_brier", "abstain"))
        assert np.allclose(got, LOCKED[name], atol=6e-4), (name, got)        # reproduces the locked table
        res["rows"][name] = dict(zip(("count_mae", "f1", "passage_brier", "answerability_brier", "abstain"), got))
    res["rows"]["fixed"] = {"f1": pooled("fixed", "f1")}
    pairs = {"DecisionRanker - Platt": ("head", "platt", tuple(NAMES)),
             "offset - Platt": ("offset", "platt", tuple(NAMES)),
             f"DecisionRanker - always {best_k} (best fixed length on DL22/23)": ("head", "fixed", ("f1",))}
    rng = np.random.default_rng(13)
    draws = [{n: rng.integers(0, len(sp[n].qids), len(sp[n].qids)) for n in YEARS} for _ in range(10000)]
    for label, (a, b, ms) in pairs.items():
        res["contrasts"][label] = {}
        for m in ms:
            bs = np.array([pooled(a, m, d) - pooled(b, m, d) for d in draws])
            res["contrasts"][label][NAMES[m]] = {"diff": pooled(a, m) - pooled(b, m),
                                                 "lo": float(np.quantile(bs, .025)), "hi": float(np.quantile(bs, .975))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "vs_platt.json").write_text(json.dumps(res, indent=1) + "\n")
    L = ["# DecisionRanker's decisions vs. the reranker's MS MARCO calibration on DL19+20 "
         "(97 queries; post hoc on the locked predictions)", "",
         "Reproduces the locked table first. Paired differences of seed-averaged per-query scores; year-stratified "
         "bootstrap over queries, 10,000 resamples. The offset row is DecisionRanker with its learned residual at zero.", "",
         "| contrast | measure | difference | 95% interval |", "|---|---|---|---|"]
    for label, c in res["contrasts"].items():
        for m, v in c.items():
            L.append(f"| {label} | {m} | {v['diff']:+.3f} | [{v['lo']:+.3f}, {v['hi']:+.3f}] |")
    (OUT / "vs_platt.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
