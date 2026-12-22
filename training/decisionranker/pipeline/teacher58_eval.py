"""Evaluate the teacher-data scale-up (teacher58.py) on CPU: leave one TREC year out over DL21-23, rule in teacher58.

Reads work/t58/outputs/<body>-<seed>-<held-out year>.npz and work/t58/dev3.pt; writes results/tables/teacher58.md
and .json. Per-query metrics are averaged over seeds 13-17, then pooled over the 211 held-out queries; intervals are
paired, year-stratified query bootstraps. Run from the repo root:
  PYTHONPATH=inference:training:baseline python -m decisionranker.pipeline.teacher58_eval
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from decisionranker.heads import dense as D
from decisionranker.pipeline.crossyear import fit_offset
from decisionranker.pipeline.teacher58 import BODIES, FOLDS, SEEDS, STOPS, YEARS

IN, OUT, PRIMARY = Path("work/t58/outputs"), Path("results/tables"), 100
NAMES = {"L12": "human counts, 12k pools (paper)", "M12": "teacher mix, 12k pools (cross-year winner)",
         "M12x": "teacher mix, 12k pools, M38's updates", "M38": "teacher mix, 38k pools",
         "L38": "human counts, M38's 38k pools", "J58": "Jev, 58k pools", "L58": "human counts, J58's 58k pools"}


def boot(d: dict, reps: int = 10000, seed: int = 13) -> list:
    rng = np.random.default_rng(seed)
    bs = np.array([np.concatenate([x[rng.integers(0, len(x), len(x))] for x in d.values()]).mean() for _ in range(reps)])
    return [float(np.concatenate(list(d.values())).mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]


def main():
    dev = torch.load("work/t58/dev3.pt", weights_only=True)
    A, B = float(dev["calibration"][0]), float(dev["calibration"][1])
    sp = {n: SimpleNamespace(valid=dev[n]["m"].bool(), judged=dev[n]["judged"].float() * dev[n]["m"],
                             rel=dev[n]["rel"].float() * dev[n]["m"], n_rel=dev[n]["n_rel"].float(),
                             qids=list(range(len(dev[n]["m"])))) for n in YEARS}
    ref = {n: (A * dev[n]["r"] + B).float() for n in YEARS}
    per, offs = {}, {}
    for tr, ev in FOLDS:
        off = fit_offset(torch.cat([ref[n] for n in tr]), torch.cat([sp[n].rel for n in tr]),
                         torch.cat([sp[n].judged for n in tr]))
        offs[ev] = off
        m = sp[ev].valid
        per.setdefault("offset", {})[ev] = D.metrics(torch.sigmoid(ref[ev] + off) * m, sp[ev])
        for body in BODIES:
            for step in STOPS:
                ps = []
                for seed in SEEDS:
                    z = np.load(IN / f"{body}-{seed}-{ev}.npz")
                    assert abs(float(z["offset"]) - off) < 2e-3, (body, seed, ev, float(z["offset"]), off)
                    ps.append(torch.from_numpy(z[f"{ev}_{step}"]).float() * m)
                per.setdefault(f"{body}@{step}", {})[ev] = D.seed_metrics(ps, sp[ev])
    rows = {}
    base, ref12 = per["offset"], per[f"M12@{PRIMARY}"]
    for name, d in per.items():
        r = {f"mae_{ev}": float(d[ev]["count_ae"].mean()) for ev in YEARS}
        for k in ("count_ae", "count_err", "f1", "pass_brier", "ans_brier", "k"):
            r[k] = float(np.concatenate([d[ev][k] for ev in YEARS]).mean())
        r["mae_vs_offset"] = boot({ev: d[ev]["count_ae"] - base[ev]["count_ae"] for ev in YEARS})
        r["mae_vs_M12"] = boot({ev: d[ev]["count_ae"] - ref12[ev]["count_ae"] for ev in YEARS})
        r["f1_vs_offset"] = boot({ev: d[ev]["f1"] - base[ev]["f1"] for ev in YEARS})
        rows[name] = r
    b = rows["offset"]
    verdict = {}
    for name, r in rows.items():
        if name == "offset":
            continue
        fails = []
        if not all(r[f"mae_{ev}"] < b[f"mae_{ev}"] for ev in YEARS): fails.append("MAE fold")
        if r["f1"] < b["f1"] - .005: fails.append("F1")
        if r["pass_brier"] > 1.02 * b["pass_brier"]: fails.append("pass. Brier")
        if r["ans_brier"] > b["ans_brier"] + .005: fails.append("ans. Brier")
        verdict[name] = {"guards_and_folds": not fails, "fails": fails,
                         "below_M12": r["count_ae"] < rows[f"M12@{PRIMARY}"]["count_ae"]}
    primary = [f"{x}@{PRIMARY}" for x in BODIES]
    passing = [x for x in primary if verdict[x]["guards_and_folds"] and (x == f"M12@{PRIMARY}" or verdict[x]["below_M12"])]
    winner = min(passing, key=lambda x: rows[x]["count_ae"]) if passing else None
    res = {"primary_step": PRIMARY, "seeds": SEEDS, "offsets": offs, "rows": rows, "verdict": verdict,
           "passing": passing, "winner": winner,
           "queries": {ev: len(sp[ev].qids) for ev in YEARS}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "teacher58.json").write_text(json.dumps(res, indent=1))
    L = ["# Teacher-data scale-up: leave one TREC year out (DL21, DL22, DL23; after the locked test, DL19/20 not loaded)", "",
         f"Held-out queries: {res['queries']}; seeds {SEEDS[0]}-{SEEDS[-1]} averaged per query; calibration fitted on the "
         f"two training years. Primary step {PRIMARY}. Intervals: paired, year-stratified bootstrap (10,000 draws).", "",
         "| body | MAE DL21 | MAE DL22 | MAE DL23 | MAE | dMAE vs offset [95% CI] | dMAE vs M12 [95% CI] | F1 | pass. Brier | ans. Brier | fails |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        label = "offset (training years)" if name == "offset" else f"{name} {NAMES[name.split('@')[0]]}" if name.endswith(f"@{PRIMARY}") else name
        mv, m12 = r["mae_vs_offset"], r["mae_vs_M12"]
        v = verdict.get(name)
        tag = "-" if v is None else (", ".join(v["fails"]) or "none")
        L.append(f"| {label} | {r['mae_dl21']:.2f} | {r['mae_dl22']:.2f} | {r['mae_dl23']:.2f} | {r['count_ae']:.2f} | "
                 f"{mv[0]:+.2f} [{mv[1]:+.2f}, {mv[2]:+.2f}] | {m12[0]:+.2f} [{m12[1]:+.2f}, {m12[2]:+.2f}] | {r['f1']:.3f} | "
                 f"{r['pass_brier']:.4f} | {r['ans_brier']:.4f} | {tag} |")
    L += ["", f"Bodies passing the rule at step {PRIMARY}: {', '.join(passing) or 'none'}. Development recipe for v2: {winner}."]
    (OUT / "teacher58.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
