"""Evaluate the cross-year development study (CPU). Reads the GPU outputs of crossyear.py; never loads DL19/20.

Folds: adapt on DL22 -> score DL23, adapt on DL23 -> score DL22. Every baseline is fitted on the training year only:
  Platt     the sparse-label MS MARCO calibration A r + B (no TREC fit)
  offset_T  A r + B + one offset (per-query averaged BCE on judged passages of the training year)
  platt2_T  alpha (A r + B) + beta, both fitted the same way
Metrics are per query, averaged over seeds 13-15 (as in the paper), then over the 158 held-out queries of both folds.
Variants computed from the saved probabilities: the 3-seed ensemble (mean probability) and the half-strength residual
sigmoid(off_T + 0.5 (logit p - off_T)).

Pre-registered rule (fixed before the outputs were read; the primary checkpoint is step 100, the paper's step):
an arm counts as an improvement only if it beats offset_T on count MAE in BOTH directions and keeps the protocol's
guards on the pooled held-out queries: F1 >= offset_T - 0.005, passage Brier <= 1.02 x offset_T,
answerability Brier <= offset_T + 0.005. Every arm is reported whatever the outcome.
Run from the repo root:  PYTHONPATH=inference:training:baseline python -m decisionranker.pipeline.crossyear_eval
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from decisionranker.heads import dense as D

ARMS = ("L-log", "L-abs", "L-cnt", "M-log", "L-log+21")
FOLDS = (("dl22", "dl23"), ("dl23", "dl22"))
SEEDS, STEPS, PRIMARY, KMAX = (13, 14, 15), (50, 100, 300), 100, 10
IN, OUT = Path("work/crossyear/outputs"), Path("results/tables")


def split(b: dict) -> SimpleNamespace:
    return SimpleNamespace(valid=b["m"].bool(), judged=b["judged"].float() * b["m"], rel=b["rel"].float() * b["m"],
                           n_rel=b["n_rel"].float(), qids=list(range(len(b["m"]))))


def fit_glm(ref, s, slope: bool) -> tuple:
    a, c = torch.ones(1, requires_grad=slope), torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([c] + ([a] if slope else []), max_iter=200)

    def closure():
        opt.zero_grad()
        bce = F.binary_cross_entropy_with_logits(a * ref + c, s.rel, reduction="none")
        tot = ((bce * s.judged).sum(1) / s.judged.sum(1).clamp(min=1)).mean()
        tot.backward()
        return tot
    opt.step(closure)
    return float(a.detach()), float(c.detach())


def f1_fixed(s, k: int) -> np.ndarray:
    n = s.n_rel.numpy(); hit = s.rel[:, :k].sum(1).numpy()
    return np.where(n == 0, 1.0, 0.0) if k == 0 else 2 * hit / (k + n)


def boot(d: dict, reps: int = 10000, seed: int = 13) -> tuple:
    """Paired, year-stratified query bootstrap of the pooled mean difference."""
    rng = np.random.default_rng(seed)
    bs = np.array([np.concatenate([x[rng.integers(0, len(x), len(x))] for x in d.values()]).mean() for _ in range(reps)])
    allv = np.concatenate(list(d.values()))
    return float(allv.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def main():
    data = torch.load("work/round3/numeric.pt", map_location="cpu", weights_only=True, mmap=True)
    dev = torch.load("work/crossyear/dev_inputs.pt", weights_only=True)
    A, B = dev["A"], dev["B"]
    sp = {n: split(data[n]) for n in ("dl22", "dl23")}
    ref = {n: (A * data[n]["r"] + B).float() for n in sp}
    per = {}                                  # per[row][eval_year] = per-query metric dict (seed-averaged)
    fixed = {}
    for tr, ev in FOLDS:
        s, m = sp[ev], sp[ev].valid
        off = fit_glm(ref[tr], sp[tr], False)[1]
        a2, b2 = fit_glm(ref[tr], sp[tr], True)
        off_T = ref[ev] + off
        per.setdefault("Platt (sparse labels)", {})[ev] = D.metrics(torch.sigmoid(ref[ev]) * m, s)
        per.setdefault("offset_T", {})[ev] = D.metrics(torch.sigmoid(off_T) * m, s)
        per.setdefault("platt2_T", {})[ev] = D.metrics(torch.sigmoid(a2 * ref[ev] + b2) * m, s)
        trf1 = [f1_fixed(sp[tr], k).mean() for k in range(KMAX + 1)]
        kb = int(np.argmax(trf1))
        allk = np.stack([f1_fixed(s, k) for k in range(KMAX + 1)], 1)
        fixed[ev] = {"fixed 10": f1_fixed(s, 10), "best fixed k on training year": f1_fixed(s, kb),
                     "oracle prefix": allk.max(1), "_k": kb}
        for arm in ARMS:
            for step in STEPS:
                ps = []
                for seed in SEEDS:
                    z = np.load(IN / f"{arm}-{seed}-{tr}.npz")
                    if not arm.endswith("+21"):                  # +21 refits its anchor on training year + DL21
                        assert abs(float(z["offset"]) - off) < 2e-3, (arm, seed, tr, float(z["offset"]), off)
                    anchor = ref[ev] + float(z["offset"])
                    ps.append(torch.from_numpy(z[f"{ev}_{step}"]).float() * m)
                per.setdefault(f"{arm}@{step}", {})[ev] = D.seed_metrics(ps, s)
                if step == PRIMARY:
                    per.setdefault(f"{arm}@{step} ens", {})[ev] = D.metrics(torch.stack(ps).mean(0), s)
                    half = []
                    for p in ps:
                        lg = torch.logit(p.clamp(1e-7, 1 - 1e-7))
                        half.append(torch.sigmoid(anchor + .5 * (lg - anchor)) * m)
                    per.setdefault(f"{arm}@{step} half", {})[ev] = D.seed_metrics(half, s)

    base = per["offset_T"]
    rows, verdict = {}, {}
    for name, d in per.items():
        r = {}
        for ev in ("dl23", "dl22"):
            r[f"mae_{ev}"] = float(d[ev]["count_ae"].mean())
        for key in ("count_ae", "count_err", "f1", "pass_brier", "ans_brier", "k"):
            r[key] = float(np.concatenate([d[ev][key] for ev in ("dl23", "dl22")]).mean())
        r["mae_vs_offset"] = boot({ev: d[ev]["count_ae"] - base[ev]["count_ae"] for ev in d})
        r["f1_vs_offset"] = boot({ev: d[ev]["f1"] - base[ev]["f1"] for ev in d})
        rows[name] = r
    b = rows["offset_T"]
    for name, r in rows.items():
        if name in ("offset_T",):
            continue
        both = all(r[f"mae_{ev}"] < b[f"mae_{ev}"] for ev in ("dl23", "dl22"))
        guards = (r["f1"] >= b["f1"] - .005 and r["pass_brier"] <= 1.02 * b["pass_brier"]
                  and r["ans_brier"] <= b["ans_brier"] + .005)
        verdict[name] = {"beats_offset_both_years": both, "guards": guards, "improves": both and guards}
    dec = {}
    for name in ("fixed 10", "best fixed k on training year", "oracle prefix"):
        dec[name] = {"f1": float(np.concatenate([fixed[ev][name] for ev in ("dl23", "dl22")]).mean()),
                     "vs_fixed10": boot({ev: fixed[ev][name] - fixed[ev]["fixed 10"] for ev in fixed})}
    for name in ("offset_T", f"L-log@{PRIMARY}", f"L-abs@{PRIMARY}", f"L-cnt@{PRIMARY}"):
        dec[name + " + expected F1"] = {"f1": rows[name]["f1"], "mean_k": rows[name]["k"],
                                        "vs_fixed10": boot({ev: per[name][ev]["f1"] - fixed[ev]["fixed 10"] for ev in fixed})}
    # robustness of the one passing arm: fresh seeds 16-18 (run after the main outputs were read), arm vs its control
    rob = {}
    for arm in ("L-log", "M-log"):
        for seeds in ((16, 17, 18), (13, 14, 15, 16, 17, 18)):
            d = {}
            for tr, ev in FOLDS:
                ps = [torch.from_numpy(np.load(IN / f"{arm}-{sd}-{tr}.npz")[f"{ev}_{PRIMARY}"]).float() * sp[ev].valid
                      for sd in seeds]
                d[ev] = D.seed_metrics(ps, sp[ev])
            r = {f"mae_{ev}": float(d[ev]["count_ae"].mean()) for ev in ("dl23", "dl22")}
            for key in ("count_ae", "f1", "pass_brier", "ans_brier"):
                r[key] = float(np.concatenate([d[ev][key] for ev in ("dl23", "dl22")]).mean())
            r["mae_vs_offset"] = boot({ev: d[ev]["count_ae"] - base[ev]["count_ae"] for ev in d})
            r["f1_vs_offset"] = boot({ev: d[ev]["f1"] - base[ev]["f1"] for ev in d})
            r["improves"] = (all(r[f"mae_{ev}"] < b[f"mae_{ev}"] for ev in ("dl23", "dl22")) and r["f1"] >= b["f1"] - .005
                             and r["pass_brier"] <= 1.02 * b["pass_brier"] and r["ans_brier"] <= b["ans_brier"] + .005)
            rob[f"{arm}@{PRIMARY} seeds {'-'.join(map(str, seeds))}"] = r
            if len(seeds) == 6:
                per[f"_{arm}6"] = d
    m6, l6 = per.pop("_M-log6"), per.pop("_L-log6")
    contrast = {k: boot({ev: m6[ev][k] - l6[ev][k] for ev in m6}) for k in ("count_ae", "f1", "pass_brier", "ans_brier")}
    res = {"primary_step": PRIMARY, "robustness": rob, "mix_minus_labels_6seeds": contrast, "queries": {ev: len(sp[ev].qids) for ev in sp},
           "best_fixed_k": {ev: fixed[ev]["_k"] for ev in fixed}, "rows": rows, "verdict": verdict, "decision": dec}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "crossyear.json").write_text(json.dumps(res, indent=1))

    L = ["# Cross-year development study (DL22 -> DL23 and DL23 -> DL22; after the locked test, DL19/20 not loaded)", "",
         f"{len(sp['dl23'].qids)} DL23 + {len(sp['dl22'].qids)} DL22 held-out queries; seeds 13-15 averaged per query; "
         f"every calibration fitted on the training year only. Primary checkpoint: step {PRIMARY}. "
         "Intervals: paired, year-stratified query bootstrap vs offset_T (10,000 draws).", "",
         "| model | MAE DL23 | MAE DL22 | MAE | signed | dMAE vs offset_T [95% CI] | F1 | dF1 [95% CI] | pass. Brier | ans. Brier | mean k | rule |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        mv, fv = r["mae_vs_offset"], r["f1_vs_offset"]
        v = verdict.get(name)
        tag = "-" if v is None else ("**pass**" if v["improves"] else ("fails guards" if v["beats_offset_both_years"] else "no"))
        L.append(f"| {name} | {r['mae_dl23']:.2f} | {r['mae_dl22']:.2f} | {r['count_ae']:.2f} | {r['count_err']:+.2f} | "
                 f"{mv[0]:+.2f} [{mv[1]:+.2f}, {mv[2]:+.2f}] | {r['f1']:.3f} | {fv[0]:+.3f} [{fv[1]:+.3f}, {fv[2]:+.3f}] | "
                 f"{r['pass_brier']:.4f} | {r['ans_brier']:.4f} | {r['k']:.2f} | {tag} |")
    L += ["", f"## Return length on the held-out years (best fixed k on the training year: "
          f"DL22 -> {fixed['dl23']['_k']}, DL23 -> {fixed['dl22']['_k']})", "",
          "| policy | F1 | vs. fixed 10 [95% CI] |", "|---|---|---|"]
    for name, r in dec.items():
        v = r["vs_fixed10"]
        L.append(f"| {name} | {r['f1']:.3f} | {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] |")
    L += ["", "## Fresh seeds for the passing arm and its control (step 100; seeds 16-18 run after the main table was read)", "",
          "| model | MAE DL23 | MAE DL22 | MAE | dMAE vs offset_T [95% CI] | F1 | dF1 [95% CI] | pass. Brier | ans. Brier | rule |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in rob.items():
        mv, fv = r["mae_vs_offset"], r["f1_vs_offset"]
        L.append(f"| {name} | {r['mae_dl23']:.2f} | {r['mae_dl22']:.2f} | {r['count_ae']:.2f} | "
                 f"{mv[0]:+.2f} [{mv[1]:+.2f}, {mv[2]:+.2f}] | {r['f1']:.3f} | {fv[0]:+.3f} [{fv[1]:+.3f}, {fv[2]:+.3f}] | "
                 f"{r['pass_brier']:.4f} | {r['ans_brier']:.4f} | {'**pass**' if r['improves'] else 'no'} |")
    L += ["", "Teacher-mix minus label pretraining, same recipe, seeds 13-18, paired per query: " + "; ".join(
        f"{k} {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" for k, v in contrast.items())]
    (OUT / "crossyear.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
