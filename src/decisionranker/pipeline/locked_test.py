"""The single locked reporting pass on DL19/20 (paper/results/locked_test/manifest.json). Run once from the repo root.

It ran once, on 18 Dec 2026, at commit 6893d6f. The manifest's 23 SHA-256 hashes name the files as they were
there (before the code moved into src/decisionranker); check that commit out to verify them and rerun the test."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from decisionranker.pipeline import heavy_apply as H     # noqa: E402
from decisionranker.heads import dense as D
from decisionranker.students import student as S             # noqa: E402
from decisionranker.core.store import Cache                          # noqa: E402

man = json.loads(Path("paper/results/locked_test/manifest.json").read_text())
for f, h in man["sha256"].items():                        # refuse to run on anything but the locked artifacts
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == h, f"changed since lock: {f}"
cfg, tag = H.cfg, H.tag
A, B, off, sh, mu, sd = H.A, H.B, H.off, H.sh, H.mu, H.sd
TEST, SEEDS = ("dl19", "dl20"), (13, 14, 15)
names = D.TRAIN + TEST
sp, inp = {}, {}
for n in names:
    sp[n], inp[n] = H.inputs(n)
sig = lambda lg, n: torch.sigmoid(lg) * sp[n].valid
ref0 = {n: A * sp[n].r + B for n in names}
preds = {"platt": {n: [sig(ref0[n], n)] for n in TEST},
         "offset": {n: [sig(ref0[n] + off, n)] for n in TEST},
         "shift3": {n: [sig(ref0[n] + sh, n)] for n in TEST}}
# CPU dense v2 rows
dd = Path(f"work/dense/{tag}")
for row, step in (("att-512x2", 300), ("att-512x3", 0), ("att-512x3+jev+gemini", 0), ("att-512x3+jev", 0),
                  ("att-512x3+gemini", 300)):
    sn = torch.load(dd / f"snaps_v2_{row}.pt")
    preds[f"{row}@{step}"] = {n: [sn[s][step][n] for s in SEEDS] for n in TEST}
# CPU students (API window) as a count prior on shift3, one weight per seed fitted on DL22/23
r_tr = Cache(cfg.work / "features" / tag / "qtrain").r
wins = {n: S.eval_windows(cfg, tag, sp[n], float(r_tr.mean()), float(r_tr.std()), False)["win"] for n in names}
ref_sh = {n: ref0[n] + sh for n in names}
for row, f in (("g2-mix", "g2-teacher"), ("g2-labels", "g2-labels"), ("g0-mix", "g0-teacher")):
    dists = torch.load(Path(f"work/student/{tag}") / f"student_v3apiwin_qtrain_{f}.pt")
    out = {n: [] for n in TEST}
    for dist in dists:
        terms = {n: S.prior_term(dist[n], ref_sh[n], wins[n]) for n in names}
        w = S.fit_w(ref_sh, terms, sp)
        for n in TEST:
            out[n].append(sig(ref_sh[n] + w * terms[n], n))
    preds[row] = out
# heavy heads (recovered weights, CPU fp32)
for arm, step in (("labels", 100), ("scratch", 50)):
    preds[f"heavy-{arm}@{step}"] = {n: [H.apply(arm, s, step, inp[n]) for s in SEEDS] for n in TEST}

per = {row: {n: D.seed_metrics(p[n], sp[n]) for n in TEST} for row, p in preds.items()}
seedspread = {row: float(np.std([np.concatenate([D.metrics(p[n][i], sp[n])["count_ae"] for n in TEST]).mean()
                                 for i in range(len(p[TEST[0]]))])) for row, p in preds.items()}
rng = np.random.default_rng(13)


def paired(a, b, m="count_ae", reps=10000):
    d = {n: per[a][n][m] - per[b][n][m] for n in TEST}
    pooled = np.concatenate([d[n] for n in TEST])
    boot = np.mean([np.concatenate([x[rng.integers(0, len(x), len(x))] for x in d.values()]).mean()
                    for _ in range(reps)]) if False else None
    bs = np.array([np.concatenate([x[rng.integers(0, len(x), len(x))] for x in d.values()]).mean() for _ in range(reps)])
    flips = rng.choice([-1.0, 1.0], (reps, len(pooled)))
    p = float((np.abs((flips * pooled).mean(1)) >= abs(pooled.mean()) - 1e-12).mean()) if np.any(pooled) else 1.0
    return {"diff": float(pooled.mean()), "lo": float(np.quantile(bs, .025)), "hi": float(np.quantile(bs, .975)),
            "p": p, **{n: float(d[n].mean()) for n in TEST}}


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[k])); adj[k] = run
    return adj.tolist()


res = {"rows": {}, "final_vs_fallback": {}, "families": {}}
for row in preds:
    pooled = {m: np.concatenate([per[row][n][m] for n in TEST]) for m in per[row][TEST[0]]}
    res["rows"][row] = {**{n: D.summary(per[row][n]) for n in TEST}, "pooled": D.summary(pooled),
                        "seed_sd_mae": seedspread[row]}
res["final_vs_fallback"] = {"count_mae": paired("heavy-labels@100", "offset"),
                            "f1": paired("heavy-labels@100", "offset", "f1")}
fam = {"direct_teaching": [("att-512x3+jev+gemini@0", "att-512x3@0"), ("att-512x3+jev@0", "att-512x3@0"),
                           ("att-512x3+gemini@300", "att-512x3@0")],
       "distillation": [("g2-mix", "g2-labels"), ("g2-mix", "g0-mix")]}
for name, pairs in fam.items():
    rows = [{"a": a, "b": b, **paired(a, b), "f1": paired(a, b, "f1")} for a, b in pairs]
    if name == "distillation":                             # heavy-mix: no eligible checkpoint -> unavailable, p = 1
        rows += [{"a": "heavy-mix", "b": x, "unavailable": True, "p": 1.0} for x in ("heavy-labels", "heavy-scratch")]
    for r, a in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = a
    res["families"][name] = rows
Path("paper/results/locked_test/locked_results.json").write_text(json.dumps(res, indent=2))

L = ["# Locked DL19/20 results (single reporting pass)", "",
     f"Manifest locked {man['locked_at']}; artifacts verified by sha256. Seeds averaged per query; 95% intervals "
     "stratified by year; two-sided paired sign-flip p.", "",
     "| row | DL19 MAE / F1 | DL20 MAE / F1 | pooled MAE | pooled F1 | pass Brier | ans Brier | abstain | seed SD (MAE) |",
     "|---|---|---|---|---|---|---|---|---|"]
for row, r in res["rows"].items():
    p = r["pooled"]
    L.append(f"| {row} | {r['dl19']['count_mae']:.3f} / {r['dl19']['f1']:.3f} | {r['dl20']['count_mae']:.3f} / "
             f"{r['dl20']['f1']:.3f} | {p['count_mae']:.3f} | {p['f1']:.3f} | {p['pass_brier']:.4f} | "
             f"{p['ans_brier']:.4f} | {p['abstain']:.3f} | {r['seed_sd_mae']:.3f} |")
fv = res["final_vs_fallback"]
ci = lambda x: f"{x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}], p = {x['p']:.4f}"
L += ["", "## Final system vs fallback (heavy-labels@100 − offset)", "",
      f"- count MAE: {ci(fv['count_mae'])} (DL19 {fv['count_mae']['dl19']:+.3f}, DL20 {fv['count_mae']['dl20']:+.3f})",
      f"- F1: {ci(fv['f1'])} (DL19 {fv['f1']['dl19']:+.3f}, DL20 {fv['f1']['dl20']:+.3f})", ""]
for name, rows in res["families"].items():
    L += [f"## {name} (Holm)", "", "| a − b | ΔMAE [95% CI] | p | p (Holm) | ΔF1 [95% CI] |", "|---|---|---|---|---|"]
    for r in rows:
        if r.get("unavailable"):
            L.append(f"| {r['a']} − {r['b']} | unavailable (no eligible checkpoint) | 1 | {r['p_holm']:.4f} | – |")
        else:
            L.append(f"| {r['a']} − {r['b']} | {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p']:.4f} | "
                     f"{r['p_holm']:.4f} | {r['f1']['diff']:+.3f} [{r['f1']['lo']:+.3f}, {r['f1']['hi']:+.3f}] |")
    L.append("")
Path("paper/results/locked_test/locked_results.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
