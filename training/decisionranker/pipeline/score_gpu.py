"""Validation-only scoring of the H100 grid (work/round3/outputs_h100). Run from the repo root.
Rule (round 3 protocol): seeds 13-15 averaged per query; a row is eligible if DL21 passage Brier <= 1.02 x offset,
DL21 answerability Brier <= offset + 0.005 and seldev weak Brier <= 1.02 x offset; it wins only with strictly lower
DL21 count MAE than offset, shift3 and its matched control. No DL19/20 is read here."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from decisionranker.heads import dense as D
from decisionranker.students import student as S

root = Path("work/round3")
out = root / "outputs_h100"
data = torch.load(root / "numeric.pt", map_location="cpu", weights_only=True, mmap=True)
local = torch.load(root / "local.pt", weights_only=True)
sp = {n: SimpleNamespace(**{k: v for k, v in local["splits"][n].items() if k != "shift"}, name=n)
      for n in ("dl22", "dl23", "dl21", "seldev")}
A, B, off, sh, mu, sd = local["calibration"]
ref_off = {n: data[n]["off"] for n in sp}
ref_sh = {n: local["splits"][n]["shift"] for n in sp}
sig = lambda lg, n: torch.sigmoid(lg) * sp[n].valid
win = {}
for n in sp:
    w = torch.zeros_like(sp[n].valid)
    w.scatter_(1, data[n]["ix"], True)
    win[n] = w & sp[n].valid


def summ(plist, n):
    return D.summary(D.seed_metrics(plist, sp[n]))


rows = {"offset": {n: [sig(ref_off[n], n)] for n in ("dl21", "seldev")},
        "shift3": {n: [sig(ref_sh[n], n)] for n in ("dl21", "seldev")}}
SEEDS = (13, 14, 15)
# dense heads: direct (512x3, steps 100/300/500) and heavy (1024x4 transfer, steps 50/100/300)
for kind, arms, steps in (("direct", ("human", "jev", "gemini", "mix"), (100, 300, 500)),
                          ("heavy", ("scratch", "labels", "mix"), (50, 100, 300))):
    for arm in arms:
        z = [np.load(out / f"{kind}-{arm}-{s}.npz") for s in SEEDS]
        for st in steps:
            rows[f"{kind}-{arm}@{st}"] = {n: [torch.from_numpy(x[f"{n}_{st}"]).float() for x in z] for n in ("dl21", "seldev")}
# students: count prior on shift3 with one weight fitted on DL22/23
for kind, arms in (("g2", ("mix", "labels", "shuffled", "jev", "gemini")), ("wide", ("mix", "labels", "shuffled"))):
    for arm in arms:
        per = {"dl21": [], "seldev": []}
        ws = []
        for s in SEEDS:
            x = np.load(out / f"{kind}-{arm}-{s}.npz")
            terms = {n: S.prior_term(torch.from_numpy(x[n]).float(), ref_sh[n], win[n]) for n in sp}
            w = S.fit_w(ref_sh, terms, {n: sp[n] for n in sp}) if False else None
            # fit_w needs Split-like objects with qids for D.losses (uses s.judged, s.rel, s.n_rel, s.valid)
            wv = torch.zeros(1, requires_grad=True)
            opt = torch.optim.LBFGS([wv], max_iter=100)

            def closure():
                opt.zero_grad()
                tot = 0.001 * (wv ** 2).sum()
                for n in D.TRAIN:
                    lg = ref_sh[n] + wv * terms[n]
                    ls = D.losses(D.outputs(lg, sp[n].valid), lg, sp[n], torch.arange(len(sp[n].qids)))
                    tot = tot + (ls["pass"] + D.W_COUNT * ls["count"] + D.W_ANS * ls["ans"]) / 2
                tot.backward()
                return tot
            opt.step(closure)
            ws.append(float(wv.detach()))
            for n in ("dl21", "seldev"):
                per[n].append(sig(ref_sh[n] + float(wv.detach()) * terms[n], n))
        rows[f"{kind}-{arm}"] = per
        rows[f"{kind}-{arm}"]["w"] = ws

res = {}
for r, v in rows.items():
    res[r] = {"dl21": summ(v["dl21"], "dl21"), "seldev": summ(v["seldev"], "seldev"), "w": v.get("w")}
o = res["offset"]
ok = lambda r: (res[r]["dl21"]["pass_brier"] <= 1.02 * o["dl21"]["pass_brier"]
                and res[r]["dl21"]["ans_brier"] <= o["dl21"]["ans_brier"] + 0.005
                and res[r]["seldev"]["weak_brier"] <= 1.02 * o["seldev"]["weak_brier"])
print("| row | DL21 MAE | DL21 F1 | DL21 pass Brier | DL21 ans Brier | seldev weak Brier | guards | prior w |")
print("|---|---|---|---|---|---|---|---|")
for r, v in res.items():
    d = v["dl21"]
    print(f"| {r} | {d['count_mae']:.3f} | {d['f1']:.3f} | {d['pass_brier']:.4f} | {d['ans_brier']:.4f} | "
          f"{v['seldev']['weak_brier']:.5f} | {'ok' if ok(r) else 'fail'} | "
          f"{', '.join(f'{x:+.2f}' for x in v['w']) if v['w'] else '-'} |")
torch.save(res, root / "gpu_validation.pt")
