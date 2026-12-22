"""Risk-coverage of selective answering on DL19+20: a post-hoc analysis of the locked predictions (the proposal's plot).

No model is trained or selected here, and every curve is threshold-free. The predictions are the locked ones (Platt,
Platt + DL22/23 offset, DecisionRanker seeds 13-15 at step 100), regenerated exactly as the locked pass and
core/fixed_length.py do. For every query the model answers with its best non-empty prefix k1 = argmax_{k>=1} E[F1(k)],
and its confidence is the expected-utility advantage of that answer over abstaining, E[F1(k1)] - E[F1(0)] with
E[F1(0)] = P(no relevant candidate) (the proposal's sweep). Answering the most confident queries first gives, at every
coverage (share of queries answered), a risk = 1 - mean realized F1 of the answered queries (core/fixed_length.f1_at:
relevant = TREC grade >= 2, unjudged = not relevant). AURC = mean risk over the 97 coverage levels; tied confidences
use the expected risk under a random order. The proposal's second comparison orders the same answers by answerability
P(any relevant) and by the maximum passage probability instead.
Run from the repo root:  PYTHONPATH=inference:training:baseline python -m decisionranker.core.risk_coverage
"""
import json
from pathlib import Path

import numpy as np
import torch

from decisionranker.core.fixed_length import SEEDS
from decisionranker.decision import expected_f1_curve
from decisionranker.pipeline import heavy_apply as H

KMAX, YEARS = 10, ("dl19", "dl20")
OUT, FIG = Path("results/tables"), Path("paper/figs")
SIGNALS = ("advantage", "answerability", "max_p")


def per_query(s, P) -> dict:
    """Answer (best non-empty prefix), its realized F1 and the three confidence signals, per query."""
    out = {k: [] for k in ("f1", "own_k", "n_rel", *SIGNALS)}
    for i in range(len(s.qids)):
        p = np.clip(P[i][s.valid[i]].double().numpy(), 0, 1)
        c = expected_f1_curve(p, max_k=KMAX)
        k1 = int(np.argmax(c[1:])) + 1
        n, hit = float(s.n_rel[i]), float(s.rel[i, :k1].sum())
        out["f1"].append(2 * hit / (k1 + n))
        out["own_k"].append(int(np.argmax(c)))
        out["n_rel"].append(n)
        out["advantage"].append(float(c[k1] - c[0]))
        out["answerability"].append(float(-np.expm1(np.log1p(-np.minimum(p, 1 - 1e-15)).sum())))
        out["max_p"].append(float(p.max()))
    return {k: np.array(v) for k, v in out.items()}


def risk_curve(conf: np.ndarray, f1: np.ndarray) -> np.ndarray:
    """Risk at coverage j/N, j = 1..N, answering in decreasing confidence; ties get their group's mean F1."""
    order = np.argsort(-conf, kind="stable")
    c, f = conf[order], f1[order].astype(float)
    start = 0
    for j in range(1, len(c) + 1):
        if j == len(c) or c[j] != c[start]:
            f[start:j] = f[start:j].mean()
            start = j
    return 1 - np.cumsum(f) / np.arange(1, len(f) + 1)


def main():
    sp, inp = {}, {}
    for n in YEARS:
        sp[n], inp[n] = H.inputs(n)
    models = {"Platt (MS MARCO calib)": [{n: torch.sigmoid(inp[n]["off"] - H.off) * sp[n].valid for n in YEARS}],
              "Platt + DL22/23 offset": [{n: torch.sigmoid(inp[n]["off"]) * sp[n].valid for n in YEARS}],
              "DecisionRanker (seeds 13-15)": [{n: H.apply("labels", sd, 100, inp[n]) for n in YEARS} for sd in SEEDS]}
    data = {}                  # model -> seed list -> year -> per-query arrays
    for name, runs in models.items():
        data[name] = [{n: per_query(sp[n], run[n]) for n in YEARS} for run in runs]

    def cat(rows, key, idx=None):
        return np.concatenate([rows[n][key] if idx is None else rows[n][key][idx[n]] for n in YEARS])

    def aurc(name, signal, idx=None, curve=False):
        cs = [risk_curve(cat(r, signal, idx), cat(r, "f1", idx)) for r in data[name]]
        m = np.mean(cs, 0)
        return m if curve else float(m.mean())

    def oracle(name, idx=None):
        cs = [risk_curve(cat(r, "f1", idx), cat(r, "f1", idx)) for r in data[name]]
        return np.mean(cs, 0)

    nq = sum(len(sp[n].qids) for n in YEARS)
    head, off, platt = "DecisionRanker (seeds 13-15)", "Platt + DL22/23 offset", "Platt (MS MARCO calib)"
    res = {"queries": nq, "empty_pools": int(sum(int((sp[n].n_rel == 0).sum()) for n in YEARS)), "models": {}}
    for name in data:
        rows = data[name]
        full = 1 - float(np.mean([cat(r, "f1").mean() for r in rows]))
        own = float(np.mean([(cat(r, "own_k") > 0).mean() for r in rows]))
        res["models"][name] = {
            "risk_at_full_coverage": full, "own_coverage": own,
            "aurc": {sg: aurc(name, sg) for sg in SIGNALS}, "oracle_aurc": float(oracle(name).mean()),
            "risk_at_50": {sg: float(aurc(name, sg, curve=True)[int(round(0.5 * nq)) - 1]) for sg in SIGNALS},
            "curve_advantage": [round(float(x), 5) for x in aurc(name, "advantage", curve=True)],
            "curve_oracle": [round(float(x), 5) for x in oracle(name)]}
    # why answerability orders badly: it saturates near 1, and the most certainly answerable queries are those with
    # the most relevant passages, whose F1 the k <= 10 cap holds down (head, per seed; top quarter = 24 of 97 queries)
    res["answerability_head_per_seed"] = []
    for r in data[head]:
        a, nr, f = cat(r, "answerability"), cat(r, "n_rel"), cat(r, "f1")
        o, q = np.argsort(-a, kind="stable"), nq // 4
        res["answerability_head_per_seed"].append({
            "above_0.999": int((a > 0.999).sum()), "median_relevant_top_quarter": float(np.median(nr[o[:q]])),
            "median_relevant_rest": float(np.median(nr[o[q:]])), "f1_top_quarter": float(f[o[:q]].mean()),
            "f1_rest": float(f[o[q:]].mean())})
    # paired, year-stratified bootstrap of the AURC difference (advantage ordering): head - offset, head - Platt
    rng = np.random.default_rng(13)
    sizes = {n: len(sp[n].qids) for n in YEARS}
    diffs = {"head - offset": [], "head - Platt": [], "head: advantage - answerability": [], "head: advantage - max p": []}
    for _ in range(2000):
        idx = {n: rng.integers(0, sizes[n], sizes[n]) for n in YEARS}
        h = aurc(head, "advantage", idx)
        diffs["head - offset"].append(h - aurc(off, "advantage", idx))
        diffs["head - Platt"].append(h - aurc(platt, "advantage", idx))
        diffs["head: advantage - answerability"].append(h - aurc(head, "answerability", idx))
        diffs["head: advantage - max p"].append(h - aurc(head, "max_p", idx))
    point = {"head - offset": res["models"][head]["aurc"]["advantage"] - res["models"][off]["aurc"]["advantage"],
             "head - Platt": res["models"][head]["aurc"]["advantage"] - res["models"][platt]["aurc"]["advantage"],
             "head: advantage - answerability": res["models"][head]["aurc"]["advantage"] - res["models"][head]["aurc"]["answerability"],
             "head: advantage - max p": res["models"][head]["aurc"]["advantage"] - res["models"][head]["aurc"]["max_p"]}
    res["contrasts"] = {k: {"diff": point[k], "lo": float(np.quantile(v, .025)), "hi": float(np.quantile(v, .975))}
                        for k, v in diffs.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "risk_coverage.json").write_text(json.dumps(res, indent=1) + "\n")
    L = ["# Risk-coverage of selective answering on DL19+20 (97 queries; post hoc on the locked predictions)", "",
         "Each model answers with its best non-empty prefix; risk = 1 - mean realized F1 of the answered queries. "
         "AURC = mean risk over the 97 coverage levels (lower is better). Orderings: expected-utility advantage over "
         "abstaining (the proposal's sweep), answerability, maximum passage probability.", "",
         "| model | risk at full coverage | own coverage (k > 0) | AURC: advantage | AURC: answerability | AURC: max p | oracle AURC | risk at 50%: advantage / answerability / max p |",
         "|---|---|---|---|---|---|---|---|"]
    for name, r in res["models"].items():
        a, h = r["aurc"], r["risk_at_50"]
        L.append(f"| {name} | {r['risk_at_full_coverage']:.3f} | {100 * r['own_coverage']:.0f}% | {a['advantage']:.3f} | "
                 f"{a['answerability']:.3f} | {a['max_p']:.3f} | {r['oracle_aurc']:.3f} | "
                 f"{h['advantage']:.3f} / {h['answerability']:.3f} / {h['max_p']:.3f} |")
    L += ["", "Paired AURC differences (year-stratified bootstrap over queries, 2,000 resamples):", "",
          "| contrast | difference | 95% interval |", "|---|---|---|"]
    for k, v in res["contrasts"].items():
        L.append(f"| {k} | {v['diff']:+.3f} | [{v['lo']:+.3f}, {v['hi']:+.3f}] |")
    L += ["", "Answerability as a confidence signal, head, seeds 13 / 14 / 15 (top quarter = the 24 most answerable queries):", "",
          "| answerability > 0.999 | median relevant: top quarter / rest | mean F1: top quarter / rest |", "|---|---|---|"]
    for x in res["answerability_head_per_seed"]:
        L.append(f"| {x['above_0.999']} of {nq} | {x['median_relevant_top_quarter']:.0f} / {x['median_relevant_rest']:.0f} | "
                 f"{x['f1_top_quarter']:.3f} / {x['f1_rest']:.3f} |")
    (OUT / "risk_coverage.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    plot(res)


def plot(res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    series = (("DecisionRanker (seeds 13-15)", "DecisionRanker head", "#257de0"),
              ("Platt + DL22/23 offset", "Platt + DL22/23 offset", "#f47230"),
              ("Platt (MS MARCO calib)", "Platt (MS MARCO calib)", "#00b894"))
    n = res["queries"]
    cov = np.arange(1, n + 1) / n
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(ink2)
    ax.tick_params(colors=ink2, labelsize=8)
    ax.grid(color=grid, linewidth=0.8)
    head = res["models"]["DecisionRanker (seeds 13-15)"]
    ax.plot(cov, head["curve_oracle"], color=ink2, linewidth=1.2, linestyle=(0, (4, 3)),
            label=f"oracle order, head's answers (AURC {head['oracle_aurc']:.3f})")
    for key, label, col in series:
        r = res["models"][key]
        ax.plot(cov, r["curve_advantage"], color=col, linewidth=2, label=f"{label} (AURC {r['aurc']['advantage']:.3f})")
        j = int(round(r["own_coverage"] * n)) - 1
        if 0 <= j < n - 1:                                   # the model's own abstention point, if it abstains at all
            ax.plot(cov[j], r["curve_advantage"][j], "o", color=col, markersize=6, markeredgecolor="white")
    ax.set_xlabel("coverage (share of the 97 queries answered, most confident first)", color=ink, fontsize=8.5)
    ax.set_ylabel("risk (1 − mean F1 of answered)", color=ink, fontsize=8.5)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=7.3, labelcolor=ink, loc="lower right")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "risk_coverage.pdf", facecolor="white")
    fig.savefig(FIG / "risk_coverage.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
