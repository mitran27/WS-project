"""The report's figures, drawn from the same numbers as its tables (baseline/report.py helpers).

Bi-encoders are blue circles, cross-encoders orange triangles (shape repeats the colour, so print and
colour-blind readers lose nothing); filled = trained broadly, hollow = MS MARCO only, grey = ours.
A figure whose runs are missing is skipped, never drawn from partial data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from baseline import report as R
from baseline.encoders import ENCODERS

BI_C, CE_C, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def _style(ax, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_xlabel(xlabel, color=INK, fontsize=9)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _marker(s: str) -> dict:
    spec = ENCODERS[s]
    color = BI_C if spec.kind == "bi" else CE_C
    face = color if spec.trained_on == "broad" else ("white" if spec.trained_on == "MS MARCO only" else "#bbbbbb")
    return dict(marker="o" if spec.kind == "bi" else "^", s=64, facecolor=face, edgecolor=color, linewidth=1.6,
                zorder=3)


def transfer(out: Path, systems: list[str]) -> Path | None:
    """In-domain nDCG@10 (TREC DL 2019+2020, subset) against the BEIR 13-set average."""
    import matplotlib.pyplot as plt
    pts = [(s, R._group(s, ["trec-dl19", "trec-dl20"], "ndcg@10"), R._group(s, R.BEIR13, "ndcg@10"))
           for s in systems if s != "bm25"]
    pts = [p for p in pts if None not in p]
    if len(pts) < 6:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    for s, x, y in pts:
        ax.scatter([x], [y], **_marker(s))
    fig.canvas.draw()
    from matplotlib.transforms import Bbox
    renderer = fig.canvas.get_renderer()
    marks = [Bbox.from_bounds(*(ax.transData.transform((x, y)) - 9), 18, 18) for _, x, y in pts]
    placed = []
    for s, x, y in sorted(pts, key=lambda p: -p[2]):
        for dx, dy, ha, va in [(4, 3, "left", "bottom"), (4, -3, "left", "top"), (-4, 3, "right", "bottom"),
                               (-4, -3, "right", "top"), (4, 9, "left", "bottom"), (4, -9, "left", "top")]:
            t = ax.annotate(s, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.5,
                            color=MUTED, ha=ha, va=va)
            box = t.get_window_extent(renderer)
            if not any(box.overlaps(b) for b in placed + marks):
                break
            t.remove()
        else:
            t = ax.annotate(s, (x, y), xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=MUTED)
            box = t.get_window_extent(renderer)
        placed.append(box)
    bx, by = R._group("bm25", ["trec-dl19", "trec-dl20"], "ndcg@10"), R._group("bm25", R.BEIR13, "ndcg@10")
    if None not in (bx, by):
        ax.axhline(by, color=MUTED, linewidth=0.8, linestyle="--")
        ax.text(ax.get_xlim()[0], by, " BM25 on BEIR", fontsize=7, color=MUTED, va="bottom")
    _style(ax, "In domain: TREC DL 2019+2020 nDCG@10 (course subset)", "Out of domain: BEIR (13 sets) nDCG@10")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", color=BI_C, linestyle="", label="bi-encoder"),
                       Line2D([], [], marker="^", color=CE_C, linestyle="", label="cross-encoder"),
                       Line2D([], [], marker="o", color=MUTED, markerfacecolor="white", linestyle="",
                              label="hollow: MS MARCO only; grey: ours")],
              fontsize=7, frameon=False, loc="center left")
    fig.tight_layout()
    path = out / "fig-transfer.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def gaps(out: Path, systems: list[str]) -> Path | None:
    """Best cross-encoder minus best bi-encoder per collection, with a paired bootstrap interval."""
    import matplotlib.pyplot as plt
    from decisionranker.eval import metrics
    names = (["msmarco-dev", "trec-dl19", "trec-dl20"] + R.FULL + R.DOC + R.BEIR13)
    rows = []
    for c in names:
        ev = R._eval(c)
        m = "mrr@10" if c == "msmarco-dev" else "ndcg@10"
        b = [(ev[s][m], s) for s in systems if s in R.BI and s in ev]
        x = [(ev[s][m], s) for s in systems if s in R.CROSS and s in ev]
        if b and x:
            r = metrics.paired_bootstrap({q: v[m] for q, v in ev[max(b)[1]]["per_query"].items()},
                                         {q: v[m] for q, v in ev[max(x)[1]]["per_query"].items()})
            rows.append((R.BEIR_SHORT.get(c, c), r["mean_diff"], r["ci_low"], r["ci_high"]))
    if len(rows) < 6:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 0.22 * len(rows) + 0.9), dpi=200)
    y = np.arange(len(rows))[::-1]
    for yi, (label, d, lo, hi) in zip(y, rows):
        color = CE_C if d >= 0 else BI_C
        ax.plot([lo, hi], [yi, yi], color=color, linewidth=2, solid_capstyle="round", zorder=2)
        ax.scatter([d], [yi], color=color, s=28, zorder=3)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    _style(ax, "Best cross-encoder minus best bi-encoder (95% interval); right of 0: cross-encoder better")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    path = out / "fig-gaps.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def typos(out: Path, systems: list[str]) -> Path | None:
    """Relative change of nDCG@10 when each query has one typo."""
    import matplotlib.pyplot as plt
    rows = []
    for s in systems:
        if s == "bm25":
            continue
        clean, typo = R._pooled(["trec-dl19", "trec-dl20"], s), R._pooled(R.TYPO, s)
        if None not in (clean, typo):
            rows.append((s, 100 * (typo - clean) / clean))
    if len(rows) < 6:
        return None
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(6.4, 0.2 * len(rows) + 0.9), dpi=200)
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], height=0.6,
            color=[BI_C if ENCODERS[r[0]].kind == "bi" else CE_C for r in rows])
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7)
    ax.axvline(0, color=INK, linewidth=0.8)
    _style(ax, "Change in nDCG@10 with one typo per query (%), TREC DL 2019+2020; blue = bi, orange = cross")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    path = out / "fig-typos.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_all(out: Path) -> dict[str, str]:
    import matplotlib
    matplotlib.use("Agg")
    out.mkdir(parents=True, exist_ok=True)
    systems = R.PUBLISHED + R.OURS
    made = {"transfer": transfer(out, systems), "gaps": gaps(out, systems), "typos": typos(out, systems + R.FT)}
    return {k: v.name for k, v in made.items() if v}
