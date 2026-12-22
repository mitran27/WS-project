"""LayaRanker vs every Phase 0 baseline, on identical queries, judgments and BM25 pools.

    python main.py baseline.compare_lr [--runs lr-core-58k-s13 lr-core-500k-s13 ...]

For MS MARCO dev (MRR@10), TREC DL 2019 and 2020 (nDCG@10): scores every baseline reranker (Phase 0 run files)
and every LayaRanker live run (work/runs/<tag>-live.<split>.run) with the same qrels and query set, then a paired
bootstrap of each LayaRanker run against the best baseline on that split. Dev, DL19 and DL20 are reported sets:
this table is for reporting, never for choosing (selection uses val only).

Writes work/results/lr_vs_baselines.{md,json}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from baseline.datasets import WORK as BWORK
from decisionranker.config import load_config
from decisionranker.data import io
from decisionranker.data.splits import split_spec
from decisionranker.eval import metrics

SPLITS = {"dev": ("msmarco-dev", "mrr@10"), "dl19": ("trec-dl19", "ndcg@10"), "dl20": ("trec-dl20", "ndcg@10")}
REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", help="LayaRanker tags (default: every lr-* live run except smoke)")
    args = ap.parse_args()
    cfg = load_config(REPO / "inference" / "decisionranker" / "configs" / "pilot.toml", [])
    table, out = {}, {}
    for split, (coll, metric) in SPLITS.items():
        spec = split_spec(cfg, split)
        qrels = spec.qrels()
        base = {p.stem: p for p in sorted((BWORK / coll / "runs").glob("*.run"))
                if not p.stem.startswith("dense-") and not p.stem.endswith(".maxp")}
        lr = {p.name.split("-live.")[0]: p for p in sorted(cfg.work.joinpath("runs").glob(f"lr-*-live.{split}.run"))
              if "smoke" not in p.name and (not args.runs or p.name.split("-live.")[0] in args.runs)}
        per = {k: metrics.per_query(io.read_run(p), qrels, spec.threshold) for k, p in {**base, **lr}.items()}
        qids = sorted(set.intersection(*(set(v) for v in per.values()))) if per else []
        mean = {k: sum(v[q][metric] for q in qids) / len(qids) for k, v in per.items()} if qids else {}
        best_base = max((k for k in base if k != "bm25"), key=lambda k: mean[k], default=None)
        rows = []
        for k in sorted(lr, key=lambda k: -mean[k]):
            b = metrics.paired_bootstrap({q: per[best_base][q][metric] for q in qids},
                                         {q: per[k][q][metric] for q in qids})
            rows.append({"run": k, metric: mean[k], "vs_best_baseline": b})
        out[split] = {"metric": metric, "queries": len(qids), "best_baseline": best_base,
                      "baselines": {k: mean[k] for k in sorted(base, key=lambda k: -mean[k])}, "layaranker": rows}
        table[split] = (metric, best_base, mean, rows, base)
    res = cfg.results_dir / "lr_vs_baselines.json"
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text(json.dumps(out, indent=2))
    md = ["# LayaRanker vs the Phase 0 baselines", "",
          "Same BM25 top-100 pools, same queries and judgments. Paired bootstrap (95%) against the best baseline "
          "reranker on each split. Reported sets only: never used to choose a model.", ""]
    for split, (metric, best_base, mean, rows, base) in table.items():
        md += [f"## {split} ({metric}, {out[split]['queries']} queries)", "",
               "| System | " + metric + " | Δ vs best baseline | 95% interval |", "|---|---|---|---|"]
        for r in rows:
            b = r["vs_best_baseline"]
            md.append(f"| **{r['run']}** | {r[metric]:.4f} | {b['mean_diff']:+.4f} | [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}] |")
        for k in sorted(base, key=lambda k: -mean[k]):
            md.append(f"| {k}{' (best baseline)' if k == best_base else ''} | {mean[k]:.4f} | | |")
        md.append("")
    (cfg.results_dir / "lr_vs_baselines.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
