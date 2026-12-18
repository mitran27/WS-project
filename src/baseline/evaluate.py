"""Scoring run files with each collection's official metrics.

- MS MARCO, BEIR, BRIGHT: trec_eval-compatible measures from `decisionranker.eval.metrics`
  (verified against trec_eval in assignment 3, and against pytrec_eval in the tests).
- FreshStack: the official `freshstack` evaluator (alpha-nDCG@10, Coverage@20, Recall@50).
"""

from __future__ import annotations

import json
from pathlib import Path

from baseline.datasets import Collection
from decisionranker.data import io
from decisionranker.eval import metrics

PRIMARY = {"msmarco-dev": "mrr@10", "msmarco": "ndcg@10", "beir": "ndcg@10", "bright": "ndcg@10",
           "bright-long": "ndcg@10", "freshstack": "alpha-ndcg@10", "msmarco-full": "ndcg@10",
           "msmarco-doc": "ndcg@10", "msmarco-typo": "ndcg@10"}


def primary_metric(col: Collection) -> str:
    return PRIMARY.get(col.name, PRIMARY[col.family])


def evaluate_run(col: Collection, run_path: Path) -> dict:
    run = io.read_run(run_path) if run_path.exists() else {}
    if col.family == "freshstack":
        from freshstack.retrieval.evaluation import EvaluateRetrieval

        n = col.nuggets
        results = {q: {p: s for p, s in hits} for q, hits in run.items()}
        for q in n["qrels_query"]:
            results.setdefault(q, {})
        alpha, cov, rec = EvaluateRetrieval(k_values=[10, 20, 50]).evaluate(
            n["qrels_nuggets"], n["query_to_nuggets"], n["qrels_query"], results)
        return {"alpha-ndcg@10": alpha["alpha-nDCG@10"], "coverage@20": cov["Coverage@20"],
                "recall@50": rec["Recall@50"], "queries": len(n["qrels_query"])}
    per_query = metrics.per_query(run, col.qrels, col.threshold)
    return metrics.aggregate(per_query) | {"per_query": per_query}


def evaluate_collection(col: Collection) -> dict[str, dict]:
    """Score every run file of one collection and save `eval.json` beside them."""
    out = {}
    for run_path in sorted((col.dir / "runs").glob("*.run")):
        out[run_path.stem] = evaluate_run(col, run_path)
    (col.dir / "eval.json").write_text(json.dumps(out))
    return out
