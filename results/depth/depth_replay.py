"""Candidate-depth replay (paper Section 4.4 and Appendix H): post hoc, reads stored rankings only.

Run from the project root with
    PYTHONPATH=inference:training:baseline .venv/bin/python -B results/depth/depth_replay.py > results/depth/depth_replay.json

Requires the course qrels, original candidate TSVs and cached Part I run files.
No model fitting, inference, or new timing. Does not evaluate the decision head.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / d) for d in ("inference", "training", "baseline")]
from decisionranker.data import io
from decisionranker.eval import metrics

DEPTHS = (20, 50, 100)
BACKBONE = "ettin-reranker-400m"
SPLITS = {
    "dev": ("msmarco-dev", "dev", 1, 1000),
    "dl19": ("trec-dl19", "eval.one", 2, 43),
    "dl20": ("trec-dl20", "eval.two", 2, 54),
}


def measure(split):
    name, suffix, threshold, n = SPLITS[split]
    folder = ROOT / "work/baseline" / name
    original = json.loads((folder / "eval.json").read_text())[BACKBONE]["per_query"]
    pools = io.read_candidates(ROOT / "work/candidates" / f"{split}.tsv")
    qrels = io.load_qrels(ROOT / "data" / f"qrels.{suffix}.tsv")
    scores = io.read_run(folder / "runs" / f"{BACKBONE}.run")
    assert len(pools) == n and pools.keys() == qrels.keys() == scores.keys() == original.keys()
    values = {d: [] for d in DEPTHS}
    for q, candidates in pools.items():
        judged = qrels[q]
        relevant = {pid for pid, grade in judged.items() if grade >= threshold}
        by_id = dict(scores[q])
        assert relevant and len(candidates) == len(by_id) == len(scores[q])
        assert set(by_id) == {c.pid for c in candidates}
        assert all(c.rank == i for i, c in enumerate(candidates, 1))
        for d in DEPTHS:
            # Cut in BM25 order, then re-sort the surviving pairs by Ettin score.
            ranked = metrics.ordered([(c.pid, by_id[c.pid]) for c in candidates[:d]])
            recall = metrics.recall(ranked, relevant, d)
            ndcg = metrics.ndcg(ranked, judged, 10)
            mrr = metrics.reciprocal_rank(ranked, relevant, 10)
            values[d].append((recall, ndcg, mrr, float(recall > 0)))
            if d == 100:
                for key, val in zip(("recall@100", "ndcg@10", "mrr@10"), (recall, ndcg, mrr)):
                    assert abs(original[q][key] - val) < 1e-10, (q, key)
    return {d: np.array(rows) for d, rows in values.items()}


def summarize(groups):
    names = ("bm25_recall_at_depth", "ettin_ndcg_at_10", "ettin_mrr_at_10", "pool_hit_rate")
    joined = {d: np.concatenate([group[d] for group in groups]) for d in DEPTHS}
    summary = {"queries": len(joined[100]), "depths": {}, "changes": {}}
    for d, vals in joined.items():
        summary["depths"][d] = dict(zip(names, vals.mean(axis=0).tolist()))
        summary["depths"][d]["pools_without_judged_relevant"] = int((vals[:, 3] == 0).sum())
    # Paired percentile intervals, sampling queries separately in each year.
    rng = np.random.default_rng(13)
    for start, end in ((20, 50), (50, 100), (20, 100)):
        diff = joined[end] - joined[start]
        bs = np.zeros((2000, len(names)))
        for group in groups:
            delta = group[end] - group[start]
            for first in range(0, 2000, 100):
                ids = rng.integers(len(delta), size=(100, len(delta)))
                bs[first:first + 100] += delta[ids].sum(axis=1) / len(diff)
        lo, hi = np.quantile(bs, [.025, .975], axis=0)
        summary["changes"][f"{end}_minus_{start}"] = {
            name: {"mean": float(mid), "ci95": [float(a), float(b)]}
            for name, mid, a, b in zip(names, diff.mean(axis=0), lo, hi)
        }
    return summary


def main():
    measured = {split: measure(split) for split in SPLITS}
    summary = {s: summarize([v]) for s, v in measured.items()}
    summary["dl19_20"] = summarize([measured["dl19"], measured["dl20"]])
    timing = json.loads((ROOT / "results/tables/latency_a100.json").read_text())
    assert timing["split"] == "dl19" and timing["backbone"].startswith(BACKBONE)
    assert set(timing["reranker"]) == set(map(str, DEPTHS))
    summary["saved_reranker_latency_dl19_only"] = timing["reranker"]
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
