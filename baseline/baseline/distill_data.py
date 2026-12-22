"""Build the distillation bundle of comparison 13 (BASELINE_DISTILL_DIR).

The teacher is Ettin-400m (revision 5dca362), scored once for Part II on the `qtrain58` pools: 32 candidates from the
BM25 top 100 of each of 58,201 MS MARCO training queries. Queries whose text matches any evaluation or validation query
(after the same normalisation as the Part II splits) are dropped. Writes distill.tsv (qid, pid, teacher score),
queries.tsv and collection.tsv (texts of the candidates only).

    python -m baseline.distill_data OUT_DIR
"""

from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

from decisionranker.data import io
from decisionranker.data.splits import normalize

FEATURES = Path("work/features/ettin-reranker-400m-v1-L512/qtrain58")
QUERIES = Path("data/msmarco/queries.train.tsv")
COLLECTION = Path("data/collection_subset.tsv")
EVAL_ROOTS = "work/baseline/kaggle/eval-*/*/queries.tsv"      # every reranking collection of Part I
BUNDLE = Path("work/baseline/kaggle/bundle")                   # validation queries of every trained model


def _queries(path) -> dict[str, str]:
    with open(path) as f:
        return {r[0]: r[1] for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) >= 2}


def _write(path: Path, table: dict[str, str]) -> None:
    with open(path, "w") as f:                                 # id <tab> text, one line each (read by load_distill_data)
        f.writelines(f"{k}\t{' '.join(v.split())}\n" for k, v in table.items())


def build(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    pools = io.read_candidates(FEATURES / "pairs.tsv")
    scores = np.load(FEATURES / "scores.npy").astype(np.float32)
    assert sum(len(c) for c in pools.values()) == len(scores) and np.isfinite(scores).all()
    queries = _queries(QUERIES)
    val = {c for c in io.read_candidates(BUNDLE / "val.tsv")}
    bundle_q = _queries(BUNDLE / "queries.tsv")
    held = {normalize(t) for p in glob.glob(EVAL_ROOTS) for t in _queries(p).values()}
    held |= {normalize(bundle_q[q]) for q in val}
    rows, keep, dropped, row = [], {}, 0, 0
    for qid, cands in pools.items():
        s = scores[row: row + len(cands)]
        row += len(cands)
        if normalize(queries[qid]) in held:
            dropped += 1
            continue
        keep[qid] = queries[qid]
        rows += [(qid, c.pid, f"{v:.6f}") for c, v in zip(cands, s)]
    with open(out / "distill.tsv", "w", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(rows)
    _write(out / "queries.tsv", keep)
    pids = {p for _, p, _ in rows}
    texts = io.load_collection(COLLECTION, pids)
    assert len(texts) == len(pids), (len(texts), len(pids))
    _write(out / "collection.tsv", texts)
    info = {"queries": len(keep), "pairs": len(rows), "passages": len(pids), "dropped_matching_eval_or_val": dropped,
            "teacher": "cross-encoder/ettin-reranker-400m-v1@5dca362 (L512)", "eval_query_files": len(glob.glob(EVAL_ROOTS)),
            "teacher_score_mean": float(scores.mean()), "teacher_score_sd": float(scores.std())}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    return info


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
