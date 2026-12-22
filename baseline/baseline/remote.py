"""Score models on a rented GPU from self-contained evaluation bundles (adapted from the Kaggle worker).

A bundle root holds one folder per collection with meta.json, queries.tsv, pools.json (the BM25 top 100) and
texts.tsv (the pooled passages only). There are no judgments: scoring happens here, evaluation back on the machine
that has the qrels. Runs land under work/baseline/<collection>/runs/ exactly as a local run would write them.

  python -m baseline.remote <bundle root> ... --models KEY ... [--nevir test.jsonl]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from baseline import runner
from baseline.datasets import EXTERNAL, Collection
from baseline.plan import run_plan
from decisionranker.data import io


def load_collections(roots: list[Path]) -> dict:
    cols = {}
    for root in roots:
        for meta_path in sorted(root.glob("*/meta.json")):
            d, meta = meta_path.parent, json.loads(meta_path.read_text())
            col = Collection(meta["name"], meta["family"], io.load_queries(d / "queries.tsv"), {}, 1, d / "texts.tsv")
            target = col.dir / "bm25.top100.json"
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(d / "pools.json", target)
            cols[meta["name"]] = col
    return cols


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--nevir")
    ap.add_argument("--rank", type=int, default=0); ap.add_argument("--world", type=int, default=1)
    a = ap.parse_args(argv)
    cols = load_collections(a.roots)
    if a.nevir and not (EXTERNAL / "nevir" / "test.jsonl").exists():   # several scorers may share one machine
        (EXTERNAL / "nevir").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a.nevir, EXTERNAL / "nevir" / "test.jsonl")
    plan = {"rerank": [(c, m) for c in cols for m in a.models], "maxp": [], "dense": [], "latency": [],
            "nevir": a.models if a.nevir else []}
    runner.log(f"remote {a.rank}/{a.world}: {len(cols)} collections x {len(a.models)} models, "
               f"device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    run_plan(plan, cols, {}, a.rank, a.world)


if __name__ == "__main__":
    main()
