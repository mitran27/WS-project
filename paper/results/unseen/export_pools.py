"""Export BM25's top 30 (ids, texts, judged-relevant ids) for the calibration, validation and held-out queries of all
13 unseen BEIR collections, so that the frozen reranker can score them on a GPU (paper Appendix E).

    PYTHONPATH=src python -B paper/results/unseen/export_pools.py      -> work/unseen13/<beir>.json.gz (local)
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

from decisionranker.app.domains import all_domains, extra_domains

OUT = Path(__file__).resolve().parents[3] / "work" / "unseen13"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for d in all_domains() + extra_domains():
        path = OUT / f"{d.beir}.json.gz"
        if path.exists():
            continue
        print(f"{d.name} ...", file=sys.stderr, flush=True)
        d.load()
        rows = []
        for split in ("calibration", "validation", "heldout"):
            for x in getattr(d, split):
                ids, texts = d.candidates(x["q"])
                rows.append({"split": split, "qid": x["id"], "q": x["q"], "ids": ids, "texts": texts,
                             "relevant": x["relevant"]})
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump({"beir": d.beir, "name": d.name, "depth": d.depth, "rows": rows}, f)
        n = {s: sum(r["split"] == s for r in rows) for s in ("calibration", "validation", "heldout")}
        print(f"  {n}", file=sys.stderr, flush=True)
        d.index = d.offsets = d.titles = None


if __name__ == "__main__":
    main()
