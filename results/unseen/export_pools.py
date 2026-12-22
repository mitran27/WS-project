"""Export BM25's top 30 (ids, texts, judged-relevant ids) for the calibration, validation and held-out queries of all
13 unseen BEIR collections, so that the frozen reranker can score them on a GPU (paper Appendix E).

    PYTHONPATH=inference:training:baseline python -B results/unseen/export_pools.py      -> work/unseen13/<beir>.json.gz (local)
    ... export_pools.py --depth 100                                     -> work/unseen13_d100/<beir>.json.gz
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

from decisionranker.app.domains import all_domains, extra_domains

DEPTH = int(sys.argv[sys.argv.index("--depth") + 1]) if "--depth" in sys.argv else 30
OUT = Path(__file__).resolve().parents[2] / "work" / ("unseen13" if DEPTH == 30 else f"unseen13_d{DEPTH}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for d in all_domains() + extra_domains():
        path = OUT / f"{d.beir}.json.gz"
        if path.exists():
            continue
        print(f"{d.name} ...", file=sys.stderr, flush=True)
        d.load()
        d.depth = DEPTH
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
