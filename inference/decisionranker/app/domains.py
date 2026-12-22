"""Three public collections for the answer-engine page and the unseen-collection check (paper Section 5.8).

    science   SciFact: 5,183 paper abstracts, searched with scientific claims       calibration: 14 train queries
    health    NFCorpus: 3,633 medical articles, plain-language health questions     calibration: 14 dev queries
    finance   FiQA: 57,638 finance forum posts, personal-finance questions          calibration: 14 test queries

Each uses the Part I BM25 index and corpus file (work/baseline/<beir>/) with BEIR's queries and judgments
(data/external/beir/<beir>/), reranks BM25's top 30 with the frozen Ettin-400m, and refits DecisionRanker's one offset
on its 14 labelled calibration queries, as the help centre does on its 14. Held-out test queries (never in the
calibration set) are the page's examples and the queries of the unseen-collection check. A document BEIR does not
judge relevant counts as not relevant (BEIR's convention). Calibration scores are cached in work/search_app/<key>/.
"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "work" / "search_app"
SEED, N_CALIB, N_HELDOUT, N_EXAMPLES, DEPTH = 13, 14, 50, 6, 30


class Beir:
    """A BEIR collection: BM25 over the Part I corpus file, BEIR's queries and judgments."""

    def __init__(self, key: str, beir: str, name: str, unit: str, blurb: str, calib_split: str) -> None:
        self.key, self.beir, self.name, self.unit, self.blurb, self.calib_split = key, beir, name, unit, blurb, calib_split
        self.index_dir = ROOT / "work" / "baseline" / beir / "bm25_index"
        self.collection = ROOT / "work" / "baseline" / beir / "collection.tsv"
        self.root = ROOT / "data" / "external" / "beir" / beir
        self.depth, self.size, self.loaded = DEPTH, 0, False
        self.calibration: list[dict] = []          # {"id", "q", "relevant": [doc ids]}
        self.heldout: list[dict] = []

    def missing(self) -> list[Path]:
        need = [self.index_dir / "bm25_matrix.npz", self.collection,
                self.root / "qrels" / "test.tsv", self.root / "qrels" / f"{self.calib_split}.tsv"]
        return [p for p in need if not p.exists()]

    def _qrels(self, split: str) -> dict[str, list[str]]:
        rel: dict[str, list[str]] = {}
        with open(self.root / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
            next(f)
            for line in f:
                q, d, g = line.rstrip("\n").split("\t")
                if int(g) >= 1 and d in self.offsets:
                    rel.setdefault(q, []).append(d)
        return rel

    def load(self) -> None:
        if self.loaded:
            return
        import pyarrow.parquet as pq

        from decisionranker.data.bm25 import BM25
        if self.missing():
            raise FileNotFoundError(f"{self.name} needs {', '.join(map(str, self.missing()))}")
        self.index = BM25(self.index_dir)
        self.offsets, pos = {}, 0
        with open(self.collection, "rb") as f:
            for line in f:
                self.offsets[line[:line.index(b"\t")].decode()] = pos
                pos += len(line)
        self.size = len(self.offsets)
        t = pq.read_table(next((self.root / "data" / "corpus").glob("*.parquet")), columns=["_id", "title"]).to_pydict()
        self.titles = {i: (x or "").strip() for i, x in zip(t["_id"], t["title"])}
        qt = pq.read_table(next((self.root / "data" / "queries").glob("*.parquet")), columns=["_id", "text"]).to_pydict()
        text = dict(zip(qt["_id"], qt["text"]))
        test = self._qrels("test")
        calib = test if self.calib_split == "test" else self._qrels(self.calib_split)
        rng = random.Random(SEED)
        pick_c = rng.sample(sorted(q for q in calib if q in text), N_CALIB)
        rest = sorted(q for q in test if q in text and q not in pick_c)
        pick_h = rng.sample(rest, min(N_HELDOUT, len(rest)))     # TREC-COVID and Touché have under 64 queries
        row = lambda q, rel: {"id": q, "q": " ".join(text[q].split()), "relevant": sorted(rel[q])}   # noqa: E731
        self.calibration = [row(q, calib) for q in pick_c]
        self.heldout = [row(q, test) for q in pick_h]
        # validation (method choice only): 50 more test queries, disjoint from both; none left for TREC-COVID, Touché
        rest_v = sorted(q for q in test if q in text and q not in pick_c and q not in pick_h)
        self.validation = [row(q, test) for q in random.Random(SEED + 1).sample(rest_v, min(N_HELDOUT, len(rest_v)))]
        self.gold = {x["q"].casefold(): (x["relevant"], split)
                     for split, rows in (("calibration", self.calibration), ("heldout", self.heldout)) for x in rows}
        self.loaded = True

    def read(self, ids: list[str]) -> list[str]:
        out = []
        with open(self.collection, "rb") as f:
            for pid in ids:
                f.seek(self.offsets[pid])
                out.append(f.readline().decode("utf-8").rstrip("\n").split("\t", 1)[1].strip())
        return out

    def candidates(self, q: str) -> tuple[list[str], list[str]]:
        """BM25's top 30: ids and the texts the reranker scores (title included, as in Part I)."""
        ids = [pid for pid, _ in self.index.search(q, self.depth)]
        return ids, self.read(ids)

    def shown(self, pid: str, text: str) -> tuple[str, str]:
        """Title and body for the page (the body without its leading title)."""
        title = self.titles.get(pid, "")
        body = text[len(title):].lstrip(" .") if title and text.startswith(title) else text
        return title, body

    def pools(self, model, rows: list[dict], name: str) -> list:
        """(ids, H, R, labels) per query, scored once and cached in work/search_app/<key>/<name>.npz."""
        path = CACHE / self.key / f"{name}.npz"
        want = [x["id"] for x in rows]
        if path.exists():
            z = np.load(path, allow_pickle=False)
            if list(z["qids"]) == want:
                out = []
                for i, x in enumerate(rows):
                    ids = list(z[f"ids{i}"]) if f"ids{i}" in z else self.candidates(x["q"])[0]
                    out.append((ids, z[f"H{i}"], z[f"R{i}"], z[f"y{i}"]))
                return out
        print(f"  {self.name}: scoring {len(rows)} {name} queries (once; cached in {path.parent}) ...", file=sys.stderr, flush=True)
        out, arrays = [], {"qids": np.array(want)}
        for i, x in enumerate(rows):
            t0 = time.perf_counter()
            ids, texts = self.candidates(x["q"])
            H, R = model.score(x["q"], texts)
            rel = set(x["relevant"])
            y = np.array([1 if d in rel else 0 for d in ids])
            out.append((ids, H, R, y))
            arrays.update({f"ids{i}": np.array(ids), f"H{i}": H, f"R{i}": R, f"y{i}": y})
            print(f"    {i + 1}/{len(rows)}  {time.perf_counter() - t0:.1f} s  {int(y.sum())} relevant in the top {len(ids)}",
                  file=sys.stderr, flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
        return out


def all_domains() -> list[Beir]:
    return [Beir("science", "scifact", "Science", "abstracts",
                 "SciFact: 5,183 paper abstracts, searched with scientific claims", "train"),
            Beir("health", "nfcorpus", "Health", "articles",
                 "NFCorpus: 3,633 medical articles, searched with plain-language health questions", "dev"),
            Beir("finance", "fiqa", "Finance", "posts",
                 "FiQA: 57,638 finance forum posts, searched with personal-finance questions", "test")]


def extra_domains() -> list[Beir]:
    """The other ten BEIR collections with a Part I index: unseen-collection check only, not on the page."""
    spec = [("arguana", "ArguAna", "arguments"), ("climate-fever", "Climate-FEVER", "Wikipedia articles"),
            ("dbpedia-entity", "DBpedia", "entities"), ("fever", "FEVER", "Wikipedia articles"),
            ("hotpotqa", "HotpotQA", "Wikipedia articles"), ("nq", "NQ", "Wikipedia passages"),
            ("quora", "Quora", "questions"), ("scidocs", "SciDocs", "paper abstracts"),
            ("trec-covid", "TREC-COVID", "COVID-19 papers"), ("webis-touche2020", "Touché-2020", "arguments")]
    return [Beir(b, b, n, u, f"{n} (BEIR)", "dev" if b == "dbpedia-entity" else "test") for b, n, u in spec]
