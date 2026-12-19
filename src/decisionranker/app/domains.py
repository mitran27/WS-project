"""The collections the local search page can search, each with its own calibration (paper Section 5.9, Appendix D).

    help      Quillfoot help centre: 56 articles we wrote, every article scored (no first stage)
    web       the course corpus (MS MARCO passages): BM25 top 100, the released TREC DL offset
    science   SciFact (5,183 paper abstracts): BM25 top 30
    health    NFCorpus (3,633 medical articles): BM25 top 30
    finance   FiQA (57,638 finance forum posts): BM25 top 30

The three BEIR collections use the baseline study's BM25 indexes and corpus files (work/baseline/<name>/) and BEIR's
queries and judgments (data/external/beir/<name>/). Each refits DecisionRanker's one offset on 14 labelled queries of
its own (SciFact train, NFCorpus dev, FiQA test), as the help centre does on its 14 calibration questions; 6 other
test queries are the page's examples. A document BEIR does not list for a query counts as not relevant (BEIR's
convention). The calibration pools are scored once and cached in work/search_app/<key>/; the fitted offsets are
written to paper/results/search_app/offsets.json. A collection whose files are missing is listed as unavailable.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np

from decisionranker.app.answer_engine import labels as kb_labels, load as load_kb, score_all

CACHE = Path("work/search_app")
OFFSETS = Path("paper/results/search_app/offsets.json")
SEED, N_CALIB, N_EXAMPLES = 13, 14, 6


class Domain:
    key = name = blurb = unit = ""
    depth = 30
    own_offset = True                              # False: the released TREC DL offset only

    def __init__(self) -> None:
        self.calibration: list[dict] = []          # {"id", "q", "relevant": [ids]}
        self.examples: list[dict] = []
        self.size = 0

    def missing(self) -> list[Path]:
        return []

    def load(self) -> None:
        pass

    def candidates(self, q: str) -> tuple[list[str], list[str], list[str]]:
        """ids, titles and texts of the candidates, in first-stage order."""
        raise NotImplementedError

    def bodies(self, ids: list[str], titles: list[str], texts: list[str]) -> list[str]:
        """The text shown under each title: the scored text without its leading title."""
        return [t[len(h):].lstrip(" .") if h and t.startswith(h) else t for h, t in zip(titles, texts)]

    def gold(self, q: str) -> tuple[list[str], str] | None:
        for split, rows in (("calibration", self.calibration), ("example", self.examples)):
            for x in rows:
                if x["q"].casefold() == q.casefold():
                    return x["relevant"], split
        return None

    def info(self) -> dict:
        return {"key": self.key, "name": self.name, "blurb": self.blurb, "unit": self.unit, "size": self.size,
                "depth": self.depth, "own_offset": self.own_offset,
                "examples": [x["q"] for x in self.examples], "calibration": [x["q"] for x in self.calibration]}


# ------------------------------------------------------------------------------------ the help centre
class HelpCentre(Domain):
    key, name, unit = "help", "Help centre", "articles"
    blurb = "Quillfoot, a fictional e-bike maker: 56 help articles we wrote, every one scored for each question"

    def load(self) -> None:
        self.kb = load_kb()
        a = self.kb["articles"]
        self.ids = [x["id"] for x in a]
        self.titles = [x["title"] for x in a]
        self.article_text = [x["text"] for x in a]
        self.texts = [f'{x["title"]}. {x["text"]}' for x in a]
        self.size = self.depth = len(a)
        self.calibration = [{"id": str(i), "q": x["q"], "relevant": x["relevant"]} for i, x in enumerate(self.kb["calibration"])]
        self.examples = [{"id": str(i), "q": x["q"], "relevant": x["relevant"]} for i, x in enumerate(self.kb["heldout"])]

    def candidates(self, q: str):
        return self.ids, self.titles, self.texts

    def bodies(self, ids, titles, texts) -> list[str]:
        return list(self.article_text)

    def calibration_pools(self, model) -> list:
        scores = score_all(model, self.kb)                                     # cached in work/answer_engine
        self.cached = scores
        return [(*scores[x["q"]], kb_labels(self.kb, x["relevant"])) for x in self.kb["calibration"]]


# ------------------------------------------------------------------------------------ BM25 collections
class Corpus(Domain):
    """BM25 over a collection file of `id<TAB>text` lines; texts are read with seeks."""
    index_dir: Path
    collection: Path

    def missing(self) -> list[Path]:
        return [p for p in (self.index_dir / "bm25_matrix.npz", self.collection) if not p.exists()]

    def load(self) -> None:
        from decisionranker.data.bm25 import BM25
        self.index = BM25(self.index_dir)
        self.offsets, pos = {}, 0
        with open(self.collection, "rb") as f:
            for line in f:
                self.offsets[line[:line.index(b"\t")].decode()] = pos
                pos += len(line)
        self.size = len(self.offsets)
        self.titles_by_id: dict[str, str] = {}

    def read(self, ids: list[str]) -> list[str]:
        out = []
        with open(self.collection, "rb") as f:
            for pid in ids:
                f.seek(self.offsets[pid])
                out.append(f.readline().decode("utf-8").rstrip("\n").split("\t", 1)[1].strip())
        return out

    def candidates(self, q: str):
        ids = [pid for pid, _ in self.index.search(q, self.depth)]
        texts = self.read(ids)
        titles = [self.titles_by_id.get(i, "") for i in ids]
        return ids, titles, texts


class CourseWeb(Corpus):
    key, name, unit, depth, own_offset = "web", "Web passages", "passages", 100, False
    blurb = "the course corpus of MS MARCO web passages: BM25's top 100, decided with the released TREC DL offset"

    def __init__(self) -> None:
        super().__init__()
        from decisionranker.cli import DEFAULT_CONFIG
        from decisionranker.config import load_config
        cfg = load_config(DEFAULT_CONFIG, [])
        self.index_dir, self.collection = Path(cfg.index_dir), Path(cfg.data.collection)

    def load(self) -> None:
        super().load()
        self.examples = [{"id": "", "q": q, "relevant": None} for q in
                         ("how much does a dental implant cost", "define photosynthesis",
                          "what is the population of new york city", "what is a corporation")]


class Beir(Corpus):
    """A BEIR collection: the baseline study's BM25 index and corpus file, BEIR's queries and judgments."""

    def __init__(self, key: str, beir: str, name: str, unit: str, blurb: str, calib_split: str) -> None:
        super().__init__()
        self.key, self.beir, self.name, self.unit, self.blurb, self.calib_split = key, beir, name, unit, blurb, calib_split
        self.index_dir = Path("work/baseline") / beir / "bm25_index"
        self.collection = Path("work/baseline") / beir / "collection.tsv"
        self.root = Path("data/external/beir") / beir

    def missing(self) -> list[Path]:
        need = [self.root / "qrels" / "test.tsv", self.root / "qrels" / f"{self.calib_split}.tsv"]
        return super().missing() + [p for p in need if not p.exists()]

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
        import pyarrow.parquet as pq
        super().load()
        corpus = next((self.root / "data" / "corpus").glob("*.parquet"))
        t = pq.read_table(corpus, columns=["_id", "title"]).to_pydict()
        self.titles_by_id = {i: (x or "").strip() for i, x in zip(t["_id"], t["title"])}
        qt = pq.read_table(next((self.root / "data" / "queries").glob("*.parquet")), columns=["_id", "text"]).to_pydict()
        text = dict(zip(qt["_id"], qt["text"]))
        test = self._qrels("test")
        calib = test if self.calib_split == "test" else self._qrels(self.calib_split)
        rng = random.Random(SEED)
        pick_c = rng.sample(sorted(q for q in calib if q in text), N_CALIB)
        pick_e = rng.sample(sorted(q for q in test if q in text and q not in pick_c), N_EXAMPLES)
        row = lambda q, rel: {"id": q, "q": " ".join(text[q].split()), "relevant": sorted(rel[q])}   # noqa: E731
        self.calibration = [row(q, calib) for q in pick_c]
        self.examples = [row(q, test) for q in pick_e]

    def calibration_pools(self, model) -> list:
        path = CACHE / self.key / "calibration.npz"
        want = [x["id"] for x in self.calibration]
        if path.exists():
            z = np.load(path, allow_pickle=False)
            if list(z["qids"]) == want:
                return [(z[f"H{i}"], z[f"R{i}"], z[f"y{i}"]) for i in range(len(want))]
        print(f"  {self.name}: scoring {len(want)} labelled calibration queries (once; cached in {path.parent}) ...",
              file=sys.stderr, flush=True)
        pools, arrays = [], {"qids": np.array(want)}
        for i, x in enumerate(self.calibration):
            t0 = time.perf_counter()
            ids, _, texts = self.candidates(x["q"])
            H, R = model.score(x["q"], texts)
            rel = set(x["relevant"])
            y = np.array([1 if d in rel else 0 for d in ids])
            pools.append((H, R, y))
            arrays.update({f"H{i}": H, f"R{i}": R, f"y{i}": y})
            print(f"    {i + 1}/{len(want)}  {time.perf_counter() - t0:.0f} s  {int(y.sum())} relevant in the top {len(ids)}",
                  file=sys.stderr, flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
        return pools


def all_domains() -> list[Domain]:
    return [HelpCentre(), CourseWeb(),
            Beir("science", "scifact", "Science", "abstracts",
                 "SciFact: 5,183 scientific paper abstracts, searched with scientific claims (BM25's top 30)", "train"),
            Beir("health", "nfcorpus", "Health", "articles",
                 "NFCorpus: 3,633 medical articles, searched with plain-language health questions (BM25's top 30)", "dev"),
            Beir("finance", "fiqa", "Finance", "posts",
                 "FiQA: 57,638 finance forum posts, searched with personal-finance questions (BM25's top 30)", "test")]


def record(offsets: dict, domains: list[Domain]) -> None:
    """Write the fitted offsets and the labelled queries behind them (evidence for the README)."""
    OFFSETS.parent.mkdir(parents=True, exist_ok=True)
    out = {"model": "DecisionRanker 1.0", "released_trec_dl_offset": offsets["released"], "domains": {}}
    if OFFSETS.exists():                                   # keep the collections this run did not load
        out["domains"] = json.loads(OFFSETS.read_text()).get("domains", {})
    for d in domains:
        if d.key in offsets:
            out["domains"][d.key] = {"name": d.name, "offset": round(offsets[d.key], 4), "candidates": d.depth,
                                     "calibration_queries": [x["id"] for x in d.calibration] if d.key != "help" else
                                     f"{len(d.calibration)} help-centre calibration questions",
                                     "example_queries": [x["id"] for x in d.examples] if d.key != "help" else
                                     f"{len(d.examples)} held-out help-centre questions"}
    OFFSETS.write_text(json.dumps(out, indent=1) + "\n")
