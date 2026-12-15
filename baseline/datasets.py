"""Every evaluation collection, loaded into one shape.

Families and their official headline metric:
- msmarco:    course 1M subset; MS MARCO dev (MRR@10), TREC DL 2019/2020 (nDCG@10)
- beir:       SciFact, NFCorpus, TREC-COVID, Touché-2020, DBPedia (nDCG@10)
- bright:     12 reasoning-intensive tasks (nDCG@10, excluded ids removed)
- freshstack: 5 technical domains (alpha-nDCG@10, Coverage@20, Recall@50, nugget-based)
- nevir:      negation pairs (pairwise accuracy; no corpus, no BM25)

Downloaded files are read as data only (parquet, TSV, JSON lines). Each corpus is
written once to `work/baseline/<name>/collection.tsv` so the shared BM25 code can index it.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXTERNAL = REPO / "data" / "external"
WORK = REPO / "work" / "baseline"

BEIR = ("scifact", "nfcorpus", "trec-covid", "webis-touche2020", "dbpedia-entity")
BRIGHT = ("biology", "earth_science", "economics", "psychology", "robotics", "stackoverflow",
          "sustainable_living", "leetcode", "pony", "aops", "theoremqa_questions", "theoremqa_theorems")
FRESHSTACK = ("angular", "godot", "langchain", "laravel", "yolo")
BRIGHT_LONG = ("biology", "earth_science", "economics", "psychology", "robotics", "stackoverflow",
               "sustainable_living", "pony")          # tasks with a long-document setting
MSMARCO = ("msmarco-dev", "trec-dl19", "trec-dl20")


@dataclass
class Collection:
    name: str
    family: str
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    threshold: int                      # grade counted as relevant by binary measures
    corpus_tsv: Path | None
    excluded: dict[str, set[str]] = field(default_factory=dict)
    nuggets: dict | None = None         # FreshStack: qrels_nuggets, query_to_nuggets, qrels_query

    @property
    def dir(self) -> Path:
        d = WORK / self.name
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def corpus_key(self) -> str:
        """Collections sharing a corpus share one dense-embedding cache."""
        return "msmarco-1m" if self.family == "msmarco" else self.name


def clean(text) -> str:
    """One line of text: collapse tabs, newlines and repeated spaces."""
    return " ".join(str(text or "").split())


def _parquet_rows(path: Path, columns: list[str]):
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=columns).to_pylist()


def _one(folder: Path) -> Path:
    files = sorted(folder.glob("*.parquet"))
    if len(files) != 1:
        raise FileNotFoundError(f"expected one parquet file in {folder}, found {len(files)}")
    return files[0]


def _write_corpus(rows, out: Path) -> Path:
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    with open(tmp, "w", encoding="utf-8") as f:
        for pid, text in rows:
            f.write(f"{clean(pid)}\t{clean(text)}\n")
    tmp.replace(out)
    return out


def _as_list(value) -> list[str]:
    """BRIGHT stores some lists as their Python repr; accept both forms."""
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str) and value.startswith("["):
        return [str(v) for v in ast.literal_eval(value)]
    return [] if value in (None, "") else [str(value)]


# ------------------------------------------------------------------- loaders

def load_msmarco(name: str) -> Collection:
    from rerank.cli import DEFAULT_CONFIG
    from rerank.config import load_config
    from rerank.data.splits import split_spec

    split = {"msmarco-dev": "dev", "trec-dl19": "dl19", "trec-dl20": "dl20"}[name]
    cfg = load_config(DEFAULT_CONFIG)
    spec = split_spec(cfg, split)
    return Collection(name, "msmarco", spec.queries(), spec.qrels(), spec.threshold, cfg.data.collection)


def load_beir(name: str) -> Collection:
    root = EXTERNAL / "beir" / name
    out = WORK / name / "collection.tsv"
    if not out.exists():
        rows = _parquet_rows(_one(root / "data" / "corpus"), ["_id", "title", "text"])
        _write_corpus(((r["_id"], f"{r['title'] or ''} {r['text'] or ''}") for r in rows), out)
    qrels: dict[str, dict[str, int]] = {}
    with open(root / "qrels" / "test.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            qid, pid, score = line.rstrip("\n").split("\t")
            qrels.setdefault(qid, {})[pid] = max(int(score), 0)   # negative grades count as 0
    qrows = _parquet_rows(_one(root / "data" / "queries"), ["_id", "text"])
    queries = {r["_id"]: clean(r["text"]) for r in qrows if r["_id"] in qrels}
    return Collection(name, "beir", queries, {q: qrels[q] for q in queries}, 1, out)


def load_bright(task: str) -> Collection:
    root = EXTERNAL / "bright"
    name = f"bright-{task}"
    out = WORK / name / "collection.tsv"
    if not out.exists():
        rows = _parquet_rows(root / "documents" / f"{task}-00000-of-00001.parquet", ["id", "content"])
        _write_corpus(((r["id"], r["content"]) for r in rows), out)
    queries, qrels, excluded = {}, {}, {}
    for r in _parquet_rows(root / "examples" / f"{task}-00000-of-00001.parquet", ["id", "query", "gold_ids", "excluded_ids"]):
        qid = str(r["id"])
        queries[qid] = clean(r["query"])
        qrels[qid] = {g: 1 for g in _as_list(r["gold_ids"])}
        excluded[qid] = {e for e in _as_list(r["excluded_ids"]) if e != "N/A"}
    return Collection(name, "bright", queries, qrels, 1, out, excluded=excluded)


def load_bright_long(task: str) -> Collection:
    """BRIGHT's long-document setting: whole web pages, judged at page level (gold_ids_long)."""
    root = EXTERNAL / "bright"
    name = f"bright-long-{task}"
    out = WORK / name / "collection.tsv"
    if not out.exists():
        rows = _parquet_rows(root / "long_documents" / f"{task}-00000-of-00001.parquet", ["id", "content"])
        _write_corpus(((r["id"], r["content"]) for r in rows), out)
    queries, qrels, excluded = {}, {}, {}
    for r in _parquet_rows(root / "examples" / f"{task}-00000-of-00001.parquet",
                           ["id", "query", "gold_ids_long", "excluded_ids"]):
        qid = str(r["id"])
        queries[qid] = clean(r["query"])
        qrels[qid] = {g: 1 for g in _as_list(r["gold_ids_long"])}
        excluded[qid] = {e for e in _as_list(r["excluded_ids"]) if e != "N/A"}
    return Collection(name, "bright-long", queries, qrels, 1, out, excluded=excluded)


def load_freshstack(topic: str) -> Collection:
    root = EXTERNAL / "freshstack"
    name = f"freshstack-{topic}"
    out = WORK / name / "collection.tsv"
    if not out.exists():
        rows = _parquet_rows(root / "corpus" / topic / "train-00000-of-00001.parquet", ["_id", "text"])
        _write_corpus(((r["_id"], r["text"]) for r in rows), out)
    qrows = _parquet_rows(root / "queries" / topic / "test-00000-of-00001.parquet",
                          ["query_id", "query_title", "query_text", "nuggets"])
    queries: dict[str, str] = {}
    qrels_nuggets: dict[str, dict[str, int]] = {}
    for r in qrows:
        queries[str(r["query_id"])] = clean(f"{r['query_title'] or ''} {r['query_text'] or ''}")
        for n in r["nuggets"]:
            judged = qrels_nuggets.setdefault(str(n["_id"]), {})
            for d in n["relevant_corpus_ids"]:
                judged[d] = 1
            for d in n["non_relevant_corpus_ids"]:
                judged[d] = 0
    from freshstack.datasets.util import nuggets_to_query_qrels   # the official conversion
    query_to_nuggets, qrels_query = nuggets_to_query_qrels(qrels_nuggets)
    qrels = {q: {d: int(g > 0) for d, g in docs.items()} for q, docs in qrels_query.items()}
    return Collection(name, "freshstack", queries, qrels, 1, out,
                      nuggets={"qrels_nuggets": qrels_nuggets, "query_to_nuggets": query_to_nuggets,
                               "qrels_query": qrels_query})


def load_nevir(split: str = "test") -> list[dict]:
    rows = [json.loads(line) for line in (EXTERNAL / "nevir" / f"{split}.jsonl").read_text().splitlines() if line]
    return [{"id": str(r["id"]), "q1": r["q1"], "q2": r["q2"], "doc1": r["doc1"], "doc2": r["doc2"]} for r in rows]


def collection_names() -> list[str]:
    return (list(MSMARCO) + list(BEIR) + [f"bright-{t}" for t in BRIGHT]
            + [f"freshstack-{t}" for t in FRESHSTACK] + [f"bright-long-{t}" for t in BRIGHT_LONG])


def load(name: str) -> Collection:
    if name in MSMARCO:
        return load_msmarco(name)
    if name in BEIR:
        return load_beir(name)
    if name.startswith("bright-long-"):
        return load_bright_long(name[len("bright-long-"):])
    if name.startswith("bright-"):
        return load_bright(name[len("bright-"):])
    if name.startswith("freshstack-"):
        return load_freshstack(name[len("freshstack-"):])
    raise ValueError(f"unknown collection {name!r}")


def expand(names: list[str]) -> list[str]:
    """Accept group names (all, msmarco, beir, bright, freshstack) as well as single collections."""
    groups = {"msmarco": list(MSMARCO), "beir": list(BEIR), "bright": [f"bright-{t}" for t in BRIGHT],
              "freshstack": [f"freshstack-{t}" for t in FRESHSTACK],
              "documents": [f"bright-long-{t}" for t in BRIGHT_LONG], "all": collection_names()}
    out: list[str] = []
    for n in names:
        out += groups.get(n, [n])
    return list(dict.fromkeys(out))
