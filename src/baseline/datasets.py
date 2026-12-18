"""Every evaluation collection, loaded into one shape.

Families and their official headline metric:
- msmarco:    course 1M subset; MS MARCO dev (MRR@10), TREC DL 2019/2020 (nDCG@10)
- msmarco-full: TREC DL 2019/2020 passage on the full 8.8M collection, reranking the official top-1000
              (the model-card protocol, nDCG@10)
- msmarco-doc:  TREC DL 2019/2020 document ranking, reranking the official top-100 (nDCG@10)
- msmarco-typo: TREC DL 2019/2020 on the course subset with one typo per query, same candidates (nDCG@10)
- beir:       SciFact, NFCorpus, TREC-COVID, Touché-2020, DBPedia, and eight more public BEIR sets (FiQA,
              ArguAna, SCIDOCS, Quora, NQ, HotpotQA, FEVER, Climate-FEVER; at most 500 seeded test
              queries each) (nDCG@10)
- bright:     12 reasoning-intensive tasks (nDCG@10, excluded ids removed)
- freshstack: 5 technical domains (alpha-nDCG@10, Coverage@20, Recall@50, nugget-based)
- nevir:      negation pairs (pairwise accuracy; no corpus, no BM25)

Downloaded files are read as data only (parquet, TSV, JSON lines). Each corpus is
written once to `work/baseline/<name>/collection.tsv` so the shared BM25 code can index it.
"""

from __future__ import annotations

import ast
import gzip
import json
import random
import zlib
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXTERNAL = REPO / "data" / "external"
WORK = REPO / "work" / "baseline"

BEIR = ("scifact", "nfcorpus", "trec-covid", "webis-touche2020", "dbpedia-entity")
BEIR_EXTRA = ("fiqa", "arguana", "scidocs", "quora", "nq", "hotpotqa", "fever", "climate-fever")
MAX_QUERIES = 500                   # BEIR-extra: seeded sample of test queries, the same for every model
POOL_QUERIES = 1000                 # BM25 pools cover the first 1,000 of the seeded order; evaluation the first 500
QUERY_SEED = 13
BRIGHT = ("biology", "earth_science", "economics", "psychology", "robotics", "stackoverflow",
          "sustainable_living", "leetcode", "pony", "aops", "theoremqa_questions", "theoremqa_theorems")
FRESHSTACK = ("angular", "godot", "langchain", "laravel", "yolo")
BRIGHT_LONG = ("biology", "earth_science", "economics", "psychology", "robotics", "stackoverflow",
               "sustainable_living", "pony")          # tasks with a long-document setting
MSMARCO = ("msmarco-dev", "trec-dl19", "trec-dl20")
MSMARCO_FULL = ("trec-dl19-full", "trec-dl20-full")
MSMARCO_DOC = ("trec-dl19-doc", "trec-dl20-doc")
MSMARCO_TYPO = ("trec-dl19-typo", "trec-dl20-typo")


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
    depth: int = 100                    # candidates reranked per query
    ranked_pool: bool = True            # False: the official pool is in no rank order, so it has no BM25 row

    @property
    def dir(self) -> Path:
        d = WORK / self.name
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def corpus_key(self) -> str:
        """Collections sharing a corpus share one dense-embedding cache."""
        return "msmarco-1m" if self.family in ("msmarco", "msmarco-typo") else self.name

    @property
    def pool_path(self) -> Path:
        return self.dir / "bm25.top100.json"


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
    from decisionranker.cli import DEFAULT_CONFIG
    from decisionranker.config import load_config
    from decisionranker.data.splits import split_spec

    split = {"msmarco-dev": "dev", "trec-dl19": "dl19", "trec-dl20": "dl20"}[name]
    cfg = load_config(DEFAULT_CONFIG)
    spec = split_spec(cfg, split)
    return Collection(name, "msmarco", spec.queries(), spec.qrels(), spec.threshold, cfg.data.collection)


def _parquet_stream(path: Path, columns: list[str]):
    """Rows one batch at a time: the 5M-document corpora do not fit in memory as Python dicts."""
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=50_000, columns=columns):
        yield from batch.to_pylist()


def load_beir(name: str) -> Collection:
    root = EXTERNAL / "beir" / name
    out = WORK / name / "collection.tsv"
    if not out.exists():
        rows = _parquet_stream(_one(root / "data" / "corpus"), ["_id", "title", "text"])
        _write_corpus(((r["_id"], f"{r['title'] or ''} {r['text'] or ''}") for r in rows), out)
    qrels: dict[str, dict[str, int]] = {}
    with open(root / "qrels" / "test.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            qid, pid, score = line.rstrip("\n").split("\t")
            qrels.setdefault(qid, {})[pid] = max(int(score), 0)   # negative grades count as 0
    qrows = _parquet_rows(_one(root / "data" / "queries"), ["_id", "text"])
    queries = {r["_id"]: clean(r["text"]) for r in qrows if r["_id"] in qrels}
    excluded: dict[str, set[str]] = {}
    if name in BEIR_EXTRA:
        order = random.Random(QUERY_SEED).sample(sorted(queries), min(len(queries), POOL_QUERIES))
        keep = set(order[:MAX_QUERIES])
        queries = {q: t for q, t in queries.items() if q in keep}
        # BEIR's evaluation drops a document whose id is the query's own (ArguAna's and Quora's queries are corpus
        # documents too); here it is removed from the candidates. Ids never coincide by accident in the others.
        excluded = {q: {q} for q in queries}
    return Collection(name, "beir", queries, {q: qrels[q] for q in queries}, 1, out, excluded=excluded)


# ------------------------------------------------- TREC DL on the full MS MARCO collections

def _trec_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            q, _, d, g = line.split()
            qrels.setdefault(q, {})[d] = int(g)
    return qrels


def _tsv_queries(path: Path) -> dict[str, str]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {q: clean(t) for q, t in (line.rstrip("\n").split("\t", 1) for line in f)}


def load_msmarco_full(name: str) -> Collection:
    """TREC DL passage ranking on the full collection: every model reranks the official top-1000 of each judged
    query, as the sentence-transformers model cards do (their TREC DL 2019 figures are measured this way). The file
    lists the candidates in no rank order (nDCG@10 of its order equals a random order's), so there is no BM25 row."""
    year = {"trec-dl19-full": 2019, "trec-dl20-full": 2020}[name]
    root = EXTERNAL / "msmarco-full"
    qrels = _trec_qrels(root / f"{year}qrels-pass.txt")
    judged = {q for q, docs in qrels.items() if any(g > 0 for g in docs.values())}
    queries = {q: t for q, t in _tsv_queries(root / f"msmarco-test{year}-queries.tsv.gz").items() if q in judged}
    col = Collection(name, "msmarco-full", queries, {q: qrels[q] for q in queries}, 2,
                     WORK / name / "collection.tsv", depth=1000, ranked_pool=False)
    if not (col.corpus_tsv.exists() and col.pool_path.exists()):
        pool: dict[str, list] = {q: [] for q in queries}
        texts: dict[str, str] = {}
        with gzip.open(root / f"msmarco-passagetest{year}-top1000.tsv.gz", "rt", encoding="utf-8") as f:
            for line in f:
                q, p, _, text = line.rstrip("\n").split("\t")
                if q in pool:
                    pool[q].append((p, 0.0))
                    texts[p] = text
        _write_corpus(texts.items(), col.corpus_tsv)
        col.pool_path.write_text(json.dumps(pool))
    return col


def load_msmarco_doc(name: str) -> Collection:
    """TREC DL document ranking: rerank the official BM25 top-100 of each judged query. Documents are title + body;
    FirstP reads the start of each, MaxP its best window. Binary measures count grade >= 1 as relevant (TREC DL)."""
    year = {"trec-dl19-doc": 2019, "trec-dl20-doc": 2020}[name]
    root = EXTERNAL / "msmarco-doc"
    qrels = _trec_qrels(root / f"{year}qrels-docs.txt")
    judged = {q for q, docs in qrels.items() if any(g > 0 for g in docs.values())}
    queries = {q: t for q, t in _tsv_queries(root / f"msmarco-test{year}-queries.tsv.gz").items() if q in judged}
    col = Collection(name, "msmarco-doc", queries, {q: qrels[q] for q in queries}, 1, root / "docs.tsv")
    if not col.pool_path.exists():
        pool: dict[str, list] = {q: [] for q in queries}
        with gzip.open(root / f"msmarco-doctest{year}-top100.gz", "rt") as f:
            for line in f:
                q, _, d, rank, score, _ = line.split()
                if q in pool:
                    pool[q].append((d, float(score), int(rank)))
        pool = {q: [(d, s) for d, s, _ in sorted(v, key=lambda t: t[2])] for q, v in pool.items()}
        col.pool_path.write_text(json.dumps(pool))
    return col


# ------------------------------------------------------------- query typos

KEYBOARD = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]


def _neighbours(ch: str) -> str:
    for r, row in enumerate(KEYBOARD):
        c = row.find(ch)
        if c >= 0:
            near = [row[c - 1] if c > 0 else "", row[c + 1] if c + 1 < len(row) else ""]
            for rr in (r - 1, r + 1):
                if 0 <= rr < len(KEYBOARD):
                    near += [KEYBOARD[rr][i] for i in (c - 1, c, c + 1) if 0 <= i < len(KEYBOARD[rr])]
            return "".join(n for n in near if n)
    return ""


def typo(query: str, qid: str) -> str:
    """One typo in one word of at least four letters, the kind and place fixed by the query id (Zhuang & Zuccon
    2021's types: swap two neighbouring letters, drop one, repeat one, or hit a neighbouring key)."""
    words = query.split()
    cands = [i for i, w in enumerate(words) if len(w) >= 4 and w.isalpha()]
    if not cands:
        return query
    rng = random.Random(zlib.crc32(qid.encode()))
    i = rng.choice(cands)
    w = words[i]
    j = rng.randrange(1, len(w) - 2)              # letters j and j+1 are inner: first and last stay, as in the paper
    kind = rng.choice(["swap", "drop", "repeat", "key"])
    if kind == "swap":
        w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    elif kind == "drop":
        w = w[:j] + w[j + 1:]
    elif kind == "repeat":
        w = w[:j] + w[j] + w[j:]
    else:
        near = _neighbours(w[j].lower()) or w[j]
        w = w[:j] + rng.choice(near) + w[j + 1:]
    words[i] = w
    return " ".join(words)


def load_typo(name: str) -> Collection:
    """The course-subset TREC DL collection with one typo per query, reranking the clean query's BM25 candidates:
    the change in a reranker's nDCG@10 is its own sensitivity to the typo, not the first stage's."""
    clean_col = load_msmarco(name.replace("-typo", ""))
    queries = {q: typo(t, q) for q, t in clean_col.queries.items()}
    col = Collection(name, "msmarco-typo", queries, clean_col.qrels, clean_col.threshold, clean_col.corpus_tsv,
                     ranked_pool=False)       # the candidates are the clean query's: no BM25 row for the typo query
    if not col.pool_path.exists():
        src = clean_col.pool_path
        if not src.exists():
            raise FileNotFoundError(f"{src}: build the clean collection's BM25 candidates first")
        col.pool_path.write_text(src.read_text())
    return col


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
    return (list(MSMARCO) + list(MSMARCO_FULL) + list(MSMARCO_DOC) + list(MSMARCO_TYPO) + list(BEIR)
            + list(BEIR_EXTRA) + [f"bright-{t}" for t in BRIGHT] + [f"freshstack-{t}" for t in FRESHSTACK]
            + [f"bright-long-{t}" for t in BRIGHT_LONG])


def load(name: str) -> Collection:
    if name in MSMARCO:
        return load_msmarco(name)
    if name in MSMARCO_FULL:
        return load_msmarco_full(name)
    if name in MSMARCO_DOC:
        return load_msmarco_doc(name)
    if name in MSMARCO_TYPO:
        return load_typo(name)
    if name in BEIR or name in BEIR_EXTRA:
        return load_beir(name)
    if name.startswith("bright-long-"):
        return load_bright_long(name[len("bright-long-"):])
    if name.startswith("bright-"):
        return load_bright(name[len("bright-"):])
    if name.startswith("freshstack-"):
        return load_freshstack(name[len("freshstack-"):])
    raise ValueError(f"unknown collection {name!r}")


def expand(names: list[str]) -> list[str]:
    """Accept group names (all, msmarco, msmarco-full, msmarco-doc, typo, beir, beir-extra, bright, freshstack) as well as single collections."""
    groups = {"msmarco": list(MSMARCO), "msmarco-full": list(MSMARCO_FULL), "msmarco-doc": list(MSMARCO_DOC),
              "typo": list(MSMARCO_TYPO), "beir": list(BEIR), "beir-extra": list(BEIR_EXTRA),
              "bright": [f"bright-{t}" for t in BRIGHT],
              "freshstack": [f"freshstack-{t}" for t in FRESHSTACK],
              "documents": [f"bright-long-{t}" for t in BRIGHT_LONG], "all": collection_names()}
    out: list[str] = []
    for n in names:
        out += groups.get(n, [n])
    return list(dict.fromkeys(out))
