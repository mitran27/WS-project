"""Running the study: BM25 candidates, reranking, dense first-stage retrieval, NevIR, latency.

Every step writes its output under `work/baseline/<collection>/` and skips work that
is already on disk, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from baseline.datasets import BEIR_EXTRA, WORK, Collection, load_nevir
from baseline.encoders import Encoder
from decisionranker.data import io
from decisionranker.data.bm25 import BM25, build_index

DEPTH = 100
_MSMARCO_SPLIT = {"msmarco-dev": "dev", "trec-dl19": "dl19", "trec-dl20": "dl20"}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ----------------------------------------------------------------- BM25 pools

def _ascii_tokens():
    """decisionranker.data.bm25.tokenize as a regex (same tokens, ~50x faster): ASCII letters and digits, lowercased."""
    import re
    pattern = re.compile(r"[A-Za-z0-9]+")
    return lambda text: [t.lower() for t in pattern.findall(text)]


def build_query_index(corpus_tsv: Path, index_dir: Path, queries: list[str]) -> dict:
    """The BM25 index of `decisionranker.data.bm25.build_index`, keeping postings only for terms that occur in `queries`.
    Document lengths still count every token, so each query's BM25 scores are those of the full index; this is
    what makes the 2.7-5.4M-document BEIR corpora fit in memory."""
    import scipy.sparse as sp
    from decisionranker.data.bm25 import tokenize
    tok = _ascii_tokens()
    terms = sorted({t for q in queries for t in tokenize(q)})
    vocab = {t: i for i, t in enumerate(terms)}
    from array import array
    pids, lengths = [], array("i")
    rows, cols, tfs = array("i"), array("i"), array("f")       # flat: 12 bytes a posting, nothing per document
    start = time.time()
    with open(corpus_tsv, encoding="utf-8") as f:
        for line in f:
            tab = line.find("\t")
            if tab < 0:
                continue
            tokens = tok(line[tab + 1:])
            row = len(pids)
            pids.append(line[:tab])
            lengths.append(len(tokens))
            counts: dict[int, int] = {}
            for t in tokens:
                tid = vocab.get(t)
                if tid is not None:
                    counts[tid] = counts.get(tid, 0) + 1
            rows.extend([row] * len(counts))
            cols.extend(counts.keys())
            tfs.extend(counts.values())
    matrix = sp.csc_matrix((np.frombuffer(tfs, np.float32), (np.frombuffer(rows, np.int32), np.frombuffer(cols, np.int32))),
                           shape=(len(pids), len(vocab)), dtype=np.float32)
    del rows, cols, tfs
    index_dir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(index_dir / "bm25_matrix.npz", matrix)
    np.savez(index_dir / "bm25_meta.npz", pids=np.asarray(pids), lengths=np.frombuffer(lengths, np.int32))
    (index_dir / "bm25_vocab.json").write_text(json.dumps(vocab))
    stats = {"passages": len(pids), "terms": len(vocab), "postings": int(matrix.nnz), "query_terms_only": True,
             "build_seconds": round(time.time() - start, 1)}
    (index_dir / "bm25_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def bm25_candidates(col: Collection, depth: int = DEPTH) -> dict[str, list[tuple[str, float]]]:
    """Top-`depth` BM25 candidates per query, BRIGHT's excluded ids removed. Cached as JSON. Collections with an
    official candidate list (TREC DL on the full collections) and the typo collections write theirs on loading."""
    path = col.pool_path
    if path.exists():
        run = {q: [(p, s) for p, s in v] for q, v in json.loads(path.read_text()).items() if q in col.queries}
        if col.ranked_pool and not (col.dir / "runs" / "bm25.run").exists():   # an official BM25 run (documents)
            io.write_run(run, col.dir / "runs" / "bm25.run", "bm25")
        return run
    if col.family == "msmarco":
        from decisionranker.cli import DEFAULT_CONFIG
        from decisionranker.config import load_config
        cands = io.read_candidates(load_config(DEFAULT_CONFIG).candidates_dir / f"{_MSMARCO_SPLIT[col.name]}.tsv")
        run = {q: [(c.pid, c.score) for c in cs][:depth] for q, cs in cands.items() if q in col.queries}
    else:
        index_dir = col.dir / "bm25_index"
        if not (index_dir / "bm25_matrix.npz").exists():
            log(f"[{col.name}] building BM25 index")
            if col.name in BEIR_EXTRA:
                log(f"[{col.name}] {build_query_index(col.corpus_tsv, index_dir, list(col.queries.values()))}")
            else:
                log(f"[{col.name}] {build_index(col.corpus_tsv, index_dir)}")
        index = BM25(index_dir)
        run = {}
        for qid, text in col.queries.items():
            excl = col.excluded.get(qid, set())
            hits = index.search(text, depth + len(excl))
            run[qid] = [(p, s) for p, s in hits if p not in excl][:depth]
    for q in col.queries:
        run.setdefault(q, [])
    path.write_text(json.dumps(run))
    io.write_run(run, col.dir / "runs" / "bm25.run", "bm25")
    return run


# ------------------------------------------------------------------ reranking

def rerank(col: Collection, enc: Encoder, cands: dict, depth: int | None = None) -> Path:
    """Score every (query, candidate) pair and write a TREC run file."""
    depth = depth or col.depth
    out = col.dir / "runs" / f"{enc.spec.key}.run"
    if out.exists():
        return out
    pids = {p for hits in cands.values() for p, _ in hits[:depth]}
    texts = io.load_collection(col.corpus_tsv, pids)
    qs, ps, keys = [], [], []
    for qid, hits in cands.items():
        for pid, _ in hits[:depth]:
            qs.append(col.queries[qid])
            ps.append(texts[pid])
            keys.append((qid, pid))
    t0 = time.perf_counter()
    scores = enc.score(qs, ps) if keys else np.zeros(0)
    enc.sync()
    seconds = time.perf_counter() - t0
    run: dict[str, list[tuple[str, float]]] = {q: [] for q in col.queries}
    for (qid, pid), s in zip(keys, scores):
        run[qid].append((pid, float(s)))
    run = {q: sorted(v, key=lambda t: -t[1]) for q, v in run.items()}
    io.write_run(run, out, enc.spec.key)
    (out.with_suffix(".meta.json")).write_text(json.dumps(
        {"pairs": len(keys), "seconds": round(seconds, 1), "device": enc.device.type}))
    log(f"[{col.name}] {enc.spec.key}: {len(keys):,} pairs in {seconds:.0f}s")
    return out


def rerank_maxp(col: Collection, enc: Encoder, cands: dict, windows: int = 4, words: int = 200,
                depth: int | None = None) -> Path:
    """Document ranking by MaxP (Dai & Callan 2019): score the first `windows` windows of
    `words` words in each document and keep the best one. Plain reranking is FirstP."""
    depth = depth or col.depth
    out = col.dir / "runs" / f"{enc.spec.key}.maxp.run"
    if out.exists():
        return out
    pids = {p for hits in cands.values() for p, _ in hits[:depth]}
    texts = io.load_collection(col.corpus_tsv, pids)
    chunks: dict[str, list[str]] = {}
    for pid, text in texts.items():
        w = text.split()
        chunks[pid] = [" ".join(w[i: i + words]) for i in range(0, max(len(w), 1), words)][:windows] or [""]
    qs, ps, keys = [], [], []
    for qid, hits in cands.items():
        for pid, _ in hits[:depth]:
            for c in chunks[pid]:
                qs.append(col.queries[qid])
                ps.append(c)
                keys.append((qid, pid))
    t0 = time.perf_counter()
    scores = enc.score(qs, ps) if keys else np.zeros(0)
    enc.sync()
    best: dict[tuple[str, str], float] = {}
    for k, s in zip(keys, scores):
        best[k] = max(best.get(k, -np.inf), float(s))
    run: dict[str, list[tuple[str, float]]] = {q: [] for q in col.queries}
    for (qid, pid), s in best.items():
        run[qid].append((pid, s))
    run = {q: sorted(v, key=lambda t: -t[1]) for q, v in run.items()}
    io.write_run(run, out, f"{enc.spec.key}.maxp")
    log(f"[{col.name}] {enc.spec.key} MaxP: {len(keys):,} windows in {time.perf_counter() - t0:.0f}s")
    return out


# ------------------------------------------------------- dense first stage

def _read_corpus(tsv: Path) -> tuple[list[str], list[str]]:
    pids, texts = [], []
    with open(tsv, encoding="utf-8") as f:
        for line in f:
            tab = line.find("\t")
            if tab > 0:
                pids.append(line[:tab])
                texts.append(line[tab + 1:].rstrip("\n"))
    return pids, texts


def dense_retrieve(col: Collection, enc: Encoder, depth: int = DEPTH, block: int = 50_000) -> Path:
    """Exact top-`depth` retrieval over the whole corpus with a bi-encoder."""
    key = enc.spec.key
    out = col.dir / "runs" / f"dense-{key}.run"
    if out.exists():
        return out
    import os
    ddir = Path(os.environ.get("BASELINE_DENSE_CACHE", WORK / "dense-cache")) / col.corpus_key
    ddir.mkdir(parents=True, exist_ok=True)
    emb_path = ddir / f"{key}.npy"
    pids, texts = _read_corpus(col.corpus_tsv)
    if not emb_path.exists():
        dim = enc.model.config.hidden_size
        tmp = ddir / f"{key}.partial.npy"
        emb = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(texts), dim))
        t0 = time.perf_counter()
        for b in range(0, len(texts), block):
            emb[b: b + block] = enc.embed(texts[b: b + block], is_query=False).astype(np.float16)
            log(f"[{col.name}] dense {key}: {min(b + block, len(texts)):,}/{len(texts):,} "
                f"({time.perf_counter() - t0:.0f}s)")
        emb.flush()
        del emb
        tmp.replace(emb_path)
    del texts
    dtype = torch.float16 if enc.device.type != "cpu" else torch.float32
    corpus = torch.from_numpy(np.load(emb_path)).to(enc.device, dtype)
    qids = list(col.queries)
    qvec = torch.from_numpy(enc.embed([col.queries[q] for q in qids], is_query=True)).to(enc.device, dtype)
    run: dict[str, list[tuple[str, float]]] = {}
    extra = max((len(col.excluded.get(q, ())) for q in qids), default=0)
    for b in range(0, len(qids), 256):
        scores = qvec[b: b + 256] @ corpus.T
        top = scores.float().topk(min(depth + extra, corpus.shape[0]), dim=1)
        for i, qid in enumerate(qids[b: b + 256]):
            excl = col.excluded.get(qid, set())
            hits = [(pids[j], float(s)) for s, j in zip(top.values[i].tolist(), top.indices[i].tolist())
                    if pids[j] not in excl]
            run[qid] = hits[:depth]
    io.write_run(run, out, f"dense-{key}")
    log(f"[{col.name}] dense {key}: wrote {out.name}")
    return out


# ---------------------------------------------------------------------- NevIR

def nevir(enc: Encoder, split: str = "test") -> dict:
    """Pairwise accuracy: both queries of a pair must rank their own document first."""
    out = WORK / "nevir" / f"{enc.spec.key}.json"
    if out.exists():
        return json.loads(out.read_text())
    rows = load_nevir(split)
    qs, ps = [], []
    for r in rows:
        for q in ("q1", "q2"):
            for d in ("doc1", "doc2"):
                qs.append(r[q])
                ps.append(r[d])
    s = enc.score(qs, ps).reshape(-1, 2, 2)
    correct = (s[:, 0, 0] > s[:, 0, 1]) & (s[:, 1, 1] > s[:, 1, 0])
    result = {"pairwise_accuracy": float(correct.mean()), "pairs": len(rows), "split": split,
              "per_pair": {r["id"]: bool(c) for r, c in zip(rows, correct)}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result))
    log(f"[nevir] {enc.spec.key}: pairwise accuracy {result['pairwise_accuracy']:.3f}")
    return result


# -------------------------------------------------------------------- latency

def _memory(device: torch.device) -> dict:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = {"peak_rss_mb": round(rss / 2**20 if sys.platform == "darwin" else rss / 1024)}
    if device.type == "cuda":
        out["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    return out


def latency(col: Collection, enc: Encoder, n_queries: int = 30, depth: int = DEPTH) -> dict:
    """Per-query reranking latency for `depth` candidates, one query at a time."""
    out = WORK / "latency" / f"{enc.spec.key}.json"
    if out.exists():
        return json.loads(out.read_text())
    cands = bm25_candidates(col)
    qids = [q for q in cands if cands[q]][: n_queries + 1]
    texts = io.load_collection(col.corpus_tsv, {p for q in qids for p, _ in cands[q][:depth]})
    if enc.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    full, query_only = [], []
    old_bs = enc.batch_size
    enc.batch_size = depth
    for qid in qids:
        ps = [texts[p] for p, _ in cands[qid][:depth]]
        enc.sync()
        t0 = time.perf_counter()
        enc.score([col.queries[qid]] * len(ps), ps)
        enc.sync()
        full.append(time.perf_counter() - t0)
        if enc.spec.kind == "bi":            # passages precomputed: query encoding + dot products
            pv = torch.from_numpy(enc.embed(ps, is_query=False)).to(enc.device)
            enc.sync()
            t0 = time.perf_counter()
            qv = torch.from_numpy(enc.embed([col.queries[qid]], is_query=True)).to(enc.device)
            (pv @ qv[0]).cpu()
            enc.sync()
            query_only.append(time.perf_counter() - t0)
        elif enc.spec.kind == "late":        # token vectors precomputed: query encoding + MaxSim
            dv = enc.late_embed(ps, is_query=False)
            enc.sync()
            t0 = time.perf_counter()
            qv = enc.late_embed([col.queries[qid]], is_query=True)[0]
            [enc.maxsim(qv, d) for d in dv]
            enc.sync()
            query_only.append(time.perf_counter() - t0)
    enc.batch_size = old_bs
    full_ms = 1000 * np.array(full[1:])               # first query is warm-up
    result = {"model": enc.spec.key, "collection": col.name, "queries": len(full_ms), "depth": depth,
              "device": enc.device.type, "ms_mean": round(float(full_ms.mean()), 1),
              "ms_p95": round(float(np.percentile(full_ms, 95)), 1)} | _memory(enc.device)
    if query_only:
        q_ms = 1000 * np.array(query_only[1:])
        result |= {"ms_mean_precomputed": round(float(q_ms.mean()), 1),
                   "ms_p95_precomputed": round(float(np.percentile(q_ms, 95)), 1)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    log(f"[latency] {enc.spec.key}: {result['ms_mean']} ms/query")
    return result
