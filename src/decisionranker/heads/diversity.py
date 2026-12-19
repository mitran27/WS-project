"""Diversity of a ranked candidate list, from calibrated probabilities (used by decisionranker.model, decisionranker.core.predict
and decisionranker.core.report).

The diversity head (pair_features, same_class, new_relevant) is a logistic regression on six features of a candidate
pair that estimates the probability that the two passages are near-duplicates, trained on NIST's near-duplicate
classes of TREC DL 2021-23 (decisionranker.core.diversity_study). Below, the older lexical version.

Redundancy is lexical: TF-IDF cosine between the passages of one pool. Near-duplicates are the main redundancy in web
collections (Bernstein & Zobel 2005), and a text similarity measures redundancy rather than shared relevance (reranker
vectors of two relevant passages are close because both are relevant; DSR, arXiv 2609.05824).

    P(novel relevant)_i = p_i * prod_{j ranked above i} (1 - p_j s_ij)        (independence approximation)

is the probability that passage i is relevant and not already covered by a relevant passage above it; summed over a
list it is the expected number of distinct relevant passages. diversify() picks greedily
argmax_i p_i * prod_{j picked} (1 - lam p_j s_ij): lam = 0 keeps the ranking, lam = 1 greedily maximises the expected
number of distinct relevant passages (an MMR-style trade-off, Carbonell & Goldstein 1998, on calibrated probabilities).
"""

from __future__ import annotations

import re

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")
DUP = 0.8                      # TF-IDF cosine above which two passages count as near-duplicates
LAMBDAS = (0.0, 0.25, 0.5, 1.0)
TAU = 0.1                      # replace(): fitted on DL 2021-23 by the diversity study's rule (replace_all_years)


def similarity(texts: list[str]) -> np.ndarray:
    """[n, n] TF-IDF cosine (sublinear tf, idf over the pool), diagonal 1."""
    docs = [TOKEN.findall((t or "").lower()) for t in texts]
    df: dict[str, int] = {}
    for d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    col = {w: i for i, w in enumerate(df)}
    n = len(docs)
    X = np.zeros((n, max(len(df), 1)))
    for i, d in enumerate(docs):
        for w in d:
            X[i, col[w]] += 1.0
    idf = np.array([np.log((1 + n) / (1 + df[w])) + 1.0 for w in df]) if df else np.ones(1)
    X = np.log1p(X) * idf
    X /= np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-12)
    S = np.clip(X @ X.T, 0.0, 1.0)
    np.fill_diagonal(S, 1.0)
    return S


FEATURES = ("tfidf_cos", "vector_cos", "jaccard_3gram", "jaccard_words", "score_gap", "length_ratio")


def pair_features(texts: list[str], vectors: np.ndarray, scores: np.ndarray, context: list[str] = ()) -> np.ndarray:
    """[n, n, 6] inputs of the diversity head for every pair of the n candidates (FEATURES order): TF-IDF cosine (idf
    over the candidates plus `context`), cosine of the frozen reranker's pair vectors, word 3-gram and word-set Jaccard,
    absolute raw-score gap and length ratio."""
    n = len(texts)
    toks = [TOKEN.findall((t or "").lower()) for t in texts]
    words = [set(t) for t in toks]
    grams = [set(zip(t, t[1:], t[2:])) for t in toks]
    v = np.asarray(vectors, np.float32)
    v = v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-12)
    r = np.asarray(scores, np.float64)
    size = np.array([max(len(t), 1) for t in toks], np.float64)
    X = np.ones((n, n, len(FEATURES)))
    X[..., 0] = similarity(list(texts) + list(context))[:n, :n]
    X[..., 1] = np.clip(v @ v.T, -1.0, 1.0)
    for i in range(n):
        for j in range(i + 1, n):
            u = len(grams[i] | grams[j])
            X[i, j, 2] = X[j, i, 2] = len(grams[i] & grams[j]) / u if u else 0.0
            u = len(words[i] | words[j])
            X[i, j, 3] = X[j, i, 3] = len(words[i] & words[j]) / u if u else 0.0
    X[..., 4] = np.abs(r[:, None] - r[None, :])
    X[..., 5] = np.minimum(size[:, None], size[None, :]) / np.maximum(size[:, None], size[None, :])
    return X


def same_class(X: np.ndarray, head: dict) -> np.ndarray:
    """The diversity head: P(two candidates are near-duplicates, i.e. in one NIST near-duplicate class) [n, n], from
    pair_features; a logistic regression fitted by decisionranker.core.diversity_study (head.json). Diagonal 1."""
    z = ((X - np.asarray(head["mean"])) / np.asarray(head["scale"])) @ np.asarray(head["coef"]) + head["intercept"]
    d = 1.0 / (1.0 + np.exp(-z))
    np.fill_diagonal(d, 1.0)
    return d


def new_relevant(p: np.ndarray, d: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Along `order`: P(the passage is relevant and no passage above it is a relevant near-duplicate of it)
    = p_i prod_{j above} (1 - p_j d_ij); summed over a list, the expected number of distinct relevant passages."""
    out = np.zeros(len(order))
    for t, i in enumerate(order):
        above = np.asarray(order[:t], dtype=int)
        out[t] = p[i] * np.prod(1.0 - p[above] * d[i, above]) if t else p[i]
    return out


def novelty(p: np.ndarray, S: np.ndarray, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Along `order`: redundancy (max similarity to a passage above) and P(novel relevant), both per position."""
    red, pn = np.zeros(len(order)), np.zeros(len(order))
    for k, i in enumerate(order):
        above = order[:k]
        if k:
            red[k] = S[i, above].max()
            pn[k] = p[i] * np.prod(1.0 - p[above] * S[i, above])
        else:
            pn[k] = p[i]
    return red, pn


def diversify(p: np.ndarray, S: np.ndarray, order: np.ndarray, lam: float, limit: int = 30) -> np.ndarray:
    """Greedy diversified order of the first `limit` positions of `order` (ties keep the ranking); the rest follows.
    The greedy uses the probabilities sorted along `order`: these are p itself when p is monotone along the ranking (a
    decision head with its reranker's order) and keep any other chosen ranking (e.g. the vote) at lam = 0."""
    q = np.empty(len(p))
    q[order] = -np.sort(-np.asarray(p, dtype=np.float64))
    head, tail = list(order[:limit]), list(order[limit:])
    cover = np.ones(len(p))
    out = []
    while head:
        g = q[head] * cover[head]
        j = head.pop(int(np.argmax(g)))                     # argmax returns the first maximum: the higher-ranked one
        out.append(j)
        cover *= 1.0 - lam * q[j] * S[:, j]
    return np.array(out + tail, dtype=int)


def replace(p: np.ndarray, S: np.ndarray, k: int, tau: float = TAU, top: int = 30) -> np.ndarray:
    """The replace-a-repeat rule (the diversity study's arm D; DecisionRanker's diversify switch). p and S are in ranking
    order. Each of the first k that repeats one kept above it (S > DUP) is swapped for the first candidate below the
    k, among the first `top`, that repeats none of the list and has probability at least its own minus tau; with
    none, it stays. k does not change. Returns positions: the k kept, in rank order, then the rest in rank order."""
    n = len(p)
    chosen = list(range(min(k, n)))
    for pos, i in enumerate(chosen):
        if not any(S[i, j] > DUP for j in chosen[:pos]):
            continue
        for j in range(len(chosen), min(top, n)):
            if p[j] >= p[i] - tau and all(S[j, t] <= DUP for t in chosen):
                chosen[pos] = j
                break
    kept = set(chosen)
    return np.array(sorted(chosen) + [i for i in range(n) if i not in kept], dtype=int)


def list_stats(p: np.ndarray, S: np.ndarray, order: np.ndarray, k: int = 10) -> dict:
    """Diversity of the first k of a ranked list."""
    top = np.asarray(order[:k])
    m = len(top)
    sub = S[np.ix_(top, top)] if m else np.zeros((0, 0))
    pairs = int(((sub > DUP).sum() - m) // 2) if m else 0
    ils = float((sub.sum() - m) / (m * (m - 1))) if m > 1 else 0.0
    return {"expected_distinct_relevant": float(novelty(p, S, top)[1].sum()) if m else 0.0,
            "expected_relevant": float(p[top].sum()) if m else 0.0,
            "intra_list_similarity": ils, "near_duplicate_pairs": pairs}


def dedup_gains(gains: np.ndarray, S: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Gains along `order` where a relevant passage that near-duplicates a higher-ranked relevant one earns nothing."""
    out, seen = [], []
    for i in order:
        g = gains[i]
        if g > 0 and any(S[i, j] > DUP for j in seen):
            g = 0
        if gains[i] > 0:
            seen.append(i)
        out.append(g)
    return np.array(out, dtype=float)


def pool_texts(cfg, split: str, pids) -> dict:
    """Texts of a split's candidate passages, cached in work/texts/<split>.json (scratch only: never packed, never
    published), so model folders and reports do not rescan the collection."""
    import json
    import os

    from decisionranker.data import io
    from decisionranker.data.extra import collection_path
    f = cfg.work / "texts" / f"{split}.json"
    want = {str(x) for x in pids}
    have = json.loads(f.read_text()) if f.exists() else {"requested": [], "texts": {}}
    if want <= set(have["requested"]):
        return have["texts"]
    req = want | set(have["requested"])
    texts = io.load_collection(collection_path(cfg, split), req)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"requested": sorted(req), "texts": texts}))
    os.replace(tmp, f)
    return texts
