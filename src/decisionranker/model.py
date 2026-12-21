"""DecisionRanker, the final model as an application: frozen Ettin-400m reranker + trained candidate-attention head.

One call takes a query and its candidate passages (for example BM25 top-100) and returns the proposal's reusable
outputs, with the backbone revision, the head's file hash and the calibration domain recorded in every response:
  ranking          the candidates in the frozen reranker's order: raw score r_i, ties by descending passage id
  p_relevant       calibrated probability that each passage is relevant (TREC grade >= 2)
  answerability    P(at least one candidate is relevant) = 1 - prod_i (1 - p_i)
  expected_count   expected number of relevant candidates = sum_i p_i
  return_count     the k in 0..10 with the highest exact expected F1 of the top-k prefix (k = 0 abstains)
  abstain          return_count == 0
  expected_f1_by_k the exact expected F1 of every prefix length 0..10
  answer_margin    expected F1 of the best non-empty prefix minus that of abstaining: how clearly answering beats a
                   hand-off (the confidence that orders queries for selective answering, paper Appendix F)
  near_duplicates  with passage texts: returned passages that repeat an earlier returned one (TF-IDF cosine above 0.8;
                   precision 0.82-0.90, recall 0.96-1.00 against NIST's near-duplicate classes on DL 2021-23). They are
                   flagged, never removed by default: replacing them cost F1 in our diversity study (paper/results/diversity)
  diversified      only with diversify=True (off by default): each returned repeat is swapped for the next candidate
                   among the first 30 that repeats nothing returned and has p_relevant at least its own minus 0.1; k
                   stays, `returned` and `expected_f1` describe the new list, and this lists what was removed and added.
                   On DL 2021-23: +0.11 distinct relevant answers per query for -0.004 F1 (paper/results/diversity)

The probability: logit_i = A r_i + B + offset + delta(c_i) + shift(pool). c_i is passage i's state after four
self-attention layers over the whole candidate pool, from the reranker's 1024-d pair vector h_i and its standardised
score z_i = (r_i - mu) / sd. There are no position embeddings, so the head sees the pool as a set. A and B are Platt
scaling on MS MARCO calib. The offset is one logit shift fitted on TREC DL 2022-23 judged passages. The head was
pretrained on MS MARCO training pools, adapted on DL 2022-23 and selected on DL 2021. The head only changes
probabilities and decisions. The ranking is exactly the frozen reranker's.

recalibrate() refits the offset on labelled pools of another domain, since the proposal notes that an application
needs calibration on its own query and retrieval distribution.

    m = DecisionRanker.load("checkpoints/decisionranker")
    out = m.predict(query, passages, ids)           # live: runs the frozen reranker, then the head
    out = m.decide(H, R, ids, query)                # from cached reranker outputs (h_i, r_i)
    out = m.predict(query, passages, ids, diversify=True)   # optional: swap repeated passages (off by default)
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from decisionranker.decision import expected_f1_curve
from decisionranker.core.decide import ranking as report_order

KMAX = 10
FOLDER = Path("checkpoints/decisionranker")
ETTIN = {"kind": "st-crossencoder", "fallback": "cross-encoder/ettin-reranker-400m-v1",
         "fallback_revision": "5dca36282a5d85f368d2544002513a29159b4c9e", "max_length": 512, "batch_size": 32}
TAG = "ettin-reranker-400m-v1-L512"


class Head(nn.Module):
    """Candidate-attention head. Parameter names match the training worker (decisionranker/pipeline/worker.py `Attention`). The
    worker's pretraining count classifier is discarded after pretraining and is not part of the model."""

    def __init__(self, dim: int = 1024, width: int = 1024, depth: int = 4, heads: int = 8) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(dim + 1), nn.Linear(dim + 1, width), nn.GELU())
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0., batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.delta = nn.Linear(width, 1)
        self.shift = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor, z: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """x [pools, n, dim] pair vectors, z [pools, n] standardised scores, m [pools, n] valid -> logit adjustment."""
        h = self.inp(torch.cat([x.float(), (z * m).unsqueeze(-1)], -1))
        h = self.body(h, src_key_padding_mask=~m)
        n = m.sum(1, keepdim=True).float()
        pooled = (h * m.unsqueeze(-1)).sum(1) / n.clamp_min(1)
        return (self.delta(h).squeeze(-1) + self.shift(pooled)).float()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DecisionRanker:
    def __init__(self, folder: Path = FOLDER) -> None:
        self.folder = Path(folder)
        self.info = json.loads((self.folder / "model.json").read_text())
        hc = self.info["head"]
        self.head = Head(hc["dim"], hc["width"], hc["depth"], hc["heads"])
        if (self.folder / "head.pt").exists():
            state = torch.load(self.folder / "head.pt", map_location="cpu", weights_only=True)
        else:  # the Hugging Face copy ships the same tensors as model.safetensors
            from safetensors.torch import load_file
            state = load_file(self.folder / "model.safetensors")
        self.head.load_state_dict(state)
        self.head.eval()
        c = self.info["calibration"]
        self.A, self.B, self.offset, self.mu, self.sd = c["A"], c["B"], c["offset"], c["mu"], c["sd"]
        self.domain = c["domain"]
        self._encoder = None

    @classmethod
    def load(cls, folder: Path = FOLDER) -> "DecisionRanker":
        return cls(folder)

    @property
    def stamp(self) -> dict:
        b = self.info["backbone"]
        return {"name": self.info["name"], "version": self.info["version"],
                "backbone": f"{b['config']['fallback']}@{b['config']['fallback_revision']}",
                "head_sha256": self.info["head"]["sha256"], "calibration_domain": self.domain,
                "offset": self.offset}

    # -------------------------------------------------------------------------------- the frozen reranker
    @property
    def encoder(self):
        if self._encoder is None:
            from decisionranker.config import BackboneConfig
            from decisionranker.models.frozen import load_frozen
            self._encoder = load_frozen(BackboneConfig(**self.info["backbone"]["config"]), torch.device("cpu"),
                                        torch.float32)
        return self._encoder

    def score(self, query: str, passages: list[str], batch_size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Frozen reranker: pair vectors h_i (rounded to float16, as cached for training) and raw scores r_i."""
        bs = batch_size or self.info["backbone"]["config"]["batch_size"]
        order = sorted(range(len(passages)), key=lambda i: len(passages[i]))      # length-sorted batches: less padding
        H = np.zeros((len(passages), self.info["head"]["dim"]), np.float16)
        R = np.zeros(len(passages), np.float32)
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            h, r = self.encoder.score_pairs([query] * len(idx), [passages[i] for i in idx])
            H[idx] = h.numpy().astype(np.float16)
            R[idx] = r.numpy()
        return H, R

    # -------------------------------------------------------------------------------- the head
    @torch.no_grad()
    def logits(self, H: np.ndarray, R: np.ndarray, offset: float | None = None) -> torch.Tensor:
        """Calibrated relevance logits [n] in input order (float32, as in training and evaluation)."""
        x = torch.from_numpy(np.asarray(H, np.float16).astype(np.float32))[None]
        r = torch.from_numpy(np.asarray(R, np.float32))[None]
        m = torch.ones_like(r, dtype=torch.bool)
        off = self.offset if offset is None else offset
        return (self.A * r + self.B + off + self.head(x, ((r - self.mu) / self.sd) * m, m))[0]

    def decide(self, H: np.ndarray, R: np.ndarray, ids: list, query: str | None = None,
               texts: list[str] | None = None, diversify: bool = False) -> dict:
        """The reusable outputs for one pool, from the frozen reranker's outputs (texts: optional, for near_duplicates;
        needed by diversify, off by default)."""
        if diversify and texts is None:
            raise ValueError("diversify needs the passage texts")
        ids = [str(i) for i in ids]
        t0 = time.perf_counter()
        if not ids:                                           # no candidates: an empty result, directly
            return {"query": query, "candidates": 0, "ranking": [], "answerability": 0.0, "expected_count": 0.0,
                    "return_count": 0, "abstain": True, "returned": [], "expected_f1": 1.0, "expected_f1_by_k": [1.0],
                    "answer_margin": None, "model": self.stamp}
        R = np.asarray(R, np.float32)
        p = torch.sigmoid(self.logits(H, R)).double().numpy()
        order = report_order(R, np.array(ids))
        curve = expected_f1_curve(p[order], max_k=KMAX)
        k = int(np.argmax(curve))
        out = {
            "query": query,
            "candidates": len(ids),
            "ranking": [{"rank": j + 1, "id": ids[i], "score": round(float(R[i]), 6), "p_relevant": float(p[i])}
                        for j, i in enumerate(order)],
            "answerability": float(-np.expm1(np.log1p(-np.clip(p, 0, 1 - 1e-15)).sum())),
            "expected_count": float(p.sum()),
            "return_count": k,
            "abstain": k == 0,
            "returned": [ids[i] for i in order[:k]],
            "expected_f1": float(curve[k]),
            "expected_f1_by_k": [float(v) for v in curve],
            "answer_margin": float(curve[1:].max() - curve[0]) if len(curve) > 1 else None,
            "model": self.stamp,
            "head_ms": round(1000 * (time.perf_counter() - t0), 2),
        }
        if texts is not None:
            from decisionranker.heads.diversity import DUP, TAU, replace, similarity
            S = similarity(list(texts))
            sel, dup = order[:k], []
            if diversify:                                     # swap repeats for the next distinct candidates
                pos = replace(p[order], S[np.ix_(order, order)], k, TAU)
                sel = order[pos[:k]]
                gone = [i for i in order[:k] if i not in set(sel.tolist())]
                above = {i: order[:list(order).index(i)] for i in gone}
                out["returned"] = [ids[i] for i in sel]
                out["expected_f1"] = float(expected_f1_curve(p[order[pos]], max_k=KMAX)[k])
                out["diversified"] = {
                    "removed": [{"id": ids[i], "repeats": ids[above[i][int(np.argmax(S[i, above[i]]))]],
                                 "tfidf_cos": round(float(S[i, above[i]].max()), 3)} for i in gone],
                    "added": [ids[i] for i in sel if i not in set(order[:k].tolist())], "tau": TAU}
            for t in range(1, k):                             # each returned passage against those above it
                j = sel[int(np.argmax(S[sel[t], sel[:t]]))]
                if S[sel[t], j] > DUP:
                    dup.append({"id": ids[sel[t]], "repeats": ids[j], "tfidf_cos": round(float(S[sel[t], j]), 3)})
            out["near_duplicates"] = dup
        return out

    def predict(self, query: str, passages: list[str], ids: list | None = None, diversify: bool = False) -> dict:
        """Live: frozen reranker on (query, passage) pairs, then the head and the decision."""
        ids = list(range(len(passages))) if ids is None else ids
        t0 = time.perf_counter()
        H, R = self.score(query, passages) if passages else (np.zeros((0, 1024), np.float16), np.zeros(0, np.float32))
        t1 = time.perf_counter()
        out = self.decide(H, R, ids, query, texts=passages, diversify=diversify)
        out["reranker_ms"] = round(1000 * (t1 - t0), 1)
        return out

    # -------------------------------------------------------------------------------- a new domain
    def recalibrate(self, pools: list, domain: str) -> float:
        """Refit the one global logit offset on labelled pools of the target domain and use it from now on.

        pools: (H, R, labels) per query, labels 1 = relevant, 0 = judged not relevant, -1 = unjudged (ignored).
        Same objective as the DL 2022-23 fit: per-query averaged binary cross-entropy on judged passages. The head
        and the ranking do not change. Returns the new offset."""
        base, ys = [], []
        for H, R, y in pools:
            y = np.asarray(y)
            j = y >= 0
            if j.any():
                base.append(self.logits(H, R, offset=0.0)[torch.from_numpy(j)])
                ys.append(torch.from_numpy((y[j] > 0).astype(np.float32)))
        if not base:
            raise ValueError("recalibrate needs at least one pool with judged passages")
        d = torch.tensor([self.offset], requires_grad=True)
        opt = torch.optim.LBFGS([d], max_iter=100)

        def closure():
            opt.zero_grad()
            loss = torch.stack([nn.functional.binary_cross_entropy_with_logits(b + d, y) for b, y in zip(base, ys)]).mean()
            loss.backward()
            return loss
        opt.step(closure)
        c = float(d.detach())
        # LBFGS has no line search here and can overshoot when the start is far from the optimum (NFCorpus: -59
        # instead of 9.16). The objective is convex in the offset and its derivative, the mean of p - y, rises with
        # it, so a fit that did not converge is redone by bisection on that derivative. Converged fits are kept
        # bit for bit (derivative below 1e-7 on the help centre, SciFact and FiQA).
        with torch.no_grad():
            base64, ys64 = [b.detach().double() for b in base], [y.double() for y in ys]
            slope = lambda v: float(torch.stack([(torch.sigmoid(b + v) - y).mean() for b, y in zip(base64, ys64)]).mean())  # noqa: E731
            lo, hi = -100.0, 100.0
            if (not np.isfinite(c) or abs(slope(c)) > 1e-5) and slope(lo) < 0 < slope(hi):
                for _ in range(200):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if slope(mid) < 0 else (lo, mid)
                c = (lo + hi) / 2
        self.offset, self.domain = c, domain
        return self.offset

    def save(self, dest: Path) -> Path:
        """Write this model (with its current calibration) as a new folder."""
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        info = json.loads(json.dumps(self.info))
        info["calibration"].update(offset=self.offset, domain=self.domain)
        torch.save(self.head.state_dict(), dest / "head.pt")
        (dest / "model.json").write_text(json.dumps(info, indent=1) + "\n")
        return dest


# ------------------------------------------------------------------------------------ BM25 front end for a demo
class Search:
    """Query text -> BM25 top-depth over the course corpus -> DecisionRanker (what `python main.py qfinal ask` runs)."""

    def __init__(self, cfg, model: DecisionRanker) -> None:
        from decisionranker.data.bm25 import BM25
        t0 = time.perf_counter()
        self.cfg, self.model = cfg, model
        self.index = BM25(cfg.index_dir, cfg.retrieval.k1, cfg.retrieval.b)
        self.offsets = self._line_offsets(cfg.data.collection)
        self.load_s = time.perf_counter() - t0

    @staticmethod
    def _line_offsets(path: Path) -> dict:
        """pid -> byte offset of its line, so a pool's texts are read with seeks instead of a corpus scan."""
        out, pos = {}, 0
        with open(path, "rb") as f:
            for line in f:
                out[line[:line.index(b"\t")].decode()] = pos
                pos += len(line)
        return out

    def texts(self, pids: list[str]) -> list[str]:
        out = []
        with open(self.cfg.data.collection, "rb") as f:
            for pid in pids:
                f.seek(self.offsets[pid])
                out.append(f.readline().decode("utf-8").rstrip("\n").split("\t", 1)[1])
        return out

    def __call__(self, query: str, depth: int = 100, diversify: bool = False) -> dict:
        t0 = time.perf_counter()
        hits = self.index.search(query, depth)
        ids = [pid for pid, _ in hits]
        texts = self.texts(ids)
        t1 = time.perf_counter()
        out = self.model.predict(query, texts, ids, diversify=diversify)
        out["bm25_ms"] = round(1000 * (t1 - t0), 1)
        out["texts"] = dict(zip(ids, texts))
        return out


# ------------------------------------------------------------------------------------ building the folder
def build(cfg, seed: int = 13, step: int = 100, dest: Path = FOLDER) -> dict:
    """The final model folder from the locked run (paper/results/locked_test/manifest.json: heavy-labels@100). The application
    carries one model: seed 13, the first of the three predeclared seeds. The locked test numbers are the mean over
    the three seeds."""
    src = Path(f"work/round3/replay_h100/heavy-labels-{seed}.pt")
    state = torch.load(src, map_location="cpu", weights_only=True)[f"_state_{step}"]
    state = {k: v.float() for k, v in state.items() if not k.startswith("count.")}
    head = Head()
    head.load_state_dict(state)
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), dest / "head.pt")
    A, B, off, _, mu, sd = torch.load("work/round3/local.pt", weights_only=True)["calibration"]
    locked = json.loads(Path("paper/results/locked_test/locked_results.json").read_text()) if Path(
        "paper/results/locked_test/locked_results.json").exists() else {}
    info = {
        "name": "DecisionRanker",
        "formerly": "LayaRanker-Q (the proposal's name; Laya ended up a teacher only, not the backbone)",
        "version": "1.0 (18 Dec 2026)",
        "backbone": {"config": ETTIN, "tag": TAG, "frozen": True,
                     "score": "r_i = the published Ettin reranker score (ranking)",
                     "vector": "h_i = input of the final Dense layer, 1024-d, rounded to float16 as in training"},
        "head": {"file": "head.pt", "sha256": _sha(dest / "head.pt"), "dim": 1024, "width": 1024, "depth": 4,
                 "heads": 8, "parameters": int(sum(v.numel() for v in head.state_dict().values())),
                 "source": f"{src} key _state_{step} (seed {seed}; count classifier dropped)",
                 "inputs": "h_i and z_i = (r_i - mu) / sd for every candidate; no position embeddings",
                 "output": "delta(c_i) + shift(mean_i c_i), added to the calibrated logit"},
        "calibration": {"A": A, "B": B, "offset": off, "mu": mu, "sd": sd,
                        "logit": "A r_i + B + offset + head",
                        "domain": "TREC DL 2022-23 judged BM25 top-100 pools (MS MARCO v2 passages); "
                                  "Platt A, B from MS MARCO calib queries",
                        "note": "refit the offset on labelled pools of a new domain: DecisionRanker.recalibrate"},
        "decision": {"kmax": KMAX, "rule": "k in 0..10 maximising exact expected F1 of the top-k prefix in ranking "
                                           "order under independent p_i; k = 0 abstains"},
        "ranking": "sort by r_i rounded to 6 decimals, descending; ties by descending passage id",
        "training": {
            "pretraining": "MS MARCO qtrain pools (11,991 queries, up to 32 candidates): cross-entropy on the "
                           "one-hot capped count of judged positives (0..9+) through a count classifier that is "
                           "discarded afterwards; 750 updates at batch 32, AdamW 1e-4",
            "adaptation": "TREC DL 2022-23 (158 queries, top-100): passage BCE on judged rows + log-count error + "
                          "answerability NLL; output layers only for 50 steps (3e-5), then the body at 3e-6; "
                          f"checkpoint {step}",
            "selection": "DL 2021 (53 queries): lowest mean count MAE over seeds 13-15 among guard-passing rows "
                         "(round-3 protocol); no DL 2019-20 data used for training or selection"},
        "evaluation": {"locked_test": "paper/results/locked_test/locked_results.md (DL 2019-20, mean over seeds 13-15)",
                       "row": "heavy-labels@100", "results": locked.get("rows", {}).get("heavy-labels@100")},
    }
    (dest / "model.json").write_text(json.dumps(info, indent=1) + "\n")
    return {"folder": str(dest), "parameters": info["head"]["parameters"], "sha256": info["head"]["sha256"]}


# ------------------------------------------------------------------------------------ checks for the report
def verify_live(cfg, split: str = "dl21", queries: int = 10, dest: Path = FOLDER) -> dict:
    """Live path (text -> frozen reranker on this CPU in float32 -> head) against the cached reranker outputs
    (the cluster's bfloat16 GPU run that training and evaluation used), on the first `queries` pools of a split
    that has passage texts (dl21: validation, never test)."""
    from scipy.stats import kendalltau
    from decisionranker.heads import dense as D
    m = DecisionRanker.load(dest)
    s = D.Split(cfg, TAG, split)
    root = Path(f"work/trecdl/{split}")
    qtext = dict(l.rstrip("\n").split("\t", 1) for l in open(root / "queries.tsv"))
    ptext = dict(l.rstrip("\n").split("\t", 1) for l in open(root / "passages.tsv"))
    t0 = time.perf_counter()
    m.encoder
    rows = []
    for i in range(min(queries, len(s.qids))):
        n = int(s.valid[i].sum())
        ids = s.pids[i][:n]
        live = m.predict(qtext[s.qids[i]], [ptext[p] for p in ids], ids)
        cache = m.decide(s.feats[i, :n].numpy().astype(np.float16), s.r[i, :n].numpy(), ids)
        rl = {x["id"]: x["score"] for x in live["ranking"]}
        pl = {x["id"]: x["p_relevant"] for x in live["ranking"]}
        pc = {x["id"]: x["p_relevant"] for x in cache["ranking"]}
        ol, oc = [x["id"] for x in live["ranking"]], [x["id"] for x in cache["ranking"]]
        rows.append({"qid": s.qids[i], "candidates": n, "reranker_ms": live["reranker_ms"], "head_ms": live["head_ms"],
                     "max_abs_dr": float(max(abs(rl[p] - float(s.r[i, j])) for j, p in enumerate(ids))),
                     "kendall_tau": float(kendalltau([rl[p] for p in ids], s.r[i, :n].numpy())[0]),
                     "top10_identical": ol[:10] == oc[:10], "positions_moved": int(sum(a != b for a, b in zip(ol, oc))),
                     "max_abs_dp": float(max(abs(pl[p] - pc[p]) for p in ids)),
                     "k_live": live["return_count"], "k_cache": cache["return_count"],
                     "count_live": live["expected_count"], "count_cache": cache["expected_count"],
                     "returned_identical": live["returned"] == cache["returned"],
                     "returned_same_set": set(live["returned"]) == set(cache["returned"]),
                     "returned_jaccard": len(set(live["returned"]) & set(cache["returned"])) / max(1, len(
                         set(live["returned"]) | set(cache["returned"])))})
        print(rows[-1], flush=True)
    lat = np.array([r["reranker_ms"] + r["head_ms"] for r in rows])
    out = {"split": split, "queries": len(rows), "device": "CPU float32 (Apple M5, %d torch threads)" % torch.get_num_threads(),
           "reranker_load_s": round(time.perf_counter() - t0 - lat.sum() / 1000, 1),
           "per_query_ms_median": float(np.median(lat)), "head_ms_median": float(np.median([r["head_ms"] for r in rows])),
           "max_abs_dr": max(r["max_abs_dr"] for r in rows), "min_kendall_tau": min(r["kendall_tau"] for r in rows),
           "top10_identical": sum(r["top10_identical"] for r in rows), "max_abs_dp": max(r["max_abs_dp"] for r in rows),
           "k_identical": sum(r["k_live"] == r["k_cache"] for r in rows),
           "returned_identical": sum(r["returned_identical"] for r in rows),
           "returned_same_set": sum(r["returned_same_set"] for r in rows),
           "returned_jaccard_mean": float(np.mean([r["returned_jaccard"] for r in rows])),
           "max_abs_dcount": max(abs(r["count_live"] - r["count_cache"]) for r in rows), "rows": rows}
    (dest / "live_check.json").write_text(json.dumps(out, indent=1) + "\n")
    return {k: v for k, v in out.items() if k != "rows"}


def _reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    """Equal-width bins: count, mean predicted p and observed relevant share per bin; ECE weighs bins by count."""
    b = np.minimum((p * bins).astype(int), bins - 1)
    rows = []
    for j in range(bins):
        k = b == j
        if k.any():
            rows.append({"bin": [j / bins, (j + 1) / bins], "n": int(k.sum()), "mean_p": float(p[k].mean()),
                         "observed": float(y[k].mean())})
    n = len(p)
    return {"passages": n, "positives": int(y.sum()), "brier_micro": float(((p - y) ** 2).mean()),
            "ece": float(sum(r["n"] / n * abs(r["observed"] - r["mean_p"]) for r in rows)),
            "mce": float(max(abs(r["observed"] - r["mean_p"]) for r in rows)), "bins": rows}


def calibration_report(cfg, dest: Path = FOLDER) -> dict:
    """Reliability of passage probabilities on judged passages: DL 2021 (validation) and DL 2019+2020 (the locked
    test split; same predictions as decisionranker/pipeline/locked_test.py, no model change). Rows: Platt on MS MARCO calib,
    + the DL 2022-23 offset (the fallback), and the final head (seeds 13-15 pooled, and seed 13 alone = the
    application model). Also predicted vs judged relevant count per query."""
    import sys
    from decisionranker.pipeline import heavy_apply as Hy
    A, B, off = Hy.A, Hy.B, Hy.off
    out, counts = {}, {}
    for name, splits in (("dl21", ("dl21",)), ("dl19+dl20", ("dl19", "dl20"))):
        acc = {r: ([], []) for r in ("platt", "offset", "final (seeds 13-15)", "final seed 13 (application)")}
        cnt = {"judged_relevant": [], "offset": [], "final (seeds 13-15)": []}
        for sp in splits:
            s, b = Hy.inputs(sp)
            j = s.judged
            y = s.rel.float()[j].numpy()
            base = A * s.r + B
            preds = {"platt": torch.sigmoid(base) * s.valid, "offset": torch.sigmoid(base + off) * s.valid}
            seeds = [Hy.apply("labels", sd, 100, b) for sd in (13, 14, 15)]
            preds["final seed 13 (application)"] = seeds[0]
            for r, p in preds.items():
                acc[r][0].append(p[j].numpy()); acc[r][1].append(y)
            for p in seeds:
                acc["final (seeds 13-15)"][0].append(p[j].numpy()); acc["final (seeds 13-15)"][1].append(y)
            cnt["judged_relevant"] += s.n_rel.tolist()
            cnt["offset"] += preds["offset"].sum(1).tolist()
            cnt["final (seeds 13-15)"] += torch.stack(seeds).sum(2).mean(0).tolist()
        out[name] = {r: _reliability(np.concatenate(p).astype(np.float64), np.concatenate(y).astype(np.float64))
                     for r, (p, y) in acc.items()}
        counts[name] = cnt
    res = {"note": "judged passages of the BM25 top-100 pools; relevant = TREC grade >= 2; 10 equal-width bins; "
                   "brier_micro is pooled over passages (the locked table's passage Brier is query-macro)",
           "splits": out}
    (dest / "calibration.json").write_text(json.dumps(res, indent=1) + "\n")
    _plot(out["dl19+dl20"], counts["dl19+dl20"], dest / "reliability_dl19_dl20.png")
    return {sp: {r: {k: round(v[k], 4) for k in ("ece", "mce", "brier_micro")} for r, v in d.items()}
            for sp, d in out.items()}


def _plot(rel: dict, cnt: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    series = (("final (seeds 13-15)", "DecisionRanker head", "#257de0", "o"),
              ("offset", "Platt + DL22/23 offset", "#f47230", "s"),
              ("platt", "Platt (MS MARCO calib)", "#00b894", "^"))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    for a in (ax, bx):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_color(ink2)
        a.tick_params(colors=ink2, labelsize=9)
        a.grid(color=grid, linewidth=0.8)
        a.set_axisbelow(True)
    ax.plot([0, 1], [0, 1], color=ink2, linewidth=1, linestyle=(0, (4, 3)), label="perfect calibration")
    for key, label, col, mk in series:
        bins = [b for b in rel[key]["bins"] if b["n"] >= 20]
        ax.plot([b["mean_p"] for b in bins], [b["observed"] for b in bins], color=col, linewidth=2, marker=mk,
                markersize=7, markeredgecolor="white", markeredgewidth=1.2,
                label=f"{label}  (ECE {rel[key]['ece']:.3f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("predicted probability of relevance (bin mean)", color=ink, fontsize=10)
    ax.set_ylabel("observed share relevant", color=ink, fontsize=10)
    ax.set_title("Passage reliability, DL19 + DL20 judged passages", color=ink, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=ink, loc="lower right")      # keeps the Platt curve visible
    y = np.array(cnt["judged_relevant"])
    for key, label, col, mk in series[:2]:
        bx.scatter(y, cnt[key], s=26, color=col, marker=mk, alpha=0.85, edgecolors="white", linewidths=0.8,
                   label=label)
    hi = max(y.max(), max(max(cnt[k]) for k in ("offset", "final (seeds 13-15)"))) * 1.05
    bx.plot([0, hi], [0, hi], color=ink2, linewidth=1, linestyle=(0, (4, 3)))
    bx.set_xlim(0, hi); bx.set_ylim(0, hi)
    bx.set_xlabel("judged relevant passages in the top 100", color=ink, fontsize=10)
    bx.set_ylabel("expected count (sum of p)", color=ink, fontsize=10)
    bx.set_title("Count per query (97 queries)", color=ink, fontsize=11, loc="left")
    bx.legend(frameon=False, fontsize=8.5, labelcolor=ink, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")     # vector copy for the paper
    plt.close(fig)
