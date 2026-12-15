"""The encoders under comparison, with each model's own pooling and prompt conventions.

Every model scores a list of (query, passage) pairs. Bi-encoders embed queries and
passages separately and score by similarity; cross-encoders read each pair jointly.
`trained_on` records each model card's training data, which is what the robustness
question turns on: MS MARCO only, or broad multi-source data.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class EncoderSpec:
    key: str
    repo: str
    kind: str                    # "bi" or "cross"
    params_m: int                # parameter count, millions (model card)
    trained_on: str              # "MS MARCO only", "broad", or "ours" (trained in this project)
    pooling: str = "cls"         # bi-encoders: "cls" or "mean"
    normalize: bool = True       # bi-encoders: cosine (True) or raw dot product
    query_prefix: str = ""
    passage_prefix: str = ""
    max_length: int = 512
    fmt: str = "pair"            # cross-encoders: tokenizer "pair", or "prompt" for decoder LLMs
    finetuned_from: str = ""     # for our fine-tunes of published models: the source key

    @property
    def available(self) -> bool:
        return self.trained_on != "ours" or (Path(self.repo) / "config.json").exists()


MODELS_DIR = Path(os.environ.get("BASELINE_MODELS_DIR",
                                  Path(__file__).resolve().parents[1] / "work" / "baseline" / "models"))
PROMPT_HEAD = "Query: {q}\nDocument: "
PROMPT_TAIL = "\nIs the document relevant to the query?"
CHARS_PER_TOKEN = 64   # texts are cut to max_length * this many characters before tokenizing


def clip(texts: list[str], max_length: int) -> list[str]:
    """Cut texts far beyond what max_length tokens can hold. Some BRIGHT long documents run to 8.5M
    characters; tokenizing them whole took tens of GB of host RAM. Text averages ~4 characters per
    token, so 64 per token leaves the truncated model input unchanged."""
    cap = max_length * CHARS_PER_TOKEN
    return [t[:cap] for t in texts]


def clip_pairs(tok, queries: list[str], passages: list[str], max_length: int,
               keep: int = 600) -> tuple[list[str], list[str]]:
    """Shorten (query, passage) pairs before longest_first pair truncation, leaving its output unchanged.

    Truncating a pair makes the Rust tokenizer split everything it drops into max_length overflow chunks
    and pair every query chunk with every passage chunk: a 19k-character BRIGHT query against a long
    document gave ~160 chunks per pair and 6-7 GB per batch. longest_first keeps at most max_length - 3
    tokens of a pair, and its split depends only on the two lengths and which side is longer. So each
    text over `keep` tokens is cut at a token boundary just past `keep` (the longer side `keep + 10`):
    every token the pair keeps is still there and the longer side stays longer.
    """
    cache: dict[str, tuple[int, list]] = {}

    def count(text: str, full: bool = False) -> tuple[int, list]:
        key = text if full else text[: max_length * CHARS_PER_TOKEN]
        if key not in cache:
            enc = tok(key, add_special_tokens=False, return_offsets_mapping=True)
            cache[key] = (len(enc["input_ids"]), enc["offset_mapping"])
        return cache[key]

    def cut(text: str, offsets: list, k: int) -> str:
        return text[: max_length * CHARS_PER_TOKEN] if k >= len(offsets) else text[: offsets[k - 1][1]]

    out_q, out_p = [], []
    cap = max_length * CHARS_PER_TOKEN
    for q, p in zip(queries, passages):
        (nq, oq), (np_, op) = count(q), count(p)
        q_cut, p_cut = len(q) > cap, len(p) > cap   # a cut text's count is only a lower bound
        if nq > keep and np_ > keep and ((q_cut and p_cut) or (p_cut and np_ <= nq) or (q_cut and nq <= np_)):
            nq, oq = count(q, full=True)          # a cut text may hide which side is longer: count in full
            np_, op = count(p, full=True)
        kq = kp = keep
        if nq > keep and np_ > keep and nq != np_:
            kq, kp = (keep + 10, keep) if nq > np_ else (keep, keep + 10)
        out_q.append(cut(q, oq, kq))
        out_p.append(cut(p, op, kp))
    return out_q, out_p


def prompt_inputs(tok, queries: list[str], passages: list[str], max_length: int) -> dict:
    """Decoder-LLM input: "Query: q / Document: d / question", truncating q and d, never the frame.

    The query keeps up to a third of the budget; the document gets the rest. The score head
    reads the last real token, so the fixed tail is always present.
    """
    pre, mid = PROMPT_HEAD.split("{q}")
    pre_ids = tok(pre, add_special_tokens=False)["input_ids"]
    mid_ids = tok(mid, add_special_tokens=False)["input_ids"]
    tail = tok(PROMPT_TAIL, add_special_tokens=False)["input_ids"]
    q_ids = tok(clip(queries, max_length), add_special_tokens=False)["input_ids"]
    docs = tok(clip(passages, max_length), add_special_tokens=False)["input_ids"]
    q_budget = max_length // 3
    seqs = []
    for q, d in zip(q_ids, docs):
        head = pre_ids + q[:q_budget] + mid_ids
        room = max(max_length - len(head) - len(tail), 0)
        seqs.append(head + d[:room] + tail)
    width = max(map(len, seqs))
    pad = tok.pad_token_id
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    return {"input_ids": ids, "attention_mask": mask}


ENCODERS: dict[str, EncoderSpec] = {s.key: s for s in [
    # Bi-encoders
    EncoderSpec("msmarco-minilm-bi", "sentence-transformers/msmarco-MiniLM-L6-cos-v5", "bi", 23, "MS MARCO only",
                pooling="mean"),
    EncoderSpec("bge-small", "BAAI/bge-small-en-v1.5", "bi", 33, "broad",
                query_prefix="Represent this sentence for searching relevant passages: "),
    EncoderSpec("bge-base", "BAAI/bge-base-en-v1.5", "bi", 109, "broad",
                query_prefix="Represent this sentence for searching relevant passages: "),
    EncoderSpec("e5-base", "intfloat/e5-base-v2", "bi", 109, "broad",
                pooling="mean", query_prefix="query: ", passage_prefix="passage: "),
    # Cross-encoders
    EncoderSpec("tinybert-ce", "cross-encoder/ms-marco-TinyBERT-L2-v2", "cross", 4, "MS MARCO only"),
    EncoderSpec("minilm-l6-ce", "cross-encoder/ms-marco-MiniLM-L6-v2", "cross", 23, "MS MARCO only"),
    EncoderSpec("minilm-l12-ce", "cross-encoder/ms-marco-MiniLM-L12-v2", "cross", 33, "MS MARCO only"),
    EncoderSpec("bge-reranker-base", "BAAI/bge-reranker-base", "cross", 278, "broad"),
    EncoderSpec("gte-reranker-modernbert", "Alibaba-NLP/gte-reranker-modernbert-base", "cross", 149, "broad"),
    # Trained in this project on the MS MARCO training split of the 1M course subset (baseline/train.py)
    EncoderSpec("ours-modernbert-bi", str(MODELS_DIR / "ours-modernbert-bi"), "bi", 149, "ours",
                pooling="mean", max_length=256),
    EncoderSpec("ours-modernbert-ce", str(MODELS_DIR / "ours-modernbert-ce"), "cross", 149, "ours"),
    EncoderSpec("ours-qwen3-ce", str(MODELS_DIR / "ours-qwen3-ce"), "cross", 596, "ours",
                max_length=384, fmt="prompt"),
]}

# Published models fine-tuned by us on exactly LayaRanker's training data (same queries, hard negatives and
# steps), keeping each model's own pooling, prefixes and head. Separates "better architecture" from
# "different training data".
FINETUNE_SOURCES = ["minilm-l12-ce", "gte-reranker-modernbert", "bge-reranker-base", "bge-base", "e5-base"]
for _src in FINETUNE_SOURCES:
    _s = ENCODERS[_src]
    ENCODERS[f"ft-{_src}"] = replace(_s, key=f"ft-{_src}", repo=str(MODELS_DIR / f"ft-{_src}"),
                                     trained_on="ours", finetuned_from=_src)   # same input limit as released

# Project rule: the Mac GPU (MPS) is never used, at any cost: pick_device() returns only CUDA or CPU,
# and refuses an explicit MPS request.
BI = [k for k, s in ENCODERS.items() if s.kind == "bi"]
CROSS = [k for k, s in ENCODERS.items() if s.kind == "cross"]


def available(keys: list[str]) -> list[str]:
    return [k for k in keys if ENCODERS[k].available]


def pick_device() -> torch.device:
    """CUDA or CPU. The Mac GPU (MPS) is never used, by project rule."""
    requested = os.environ.get("RERANK_DEVICE")
    if requested:
        if requested.startswith("mps"):
            raise RuntimeError("the Mac GPU (MPS) is off limits for this project; use cuda or cpu")
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Encoder:
    """Loads one model and scores pairs in length-sorted batches."""

    def __init__(self, key: str, device: torch.device | None = None, half: bool | None = None,
                 batch_size: int = 64) -> None:
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        self.spec = ENCODERS[key]
        self.device = device or pick_device()
        half = self.device.type != "cpu" if half is None else half
        dtype = torch.float16 if half else torch.float32
        self._fp32_fallback = None
        if half and self.spec.fmt == "prompt":     # decoder LLMs can overflow fp16: bf16 where available,
            if self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8:
                dtype = torch.bfloat16
            else:                                  # else fp16 with an fp32 re-run of any non-finite batch
                self._fp32_fallback = True
        self.tok = AutoTokenizer.from_pretrained(self.spec.repo)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        loader = AutoModelForSequenceClassification if self.spec.kind == "cross" else AutoModel
        model = loader.from_pretrained(self.spec.repo, use_safetensors=True)
        if getattr(model.config, "pad_token_id", None) is None:
            model.config.pad_token_id = self.tok.pad_token_id
        if hasattr(model.config, "reference_compile"):
            model.config.reference_compile = False
        self.model = model.to(self.device, dtype).eval()
        self.batch_size = batch_size

    @classmethod
    def wrap(cls, spec: EncoderSpec, model, tok, device: torch.device, batch_size: int = 64) -> "Encoder":
        """Score with an in-memory model (validation during training) using the same code path."""
        self = cls.__new__(cls)
        self.spec, self.model, self.tok, self.device, self.batch_size = spec, model, tok, device, batch_size
        self._fp32_fallback = None
        return self

    # ------------------------------------------------------------- bi-encoder
    @torch.inference_mode()
    def embed(self, texts: list[str], is_query: bool) -> np.ndarray:
        """Embeddings in input order, float32 numpy."""
        s = self.spec
        prefix = s.query_prefix if is_query else s.passage_prefix
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        for b in range(0, len(order), self.batch_size):
            idx = order[b: b + self.batch_size]
            enc = self.tok(clip([prefix + texts[i] for i in idx], s.max_length), padding=True, truncation=True,
                           max_length=s.max_length, return_tensors="pt").to(self.device)
            hidden = self.model(**enc).last_hidden_state
            if s.pooling == "cls":
                vec = hidden[:, 0]
            else:
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            vec = vec.float()
            if s.normalize:
                vec = torch.nn.functional.normalize(vec, dim=-1)
            out[idx] = vec.cpu().numpy()
        return out

    # ---------------------------------------------------------- cross-encoder
    @torch.inference_mode()
    def score_pairs(self, queries: list[str], passages: list[str]) -> np.ndarray:
        """One relevance logit per (query, passage) pair, in input order."""
        order = sorted(range(len(queries)), key=lambda i: len(queries[i]) + len(passages[i]))
        out = np.zeros(len(queries), dtype=np.float32)
        for b in range(0, len(order), self.batch_size):
            idx = order[b: b + self.batch_size]
            if self.spec.fmt == "prompt":
                enc = prompt_inputs(self.tok, [queries[i] for i in idx], [passages[i] for i in idx],
                                    self.spec.max_length)
                enc = {k: v.to(self.device) for k, v in enc.items()}
            else:
                # longest_first: identical to cutting the passage when queries are short, and never
                # fails on BRIGHT queries (whole forum posts) that alone exceed the length limit.
                qs, ps = clip_pairs(self.tok, [queries[i] for i in idx], [passages[i] for i in idx], self.spec.max_length)
                enc = self.tok(qs, ps, padding=True,
                               truncation="longest_first", max_length=self.spec.max_length,
                               return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits[:, 0].float()
            if getattr(self, "_fp32_fallback", None) and not bool(torch.isfinite(logits).all()):
                if self._fp32_fallback is True:
                    import copy
                    self._fp32_fallback = copy.deepcopy(self.model).float()
                logits = self._fp32_fallback(**enc).logits[:, 0].float()
            out[idx] = logits.cpu().numpy()
        return out

    def score(self, queries: list[str], passages: list[str]) -> np.ndarray:
        """Score pairs with either kind of model. Bi-encoders embed unique texts once."""
        if self.spec.kind == "cross":
            return self.score_pairs(queries, passages)
        uq = list(dict.fromkeys(queries))
        up = list(dict.fromkeys(passages))
        qv = dict(zip(uq, self.embed(uq, is_query=True)))
        pv = dict(zip(up, self.embed(up, is_query=False)))
        return np.array([float(qv[q] @ pv[p]) for q, p in zip(queries, passages)], dtype=np.float32)

    def sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
