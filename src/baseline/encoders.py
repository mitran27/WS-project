"""The encoders under comparison, with each model's own pooling and prompt conventions.

Every model scores a list of (query, passage) pairs. Bi-encoders embed queries and
passages separately and score by similarity; cross-encoders read each pair jointly;
late-interaction models (ColBERTv2) embed each side separately but keep one vector per
token and score by MaxSim (each query token's best match in the passage, summed).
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
    kind: str                    # "bi", "cross" or "late" (late interaction, ColBERT)
    params_m: int                # parameter count, millions (model card)
    trained_on: str              # "MS MARCO only", "broad", or "ours" (trained in this project)
    pooling: str = "cls"         # bi-encoders: "cls", "mean", or "last" (decoder LLMs: the final token, an end token)
    normalize: bool = True       # bi-encoders: cosine (True) or raw dot product
    query_prefix: str = ""
    passage_prefix: str = ""
    max_length: int = 512
    fmt: str = "pair"            # cross-encoders: tokenizer "pair", "prompt" (our decoder LLM with a score head),
                                 # "yesno" (Qwen3-Reranker: a language model scored on its "yes" vs "no" logits),
                                 # or "st" (sentence-transformers reranker whose scoring layers sit outside the model)
    finetuned_from: str = ""     # for our fine-tunes of published models: the source key
    seed_of: str = ""            # extra training seeds of one of our models: the main model's key
    matched: str = ""            # matched-supervision study (comparison 12): the shared recipe's name
    study: str = ""              # distillation study (comparison 13): "teacher" or "student"
    revision: str | None = None  # published models: pinned Hugging Face commit

    @property
    def decoder(self) -> bool:
        """Decoder LLMs (Qwen3): bf16 where the GPU has it, else fp16 with an fp32 re-run of non-finite batches."""
        return self.fmt in ("prompt", "yesno") or self.pooling == "last"

    @property
    def available(self) -> bool:
        return self.trained_on != "ours" or (Path(self.repo) / "config.json").exists()


MODELS_DIR = Path(os.environ.get("BASELINE_MODELS_DIR",
                                  Path(__file__).resolve().parents[2] / "work" / "baseline" / "models"))
PROMPT_HEAD = "Query: {q}\nDocument: "
PROMPT_TAIL = "\nIs the document relevant to the query?"
# Qwen3-Reranker's own input format (model card): a system prompt, the instruction, query and document, and an
# empty think block; the score is the "yes" logit minus the "no" logit at the answer position.
YESNO_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
                "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
YESNO_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
YESNO_INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"
QWEN3_EMBED_QUERY = f"Instruct: {YESNO_INSTRUCT}\nQuery:"   # Qwen3-Embedding's query prompt (documents: none)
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


def yesno_inputs(tok, queries: list[str], passages: list[str], max_length: int) -> dict:
    """Qwen3-Reranker input, built as its model card builds it and left-padded so the answer position is the last
    column. When a pair does not fit, the card cuts the joined text from the end, which drops the whole document
    once a query (some BRIGHT queries are whole forum posts) fills the window; here the query instead keeps at
    most a third of the room and the document the rest. Pairs that fit get exactly the card's token ids."""
    pre = tok(YESNO_PREFIX, add_special_tokens=False)["input_ids"]
    suf = tok(YESNO_SUFFIX, add_special_tokens=False)["input_ids"]
    room = max_length - len(pre) - len(suf)
    head = f"<Instruct>: {YESNO_INSTRUCT}\n<Query>: "
    n_head = len(tok(head.rstrip(), add_special_tokens=False)["input_ids"])
    seqs = []
    for q, d in zip(clip(queries, max_length), clip(passages, max_length)):
        ids = tok(f"{head}{q}\n<Document>: {d}", add_special_tokens=False)["input_ids"]
        if len(ids) > room:
            hq = tok(f"{head}{q}", add_special_tokens=False)["input_ids"]
            hq = hq[: max(n_head + room // 3, room - len(tok(f"\n<Document>: {d}", add_special_tokens=False)["input_ids"]))]
            ids = hq + tok(f"\n<Document>: {d}", add_special_tokens=False)["input_ids"][: room - len(hq)]
        seqs.append(pre + ids + suf)
    width = max(map(len, seqs))
    pad = tok.pad_token_id
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, width - len(s):] = torch.tensor(s)
        mask[i, width - len(s):] = 1
    return {"input_ids": ids, "attention_mask": mask}


def end_token(tok) -> int | None:
    """The end token a last-token-pooling encoder reads. Qwen3-Embedding's tokenizer appends <|endoftext|> itself;
    for tokenizers that append nothing (Qwen3-0.6B, our bi-encoder) we append that same token, in training and at
    evaluation alike. Returns None when the tokenizer already appends it."""
    ids = tok("a")["input_ids"]
    end = tok.convert_tokens_to_ids("<|endoftext|>")
    if end is None or end == tok.unk_token_id:
        end = tok.eos_token_id
    return None if ids and ids[-1] == end else end


def last_token_inputs(tok, texts: list[str], max_length: int) -> dict:
    """Right-padded ids ending in the end token, for last-token pooling."""
    end = end_token(tok)
    if end is None:
        return tok(clip(texts, max_length), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    seqs = [ids[: max_length - 1] + [end] for ids in tok(clip(texts, max_length), add_special_tokens=False)["input_ids"]]
    width = max(map(len, seqs))
    ids = torch.full((len(seqs), width), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    return {"input_ids": ids, "attention_mask": mask}


def pool(hidden: torch.Tensor, mask: torch.Tensor, pooling: str) -> torch.Tensor:
    if pooling == "cls":
        return hidden[:, 0]
    if pooling == "last":                    # the last real token of each row, whichever side was padded
        last = (mask * torch.arange(mask.shape[1], device=mask.device)).argmax(1)
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1)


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
    # Recent LLM-based pair (Qwen3, June 2025): the same 0.6B decoder trained as an embedder and as a reranker
    EncoderSpec("qwen3-embedding-0.6b", "Qwen/Qwen3-Embedding-0.6B", "bi", 596, "broad", pooling="last",
                query_prefix=QWEN3_EMBED_QUERY, revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
    EncoderSpec("qwen3-reranker-0.6b", "Qwen/Qwen3-Reranker-0.6B", "cross", 596, "broad", fmt="yesno",
                revision="e61197ed45024b0ed8a2d74b80b4d909f1255473"),
    # Late interaction (Santhanam et al. 2022): BERT-base, 128-d token vectors, MaxSim; trained on MS MARCO with
    # cross-encoder distillation. Its own settings (artifact.metadata): queries 32 tokens padded with [MASK]
    # (query augmentation, not attended to), documents 180 tokens, punctuation masked out of documents.
    EncoderSpec("colbertv2", "colbert-ir/colbertv2.0", "late", 110, "MS MARCO only", max_length=180,
                revision="c1e84128e85ef755c096a95bdb06b47793b13acf"),
    # Trained in this project on the MS MARCO training split of the 1M course subset (baseline/train.py)
    EncoderSpec("ours-modernbert-bi", str(MODELS_DIR / "ours-modernbert-bi"), "bi", 149, "ours",
                pooling="mean", max_length=256),
    EncoderSpec("ours-modernbert-ce", str(MODELS_DIR / "ours-modernbert-ce"), "cross", 149, "ours"),
    EncoderSpec("ours-qwen3-ce", str(MODELS_DIR / "ours-qwen3-ce"), "cross", 596, "ours",
                max_length=384, fmt="prompt"),
    EncoderSpec("ours-qwen3-bi", str(MODELS_DIR / "ours-qwen3-bi"), "bi", 596, "ours", pooling="last",
                query_prefix="Query: ", passage_prefix="Document: ", max_length=256),
]}

# Published models fine-tuned by us on exactly LayaRanker's training data (same queries, hard negatives and
# steps), keeping each model's own pooling, prefixes and head. Separates "better architecture" from
# "different training data".
FINETUNE_SOURCES = ["minilm-l12-ce", "gte-reranker-modernbert", "bge-reranker-base", "bge-base", "e5-base"]
for _src in FINETUNE_SOURCES:
    _s = ENCODERS[_src]
    ENCODERS[f"ft-{_src}"] = replace(_s, key=f"ft-{_src}", repo=str(MODELS_DIR / f"ft-{_src}"),
                                     trained_on="ours", finetuned_from=_src)   # same input limit as released

# Two more training seeds of our ModernBERT pair (seed 13 is the main model): how much of the bi/cross gap is seed noise.
SEEDS = (14, 15)
for _src in ("ours-modernbert-bi", "ours-modernbert-ce"):
    for _seed in SEEDS:
        ENCODERS[f"{_src}-s{_seed}"] = replace(ENCODERS[_src], key=f"{_src}-s{_seed}",
                                                repo=str(MODELS_DIR / f"{_src}-s{_seed}"), seed_of=_src)

# Matched supervision (comparison 12): the ModernBERT pair trained on identical batches (the same 8 queries per step, each
# with its positive and the same 7 BM25 negatives), the same listwise loss, schedule, steps and validation, no in-batch
# negatives; at both learning rates of the original recipes (3e-5 cross, 5e-5 bi) and three seeds.
MATCHED_LRS = {"lr3": 3e-5, "lr5": 5e-5}
for _kind, _src in (("bi", "ours-modernbert-bi"), ("ce", "ours-modernbert-ce")):
    for _lr in MATCHED_LRS:
        for _seed in (13, 14, 15):
            _k = f"matched-{_kind}-{_lr}-s{_seed}"
            ENCODERS[_k] = replace(ENCODERS[_src], key=_k, repo=str(MODELS_DIR / _k), matched=_lr)

# Distillation (comparison 13): Ettin-400m, the DecisionRanker backbone (best MRR@10 of the backbone screen), teaches
# ModernBERT-base and ModernBERT-large students, each as a bi-encoder and as a cross-encoder, on 58k MS MARCO training
# queries with 32 BM25 candidates each (the teacher-pool windows of Part II).
ENCODERS["ettin-reranker-400m"] = EncoderSpec("ettin-reranker-400m", "cross-encoder/ettin-reranker-400m-v1", "cross", 400,
                                              "published, the teacher", study="teacher", fmt="st",
                                              revision="5dca36282a5d85f368d2544002513a29159b4c9e")
DISTILL_SIZES = {"base": ("answerdotai/ModernBERT-base", 149, (13, 14, 15)),
                 "large": ("answerdotai/ModernBERT-large", 395, (13,))}
for _size, (_base, _params, _seeds) in DISTILL_SIZES.items():
    for _kind, _src in (("bi", "ours-modernbert-bi"), ("ce", "ours-modernbert-ce")):
        for _seed in _seeds:
            _k = f"distill-{_size}-{_kind}-s{_seed}"
            ENCODERS[_k] = replace(ENCODERS[_src], key=_k, repo=str(MODELS_DIR / _k), params_m=_params, study="student")

# Project rule: the Mac GPU (MPS) is never used, at any cost: pick_device() returns only CUDA or CPU,
# and refuses an explicit MPS request.
BI = [k for k, s in ENCODERS.items() if s.kind == "bi"]
CROSS = [k for k, s in ENCODERS.items() if s.kind == "cross"]
LATE = [k for k, s in ENCODERS.items() if s.kind == "late"]
COLBERT_QUERY_LEN = 32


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
        if half and self.spec.decoder:             # decoder LLMs can overflow fp16: bf16 where available,
            if self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8:
                dtype = torch.bfloat16
            else:                                  # else fp16 with an fp32 re-run of any non-finite batch
                self._fp32_fallback = True
        self.tok = AutoTokenizer.from_pretrained(self.spec.repo, revision=self.spec.revision)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if self.spec.kind == "late":
            self._init_late(dtype)
            self.batch_size = batch_size
            return
        if self.spec.fmt == "st":                  # sentence-transformers reranker: its own scoring layers (Part II's loader)
            from decisionranker.config import BackboneConfig
            from decisionranker.models.frozen import STCrossEncoder
            if half and self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8:
                dtype = torch.bfloat16
            self.st = STCrossEncoder(BackboneConfig(kind="st-crossencoder", fallback=self.spec.repo,
                                                    fallback_revision=self.spec.revision,
                                                    max_length=self.spec.max_length), self.device, dtype)
            self.model, self.batch_size = self.st.model, batch_size
            return
        if self.spec.fmt == "yesno":
            from transformers import AutoModelForCausalLM
            self.yes, self.no = self.tok.convert_tokens_to_ids("yes"), self.tok.convert_tokens_to_ids("no")
            loader = AutoModelForCausalLM
        else:
            loader = AutoModelForSequenceClassification if self.spec.kind == "cross" else AutoModel
        model = loader.from_pretrained(self.spec.repo, revision=self.spec.revision, use_safetensors=True)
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
            batch = [prefix + texts[i] for i in idx]
            if s.pooling == "last":
                enc = {k: v.to(self.device) for k, v in last_token_inputs(self.tok, batch, s.max_length).items()}
            else:
                enc = self.tok(clip(batch, s.max_length), padding=True, truncation=True,
                               max_length=s.max_length, return_tensors="pt").to(self.device)
            vec = pool(self.model(**enc).last_hidden_state, enc["attention_mask"], s.pooling).float()
            if getattr(self, "_fp32_fallback", None) and not bool(torch.isfinite(vec).all()):
                vec = pool(self._fp32_model()(**enc).last_hidden_state, enc["attention_mask"], s.pooling).float()
            if s.normalize:
                vec = torch.nn.functional.normalize(vec, dim=-1)
            out[idx] = vec.cpu().numpy()
        return out

    # ------------------------------------------------------- late interaction
    def _init_late(self, dtype) -> None:
        """ColBERTv2: the BERT body plus its 768 -> 128 projection (`linear.weight` in the checkpoint)."""
        import string
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import AutoModel
        s = self.spec
        self.model = AutoModel.from_pretrained(s.repo, revision=s.revision, use_safetensors=True).to(self.device, dtype).eval()
        w = load_file(hf_hub_download(s.repo, "model.safetensors", revision=s.revision))["linear.weight"]
        self.linear = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
        self.linear.weight.data.copy_(w)
        self.linear = self.linear.to(self.device, dtype).eval()
        self.markers = {True: self.tok.convert_tokens_to_ids("[unused0]"), False: self.tok.convert_tokens_to_ids("[unused1]")}
        self.skip = torch.tensor(sorted({self.tok.encode(c, add_special_tokens=False)[0] for c in string.punctuation}))

    @torch.inference_mode()
    def late_embed(self, texts: list[str], is_query: bool) -> list[torch.Tensor]:
        """Per text, its normalised token vectors [n_tokens, 128] (float16, CPU), in input order. As in the ColBERT
        code: '. ' + text with the '.' replaced by the [Q] / [D] marker; queries padded to 32 with [MASK] (attention
        mask 0 there, but their vectors are kept); documents lose padding and punctuation tokens."""
        n = COLBERT_QUERY_LEN if is_query else self.spec.max_length
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: list = [None] * len(texts)
        for b in range(0, len(order), self.batch_size):
            idx = order[b: b + self.batch_size]
            enc = self.tok([". " + t for t in clip([texts[i] for i in idx], n)], padding="max_length" if is_query else True,
                           truncation=True, max_length=n, return_tensors="pt")
            ids, am = enc["input_ids"], enc["attention_mask"]
            ids[:, 1] = self.markers[is_query]
            if is_query:
                ids[ids == self.tok.pad_token_id] = self.tok.mask_token_id
                keep = torch.ones_like(ids, dtype=torch.bool)
            else:
                keep = am.bool() & ~torch.isin(ids, self.skip)
            h = self.model(input_ids=ids.to(self.device), attention_mask=am.to(self.device)).last_hidden_state
            v = torch.nn.functional.normalize(self.linear(h).float(), dim=-1).cpu()
            for j, i in enumerate(idx):
                out[i] = v[j][keep[j]].half()
        return out

    @staticmethod
    def maxsim(q: torch.Tensor, d: torch.Tensor) -> float:
        return float((q.float() @ d.float().T).max(1).values.sum())

    # ---------------------------------------------------------- cross-encoder
    @torch.inference_mode()
    def score_pairs(self, queries: list[str], passages: list[str]) -> np.ndarray:
        """One relevance logit per (query, passage) pair, in input order."""
        order = sorted(range(len(queries)), key=lambda i: len(queries[i]) + len(passages[i]))
        out = np.zeros(len(queries), dtype=np.float32)
        for b in range(0, len(order), self.batch_size):
            idx = order[b: b + self.batch_size]
            if self.spec.fmt == "st":
                out[idx] = self.st.score_pairs([queries[i] for i in idx], [passages[i] for i in idx])[1].numpy()
                continue
            if self.spec.fmt == "yesno":
                enc = yesno_inputs(self.tok, [queries[i] for i in idx], [passages[i] for i in idx], self.spec.max_length)
                enc = {k: v.to(self.device) for k, v in enc.items()}
                last = self.model(**enc, logits_to_keep=1).logits[:, -1].float()
                if getattr(self, "_fp32_fallback", None) and not bool(torch.isfinite(last).all()):
                    last = self._fp32_model()(**enc, logits_to_keep=1).logits[:, -1].float()
                out[idx] = (last[:, self.yes] - last[:, self.no]).cpu().numpy()
                continue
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
                logits = self._fp32_model()(**enc).logits[:, 0].float()
            out[idx] = logits.cpu().numpy()
        return out

    def score(self, queries: list[str], passages: list[str]) -> np.ndarray:
        """Score pairs with either kind of model. Bi-encoders embed unique texts once."""
        if self.spec.kind == "cross":
            return self.score_pairs(queries, passages)
        uq = list(dict.fromkeys(queries))
        up = list(dict.fromkeys(passages))
        if self.spec.kind == "late":           # passages in chunks: token vectors are dropped once scored
            qv = dict(zip(uq, self.late_embed(uq, is_query=True)))
            pairs: dict[str, list[int]] = {}
            for i, p in enumerate(passages):
                pairs.setdefault(p, []).append(i)
            out = np.zeros(len(queries), dtype=np.float32)
            for c in range(0, len(up), 8192):
                chunk = up[c: c + 8192]
                for p, d in zip(chunk, self.late_embed(chunk, is_query=False)):
                    for i in pairs[p]:
                        out[i] = self.maxsim(qv[queries[i]], d)
            return out
        qv = dict(zip(uq, self.embed(uq, is_query=True)))
        pv = dict(zip(up, self.embed(up, is_query=False)))
        return np.array([float(qv[q] @ pv[p]) for q, p in zip(queries, passages)], dtype=np.float32)

    def _fp32_model(self):
        """An fp32 copy of the model, made on first need (fp16 GPUs, decoder LLMs only)."""
        if self._fp32_fallback is True:
            import copy
            self._fp32_fallback = copy.deepcopy(self.model).float()
        return self._fp32_fallback

    def sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
