"""Training our own encoders on the project's MS MARCO training split.

The course description allows "training your own encoder, say based on a recent LLM
architecture". All three models below train on the same data: 15,761 training queries
from the 1M-passage course subset, each with its BM25-retrieved judged positive and BM25
hard negatives. Validation and evaluation queries never enter training.

- ours-modernbert-ce: ModernBERT-base (2024 encoder) cross-encoder, full fine-tuning,
  listwise softmax cross-entropy over 1 positive + 15 hard negatives per query.
- ours-modernbert-bi: ModernBERT-base bi-encoder, mean pooling, InfoNCE with in-batch
  negatives plus 3 hard negatives per query, temperature 0.05.
- ours-qwen3-ce: Qwen3-0.6B decoder LLM as a cross-encoder (prompt + last-token score
  head), LoRA rank 16 on attention and MLP projections, same listwise loss.
- ours-qwen3-bi: the same Qwen3-0.6B as a bi-encoder (last-token pooling over an appended end token, as
  Qwen3-Embedding does), the same LoRA, InfoNCE as ours-modernbert-bi: with ours-qwen3-ce, the bi/cross
  comparison on one LLM backbone.
- ours-modernbert-{bi,ce}-s14/-s15: the ModernBERT recipes again with training seeds 14 and 15.
- ft-<published model>: five published models (FINETUNE_SOURCES) trained further on the same
  data, steps and validation, at learning rate 2e-5, keeping their own head, pooling and prefixes.

The step with the best validation MRR@10 is saved as an ordinary Hugging Face model in
`work/baseline/models/<key>/`, so evaluation loads it like any published encoder.
"""

from __future__ import annotations

import contextlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from baseline.encoders import (ENCODERS, FINETUNE_SOURCES, MODELS_DIR, SEEDS, Encoder, last_token_inputs,
                               pick_device, pool, prompt_inputs)
from baseline.runner import log

# `queries` is per micro-batch; `accum` micro-batches make one optimizer step. Activation
# checkpointing is always on, so the same recipe fits a 16 GB T4.
RECIPES = {
    "ours-modernbert-ce": dict(base="answerdotai/ModernBERT-base", kind="cross", steps=2000, queries=2, accum=2,
                               group=16, lr=3e-5, max_len=256, eval_every=250, val_queries=200, val_depth=100),
    "ours-modernbert-bi": dict(base="answerdotai/ModernBERT-base", kind="bi", steps=2000, queries=32, accum=1,
                               hard=3, lr=5e-5, max_len=256, temp=0.05, eval_every=250,
                               val_queries=200, val_depth=100),
    # amp_fp16=False: Qwen-family activations can overflow fp16, so on GPUs without bf16 (T4/P100)
    # this recipe runs in fp32 instead of fp16.
    "ours-qwen3-ce": dict(base="Qwen/Qwen3-0.6B", kind="cross", steps=1000, queries=2, accum=1, group=8, lr=2e-4,
                          max_len=384, eval_every=250, val_queries=100, val_depth=50, amp_fp16=False,
                          lora=dict(r=16, alpha=32, targets=("q_proj", "k_proj", "v_proj", "o_proj",
                                                              "gate_proj", "up_proj", "down_proj"))),
    "ours-qwen3-bi": dict(base="Qwen/Qwen3-0.6B", kind="bi", steps=1000, queries=16, accum=1, hard=3, lr=2e-4,
                          max_len=256, temp=0.05, eval_every=250, val_queries=100, val_depth=50, amp_fp16=False,
                          lora=dict(r=16, alpha=32, targets=("q_proj", "k_proj", "v_proj", "o_proj",
                                                              "gate_proj", "up_proj", "down_proj"))),
}
for _src in ("ours-modernbert-bi", "ours-modernbert-ce"):
    for _seed in SEEDS:
        RECIPES[f"{_src}-s{_seed}"] = dict(RECIPES[_src], seed=_seed)


def _finetune_recipe(src: str) -> dict:
    """Published model, further trained on our split: same data, steps and validation as our own
    models, a lower learning rate (it starts trained), and its own head, pooling and prefixes."""
    s = ENCODERS[src]
    common = dict(base=s.repo, kind=s.kind, steps=2000, lr=2e-5, max_len=256, eval_every=250,
                  val_queries=200, val_depth=100, validate_at_start=True)
    if s.kind == "cross":
        return dict(common, queries=2, accum=2, group=16)
    return dict(common, queries=32, accum=1, hard=3, temp=0.02)   # BGE/E5 were trained near 0.01–0.02


RECIPES |= {f"ft-{src}": _finetune_recipe(src) for src in FINETUNE_SOURCES}


BUNDLE_FILES = ("collection.tsv", "train.tsv", "val.tsv", "queries.tsv", "val_qrels.tsv")


def load_training_data(val_queries: int, val_depth: int, bundle: str | None = None):
    """Training data from the project config, or from a self-contained bundle folder
    (`BASELINE_TRAIN_BUNDLE`, used on hosted GPUs) holding BUNDLE_FILES."""
    import os
    from pathlib import Path
    from decisionranker.data import io

    bundle = bundle or os.environ.get("BASELINE_TRAIN_BUNDLE")
    if bundle:
        b = Path(bundle)
        cands = io.read_candidates(b / "train.tsv")
        val_all = io.read_candidates(b / "val.tsv")
        queries = io.load_queries(b / "queries.tsv")
        qrels = io.load_qrels(b / "val_qrels.tsv")
        collection = b / "collection.tsv"
    else:
        from decisionranker.cli import DEFAULT_CONFIG
        from decisionranker.config import load_config
        from decisionranker.data.splits import split_spec
        cfg = load_config(DEFAULT_CONFIG)
        tspec, vspec = split_spec(cfg, "train"), split_spec(cfg, "val")
        cands = io.read_candidates(cfg.candidates_dir / "train.tsv")
        val_all = io.read_candidates(cfg.candidates_dir / "val.tsv")
        queries = tspec.queries() | vspec.queries()
        qrels = vspec.qrels()
        collection = cfg.data.collection
    qids = [q for q, cs in cands.items() if any(c.grade >= 1 for c in cs)]
    val = {q: cs[:val_depth] for q, cs in list(val_all.items())[:val_queries]}
    pids = {c.pid for q in qids for c in cands[q]} | {c.pid for cs in val.values() for c in cs}
    texts = io.load_collection(collection, pids)
    val_qrels = {q: j for q, j in qrels.items() if q in val}
    return cands, qids, queries, texts, val, val_qrels


def _amp_dtype(device: torch.device, allow_fp16: bool = True):
    """bf16 on GPUs that have it (A100); on T4/P100, fp16 with loss scaling, or plain fp32 when the
    recipe forbids fp16. CPU runs in fp32. (The Mac GPU is never used.)"""
    if device.type == "cuda":
        if torch.cuda.get_device_capability(device)[0] >= 8:
            return torch.bfloat16
        return torch.float16 if allow_fp16 else None
    return None


def _autocast(device: torch.device, allow_fp16: bool = True):
    dtype = _amp_dtype(device, allow_fp16)
    return torch.autocast(device_type=device.type, dtype=dtype) if dtype else contextlib.nullcontext()


def _validate(enc: Encoder, val, val_qrels, queries, texts, allow_fp16: bool = True) -> float:
    from decisionranker.eval import metrics
    enc.model.eval()
    qs, ps, keys = [], [], []
    for q, cs in val.items():
        for c in cs:
            qs.append(queries[q]); ps.append(texts[c.pid]); keys.append((q, c.pid))
    with _autocast(enc.device, allow_fp16):
        scores = enc.score(qs, ps)
    run: dict = {}
    for (q, p), s in zip(keys, scores):
        run.setdefault(q, []).append((p, float(s)))
    return metrics.evaluate_run(run, val_qrels, 1)["mrr@10"]


def train(key: str, steps: int | None = None, seed: int = 13, out_dir=None,
          val_queries: int | None = None, val_depth: int | None = None, bundle: str | None = None) -> dict:
    """Train one recipe. Smoke tests must pass their own `out_dir`: a model saved in the
    default location counts as trained and joins every later evaluation."""
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    r = dict(RECIPES[key])
    seed = r.get("seed", seed)                   # seed recipes carry their own
    steps = steps or r["steps"]
    r["val_queries"] = val_queries or r["val_queries"]
    r["val_depth"] = val_depth or r["val_depth"]
    r["eval_every"] = min(r["eval_every"], steps)
    spec = ENCODERS[key]
    out_dir = MODELS_DIR / key if out_dir is None else Path(out_dir)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = random.Random(seed)
    device = pick_device()

    cands, qids, queries, texts, val, val_qrels = load_training_data(r["val_queries"], r["val_depth"], bundle)
    log(f"[train {key}] {len(qids):,} training queries, {len(val)} validation queries, device {device.type}")

    tok = AutoTokenizer.from_pretrained(r["base"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if r["kind"] == "cross":
        model = AutoModelForSequenceClassification.from_pretrained(r["base"], num_labels=1, use_safetensors=True)
    else:
        model = AutoModel.from_pretrained(r["base"], use_safetensors=True)
    model = model.float()        # fp32 master weights: checkpoints may load as bf16 (Qwen3 does)
    model.config.pad_token_id = tok.pad_token_id
    if hasattr(model.config, "reference_compile"):
        model.config.reference_compile = False
    if r.get("lora"):
        from decisionranker.models.lora import add_lora
        add_lora(model, r["lora"]["r"], r["lora"]["alpha"], 0.05, targets=r["lora"]["targets"])
        if r["kind"] == "cross":
            model.score.requires_grad_(True)                  # the new relevance head trains fully
    kwargs = {"use_reentrant": False}
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs=kwargs)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=r["lr"], weight_decay=0.01)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(steps - warm, 1))))
    enc = Encoder.wrap(spec, model, tok, device, batch_size=32)

    order: list[str] = []
    best, best_state, history = -1.0, None, []
    t0 = time.time()
    def next_batch() -> list[str]:
        nonlocal order
        if len(order) < r["queries"]:
            fresh = qids[:]
            rng.shuffle(fresh)
            order += fresh
        batch, order = order[: r["queries"]], order[r["queries"]:]
        return batch

    fp16_ok = r.get("amp_fp16", True)
    scaler = torch.amp.GradScaler("cuda") if _amp_dtype(device, fp16_ok) == torch.float16 else None
    start = None
    if r.get("validate_at_start"):               # fine-tunes: the released model's score on the same queries
        start = _validate(enc, val, val_qrels, queries, texts, fp16_ok)
        log(f"[train {key}] step 0 (as released) validation MRR@10 {start:.4f}")
    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        for _ in range(r.get("accum", 1)):
            loss = _micro_loss(r, spec, model, tok, next_batch(), cands, queries, texts, rng, device)
            scaled = loss / r.get("accum", 1)
            (scaler.scale(scaled) if scaler else scaled).backward()
        if scaler:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        sched.step()
        if step % 50 == 0:
            log(f"[train {key}] step {step}/{steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
        if step % r["eval_every"] == 0 or step == steps:
            mrr = _validate(enc, val, val_qrels, queries, texts, fp16_ok)
            history.append({"step": step, "val_mrr@10": mrr, "seconds": round(time.time() - t0)})
            log(f"[train {key}] step {step} validation MRR@10 {mrr:.4f}")
            if mrr > best:
                best = mrr
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    if r.get("lora"):
        from decisionranker.models.lora import merge_lora
        merge_lora(model)
        model = model.to(torch.bfloat16)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    meta = {"key": key, "recipe": r, "steps": steps, "best_val_mrr@10": best, "history": history,
            "start_val_mrr@10": start, "finetuned_from": spec.finetuned_from,
            "train_queries": len(qids), "seconds": round(time.time() - t0), "device": device.type}
    (out_dir / "training.json").write_text(json.dumps(meta, indent=2, default=str))
    log(f"[train {key}] saved {out_dir} (best validation MRR@10 {best:.4f})")
    return meta


def _micro_loss(r, spec, model, tok, batch, cands, queries, texts, rng, device):
    """Loss for one micro-batch of training queries."""
    from decisionranker.data.groups import sample_group
    with _autocast(device, r.get("amp_fp16", True)):
        if r["kind"] == "cross":
            groups = [sample_group(cands[q], r["group"], 100, rng) for q in batch]
            qs = [queries[q] for q, g in zip(batch, groups) for _ in g]
            ps = [texts[c.pid] for g in groups for c in g]
            if spec.fmt == "prompt":
                inputs = {k: v.to(device) for k, v in prompt_inputs(tok, qs, ps, r["max_len"]).items()}
            else:
                inputs = tok(qs, ps, padding=True, truncation="longest_first", max_length=r["max_len"],
                             return_tensors="pt").to(device)
            logits = model(**inputs).logits[:, 0].float()
            loss, row = 0.0, 0
            for g in groups:                         # listwise softmax CE: positives against the group
                s = logits[row: row + len(g)]
                pos = torch.tensor([c.grade >= 1 for c in g], device=device)
                loss = loss + (torch.logsumexp(s, 0) - torch.logsumexp(s[pos], 0))
                row += len(g)
            return loss / len(groups)

        passages = []                                # bi-encoder: 1 positive + `hard` negatives per query
        for q in batch:
            cs = cands[q]
            positives = [c for c in cs if c.grade >= 1]
            negatives = [c for c in cs[:50] if c.grade < 1]
            passages.append(texts[rng.choice(positives).pid])
            passages += [texts[c.pid] for c in rng.sample(negatives, min(r["hard"], len(negatives)))]
            while len(passages) % (1 + r["hard"]):
                passages.append(texts[rng.choice(cs).pid])   # rare: too few negatives

        def pooled(txts, max_len, prefix):           # the model's own pooling and prefixes, as at evaluation
            txts = [prefix + x for x in txts]
            if spec.pooling == "last":
                t = {k: v.to(device) for k, v in last_token_inputs(tok, txts, max_len).items()}
            else:
                t = tok(txts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            h = model(**t).last_hidden_state
            v = pool(h, t["attention_mask"], spec.pooling).float()
            return F.normalize(v, dim=-1) if spec.normalize else v

        qv = pooled([queries[q] for q in batch], 64, spec.query_prefix)
        pv = pooled(passages, r["max_len"], spec.passage_prefix)
        sim = qv @ pv.T / r["temp"]                  # in-batch negatives: every other query's passages
        target = torch.arange(len(batch), device=device) * (1 + r["hard"])
        return F.cross_entropy(sim, target)
