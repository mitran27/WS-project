"""What each comparison runs, which parts are still missing, and how to run them on any CUDA machine.

    baseline comparison <name>          run whatever is still missing for one comparison, on this machine

Each comparison folder (baseline/baseline/comparisons/<name>/) is defined here once: which collections are
reranked by which models, which get MaxP, NevIR, dense retrieval or latency. `todo` lists the
(collection, model) runs with no output yet, and `run_plan` computes them. Any launcher (a local GPU,
a cluster job, a hosted notebook) calls the same two functions, so every platform writes identical
files under work/baseline/.
"""

from __future__ import annotations

from baseline import datasets as D
from baseline import runner
from baseline.datasets import WORK
from baseline.encoders import BI, CROSS, ENCODERS, LATE, Encoder

MSMARCO = list(D.MSMARCO)
FULL = list(D.MSMARCO_FULL)
DOC = list(D.MSMARCO_DOC)
TYPO = list(D.MSMARCO_TYPO)
BEIR = list(D.BEIR)
BEIR_X = list(D.BEIR_EXTRA)
BRIGHT = [f"bright-{t}" for t in D.BRIGHT]
FRESH = [f"freshstack-{t}" for t in D.FRESHSTACK]
LONG = [f"bright-long-{t}" for t in D.BRIGHT_LONG]
DOCUMENTS = LONG + DOC                 # collections of long documents: FirstP and MaxP
FAMILY_OF = {**{c: "msmarco" for c in MSMARCO}, **{c: "beir" for c in BEIR}, **{c: "bright" for c in BRIGHT},
             **{c: "freshstack" for c in FRESH}, **{c: "documents" for c in LONG}, **{c: "msmarco-full" for c in FULL},
             **{c: "msmarco-doc" for c in DOC}, **{c: "typo" for c in TYPO}, **{c: "beir-extra" for c in BEIR_X}}
PUBLISHED = [k for k in BI + CROSS if ENCODERS[k].trained_on != "ours" and not ENCODERS[k].study]
OURS = [k for k in BI + CROSS if ENCODERS[k].trained_on == "ours" and not ENCODERS[k].finetuned_from
        and not ENCODERS[k].seed_of and not ENCODERS[k].matched and not ENCODERS[k].study]
MATCHED = [k for k in BI + CROSS if ENCODERS[k].matched]       # matched-supervision study of our ModernBERT pair
DISTILL = [k for k in BI + CROSS if ENCODERS[k].study]         # distillation study: the Ettin-400m teacher and students
FT = [k for k in BI + CROSS if ENCODERS[k].finetuned_from]      # published models fine-tuned on our split
SEEDS = [k for k in BI + CROSS if ENCODERS[k].seed_of]          # further training seeds of our ModernBERT pair
SMALL = [k for k in PUBLISHED if ENCODERS[k].params_m < 300]    # dense retrieval over whole corpora: BERT-size only

COMPARISONS = {
    "01-pretrained-bi-vs-cross": dict(rerank=MSMARCO, models=PUBLISHED),
    "02-transfer-robustness": dict(rerank=BEIR + BRIGHT + FRESH, models=PUBLISHED, nevir=PUBLISHED),
    "03-first-stage-retrieval": dict(dense=MSMARCO + BEIR, dense_models=[k for k in SMALL if k in BI]),
    "04-document-ranking": dict(rerank=LONG, models=PUBLISHED,
                                maxp=["minilm-l12-ce", "bge-reranker-base", "bge-base"]),
    "05-trained-bi-vs-cross": dict(rerank=MSMARCO + BEIR + BRIGHT + FRESH + LONG, models=OURS, nevir=OURS,
                                   maxp=["ours-modernbert-ce"], dense=MSMARCO + BEIR,
                                   dense_models=["ours-modernbert-bi"], latency=OURS, trained=True),
    "06-efficiency": dict(latency=PUBLISHED),
    # Same architectures and input limits as released, so latency is comparison 06's.
    "07-finetuned-existing": dict(rerank=MSMARCO + BEIR + BRIGHT + FRESH + LONG, models=FT, nevir=FT,
                                  maxp=["ft-minilm-l12-ce", "ft-bge-reranker-base", "ft-bge-base"],
                                  dense=MSMARCO + BEIR, dense_models=[k for k in FT if k in BI], trained=True),
    # TREC DL on the full MS MARCO collections (passages: the official top-1000, documents: the official top-100,
    # FirstP and MaxP for every model) and eight more BEIR sets.
    "08-standard-benchmarks": dict(rerank=FULL + DOC + BEIR_X, models=PUBLISHED + OURS, maxp=PUBLISHED + OURS,
                                   trained=True),
    "09-query-typos": dict(rerank=TYPO, models=PUBLISHED + OURS + FT, trained=True),
    "10-training-seeds": dict(rerank=MSMARCO + BEIR + TYPO, models=SEEDS, trained=True),
    # Late interaction (ColBERTv2) as a third architecture, on every collection the others ran on. Kept in its own
    # comparison so the bi-vs-cross results above never wait for it. No first-stage retrieval: that needs a
    # PLAID index, outside this study.
    # Our ModernBERT pair under matched supervision: identical batches, groups, loss and schedule (two learning rates).
    "12-matched-supervision": dict(rerank=MSMARCO + BEIR + BRIGHT + FRESH, models=MATCHED, nevir=MATCHED, trained=True),
    # Ettin-400m distilled into ModernBERT-base and -large, bi and cross, with identical groups and loss.
    "13-distillation": dict(rerank=MSMARCO + BEIR + BRIGHT + FRESH, models=DISTILL, nevir=DISTILL, trained=True),
    "11-late-interaction": dict(rerank=MSMARCO + BEIR + BRIGHT + FRESH + LONG + FULL + DOC + BEIR_X + TYPO,
                                models=LATE, nevir=LATE, maxp=LATE, latency=LATE),
}


def todo(spec: dict) -> dict:
    """The parts of a comparison that have no output locally yet. Trained comparisons cover only the
    models whose training finished and is installed under work/baseline/models/."""
    out: dict = {"rerank": [], "maxp": [], "nevir": [], "dense": [], "latency": []}
    if spec.get("trained"):
        spec = {k: [m for m in v if ENCODERS[m].available] if k in ("models", "maxp", "nevir", "dense_models",
                                                                    "latency") else v for k, v in spec.items()}
    for m in spec.get("models", []):
        for c in spec.get("rerank", []):
            if not (WORK / c / "runs" / f"{m}.run").exists():
                out["rerank"].append([c, m])
    for m in spec.get("maxp", []):
        for c in [c for c in spec.get("rerank", LONG) if c in DOCUMENTS]:
            if not (WORK / c / "runs" / f"{m}.maxp.run").exists():
                out["maxp"].append([c, m])
    out["nevir"] = [m for m in spec.get("nevir", []) if not (WORK / "nevir" / f"{m}.json").exists()]
    for m in spec.get("dense_models", []):
        for c in spec.get("dense", []):
            if not (WORK / c / "runs" / f"dense-{m}.run").exists():
                out["dense"].append([c, m])
    out["latency"] = [m for m in spec.get("latency", []) if not (WORK / "latency" / f"{m}.json").exists()]
    return out


def _batch(key: str) -> int:
    return 32 if ENCODERS[key].params_m > 100 else 64


def run_plan(plan: dict, rerank_cols: dict, dense_cols: dict, rank: int = 0, world: int = 1) -> None:
    """Score this worker's share of the models (largest first, dealt round-robin across workers)."""
    import torch
    models = {m for _, m in plan["rerank"] + plan["maxp"] + plan["dense"]} | set(plan["nevir"])
    mine = sorted(models, key=lambda m: (-ENCODERS[m].params_m, m))[rank::world]   # name breaks ties: same order in every worker
    runner.log(f"worker {rank}: models {mine}")
    for m in mine:
        enc = Encoder(m, batch_size=_batch(m))
        for c, mm in plan["rerank"]:
            if mm == m:
                runner.rerank(rerank_cols[c], enc, runner.bm25_candidates(rerank_cols[c]))
        for c, mm in plan["maxp"]:
            if mm == m:
                runner.rerank_maxp(rerank_cols[c], enc, runner.bm25_candidates(rerank_cols[c]))
        if m in plan["nevir"]:
            runner.nevir(enc)
        dense_jobs = [c for c, mm in plan["dense"] if mm == m]
        if dense_jobs:
            enc.batch_size = 128
            for c in dense_jobs:
                runner.dense_retrieve(dense_cols[c], enc)
        runner.log(f"worker {rank}: finished {m}")
        del enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_latency(plan: dict, col) -> None:
    """Per-query latency, one model at a time, with nothing else on the GPU."""
    import torch
    for m in plan["latency"]:
        runner.latency(col, Encoder(m))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_comparison(name: str) -> None:
    """Run what is missing for one comparison on this machine, then evaluate and rebuild the tables."""
    from baseline.evaluate import evaluate_collection
    from baseline.report import build
    spec = COMPARISONS[name]
    plan = todo(spec)
    runner.log(f"[{name}] missing: " + ", ".join(f"{k} {len(v)}" for k, v in plan.items()))
    needed = {c for c, _ in plan["rerank"] + plan["maxp"]} | ({"trec-dl19"} if plan["latency"] else set())
    rerank_cols = {c: D.load(c) for c in sorted(needed)}
    for col in rerank_cols.values():
        runner.bm25_candidates(col)
    dense_cols = {c: D.load(c) for c in sorted({c for c, _ in plan["dense"]})}
    run_plan(plan, rerank_cols, dense_cols)
    if plan["latency"]:
        run_latency(plan, rerank_cols["trec-dl19"])
    for c in sorted(set(spec.get("rerank", []) + spec.get("dense", []) + (MSMARCO if spec.get("latency") else []))):
        evaluate_collection(D.load(c))
    print(build())
