"""DecisionRanker and the Part I baseline: one entry point. Run from the repository root.

Use the final model:
  python main.py ask "how many moons does neptune have"      BM25 top-100 -> frozen Ettin-400m -> DecisionRanker head
  python main.py ask --json "how many moons does neptune have"   the full response as JSON
  python main.py ask --diversify "..."     swap repeated passages in the returned list (off by default)
  python main.py evaluate                                     reliability report on TREC DL 2019+2020 (the paper's figure)
  python main.py check                                        live scoring on CPU against the cached GPU features
  python main.py build                                        write checkpoints/decisionranker from a trained head
  python main.py serve                                        the support answer engine on http://127.0.0.1:8000
  python main.py serve --replay                               the same page from recorded answers (no weights needed)

Data and features:
  python main.py index | splits | retrieve <splits> | trecdl  BM25 index, query splits, candidate pools, TREC DL 2021-23
  python main.py --backbone ettin400 encode <split>           cache the frozen reranker's scores and pair vectors (GPU)

Part I (bi- vs cross-encoders):
  python main.py baseline -h                                  every Part I command (comparisons, evaluation, report)

Every pipeline stage behind the paper:
  python main.py -h
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent / d) for d in ("inference", "training", "baseline")]

SHORTCUTS = {"ask": ["qfinal", "ask"], "evaluate": ["qfinal", "calib"], "check": ["qfinal", "check"],
             "build": ["qfinal", "build"]}

# Frozen rerankers screened in the paper (revisions pinned); --backbone NAME sets the reranker for `encode`.
_ST, _HF, _QW = "backbone.kind=st-crossencoder", "backbone.kind=hf-seqcls", "backbone.kind=qwen-reranker"
BACKBONES = {
    "ettin400": [_ST, "backbone.fallback=cross-encoder/ettin-reranker-400m-v1",
                 "backbone.fallback_revision=5dca36282a5d85f368d2544002513a29159b4c9e", "backbone.batch_size=128"],
    "ettin150": [_ST, "backbone.fallback=cross-encoder/ettin-reranker-150m-v1",
                 "backbone.fallback_revision=025501c4e0f9bbeb4c5b198318e0089ff061cc14", "backbone.batch_size=256"],
    "ettin1b": [_ST, "backbone.fallback=cross-encoder/ettin-reranker-1b-v1",
                "backbone.fallback_revision=7d20e9baad17016fdf5549c08f69a2d7ca3e60c3", "backbone.batch_size=64"],
    "bgem3": [_HF, "backbone.fallback=BAAI/bge-reranker-v2-m3",
              "backbone.fallback_revision=953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e", "backbone.batch_size=128"],
    "gtemb": [_HF, "backbone.fallback=Alibaba-NLP/gte-reranker-modernbert-base",
              "backbone.fallback_revision=f7481e6055501a30fb19d090657df9ec1f79ab2c", "backbone.batch_size=256"],
    "qwen06": [_QW, "backbone.fallback=Qwen/Qwen3-Reranker-0.6B",
               "backbone.fallback_revision=e61197ed45024b0ed8a2d74b80b4d909f1255473", "backbone.batch_size=64"],
}


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "baseline":
        from baseline.cli import main as baseline_main
        return baseline_main(argv[1:])
    if argv and argv[0] == "serve":
        from decisionranker.app.server import main as serve
        return serve(argv[1:])
    if "--backbone" in argv:
        i = argv.index("--backbone")
        sets = BACKBONES[argv[i + 1]] + ["backbone.max_length=512"]
        argv = [a for s in sets for a in ("--set", s)] + argv[:i] + argv[i + 2:]
    if argv and argv[0] in SHORTCUTS:
        argv = SHORTCUTS[argv[0]] + argv[1:]
    from decisionranker.cli import main as pipeline_main
    pipeline_main(argv)


if __name__ == "__main__":
    main()
