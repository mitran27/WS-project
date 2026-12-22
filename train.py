"""Training entry points, in the order the paper uses them. Run from the repository root.

DecisionRanker (Part II):
  python train.py phase1        Phase 1: heads trained on MS MARCO (labels, distillation, RLCD)      CPU/GPU
  python train.py teachers      LLM decision teachers on the training pools (OpenRouter key; paid)   API
                                (the answers are cached in work/teachers/<jev|gemini>/<split>.npz; later
                                steps read only those files, so a rebuild replays them without new calls)
  python train.py dense         Phase 2: heads on dense TREC DL 2022-23 labels, selected on DL 2021  CPU
  python train.py students      count students distilled from the LLM teachers                       CPU
  python train.py prepare       inputs for the 1024-wide heads (work/round3/numeric.pt)              CPU
  python train.py grid          every Round-3 candidate head (writes work/round3/outputs_h100)      GPU (H100)
  python train.py validate      DL 2021 / seldev scores of that grid under the selection rule       CPU
  python train.py head          DecisionRanker's head alone: pretrain on MS MARCO counts, adapt on  GPU (H100)
                                DL22/23, keep steps 50/100/300 (writes work/round3/replay_h100)
  python main.py build          package seed 13, step 100 from work/round3/replay_h100
  python train.py crossyear     cross-year development study (DL22 <-> DL23; after the locked test) GPU, then CPU
  python train.py teacher58     teacher-data scale-up, leave one year out over DL21-23; packages the GPU, then CPU
                                rule's winner as checkpoints/decisionranker-v2 (development model)

Part I (our own encoders):
  python train.py encoders      ModernBERT and Qwen3-0.6B bi- and cross-encoders (four recipes)      GPU
  python train.py matched       the ModernBERT pair with matched supervision (comparison 12; 12 runs) GPU
  python train.py distill       Ettin-400m distilled into ModernBERT-base/-large students            GPU
                                (comparison 13; builds work/baseline/distill first; 8 runs)

Extra arguments are passed through, e.g. `python train.py head --seeds 13` or `python train.py encoders ours-modernbert-ce`.
"""
import runpy
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent / d) for d in ("inference", "training", "baseline")]

BACKBONE = "ettin-reranker-400m-v1-L512"


def _pipeline(args: list[str]) -> None:
    from decisionranker.cli import main as pipeline_main
    pipeline_main(args)


def _script(module: str, args: list[str]) -> None:
    sys.argv = [module] + args
    runpy.run_module(module, run_name="__main__")


STEPS = {
    "phase1": lambda a: (_pipeline(["qheads"] + a), _pipeline(["qext"]), _pipeline(["q-report"])),
    "teachers": lambda a: [_pipeline(["qapi", t] + (a or ["qtrain", "seldev", "calib", "dl21", "dl22", "dl23"])) for t in ("jev", "gemini")],
    "dense": lambda a: _pipeline(["qdense", BACKBONE, "--teachers", "jev", "gemini", "jev+gemini"] + a),
    "students": lambda a: _pipeline(["qstudent", BACKBONE, "--kinds", "g0", "g2"] + a),
    "prepare": lambda a: _script("decisionranker.pipeline.prepare", a),
    "grid": lambda a: _script("decisionranker.pipeline.worker", ["--out", "outputs_h100"] + a),
    "validate": lambda a: _script("decisionranker.pipeline.score_gpu", a),
    "head": lambda a: _script("decisionranker.pipeline.worker",
                              ["--kinds", "heavy", "--arms", "labels", "--out", "replay_h100"] + a),
    "crossyear": lambda a: (_script("decisionranker.pipeline.crossyear", a),
                            _script("decisionranker.pipeline.crossyear_eval", [])),
    "teacher58": lambda a: (_script("decisionranker.pipeline.teacher58", ["build"]),
                            _script("decisionranker.pipeline.teacher58", ["run"] + a),
                            _script("decisionranker.pipeline.teacher58_eval", []),
                            _script("decisionranker.pipeline.teacher58", ["package"])),
    "matched": lambda a: __import__("baseline.cli", fromlist=["main"]).main(
        ["train"] + (a or [k for k in _encoders() if _encoders()[k].matched])),
    "distill": lambda a: (_script("baseline.distill_data", ["work/baseline/distill"]),
                          __import__("baseline.cli", fromlist=["main"]).main(
                              ["train"] + (a or [k for k in _encoders() if _encoders()[k].study == "student"]))),
    "encoders": lambda a: __import__("baseline.cli", fromlist=["main"]).main(
        ["train"] + (a or ["ours-modernbert-ce", "ours-modernbert-bi", "ours-qwen3-ce", "ours-qwen3-bi"])),
}


def _encoders():
    from baseline.encoders import ENCODERS
    return ENCODERS


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in STEPS:
        print(__doc__)
        sys.exit(0 if not argv or argv[0] in ("-h", "--help") else 2)
    STEPS[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
