"""Part II: train DecisionRanker step by step, in the paper's order. Code: inference/decisionranker.

    python training/reproduce.py                  # list the steps, what each needs (CPU / GPU / API)
    python training/reproduce.py head --seeds 13  # run one step (extra arguments pass through)
    python training/reproduce.py check            # are the teacher caches present?
    python training/reproduce.py all              # every training step of the released model, in order
    python training/check_weights.py --hf         # the released weights are exactly the training output

First build the data and features (paper Appendix C). Teacher caches are not in the archive; `all`
checks them and prints the command that rebuilds any that are missing.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("qtrain", "seldev", "dl21", "dl22", "dl23")
PREREQS = [  # (what, files under work/teachers, how to rebuild it)
    ("LLM teachers Jev and Gemini (dense, prepare, grid)",
     [f"{t}/{s}.npz" for t in ("jev", "gemini") for s in SPLITS],
     "python train.py teachers   # paid API (DECISIONS_API_KEY), see the note above"),
    ("Laya teacher scores (phase1 distillation arms)",
     [f"laya/{s}.npz" for s in ("qtrain", "calib", "seldev")],
     "python main.py qteach laya qtrain calib seldev   # GPU, Laya weights"),
    ("screened rerankers as teachers (phase1)",
     ["rr-ettin-reranker-400m-v1-L512/qtrain.npz"],
     "python main.py qrrteach   # CPU, from the six rerankers' cached scores"),
]
RELEASE = [["train.py", "phase1"], ["train.py", "dense"], ["train.py", "prepare"], ["train.py", "grid"],
           ["train.py", "validate"], ["train.py", "head"], ["main.py", "build"], ["main.py", "evaluate"]]


def run(cmd: list) -> None:
    print("$ python " + " ".join(cmd), file=sys.stderr)
    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


def check() -> bool:
    """Report each teacher cache the release steps read; True when all are present."""
    ok = True
    for what, files, how in PREREQS:
        missing = [f for f in files if not (ROOT / "work" / "teachers" / f).exists()]
        print(f"{'ok     ' if not missing else 'MISSING'} {what}", file=sys.stderr)
        if missing:
            ok = False
            print(f"        {len(missing)} of {len(files)} files absent, e.g. work/teachers/{missing[0]}\n"
                  f"        rebuild: {how}", file=sys.stderr)
    return ok


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        run(["train.py", "--help"])
    elif args[0] == "check":
        sys.exit(0 if check() else 1)
    elif args[0] == "all":
        if not check():
            sys.exit("teacher caches missing (above); build them first, then rerun `reproduce.py all`")
        for cmd in RELEASE:
            run(cmd)
    else:
        run(["train.py", *args])


if __name__ == "__main__":
    main()
