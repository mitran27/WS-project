"""Part II: train DecisionRanker step by step, in the paper's order. Code: src/decisionranker.

    python part2_training/reproduce.py                  # list the steps, what each needs (CPU / GPU / API)
    python part2_training/reproduce.py head --seeds 13  # run one step (any train.py step; extra arguments pass through)
    python part2_training/reproduce.py all              # every training step of the released model, in order
    python part2_training/check_weights.py --hf         # the released weights are exactly the training output

First build the data and features once (paper Appendix C): python main.py index, splits, retrieve <splits>, trecdl and
--backbone ettin400 encode <split>. The released model then needs phase1 (MS MARCO heads), dense (dense TREC DL
labels), prepare, grid and validate (the candidate heads and the selection on DL 2021), head (the selected head, GPU)
and main.py build. The LLM teachers (paid API) and the post-test studies are separate steps; their answers and
results are already in work/ and paper/results/, so the released model never calls the API again.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = [["train.py", "phase1"], ["train.py", "dense"], ["train.py", "prepare"], ["train.py", "grid"],
           ["train.py", "validate"], ["train.py", "head"], ["main.py", "build"], ["main.py", "evaluate"]]


def run(cmd: list) -> None:
    print("$ python " + " ".join(cmd), file=sys.stderr)
    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        run(["train.py", "--help"])
    elif args[0] == "all":
        for cmd in RELEASE:
            run(cmd)
    else:
        run(["train.py", *args])


if __name__ == "__main__":
    main()
