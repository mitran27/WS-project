"""Part I: bi-encoders vs cross-encoders (the course's Project 16 study). Code: baseline/baseline.

    python baseline/run.py                                   # list the 13 comparisons and their result files
    python baseline/run.py report                            # rebuild every results table from stored runs (CPU)
    python baseline/run.py comparison 01-pretrained-bi-vs-cross   # run what is missing for one comparison (GPU)
    python baseline/run.py run msmarco beir --models cross   # rerank BM25 top 100 with the cross-encoders
    python baseline/run.py train ours-modernbert-ce          # train one of our own encoders (GPU)

Any other arguments go to the Part I command line (python main.py baseline -h lists them all).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("inference", "training", "baseline")]
COMPARISONS = ROOT / "baseline" / "baseline" / "comparisons"


def main() -> None:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        for d in sorted(COMPARISONS.iterdir()):
            title = (d / "README.md").read_text().splitlines()[0].lstrip("# ")
            print(f"  {d.name:30s} {title}\n  {'':30s} results: {(d / 'RESULTS.md').relative_to(ROOT)}")
        return
    from baseline.cli import main as baseline
    baseline(args)


if __name__ == "__main__":
    main()
