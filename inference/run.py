"""Part II application: run the released DecisionRanker in the support answer engine.

    python inference/run.py --replay   # start here: the page from the 24 recorded answers; no weights, no reranker
    python inference/run.py            # get the weights (Hugging Face), score the help centre, check the paper
    python inference/run.py --serve    # the live page on http://127.0.0.1:8000 (help centre)

The four-collection search box (python main.py serve) also needs the BEIR files and BM25 indexes under
data/external/beir (see baseline/README.md); collections that are missing are left out with a message.

1. The head is downloaded from Hugging Face (Mitrannyu/decisionranker, model.safetensors, 206 MB) into
   checkpoints/decisionranker unless it is already there; a locally built head.pt is checked against model.json. The frozen Ettin-400m reranker is downloaded by
   sentence-transformers at its pinned revision on first use.
2. The help centre's 24 labelled questions are scored on the CPU (about 3 minutes the first time, then cached), the
   offset is refitted on the 14 calibration questions, and the 10 held-out questions are decided with both offsets.
3. Every decision is compared with results/answer_engine/outputs.json, the file behind the paper's numbers
   (mean F1 0.71 with the TREC DL offset, 0.82 with the help-centre one). The file is never rewritten here;
   any difference exits with status 1.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("inference", "training", "baseline")]
HF_REPO = "Mitrannyu/decisionranker"
CKPT = ROOT / "checkpoints" / "decisionranker"
PAPER = ROOT / "results" / "answer_engine" / "outputs.json"


def weights() -> None:
    if not ((CKPT / "head.pt").exists() or (CKPT / "model.safetensors").exists()):
        from huggingface_hub import snapshot_download
        print(f"downloading the head from huggingface.co/{HF_REPO} ...", file=sys.stderr)
        snapshot_download(HF_REPO, local_dir=CKPT, allow_patterns=["model.safetensors", "model.json", "calibration.json",
                                                                   "README.md"])
    if (CKPT / "head.pt").exists():                                   # built locally (python main.py build)
        want = json.loads((CKPT / "model.json").read_text())["head"]["sha256"]
        h = hashlib.sha256()
        with open(CKPT / "head.pt", "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        assert h.hexdigest() == want, f"head.pt SHA-256 {h.hexdigest()} != model.json {want}"
        print(f"head.pt matches model.json (sha256 {want[:16]}...)", file=sys.stderr)
    else:
        print("using the Hugging Face copy (model.safetensors); training/check_weights.py --hf compares it "
              "with the training output", file=sys.stderr)


def check() -> None:
    paper = json.loads(PAPER.read_text())
    from decisionranker.app.answer_engine import run
    out = run(write=False)
    same = 0
    for name, rows in paper["heldout"].items():
        for old, new in zip(rows, out["heldout"][name]):
            assert old["q"] == new["q"]
            ok = old["return_count"] == new["return_count"] and abs(old["f1"] - new["f1"]) < 1e-9
            same += ok
            if not ok:
                print(f"  DIFFERS {name}: {old['q']}  k {old['return_count']} -> {new['return_count']}")
    n = sum(len(r) for r in paper["heldout"].values())
    for name, s in out["summary"].items():
        print(f"{name:12s} offset {s['offset']:.3f}  mean F1 {s['mean_f1']:.3f}  answered {s['answered_correctly']}/"
              f"{s['answerable']}  handed off {s['abstained_correctly']}/{s['unanswerable']}")
    print(f"{same}/{n} held-out decisions match the paper")
    if same != n:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serve", action="store_true", help="start the web page with the live model")
    ap.add_argument("--replay", action="store_true", help="start the web page from the recorded answers")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    os.chdir(ROOT)                                                    # the app reads and caches under work/ and paper/
    from decisionranker.app.server import main as serve
    if a.replay:
        return serve(["--replay", "--port", str(a.port)])
    weights()
    if a.serve:
        return serve(["--port", str(a.port)])
    check()


if __name__ == "__main__":
    main()
