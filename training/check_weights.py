"""Part II: check that the released weights are exactly what training produced.

    python training/check_weights.py           # rebuild from the training output, compare with checkpoints/
    python training/check_weights.py --hf      # also download the Hugging Face copy (model.safetensors) and compare

The training run `python train.py head` writes work/round3/replay_h100/heavy-labels-<seed>.pt (GPU, H100). The release
is seed 13 at step 100, with the count classifier dropped (decisionranker.model.build). This script rebuilds that head
into a temporary folder, loads it into the DecisionRanker head architecture (4 attention blocks, width 1024, 8 heads,
51,439,620 parameters) and compares every tensor with the released head.pt, and its SHA-256 with model.json.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("inference", "training", "baseline")]
CKPT = ROOT / "checkpoints" / "decisionranker"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def same(a: dict, b: dict) -> bool:
    import torch
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", action="store_true", help="also compare with the Hugging Face copy")
    a = ap.parse_args()
    os.chdir(ROOT)
    need = [CKPT / "model.json", CKPT / "head.pt", ROOT / "work/round3/replay_h100/heavy-labels-13.pt",
            ROOT / "work/round3/local.pt"]
    missing = [str(p.relative_to(ROOT)) for p in need if not p.exists()]
    if missing:
        sys.exit("check_weights needs the training output and the locally built release; missing: "
                 + ", ".join(missing) + "\n  build them with `python train.py head` (GPU) and `python main.py build`."
                 "\n  To check the published weights without training, run `python inference/run.py`.")
    import torch

    from decisionranker.cli import DEFAULT_CONFIG
    from decisionranker.config import load_config
    from decisionranker.model import Head, build

    info = json.loads((CKPT / "model.json").read_text())["head"]
    released = torch.load(CKPT / "head.pt", map_location="cpu", weights_only=True)
    head = Head()
    head.load_state_dict(released)                                     # the architecture accepts the weights
    n = sum(v.numel() for v in released.values())
    print(f"architecture: Head() loads head.pt; {n:,} parameters (model.json: {info['parameters']:,})")
    print(f"head.pt sha256 matches model.json: {sha(CKPT / 'head.pt') == info['sha256']}")
    with tempfile.TemporaryDirectory() as tmp:
        build(load_config(DEFAULT_CONFIG, []), 13, 100, Path(tmp))
        rebuilt = torch.load(Path(tmp) / "head.pt", map_location="cpu", weights_only=True)
        print(f"rebuilt from {info['source'].split(' key')[0]}: every tensor identical: {same(rebuilt, released)}")
    if a.hf:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        hub = load_file(hf_hub_download("Mitrannyu/decisionranker", "model.safetensors"))
        print(f"Hugging Face model.safetensors: every tensor identical: {same(hub, released)}")


if __name__ == "__main__":
    main()
