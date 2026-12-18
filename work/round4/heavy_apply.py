"""Apply recovered heavy 1024x4 states (work/round3/replay_h100) on CPU in fp32 to a split, same inputs as the worker:
x = Ettin vectors, z = (r - mu_qtrain) / sd_qtrain, m = valid, off = A r + B + offset (all from work/round3/local.pt)."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, "work/round3")
from rerank.config import load_config
from rerank.q import dense as D
import importlib.util
spec = importlib.util.spec_from_file_location("worker", "work/round3/worker.py"); W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)          # defines Attention only (main guarded)
cfg = load_config("configs/pilot.toml")
tag = "ettin-reranker-400m-v1-L512"
A, B, off, sh, mu, sd = torch.load("work/round3/local.pt", weights_only=True)["calibration"]

def inputs(split):
    s = D.Split(cfg, tag, split)
    return s, dict(x=s.feats, z=((s.r - mu) / sd) * s.valid, m=s.valid, off=A * s.r + B + off)

@torch.no_grad()
def apply(arm, seed, step, b):
    st = torch.load(f"work/round3/replay_h100/heavy-{arm}-{seed}.pt", weights_only=True)[f"_state_{step}"]
    m = W.Attention(1024, 1024, 4); m.load_state_dict(st); m.eval()
    out = []
    for i in range(0, len(b["x"]), 16):
        sl = slice(i, i + 16)
        out.append(torch.sigmoid(b["off"][sl] + m(b["x"][sl], b["z"][sl], b["m"][sl], False)) * b["m"][sl])
    return torch.cat(out)
