"""Depth-100 pools for the 13 unseen BEIR collections (paper Appendix E): score only the (question, document) pairs that
the depth-30 run did not, on several Kaggle GPUs, and merge them with the depth-30 scores.

    PYTHONPATH=inference:training:baseline python -B results/unseen/d100.py build    -> work/unseen13_d100/shards/ (tars + kernels)
    (each kernel: kaggle kernels push; outputs part<k>.npz)       -> work/unseen13_d100/shards/out/
    PYTHONPATH=inference:training:baseline python -B results/unseen/d100.py merge    -> work/unseen13_d100/scored/<beir>.npz

The depth-100 export (export_pools.py --depth 100) has the same questions and splits as depth 30; its first 30
candidates are BM25's depth-30 list, and every pair scored at depth 30 is reused by (question, document id).
"""
from __future__ import annotations

import gzip
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D30, D100 = ROOT / "work" / "unseen13", ROOT / "work" / "unseen13_d100"
SH = D100 / "shards"
PARTS = 10
KERNELS = {"A1": ("mitranrameshkumar2", [0, 1]), "B1": ("mitranramesh2te", [2, 3]), "B2": ("mitranramesh2te", [4, 5]),
           "C1": ("sanchukb", [6, 7]), "C2": ("sanchukb", [8, 9])}

WORKER = r'''
import glob, json, os, sys, tarfile, time, subprocess
import numpy as np
PARTS = %(parts)s
BASE = os.environ.get("KBASE", "/kaggle")              # local CPU preflight: KBASE=<dir>, LIMIT=<rows>
LIMIT = int(os.environ.get("LIMIT", "0"))
if len(sys.argv) > 1:                                   # worker: python script.py <part> (one GPU)
    import torch
    sys.path.insert(0, BASE + "/working/w/src")
    from decisionranker.config import BackboneConfig
    from decisionranker.models.frozen import load_frozen
    cfg = {"kind": "st-crossencoder", "fallback": "cross-encoder/ettin-reranker-400m-v1",
           "fallback_revision": "5dca36282a5d85f368d2544002513a29159b4c9e", "max_length": 512, "batch_size": 32}
    enc = load_frozen(BackboneConfig(**cfg), torch.device("cuda" if torch.cuda.is_available() else "cpu"), torch.float32)
    k = int(sys.argv[1])
    rows = json.load(open(f"{BASE}/working/w/part{k}.json"))
    rows = rows[:LIMIT] if LIMIT else rows
    out, t0 = {}, time.time()
    for i, r in enumerate(rows):
        texts = r["texts"]
        order = sorted(range(len(texts)), key=lambda j: len(texts[j]))
        H = np.zeros((len(texts), 1024), np.float16)
        R = np.zeros(len(texts), np.float32)
        for s in range(0, len(order), cfg["batch_size"]):
            idx = order[s:s + cfg["batch_size"]]
            h, sc = enc.score_pairs([r["q"]] * len(idx), [texts[j] for j in idx])
            H[idx] = h.numpy().astype(np.float16)
            R[idx] = sc.numpy()
        out[f"H{i}"], out[f"R{i}"] = H, R
        if i %% 50 == 0:
            print(f"part {k}: {i}/{len(rows)} rows {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(f"{BASE}/working/part{k}.npz", **out)
    print(f"part {k} done: {len(rows)} rows {time.time() - t0:.0f} s", flush=True)
    sys.exit(0)
src = glob.glob(BASE + "/input/**/shards.bin", recursive=True)[0]
os.makedirs(BASE + "/working/w", exist_ok=True)
tarfile.open(src).extractall(BASE + "/working/w")
import torch
n = torch.cuda.device_count()
print("GPUs", n, flush=True)
if n >= len(PARTS):
    procs = [subprocess.Popen([sys.executable, __file__, str(k)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)})
             for g, k in enumerate(PARTS)]
    codes = [p.wait() for p in procs]
else:
    codes = [subprocess.call([sys.executable, __file__, str(k)], env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"}) for k in PARTS]
print("exit codes", codes, flush=True)
subprocess.run(["rm", "-rf", BASE + "/working/w"])
print("DONE" if all(c == 0 for c in codes) else "FAILED", flush=True)
'''


def rows_of(path: Path) -> list:
    return json.load(gzip.open(path, "rt", encoding="utf-8"))["rows"]


def build() -> None:
    SH.mkdir(parents=True, exist_ok=True)
    items = []                                           # (cost, beir, row index, question, new ids, new texts)
    for p in sorted(D100.glob("*.json.gz")):
        beir = p.name[:-len(".json.gz")]
        r100, r30 = rows_of(p), rows_of(D30 / p.name)
        assert [r["qid"] for r in r100] == [r["qid"] for r in r30], beir
        for i, (a, b) in enumerate(zip(r100, r30)):
            assert a["ids"][:len(b["ids"])] == b["ids"] or set(b["ids"]) <= set(a["ids"]), (beir, i)
            old = set(b["ids"])
            new = [(d, t) for d, t in zip(a["ids"], a["texts"]) if d not in old]
            if new:
                items.append((sum(min(len(t), 2500) for _, t in new), beir, i, a["q"], [d for d, _ in new], [t for _, t in new]))
    items.sort(key=lambda x: -x[0])
    load, parts = [0] * PARTS, [[] for _ in range(PARTS)]
    for it in items:                                     # greedy balance by text length
        k = int(np.argmin(load))
        load[k] += it[0]
        parts[k].append(it)
    meta = {k: [{"beir": b, "row": i, "ids": ids} for _, b, i, _, ids, _ in parts[k]] for k in range(PARTS)}
    (SH / "parts_meta.json").write_text(json.dumps(meta))
    print("pairs per part:", [sum(len(x[4]) for x in p) for p in parts], "total", sum(len(x[4]) for x in items))
    code = [p for t in ("inference", "training") for p in (ROOT / t / "decisionranker").rglob("*.py") if "__pycache__" not in p.parts]
    for name, (owner, ks) in KERNELS.items():
        d = SH / name
        (d / "data").mkdir(parents=True, exist_ok=True)
        (d / "kernel").mkdir(parents=True, exist_ok=True)
        with tarfile.open(d / "data" / "shards.bin", "w") as tar:
            for k in ks:
                blob = json.dumps([{"q": q, "texts": t} for _, _, _, q, _, t in parts[k]]).encode()
                ti = tarfile.TarInfo(f"part{k}.json")
                ti.size = len(blob)
                tar.addfile(ti, io.BytesIO(blob))
            for p in code:
                tar.add(p, arcname="src/" + "/".join(p.relative_to(ROOT).parts[1:]))   # the kernel reads src/decisionranker
        slug = f"wsfinal-d100-{name.lower()}"
        (d / "data" / "dataset-metadata.json").write_text(json.dumps(
            {"title": slug, "id": f"{owner}/{slug}", "licenses": [{"name": "other"}]}))
        (d / "kernel" / "score_shards.py").write_text(WORKER % {"parts": ks})
        (d / "kernel" / "kernel-metadata.json").write_text(json.dumps(
            {"id": f"{owner}/{slug}", "title": slug, "code_file": "score_shards.py", "language": "python",
             "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
             "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{owner}/{slug}"], "competition_sources": [],
             "kernel_sources": [], "model_sources": []}))
    print("built", list(KERNELS))


def merge() -> None:
    meta = json.loads((SH / "parts_meta.json").read_text())
    new = {}                                             # (beir, row) -> {doc id: (h, r)}
    for k, rows in meta.items():
        z = np.load(SH / "out" / f"part{k}.npz")
        for i, m in enumerate(rows):
            H, R = z[f"H{i}"], z[f"R{i}"]
            assert len(H) == len(m["ids"])
            new[(m["beir"], m["row"])] = {d: (H[j], R[j]) for j, d in enumerate(m["ids"])}
    (D100 / "scored").mkdir(parents=True, exist_ok=True)
    for p in sorted(D100.glob("*.json.gz")):
        beir = p.name[:-len(".json.gz")]
        r100, r30 = rows_of(p), rows_of(D30 / p.name)
        z30 = np.load(D30 / "scored" / f"{beir}.npz")
        out = {"qids": np.array([r["qid"] for r in r100])}
        for i, (a, b) in enumerate(zip(r100, r30)):
            old = {d: (z30[f"H{i}"][j], z30[f"R{i}"][j]) for j, d in enumerate(b["ids"])}
            got = {**old, **new.get((beir, i), {})}
            out[f"H{i}"] = np.stack([got[d][0] for d in a["ids"]]).astype(np.float16) if a["ids"] else np.zeros((0, 1024), np.float16)
            out[f"R{i}"] = np.array([got[d][1] for d in a["ids"]], np.float32)
        np.savez_compressed(D100 / "scored" / f"{beir}.npz", **out)
        print("merged", beir, len(r100))


if __name__ == "__main__":
    {"build": build, "merge": merge}[sys.argv[1]]()
