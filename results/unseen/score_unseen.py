"""Score the exported BM25 pools of 13 unseen BEIR collections with the frozen Ettin-400m (pinned revision):
pair vectors H (float16) and raw scores R, exactly as DecisionRanker.score does, written per collection."""
import glob, gzip, json, os, sys, time
import numpy as np
import torch

IN = os.environ.get("INPUT", "/kaggle/input")
found = glob.glob(IN + "/**/decisionranker/__init__.py", recursive=True)
if not found:                                   # the code folder arrived as decisionranker.zip
    import zipfile
    zipfile.ZipFile(glob.glob(IN + "/**/decisionranker.zip", recursive=True)[0]).extractall("/tmp/inference/decisionranker")
    found = glob.glob("/tmp/src/**/decisionranker/__init__.py", recursive=True)
src = os.path.dirname(os.path.dirname(found[0]))
sys.path.insert(0, src)
from decisionranker.config import BackboneConfig
from decisionranker.models.frozen import load_frozen

CFG = {"kind": "st-crossencoder", "fallback": "cross-encoder/ettin-reranker-400m-v1",
       "fallback_revision": "5dca36282a5d85f368d2544002513a29159b4c9e", "max_length": 512, "batch_size": 32}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
enc = load_frozen(BackboneConfig(**CFG), dev, torch.float32)
limit = int(os.environ.get("LIMIT", "0"))
files = sorted(glob.glob(IN + "/**/*.json.gz", recursive=True) + glob.glob(IN + "/**/*.json", recursive=True))
files = [f for f in files if not f.endswith("dataset-metadata.json")]
print("\n".join(sorted(glob.glob(IN + "/**/*", recursive=True))[:60]), flush=True)
print(len(files), "collections on", dev, flush=True)
for f in files:
    d = json.load(gzip.open(f, "rt", encoding="utf-8") if f.endswith(".gz") else open(f, encoding="utf-8"))
    rows = d["rows"][:limit] if limit else d["rows"]
    out, t0 = {}, time.time()
    for i, r in enumerate(rows):
        texts = r["texts"]
        order = sorted(range(len(texts)), key=lambda j: len(texts[j]))
        H = np.zeros((len(texts), 1024), np.float16)
        R = np.zeros(len(texts), np.float32)
        for s in range(0, len(order), CFG["batch_size"]):
            idx = order[s:s + CFG["batch_size"]]
            with torch.no_grad():
                h, sc = enc.score_pairs([r["q"]] * len(idx), [texts[j] for j in idx])
            H[idx] = h.float().cpu().numpy().astype(np.float16)
            R[idx] = sc.float().cpu().numpy()
        out[f"H{i}"], out[f"R{i}"] = H, R
    np.savez_compressed(os.path.join("/kaggle/working" if os.path.isdir("/kaggle/working") else ".", d["beir"] + ".npz"),
                        qids=np.array([r["qid"] for r in rows]), **out)
    print(d["beir"], len(rows), "queries", f"{time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
