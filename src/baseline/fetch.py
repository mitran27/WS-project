"""Download the external evaluation data at pinned revisions, recording each file in data/external/MANIFEST.json.

    python main.py baseline fetch beir-extra     the eight further public BEIR sets (Hugging Face, pinned commits)
    python main.py baseline fetch msmarco-full   TREC DL 2019/2020 passage ranking on the full 8.8M collection:
                                            the official BM25 top-1000 (with passage text), queries and qrels
    python main.py baseline fetch msmarco-doc    TREC DL 2019/2020 document ranking: the official top-100,
                                            queries, qrels, and the text of those documents only

Everything is read as data (parquet, TSV, gzip). MS MARCO is licensed for non-commercial research: its files
stay in data/external/ and are never published. The 8.4 GB document corpus is streamed once to keep the
~8,800 documents the TREC DL top-100 lists need, then deleted.
"""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

from baseline.datasets import EXTERNAL

MANIFEST = Path(__file__).with_name("external_manifest.json")   # pinned revisions, kept in git
MSMARCO_URL = "https://msmarco.z22.web.core.windows.net/msmarcoranking"
TREC_URL = "https://trec.nist.gov/data/deep"
BEIR_EXTRA = {   # name: (corpus commit, qrels commit), resolved 14 Dec 2026
    "fiqa": ("979c07a7cb5ccc6ca009792241fa1250b98055dd", "252958f2d646e22cab6d0c72dd3f0d5de6d0655a"), "arguana": ("9bcf8fc0320c4e3860e25b8b85fa205fcdd7078f", "ae5468c6f1c198109a8af5f0d4dc58bd18b6fea7"),
    "scidocs": ("acebceec772628c6679d76d6cff30ad517d17f4e", "735ea1048e37b1ebce14c6dc3d33a5edaf66d3dc"), "quora": ("54934c6ffc800b0928b057f047315b5d1a1d71d8", "7906857d63e4b4d41fd16c954c929c3ff3c580d9"),
    "nq": ("b7253e6c379163d024ddb1d6948152a91a2e3b46", "519acd4e48bb3e5da22b2b888ce36c614f4f2bc9"), "hotpotqa": ("a7e8bab212f5a89f9be1bc9b654aa6dfa317f32b", "b15429e9244c8ec966985d7778427c3b1543b314"),
    "fever": ("426aea4d30c65c041f093ae072e25fb5a0e64659", "64cd0e4ef9b63a88ac8e69d1133a2f649acd4745"), "climate-fever": ("d4edc15f76aef202e29b730b4d6801a7dd70df01", "ca2c7ed51cf8b40c10c23a099a27eceb3678156b"),
}


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _record(key: str, entry: dict) -> None:
    with open(MANIFEST.with_suffix(".lock"), "w") as lock:     # two fetches may run side by side
        fcntl.flock(lock, fcntl.LOCK_EX)
        m = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
        m[key] = entry
        MANIFEST.write_text(json.dumps(m, indent=2) + "\n")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _mb(path: Path) -> float:
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    return round(sum(p.stat().st_size for p in files) / 1e6, 1)


def _hf(repo: str, revision: str, dest: Path, patterns: list[str] | None = None) -> str:
    """One Hugging Face dataset repo at a commit; returns the full commit hash."""
    from huggingface_hub import HfApi, snapshot_download
    sha = HfApi().dataset_info(repo, revision=revision).sha
    snapshot_download(repo, repo_type="dataset", revision=sha, local_dir=dest, allow_patterns=patterns)
    _record(repo, {"revision": sha, "path": str(dest.relative_to(EXTERNAL.parents[1])), "mb": _mb(dest)})
    return sha


def _corpus_sha(repo: str, revision: str) -> str:
    from huggingface_hub import HfApi
    info = HfApi().dataset_info(repo, revision=revision, files_metadata=True)
    return next(s.lfs.sha256 for s in info.siblings if s.rfilename.startswith("corpus/"))


def beir_extra() -> None:
    for name, (rev, qrev) in BEIR_EXTRA.items():
        root = EXTERNAL / "beir" / name
        if (root / "qrels" / "test.tsv").exists() and any((root / "data" / "queries").glob("*.parquet")):
            _log(f"[{name}] present")
            continue
        patterns = None
        if name == "climate-fever":            # BEIR's Climate-FEVER corpus is FEVER's: identical file, one copy
            if _corpus_sha("BeIR/climate-fever", rev) == _corpus_sha("BeIR/fever", BEIR_EXTRA["fever"][0]):
                patterns = ["README.md", "queries/*"]
        _log(f"[{name}] downloading")
        _hf(f"BeIR/{name}", rev, root / "data", patterns)
        if patterns:
            (root / "data" / "corpus").symlink_to(EXTERNAL / "beir" / "fever" / "data" / "corpus")
        _hf(f"BeIR/{name}-qrels", qrev, root / "qrels", ["README.md", "test.tsv"])
        _log(f"[{name}] done ({_mb(root)} MB)")


def _url(url: str, dest: Path, keep: bool = True) -> Path:
    """Download (resuming) and record the file's checksum.

    Each attempt continues from the bytes already on disk; a connection that stalls (under 50 KB/s for a
    minute) is dropped and resumed. curl's own --retry is not used: it discards a failed attempt's bytes.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_name(dest.name + ".partial")
        for attempt in range(60):
            r = subprocess.run(["curl", "-sSfL", "--connect-timeout", "30", "--speed-limit", "50000",
                                "--speed-time", "60", "-C", "-", "-o", str(tmp), url])
            if r.returncode == 0:
                break
            time.sleep(min(60, 5 * (attempt + 1)))
        else:
            raise SystemExit(f"download failed: {url}")
        tmp.replace(dest)
    if keep:
        _record(f"url:{url.rsplit('/', 1)[-1]}", {"url": url, "sha256": _sha256(dest),
                                                  "path": str(dest.relative_to(EXTERNAL.parents[1])), "mb": _mb(dest)})
    return dest


def msmarco_full() -> None:
    root = EXTERNAL / "msmarco-full"
    for year in (2019, 2020):
        _url(f"{MSMARCO_URL}/msmarco-passagetest{year}-top1000.tsv.gz", root / f"msmarco-passagetest{year}-top1000.tsv.gz")
        _url(f"{MSMARCO_URL}/msmarco-test{year}-queries.tsv.gz", root / f"msmarco-test{year}-queries.tsv.gz")
        _url(f"{TREC_URL}/{year}qrels-pass.txt", root / f"{year}qrels-pass.txt")
    _log(f"[msmarco-full] {_mb(root)} MB in {root}")


def msmarco_doc() -> None:
    root = EXTERNAL / "msmarco-doc"
    need: set[str] = set()
    for year in (2019, 2020):
        _url(f"{MSMARCO_URL}/msmarco-doctest{year}-top100.gz", root / f"msmarco-doctest{year}-top100.gz")
        _url(f"{MSMARCO_URL}/msmarco-test{year}-queries.tsv.gz", root / f"msmarco-test{year}-queries.tsv.gz")
        qrels = _url(f"{TREC_URL}/{year}qrels-docs.txt", root / f"{year}qrels-docs.txt")
        judged = {line.split()[0] for line in qrels.read_text().splitlines() if line.strip()}
        with gzip.open(root / f"msmarco-doctest{year}-top100.gz", "rt") as f:
            need |= {p[2] for p in (line.split() for line in f) if p and p[0] in judged}
    out = root / "docs.tsv"
    if out.exists():
        _log(f"[msmarco-doc] {out} present")
        return
    big = _url(f"{MSMARCO_URL}/msmarco-docs.tsv.gz", root / "msmarco-docs.tsv.gz", keep=False)
    _log(f"[msmarco-doc] keeping {len(need):,} documents from {big.name}")
    found = 0
    tmp = out.with_suffix(".partial")
    with gzip.open(big, "rt", encoding="utf-8") as f, open(tmp, "w", encoding="utf-8") as g:
        for line in f:                      # docid \t url \t title \t body
            tab = line.find("\t")
            if line[:tab] in need:
                parts = line.rstrip("\n").split("\t")
                parts += [""] * (4 - len(parts))
                g.write(f"{parts[0]}\t{' '.join((parts[2] + ' ' + parts[3]).split())}\n")   # title + body
                found += 1
    tmp.replace(out)
    _record("url:msmarco-docs.tsv.gz", {"url": f"{MSMARCO_URL}/msmarco-docs.tsv.gz", "sha256": _sha256(big),
                                        "path": "(streamed; only the documents in data/external/msmarco-doc/docs.tsv kept)",
                                        "mb": _mb(big)})
    big.unlink()
    _log(f"[msmarco-doc] wrote {found:,} of {len(need):,} documents to {out}")
    if found != len(need):
        raise SystemExit(f"{len(need) - found} documents missing from the corpus")


SOURCES = {"beir-extra": beir_extra, "msmarco-full": msmarco_full, "msmarco-doc": msmarco_doc}


def fetch(names: list[str]) -> None:
    for n in names:
        SOURCES[n]()
