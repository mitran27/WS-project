"""DecisionRanker, a local answer-engine web page (paper Section 5.8, Appendix E); its demo collection is a fictional help centre.

    python main.py serve                   # then open http://127.0.0.1:8000
    python main.py serve --port 8080
    python main.py serve --replay          # no model needed: replays the recorded answers to the 24 labelled questions
    python main.py serve --record          # (with the model) rewrite those recordings, app/replay.json

Each question is scored against all 56 articles by the frozen reranker on the CPU (the help centre is small, so there is
no first stage). The head then turns the scores into calibrated probabilities and the decision. The order stays the
reranker's, the answer is the top k with the highest expected F1, and k = 0 passes the question to a person. At start-up
the offset is refitted on the 14 labelled calibration questions, as in the paper; a switch on the page shows the TREC DL
offset instead. The 24 labelled questions are scored once and cached in work/answer_engine/scores.npz, which took
about 5 minutes on a fresh clone. A new question takes a few seconds and is kept in memory while the server runs.

A second mode, web passages, answers from BM25's top 100 over the course corpus (data/collection_subset.tsv and its
index in work/index, loaded on first use; about 10 s a question) with the released TREC DL offset. Web results often
repeat a passage, so this mode has the diversify switch: off, repeats are flagged; on, each is swapped for the next
distinct candidate (DecisionRanker's diversify=True; results in results/diversity). The passages are shown on this computer only.
Three more tabs search public collections, each with its own offset refitted at start-up on 14 labelled queries
(app/domains.py): Science (SciFact), Health (NFCorpus) and Finance (FiQA), BM25's top 30 each, using the Part I
indexes; a collection whose files are missing is left out.
Replay mode serves the same page from app/replay.json: the responses the live model gave to the 24 labelled questions,
recorded with --record. The page says it is a replay and answers only those questions. It needs neither the weights nor
the reranker, so the page can be seen on any computer; the paper's screenshots come from the live model.
Only the standard library serves the page; nothing is sent anywhere.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

KMAX = 10           # = decisionranker.model.KMAX; the model and torch load only in live mode

MAXQ = 300          # longest question accepted, in characters
KEEP = 512          # new questions kept in memory
WEB_KEEP = 64       # web questions kept in memory (100 pair vectors each)
DEPTH = 100         # BM25 candidates per web question
REPLAY = Path(__file__).with_name("replay.json")


def norm(q: str) -> str:
    return " ".join(q.split())


class Engine:
    """DecisionRanker v1 with the help centre; one lock serialises the model."""

    def __init__(self) -> None:
        import torch

        from decisionranker.model import KMAX as K, DecisionRanker
        assert K == KMAX
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        from decisionranker.app.answer_engine import labels, load, score_all
        self.kb = load()
        self.ids = [a["id"] for a in self.kb["articles"]]
        self.texts = [f'{a["title"]}. {a["text"]}' for a in self.kb["articles"]]
        self.articles = {a["id"]: a for a in self.kb["articles"]}
        self.m = DecisionRanker.load()
        labelled = self.kb["calibration"] + self.kb["heldout"]
        print(f"scoring the {len(labelled)} labelled questions (cached after the first start) ...", file=sys.stderr)
        scores = score_all(self.m, self.kb)
        trec = self.m.offset
        pools = [(*scores[x["q"]], labels(self.kb, x["relevant"])) for x in self.kb["calibration"]]
        hc = self.m.recalibrate(pools, f"Quillfoot help centre ({len(pools)} labelled queries)")
        self.m.offset = trec
        self.offsets = {"help_centre": hc, "trec_dl": trec}
        self.cache = OrderedDict((norm(q), s) for q, s in scores.items())      # exact text -> (H, R)
        self.fixed = len(self.cache)                                           # the labelled ones are never evicted
        self.gold = {norm(x["q"]).casefold(): (x["relevant"], split)
                     for split in ("calibration", "heldout") for x in self.kb[split]}
        self.lock = threading.Lock()
        self.search, self.web_cache = None, OrderedDict()
        print("loading the frozen reranker ...", file=sys.stderr)
        self.m.score("warm up", self.texts[:2])
        from decisionranker.app.domains import all_domains
        self.domains, self.dom_offsets, self.dom_cache = {}, {}, OrderedDict()
        for d in all_domains():
            if d.missing():
                print(f"  {d.name}: left out (missing {d.missing()[0]})", file=sys.stderr)
                continue
            d.load()
            cal = d.pools(self.m, d.calibration, "calibration")
            self.dom_offsets[d.key] = self.m.recalibrate([(H, R, y) for _, H, R, y in cal], f"{d.name} ({len(cal)} labelled queries)")
            self.m.offset = trec
            self.domains[d.key] = d
            print(f"  {d.name}: offset {self.dom_offsets[d.key]:.2f} (refitted on {len(cal)} labelled queries)", file=sys.stderr)

    def config(self) -> dict:
        return {"offsets": self.offsets, "articles": len(self.ids), "corpus": self.kb["name"],
                "heldout": [x["q"] for x in self.kb["heldout"]],
                "calibration": [x["q"] for x in self.kb["calibration"]],
                "model": f'{self.m.info["name"]} {self.m.info["version"]}', "web_depth": DEPTH,
                "domains": {k: {"name": d.name, "beir": d.beir, "unit": d.unit, "blurb": d.blurb, "size": d.size,
                                "depth": d.depth, "offset": self.dom_offsets[k], "calibration": len(d.calibration),
                                "examples": [x["q"] for x in d.heldout[:6]]} for k, d in self.domains.items()}}

    def pairs(self, q: str) -> tuple:
        with self.lock:
            if q in self.cache:
                return self.cache[q], 0.0
            t0 = time.perf_counter()
            s = self.m.score(q, self.texts)
            ms = 1000 * (time.perf_counter() - t0)
            self.cache[q] = s
            while len(self.cache) > self.fixed + KEEP:
                k = next(k for i, k in enumerate(self.cache) if i >= self.fixed)
                del self.cache[k]
            return s, ms

    def answer(self, q: str) -> dict:
        from decisionranker.app.answer_engine import full, score_decision
        (H, R), ms = self.pairs(q)
        with self.lock:
            outs = {name: full(self.m, self.kb, H, R, off, self.texts) for name, off in self.offsets.items()}
        rel, split = self.gold.get(q.casefold(), (None, None))
        top = outs["help_centre"]["ranking"][:KMAX]
        assert [r["id"] for r in top] == [r["id"] for r in outs["trec_dl"]["ranking"][:KMAX]]   # offsets keep the order
        arts = [{"rank": r["rank"], "id": r["id"], "title": self.articles[r["id"]]["title"],
                 "text": self.articles[r["id"]]["text"], "score": r["score"]} for r in top]
        dec = {}
        for name, o in outs.items():
            p = {r["id"]: r["p_relevant"] for r in o["ranking"]}
            dec[name] = {"k": o["return_count"], "answerability": o["answerability"],
                         "expected_count": o["expected_count"], "expected_f1": o["expected_f1"],
                         "f1_curve": o["f1_curve"], "p": [p[a["id"]] for a in arts], "head_ms": o["head_ms"],
                         "answer_margin": o["answer_margin"], "near_duplicates": o["near_duplicates"]}
            if rel is not None:
                dec[name]["f1"] = score_decision(o, rel)["f1"]
        k = dec["help_centre"]["k"]
        print(f'  k = {k}  {"cached" if not ms else f"{ms / 1000:.1f} s"}  {q}', file=sys.stderr)
        return {"q": q, "articles": arts, "decisions": dec, "reranker_ms": round(ms),
                "gold": None if rel is None else {"split": split, "relevant": rel}}


    def web(self, q: str, diversify: bool) -> dict:
        """Web passages: BM25 top 100 over the course corpus, the TREC DL offset, optionally diversified."""
        with self.lock:
            ms = 0.0
            if q not in self.web_cache:
                t0 = time.perf_counter()
                if self.search is None:
                    from decisionranker.cli import DEFAULT_CONFIG
                    from decisionranker.config import load_config
                    from decisionranker.model import Search
                    cfg = load_config(DEFAULT_CONFIG, [])
                    if not (cfg.index_dir.exists() and cfg.data.collection.exists()):
                        raise FileNotFoundError("web passages need the course corpus and its BM25 index "
                                                f"({cfg.data.collection}, {cfg.index_dir}); see the README")
                    self.search = Search(cfg, self.m)
                ids = [pid for pid, _ in self.search.index.search(q, DEPTH)]
                texts = self.search.texts(ids)
                H, R = self.m.score(q, texts) if ids else (None, None)
                ms = 1000 * (time.perf_counter() - t0)
                self.web_cache[q] = (ids, texts, H, R)
                while len(self.web_cache) > WEB_KEEP:
                    self.web_cache.popitem(last=False)
            ids, texts, H, R = self.web_cache[q]
            assert self.m.offset == self.offsets["trec_dl"]
            o = self.m.decide(H, R, ids, q, texts=texts, diversify=diversify) if ids else self.m.decide(H, R, [], q)
        text = dict(zip(ids, texts))
        show = [r for r in o["ranking"] if r["rank"] <= KMAX + 5 or r["id"] in o["returned"]]
        k = o["return_count"]
        dec = {"k": k, "answerability": o["answerability"], "expected_count": o["expected_count"],
               "expected_f1": o["expected_f1"], "expected_f1_original": o["expected_f1_by_k"][k],
               "f1_curve": o["expected_f1_by_k"], "answer_margin": o["answer_margin"], "returned": o["returned"],
               "near_duplicates": o.get("near_duplicates", []), "diversified": o.get("diversified"),
               "head_ms": o.get("head_ms", 0.0)}
        print(f'  web k = {k}{" diversified" if diversify else ""}  {f"{ms / 1000:.1f} s" if ms else "cached"}  {q}',
              file=sys.stderr)
        return {"q": q, "candidates": len(ids), "diversify": diversify, "reranker_ms": round(ms), "decision": dec,
                "passages": [{"rank": r["rank"], "id": r["id"], "text": text[r["id"]], "score": r["score"],
                              "p": r["p_relevant"]} for r in show]}


    def collection(self, key: str, q: str, quiet: bool = False) -> dict:
        """A public collection: BM25 top 30, the frozen reranker, the collection's refitted offset."""
        if key not in self.domains:
            raise LookupError(f"no collection {key!r} on this server")
        d, ms = self.domains[key], 0.0
        with self.lock:
            if (key, q) not in self.dom_cache:
                t0 = time.perf_counter()
                ids, texts = d.candidates(q)
                H, R = self.m.score(q, texts) if ids else (None, None)
                ms = 1000 * (time.perf_counter() - t0)
                self.dom_cache[(key, q)] = (ids, texts, H, R)
                while len(self.dom_cache) > WEB_KEEP:
                    self.dom_cache.popitem(last=False)
            ids, texts, H, R = self.dom_cache[(key, q)]
            outs = {}
            for name, off in (("collection", self.dom_offsets[key]), ("trec_dl", self.offsets["trec_dl"])):
                self.m.offset = off
                outs[name] = self.m.decide(H, R, ids, q, texts=texts) if ids else self.m.decide(H, R, [], q)
            self.m.offset = self.offsets["trec_dl"]
        o, text = outs["collection"], dict(zip(ids, texts))
        rel, split = d.gold.get(q.casefold(), (None, None))
        inpool = None if rel is None else sorted(set(rel) & set(ids))
        k = o["return_count"]
        dec = {"k": k, "answerability": o["answerability"], "expected_count": o["expected_count"],
               "expected_f1": o["expected_f1"], "f1_curve": o["expected_f1_by_k"], "answer_margin": o["answer_margin"],
               "returned": o["returned"], "near_duplicates": o.get("near_duplicates", []), "head_ms": o.get("head_ms", 0.0),
               "trec_k": outs["trec_dl"]["return_count"], "trec_answerability": outs["trec_dl"]["answerability"]}
        if inpool is not None:
            ret, R_ = set(o["returned"]), set(inpool)
            dec["f1"] = 1.0 if not ret and not R_ else 0.0 if not ret or not R_ else 2 * len(ret & R_) / (len(ret) + len(R_))
        show = [r for r in o["ranking"] if r["rank"] <= KMAX + 5 or r["id"] in o["returned"]]
        passages = []
        for r in show:
            title, body = d.shown(r["id"], text[r["id"]])
            passages.append({"rank": r["rank"], "id": r["id"], "title": title, "text": body, "score": r["score"],
                             "p": r["p_relevant"], "gold": inpool is not None and r["id"] in inpool})
        if quiet:                                                              # for search_all: every candidate
            allc = []
            for r in o["ranking"]:
                title, body = d.shown(r["id"], text[r["id"]])
                allc.append({"id": r["id"], "title": title, "text": body, "score": r["score"], "p": r["p_relevant"]})
            return {"candidates": len(ids), "decision": dec, "all": allc}
        print(f'  {key} k = {k}  {f"{ms / 1000:.1f} s" if ms else "cached"}  {q}', file=sys.stderr)
        return {"q": q, "domain": key, "candidates": len(ids), "reranker_ms": round(ms), "decision": dec,
                "passages": passages, "gold": None if rel is None else {"split": split, "relevant_in_pool": inpool}}


    def search_all(self, q: str) -> dict:
        """One search box over every collection: the help centre (all 56 articles) and BM25's top 30 of each public
        collection. Each candidate gets its probability from its own collection's decision (the released head, that
        collection's refitted offset); the merged list keeps the frozen reranker's order (one reranker, comparable
        scores), and one expected-F1 cutoff over it decides where the answer list ends (0 = no answer)."""
        import numpy as np

        from decisionranker.decision import expected_f1_curve
        t0 = time.perf_counter()
        (H, R), _ = self.pairs(q)
        with self.lock:
            self.m.offset = self.offsets["help_centre"]
            o = self.m.decide(H, R, self.ids, q)
            self.m.offset = self.offsets["trec_dl"]
        items = [{"source": "help", "id": r["id"], "title": self.articles[r["id"]]["title"],
                  "text": self.articles[r["id"]]["text"], "score": r["score"], "p": r["p_relevant"]} for r in o["ranking"]]
        sources = {"help": {"name": "Help centre", "offset": self.offsets["help_centre"],
                            "answerability": o["answerability"], "candidates": len(self.ids)}}
        head_ms = o.get("head_ms", 0.0)
        for key, d in self.domains.items():
            r = self.collection(key, q, quiet=True)
            sources[key] = {"name": d.name, "offset": self.dom_offsets[key],
                            "answerability": r["decision"]["answerability"], "candidates": r["candidates"]}
            head_ms += r["decision"]["head_ms"]
            items += [dict(x, source=key) for x in r["all"]]
        items.sort(key=lambda x: (-x["score"], x["source"], x["id"]))
        p = np.array([x["p"] for x in items])
        curve = expected_f1_curve(p, max_k=KMAX)
        k = int(np.argmax(curve))
        gold, f1 = None, None
        g = self.gold.get(q.casefold())
        if g is not None:
            gold = {"source": "help", "relevant": g[0], "split": g[1]}
        else:
            for key, d in self.domains.items():
                g = d.gold.get(q.casefold())
                if g is not None:
                    inpool = sorted({x["id"] for x in items if x["source"] == key} & set(g[0]))
                    gold = {"source": key, "relevant": inpool, "split": g[1]}
                    break
        for x in items:
            x["gold"] = gold is not None and x["source"] == gold["source"] and x["id"] in gold["relevant"]
        if gold is not None:
            rel = {(gold["source"], i) for i in gold["relevant"]}
            ret = {(x["source"], x["id"]) for x in items[:k]}
            f1 = 1.0 if not ret and not rel else 0.0 if not ret or not rel else 2 * len(ret & rel) / (len(ret) + len(rel))
        ms = 1000 * (time.perf_counter() - t0)
        dec = {"k": k, "answerability": float(1 - np.prod(1 - p)), "expected_count": float(p.sum()),
               "f1_curve": [float(v) for v in curve], "answer_margin": float(curve[1:].max() - curve[0]),
               "head_ms": head_ms, "f1": f1}
        print(f"  all k = {k}  {ms / 1000:.1f} s  {q}", file=sys.stderr)
        return {"q": q, "candidates": len(items), "decision": dec, "reranker_ms": round(ms), "sources": sources,
                "gold": gold, "passages": [dict(x, rank=i + 1) for i, x in enumerate(items[:max(k, KMAX) + 5])]}

class Replay:
    """The recorded answers of the live engine (--record); no model, no reranker, no web passages."""

    def __init__(self, path: Path = REPLAY) -> None:
        rec = json.loads(path.read_text())
        self.cfg, self.answers = rec["config"], {norm(q).casefold(): a for q, a in rec["answers"].items()}

    def config(self) -> dict:
        return {**self.cfg, "replay": True}

    def answer(self, q: str) -> dict:
        if q.casefold() not in self.answers:
            raise LookupError("replay mode answers only the 24 labelled questions shown above; "
                              "run `python main.py serve` without --replay for live answers")
        print(f"  replay  {q}", file=sys.stderr)
        return self.answers[q.casefold()]

    def web(self, q: str, diversify: bool) -> dict:
        raise LookupError("web passages need the live model; run `python main.py serve` without --replay")

    def search_all(self, q: str) -> dict:
        raise LookupError("searching every collection needs the live model; run `python main.py serve` without --replay")

    def collection(self, key: str, q: str) -> dict:
        raise LookupError("the public collections need the live model; run `python main.py serve` without --replay")


def record(engine: Engine, path: Path = REPLAY) -> None:
    """Ask the live engine every labelled question and store its exact responses for --replay."""
    qs = [x["q"] for split in ("heldout", "calibration") for x in engine.kb[split]]
    rec = {"config": engine.config(), "answers": {q: engine.answer(norm(q)) for q in qs}}
    for a in rec["answers"].values():
        a["reranker_ms"] = 0                                                   # scores were cached; times are not replayed
    path.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"recorded {len(qs)} answers in {path}", file=sys.stderr)


def handler(engine, page: bytes):
    class Handler(BaseHTTPRequestHandler):
        server_version = "DecisionRankerDemo/1.0"

        def send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def json(self, code: int, obj: dict) -> None:
            self.send(code, json.dumps(obj).encode(), "application/json; charset=utf-8")

        def do_GET(self) -> None:
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                return self.send(200, page, "text/html; charset=utf-8")
            if u.path in ("/api/ask", "/api/web", "/api/col", "/api/search"):
                args = parse_qs(u.query)
                q = norm(args.get("q", [""])[0])
                if not q:
                    return self.json(400, {"error": "Type a question first."})
                if len(q) > MAXQ:
                    return self.json(400, {"error": f"Questions are limited to {MAXQ} characters."})
                try:
                    if u.path == "/api/web":
                        return self.json(200, engine.web(q, args.get("diversify", ["0"])[0] == "1"))
                    if u.path == "/api/search":
                        return self.json(200, engine.search_all(q))
                    if u.path == "/api/col":
                        return self.json(200, engine.collection(args.get("d", [""])[0], q))
                    return self.json(200, engine.answer(q))
                except LookupError as ex:
                    return self.json(404, {"error": str(ex).strip("'\"")})
                except Exception as ex:                                        # shown on the page, server keeps going
                    return self.json(500, {"error": f"{type(ex).__name__}: {ex}"})
            if u.path == "/favicon.ico":
                return self.send(204, b"", "image/x-icon")
            self.json(404, {"error": "not found"})

        def log_message(self, fmt, *args) -> None:                             # Engine.answer logs each question
            pass
    return Handler


def main(argv: list | None = None) -> None:
    ap = argparse.ArgumentParser(prog="main.py serve", description="The answer engine of the paper (Section 5.8) on a local web page.")
    ap.add_argument("--host", default="127.0.0.1", help="interface to listen on (default: this computer only)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--replay", action="store_true", help="serve the recorded answers (app/replay.json); no model needed")
    ap.add_argument("--record", action="store_true", help="rewrite app/replay.json from the live model, then exit")
    a = ap.parse_args(argv)
    if a.record:
        return record(Engine())
    engine = Replay() if a.replay else Engine()
    cfg = json.dumps(engine.config()).replace("</", "<\\/")
    server = ThreadingHTTPServer((a.host, a.port), handler(engine, PAGE.replace("__CONFIG__", cfg).encode()))
    kind = "replay of recorded answers" if a.replay else "live model"
    print(f"\nDecisionRanker answer engine ({kind}): http://{a.host}:{a.port}   (Ctrl-C stops it)\n", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DecisionRanker · Answer engine</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 20 20'%3E%3Ccircle cx='10' cy='10' r='9' fill='%230f766e'/%3E%3Cpath d='M6 13 L10 5 L14 13' stroke='white' stroke-width='2' fill='none' stroke-linecap='round'/%3E%3C/svg%3E">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap">
<style>
:root { --teal: #0f766e; --teal-d: #0f5e57; --teal-l: #e2f4f1; --ink: #12363a; --fg: #1f2933; --mut: #4b5763;
        --mut2: #66727f; --faint: #98a2ad; --line: #e6e9ed; --bg: #f4f6f8; --amber: #b45309; --amber-d: #7a3a06 }
* { box-sizing: border-box }
[hidden] { display: none !important }
body { margin: 0; background: var(--bg); color: var(--fg); font: 15px/1.45 Inter, "Helvetica Neue", Arial, sans-serif }
button { font: inherit }
.top { background: #fff; border-bottom: 1px solid var(--line); position: sticky; top: 0; z-index: 5 }
.top .in, .wrap { max-width: 1120px; margin: 0 auto; padding-left: max(16px, env(safe-area-inset-left, 0px));
                  padding-right: max(16px, env(safe-area-inset-right, 0px)) }
.top .in { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 18px; padding-block: 12px }
.logo { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 18px; color: var(--teal-d);
        white-space: nowrap }
.logo span { color: var(--mut2); font-weight: 500 }
form.search { flex: 1; min-width: 240px; display: flex; border: 1.5px solid var(--teal); border-radius: 9px;
              overflow: hidden; background: #fff }
form.search:focus-within { box-shadow: 0 0 0 3px rgba(15, 118, 110, .2) }
form.search input { flex: 1; min-width: 0; border: 0; outline: 0; padding: 10px 14px; font: inherit; font-size: 16px }
form.search button { border: 0; background: var(--teal); color: #fff; font-weight: 600; padding: 0 22px; cursor: pointer }
.demo { font-size: 12.5px; color: var(--mut2); padding-block: 0 10px }
.wrap { padding-block: 16px 40px }
.try { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; margin-bottom: 8px }
.label { font-size: 11px; letter-spacing: .06em; text-transform: uppercase; color: var(--mut2); font-weight: 600 }
.try .label { margin-right: 4px }
.chip { border: 1px solid #d5dae1; background: #fff; border-radius: 16px; padding: 4px 11px; font-size: 13px;
        color: var(--ink); cursor: pointer }
.chip:hover, .chip:focus-visible { border-color: var(--teal); color: var(--teal-d) }
details.more { margin-bottom: 14px; font-size: 13px; color: var(--mut) }
details.more summary { cursor: pointer; color: var(--mut2) }
details.more .try { margin-top: 8px }
.grid { display: grid; grid-template-columns: minmax(0, 1fr) 320px; gap: 18px; align-items: start }
@media (max-width: 880px) { .grid { grid-template-columns: minmax(0, 1fr) } }
.card { background: #fff; border: 1px solid #dfe4e9; border-radius: 12px; padding: 16px 18px; min-width: 0 }
.banner { display: flex; gap: 10px; align-items: flex-start; border-radius: 9px; padding: 10px 13px; margin-bottom: 8px }
.banner.ok { background: #eefaf8; border: 1px solid #9fd8d0 }
.banner.hand { background: #fff6e8; border: 1px solid #f0b257 }
.banner b { font-size: 16px; display: block; color: var(--ink) }
.banner.hand b { color: var(--amber-d) }
.banner small { color: var(--mut); font-size: 13px; display: block }
.icon { width: 24px; height: 24px; border-radius: 50%; flex: none; display: flex; align-items: center;
        justify-content: center; color: #fff; font-weight: 700; font-size: 14px; margin-top: 1px }
.ok .icon { background: var(--teal) }
.hand .icon { background: var(--amber) }
.btn2 { margin-top: 8px; border: 0; background: var(--amber); color: #fff; font-weight: 600; font-size: 13px;
        padding: 6px 14px; border-radius: 7px; cursor: pointer }
.hint { font-size: 12.5px; color: var(--amber-d); margin-top: 6px }
.answer { border-left: 3px solid var(--teal); background: #fbfdfd; padding: 10px 14px; border-radius: 0 9px 9px 0;
          margin: 4px 0 8px }
.answer .t { display: flex; justify-content: space-between; gap: 12px; align-items: baseline }
.answer h2 { margin: 0; font-size: 17px; color: var(--ink) }
.answer p { margin: 5px 0 0; color: #33404c }
.pchip { font-size: 12.5px; font-weight: 700; color: var(--teal-d); background: var(--teal-l); border-radius: 10px;
         padding: 1px 9px; white-space: nowrap }
.item { display: grid; grid-template-columns: 22px minmax(0, 1fr) 88px; gap: 10px; padding: 9px 2px;
        border-bottom: 1px solid #eef0f3; align-items: start }
.rank { font-size: 12px; color: var(--mut2); font-weight: 600; padding-top: 2px }
.title { font-weight: 600; color: var(--ink) }
.meta { margin-top: 3px; line-height: 1.2 }
.kid { font: 500 11px ui-monospace, Menlo, monospace; color: var(--faint); white-space: nowrap }
.rep { font-size: 11px; font-weight: 600; color: #8a4b08; background: #fdf0dc; border-radius: 8px; padding: 0 7px;
       margin-left: 6px; white-space: nowrap }
.gold { font-size: 11px; font-weight: 600; color: var(--teal-d); background: var(--teal-l); border-radius: 8px;
        padding: 0 7px; margin-left: 6px; white-space: nowrap }
.text { font-size: 13.5px; color: var(--mut) }
.muted .text { display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden }
.prob { text-align: right; font-size: 11.5px; color: var(--mut) }
.prob b { display: block; font-size: 15px; color: var(--ink); font-variant-numeric: tabular-nums }
.track { height: 5px; background: #e3e7eb; border-radius: 3px; margin-top: 3px; overflow: hidden }
.fill { height: 100%; background: var(--teal); border-radius: 3px }
@media (max-width: 520px) { .item { grid-template-columns: 16px minmax(0, 1fr) 62px; gap: 8px } }
.muted .title, .muted .prob b, .muted .rank { color: var(--faint) }
.muted .text { color: #a3acb5 }
.muted .fill { background: #a9b4be }
.cut { display: flex; align-items: center; gap: 8px; margin: 14px 0 2px; color: #8a4b08; font-size: 12.5px;
       font-weight: 600; text-align: center }
.cut:before, .cut:after { content: ""; flex: 1; min-width: 16px; border-top: 1.5px dashed #c98a2b }
details.rest summary { cursor: pointer; font-size: 12.5px; color: var(--mut2); padding: 8px 2px }
.side h3 { margin: 0; font-size: 13px; letter-spacing: .06em; text-transform: uppercase; color: var(--mut2) }
.side .sub { margin: 2px 0 10px; font-size: 12.5px; color: var(--mut2) }
.seg { display: grid; grid-template-columns: 1fr 1fr; border: 1px solid #cfd5dc; border-radius: 8px; overflow: hidden;
       margin-bottom: 4px }
.seg button { border: 0; background: #fff; padding: 6px 4px; font-size: 13px; font-weight: 600; color: var(--mut);
              cursor: pointer; line-height: 1.2 }
.seg button small { display: block; font-weight: 500; font-size: 11.5px; color: var(--mut2) }
.seg button[aria-pressed="true"] { background: var(--teal); color: #fff }
.seg button[aria-pressed="true"] small { color: #d6efeb }
.stat { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; padding: 7px 0;
        border-bottom: 1px solid #e3e7eb }
.stat .v { font-size: 20px; font-weight: 700; color: var(--ink); font-variant-numeric: tabular-nums; white-space: nowrap }
.stat .l { font-size: 13px; color: var(--mut) }
.stat .l i { font-style: normal; color: #7b8691; font-size: 11.5px; display: block }
.chart { margin-top: 10px }
.chart svg { display: block; width: 100%; height: auto }
.note { font-size: 12.5px; color: var(--mut); margin: 8px 0 0 }
.note b { color: var(--ink) }
.cmp { margin: 12px 0 4px } .cmp table { width: 100%; border-collapse: collapse; font-size: 13px }
.cmp th, .cmp td { text-align: right; padding: 3px 4px; border-bottom: 1px solid #e1e5e9 } .cmp th:first-child, .cmp td:first-child { text-align: left }
.cmp th { font-weight: 600; color: #485d75 } .cmp tr.dr td { font-weight: 700; color: #0f766e; background: #ecfdf5 }
.goldbox { margin-top: 10px; background: #f6f8f9; border: 1px solid #e1e5e9; border-radius: 8px; padding: 8px 11px;
           font-size: 12.5px; color: var(--mut) }
.goldbox b { color: var(--ink) }
.foot { font-size: 11.5px; color: #7b8691; margin-top: 10px }
.how { margin: 0; padding-left: 18px; color: var(--mut) }
.how li { margin: 4px 0 }
.how b { color: var(--ink) }
.wait { display: flex; gap: 12px; align-items: center; color: var(--mut) }
.spin { width: 20px; height: 20px; border: 3px solid #cfe7e3; border-top-color: var(--teal); border-radius: 50%;
        animation: spin .8s linear infinite; flex: none }
@keyframes spin { to { transform: rotate(360deg) } }
.err { color: #9b1c1c }
.tabs { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px }
.tabs button { border: 1px solid #cfd5dc; background: #fff; border-radius: 8px; padding: 6px 12px; font-size: 13.5px;
               font-weight: 600; color: var(--mut); cursor: pointer }
.tabs button small { font-weight: 500; color: var(--mut2); margin-left: 5px }
.tabs button[aria-pressed="true"] { background: var(--teal); border-color: var(--teal); color: #fff }
.tabs button[aria-pressed="true"] small { color: #d6efeb }
.ptext { font-size: 14px; color: var(--fg) }
.muted .ptext { color: #a3acb5; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden }
.swin { font-size: 11px; font-weight: 600; color: var(--teal-d); background: var(--teal-l); border-radius: 8px;
        padding: 0 7px; margin-left: 6px; white-space: nowrap }
footer { font-size: 12px; color: var(--mut2); margin-top: 18px }
.demo.replay { color: var(--amber-d); font-weight: 600 }
</style>
</head>
<body>
<header class="top">
  <div class="in">
    <div class="logo"><svg width="22" height="22" viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="9" fill="#0f766e"/><path d="M6 13 L10 5 L14 13" stroke="#fff" stroke-width="2" fill="none" stroke-linecap="round"/></svg>DecisionRanker <span>Answer engine</span></div>
    <form class="search" id="f" role="search"><input id="q" name="q" maxlength="300" autocomplete="off"
      placeholder="Ask a question, e.g. how long does a full charge take" aria-label="Your question"><button>Ask</button></form>
  </div>
  <div class="in demo" id="demo"></div>
</header>
<div class="wrap">
  <div class="tabs" id="tabs" role="group" aria-label="What to search"></div>
  <div id="helpex">
    <div class="try" id="heldout"><span class="label">Held-out questions</span></div>
    <details class="more"><summary>The 14 calibration questions (these fitted the help-centre offset)</summary>
      <div class="try" id="calib"></div></details>
  </div>
  <div class="try" id="webex" hidden><span class="label">Try</span></div>
  <div class="grid">
    <section class="card" id="answer" aria-live="polite"></section>
    <aside class="card side" id="signals"></aside>
  </div>
  <footer id="foot"></footer>
</div>
<script>
const C = __CONFIG__;
const NAMES = {help_centre: "help-centre", trec_dl: "TREC DL"};
const params = new URLSearchParams(location.search);
let cur = null, cal = params.get("offset") === "trec_dl" ? "trec_dl" : "help_centre", seq = 0;
const DOM = C.domains || {}, isDom = m => Object.prototype.hasOwnProperty.call(DOM, m);
const pm = params.get("mode");
let mode = pm === "web" || pm === "help" || isDom(pm) ? pm : "all";
let div = params.get("diversify") === "1";
const WEBQ = ["how much does a dental implant cost", "define photosynthesis",
              "what is the population of new york city", "what is a corporation"];
const $ = s => document.querySelector(s);
function remember(q) {
  const u = new URLSearchParams();
  if (q) u.set("q", q);
  if (mode === "web") { u.set("mode", "web"); if (div) u.set("diversify", "1"); }
  else if (mode !== "all") u.set("mode", mode);
  else if (cal === "trec_dl") u.set("offset", "trec_dl");
  history.replaceState(null, "", "?" + u.toString());
}

function el(tag, attrs, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false)
    n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return n;
}
const pct = p => p < 0.005 ? "<1%" : p > 0.995 ? ">99%" : Math.round(100 * p) + "%";
const fix = (x, d) => Number(x).toFixed(d);
const signed = x => (x >= 0 ? "+" : "\u2212") + fix(Math.abs(x), 2);

function banner(kind, icon, title, text, ...extra) {
  return el("div", {class: "banner " + kind}, el("div", {class: "icon", "aria-hidden": "true"}, icon),
            el("div", {}, el("b", {}, title), el("small", {}, text), ...extra));
}
function item(a, p, muted, gold, rep) {
  return el("div", {class: "item" + (muted ? " muted" : "")},
    el("div", {class: "rank"}, a.rank),
    el("div", {}, el("div", {class: "title"}, a.title), el("div", {class: "text"}, a.text), meta(a, gold, rep)),
    el("div", {class: "prob"}, el("b", {}, pct(p)), "relevant",
       el("div", {class: "track"}, el("div", {class: "fill", style: `width:${fix(100 * p, 1)}%`}))));
}
function meta(a, gold, rep) {
  return el("div", {class: "meta"}, el("span", {class: "kid"}, a.id),
            gold ? el("span", {class: "gold"}, "labelled relevant") : null,
            rep ? el("span", {class: "rep"}, `repeats ${rep}`) : null);
}
function stat(label, hint, value) {
  return el("div", {class: "stat"}, el("div", {class: "l"}, label, el("i", {}, hint)), el("div", {class: "v"}, value));
}
function f1chart(curve, k) {
  const NS = "http://www.w3.org/2000/svg", w = 280, h = 100, top = 16, base = 82, bw = w / curve.length;
  const s = document.createElementNS(NS, "svg");
  s.setAttribute("viewBox", `0 0 ${w} ${h}`);
  s.setAttribute("role", "img");
  s.setAttribute("aria-label", `Expected F1 for list lengths 0 to ${curve.length - 1}; the highest is at k = ${k}`);
  const add = (tag, at, text) => {
    const n = document.createElementNS(NS, tag);
    for (const [a, v] of Object.entries(at)) n.setAttribute(a, v);
    if (text !== undefined) n.textContent = text;
    s.append(n);
    return n;
  };
  add("line", {x1: 0, x2: w, y1: top, y2: top, stroke: "#e1e5e9", "stroke-dasharray": "3 3"});
  add("text", {x: w, y: top - 4, "font-size": 9.5, "text-anchor": "end", fill: "#98a2ad"}, "1.0");
  curve.forEach((v, i) => {
    const x = i * bw + 3, bh = Math.max(v, 0) * (base - top), cx = fix(x + (bw - 6) / 2, 1);
    const r = add("rect", {x: fix(x, 1), y: fix(base - bh, 1), width: fix(bw - 6, 1), height: fix(bh, 1), rx: 2,
                           fill: i === k ? "#0f766e" : "#b9cfcc"});
    const t = document.createElementNS(NS, "title");
    t.textContent = `k = ${i}: expected F1 ${fix(v, 3)}`;
    r.append(t);
    add("text", {x: cx, y: base + 13, "font-size": 10, "text-anchor": "middle", fill: "#66727f"}, String(i));
    if (i === k) add("text", {x: cx, y: fix(base - bh - 4, 1), "font-size": 10.5, "font-weight": 700,
                              "text-anchor": "middle", fill: "#12363a"}, fix(v, 2));
  });
  add("line", {x1: 0, x2: w, y1: base, y2: base, stroke: "#9aa5b0"});
  return s;
}

function welcome() {
  if (mode === "all") {
    const names = ["Help centre", ...Object.values(DOM).map(D => D.name)];
    $("#answer").replaceChildren(
      el("div", {class: "label"}, "One search box, every collection"),
      el("ul", {class: "how"},
        el("li", {}, el("b", {}, "Searches: "), `${names.join(", ")}: the help centre's ${C.articles} articles and BM25's top `
          + "30 of each public collection, all scored by the same frozen reranker."),
        el("li", {}, el("b", {}, "Calibrates: "), "each result's probability uses its own collection's offset, refitted on a "
          + "few labelled queries; the head is the released one."),
        el("li", {}, el("b", {}, "Decides: "), "the merged list keeps the reranker's order, and k is the length with the highest "
          + "expected F1. k = 0 means no collection answers, so nothing is shown.")),
      el("p", {class: "note"}, "Try one of the example questions above, or ask your own."));
    $("#signals").replaceChildren(el("h3", {}, "Decision signals"),
      el("p", {class: "sub"}, "The numbers behind each decision appear here."));
    return;
  }
  if (isDom(mode)) {
    const D = DOM[mode];
    $("#answer").replaceChildren(
      el("div", {class: "label"}, `${D.name}: ${D.beir}`),
      el("ul", {class: "how"},
        el("li", {}, el("b", {}, "Same model: "), `BM25 retrieves ${D.depth} of the ${D.size.toLocaleString()} ${D.unit}, the frozen `
          + "reranker orders them, and DecisionRanker returns the list length with the highest expected F1 (k = 0 abstains)."),
        el("li", {}, el("b", {}, "Own calibration: "), `the head is the released one; only the offset is refitted, on ${D.calibration} `
          + `labelled ${D.name.toLowerCase()} queries (c = ${fix(D.offset, 2)}).`),
        el("li", {}, el("b", {}, "Unseen during training: "), "no query or document of this collection was used to train or "
          + "select the model.")),
      el("p", {class: "note"}, "The example questions above are held-out test queries with BEIR's judgments, so each answer "
        + "shows its F1. Ask your own question too."));
    $("#signals").replaceChildren(el("h3", {}, "Decision signals"),
      el("p", {class: "sub"}, "The numbers behind each decision appear here."));
    return;
  }
  if (mode === "web") {
    $("#answer").replaceChildren(
      el("div", {class: "label"}, "Web passages"),
      el("ul", {class: "how"},
        el("li", {}, el("b", {}, "Same decision: "), `BM25 retrieves ${C.web_depth} passages from the course corpus, the frozen `
          + "reranker orders them, and k is the list length with the highest expected F1 (k = 0 abstains)."),
        el("li", {}, el("b", {}, "Repeats: "), "web results often contain the same passage twice. DecisionRanker flags a "
          + "returned passage that near-duplicates one above it."),
        el("li", {}, el("b", {}, "Diversify: "), "switched on, each repeat is swapped for the next distinct passage whose "
          + "probability is at most 0.1 lower. The list keeps its length k.")),
      el("p", {class: "note"}, "Diversify is off by default because, on TREC DL 2021\u201323, it added 0.11 distinct relevant "
        + "answers per query but cost 0.004 F1 (results/diversity). Try a question above; the first one also loads the index."));
    $("#signals").replaceChildren(el("h3", {}, "Decision signals"),
      el("p", {class: "sub"}, "The numbers behind each decision appear here."));
    return;
  }
  $("#answer").replaceChildren(
    el("div", {class: "label"}, "How the page decides"),
    el("ul", {class: "how"},
      el("li", {}, el("b", {}, "k = 0: "), "no article answers, so the question goes to a person instead of a guessed answer."),
      el("li", {}, el("b", {}, "k = 1: "), "one article answers, and it is shown as the answer."),
      el("li", {}, el("b", {}, "k ≥ 2: "), "the top k articles are listed in the reranker's order; the rest stay with the support team.")),
    el("p", {class: "note"}, `k is the list length with the highest expected F1, computed from DecisionRanker's calibrated `
      + `probabilities for all ${C.articles} articles. The answer margin says how clearly answering beats a hand-off, and `
      + `returned articles that repeat one above them are flagged. Ask your own question, or try a held-out one above.`));
  $("#signals").replaceChildren(el("h3", {}, "Decision signals"),
    el("p", {class: "sub"}, "The numbers behind each decision appear here."));
}
function waiting(q) {
  const how = mode === "all"
    ? "Searching every collection and scoring the candidates with the frozen reranker on this computer's CPU; a new question "
      + "takes 10 to 30 seconds."
    : isDom(mode)
    ? `Retrieving BM25's top ${DOM[mode].depth} ${DOM[mode].unit} and scoring them with the frozen reranker on this computer's CPU.`
    : mode === "web"
    ? `Retrieving BM25's top ${C.web_depth} from the course corpus and scoring them with the frozen reranker on this `
      + "computer's CPU; a new question takes about 10 seconds."
    : `Scoring all ${C.articles} articles with the frozen reranker on this computer's CPU; a new question takes a few seconds.`;
  $("#answer").replaceChildren(el("div", {class: "wait"}, el("div", {class: "spin", "aria-hidden": "true"}),
    el("div", {}, el("b", {}, q), el("div", {class: "note"}, how))));
}
function failed(msg) {
  $("#answer").replaceChildren(el("p", {class: "err"}, msg));
}

function render() {
  const d = cur.decisions[cal], k = d.k, A = cur.articles, P = d.p;
  const other = cal === "help_centre" ? "trec_dl" : "help_centre", od = cur.decisions[other];
  const rel = cur.gold ? new Set(cur.gold.relevant) : null, isRel = a => rel !== null && rel.has(a.id);
  const reps = Object.fromEntries(d.near_duplicates.map(x => [x.id, x.repeats]));
  const main = [];
  if (k === 0) {
    const hint = el("div", {class: "hint", hidden: true},
      "In a deployment this opens a ticket with the question attached; the demo stops here.");
    main.push(banner("hand", "!", "No help article answers this",
      "Returning nothing has the highest expected F1, so the question goes to the support team instead of a guessed answer.",
      el("div", {}, el("button", {type: "button", class: "btn2", onclick: () => { hint.hidden = false; }},
                       "Chat with support")), hint));
  } else if (k === 1) {
    const a = A[0];
    main.push(banner("ok", "✓", "One article answers this", "k = 1, so it is shown as the answer."),
      el("article", {class: "answer"},
        el("div", {class: "t"}, el("h2", {}, a.title), el("span", {class: "pchip"}, pct(P[0]) + " relevant")),
        el("p", {}, a.text), meta(a, isRel(a))));
  } else {
    main.push(banner("ok", "✓", `${k} help articles answer this`,
      "The list stops where expected F1 is highest; the order is the reranker's."),
      ...A.slice(0, k).map((a, i) => item(a, P[i], false, isRel(a), reps[a.id])));
  }
  const rest = A.slice(k).map((a, j) => item(a, P[k + j], true, isRel(a)));
  main.push(el("div", {class: "cut"}, k === 0 ? "Support-team view: the closest articles, not shown to the customer"
                                              : `k = ${k}: articles below the line go to the support team, not the customer`),
            ...rest.slice(0, 3));
  if (rest.length > 3) main.push(el("details", {class: "rest"},
    el("summary", {}, `Show the next ${rest.length - 3} candidates (down to rank ${A.length})`), ...rest.slice(3)));
  $("#answer").replaceChildren(...main);

  const seg = el("div", {class: "seg", role: "group", "aria-label": "Offset"},
    ["help_centre", "trec_dl"].map(n => el("button", {type: "button", "aria-pressed": String(n === cal),
      onclick: () => { cal = n; remember(cur.q); render(); }}, n === "help_centre" ? "Collection offset" : "TREC DL offset",
      el("small", {}, `c = ${fix(C.offsets[n], 2)}`))));
  let goldbox;
  if (cur.gold) {
    const g = cur.gold, labs = g.relevant.length ? g.relevant.join(", ") : "none (no article answers it)";
    goldbox = el("div", {class: "goldbox"},
      el("b", {}, g.split === "heldout" ? "Held-out labelled question. " : "Calibration question. "),
      g.split === "heldout" ? "" : "It is one of the 14 that fitted the help-centre offset, so this is not a held-out result. ",
      `Our labels: ${labs}. F1 of this answer: `, el("b", {}, fix(d.f1, 2)), ".");
  } else {
    goldbox = el("div", {class: "goldbox"}, el("b", {}, "A new question. "),
      "It has no labels, so there is no score; the decision comes from the probabilities alone.");
  }
  const timing = cur.reranker_ms ? `Reranker ${fix(cur.reranker_ms / 1000, 1)} s for ${C.articles} articles on CPU`
                                 : "Reranker scores cached";
  $("#signals").replaceChildren(
    el("h3", {}, "Decision signals"), el("p", {class: "sub"}, "What the support team and the logs see"), seg,
    stat("Answerability", "P(at least one article answers)", fix(d.answerability, 3)),
    stat("Expected relevant articles", `sum of the ${C.articles} probabilities`, fix(d.expected_count, 2)),
    stat("Return count", "argmax of expected F1; 0 = hand off", `k = ${k}`),
    stat("Answer margin", "expected F1 of answering minus handing off", signed(d.answer_margin)),
    stat("Repeated articles", "returned articles that near-duplicate one above (flagged, never removed)",
         d.near_duplicates.length ? String(d.near_duplicates.length) : (k > 1 ? "none" : "n/a")),
    el("div", {class: "chart"}, el("div", {class: "label"}, "Expected F1 by list length"), f1chart(d.f1_curve, k)),
    el("p", {class: "note"}, `With the ${NAMES[other]} offset (c = ${fix(C.offsets[other], 2)}) this question gets `,
       el("b", {}, `k = ${od.k}`), ` (answerability ${fix(od.answerability, 2)}).`),
    goldbox,
    el("div", {class: "foot"}, `${timing}; head and decision ${fix(d.head_ms, 0)} ms.`));
}

function witem(a, muted, ...badges) {
  return el("div", {class: "item" + (muted ? " muted" : "")},
    el("div", {class: "rank"}, a.rank),
    el("div", {}, a.title ? el("div", {class: "title"}, a.title) : null, el("div", {class: "ptext"}, a.text),
       el("div", {class: "meta"}, el("span", {class: "kid"}, a.id), a.gold ? el("span", {class: "gold"}, "judged relevant") : null,
          ...badges)),
    el("div", {class: "prob"}, el("b", {}, pct(a.p)), "relevant",
       el("div", {class: "track"}, el("div", {class: "fill", style: `width:${fix(100 * a.p, 1)}%`}))));
}
function renderWeb() {
  const d = cur.decision, k = d.k, by = Object.fromEntries(cur.passages.map(a => [a.id, a]));
  const reps = Object.fromEntries(d.near_duplicates.map(x => [x.id, x.repeats]));
  const sw = d.diversified, added = new Set(sw ? sw.added : []), removed = sw ? sw.removed : [];
  const gone = new Set(removed.map(x => x.id)), ret = new Set(d.returned);
  const badge = (cls, text) => el("span", {class: cls}, text);
  const D = isDom(mode) ? DOM[mode] : null, unit = D ? D.unit : "passages", one = unit.replace(/s$/, "");
  const main = [];
  if (k === 0) {
    main.push(banner("hand", "!", `No ${one} answers this`,
      "Returning nothing has the highest expected F1, so the engine abstains instead of guessing."));
  } else {
    let why = "The list stops where expected F1 is highest; the order is the reranker's.";
    if (sw) why = removed.length
      ? `Diversified: ${removed.length === 1 ? "a repeated passage was" : removed.length + " repeated passages were"} `
        + "swapped for the next distinct one, and the list keeps its length k."
      : d.near_duplicates.length
        ? "Diversified, but no distinct passage was within 0.1 in probability, so the repeat stays."
        : "Diversified: nothing in this list repeats, so it is unchanged.";
    main.push(banner("ok", "\u2713", k === 1 ? `One ${one} answers this` : `${k} ${unit} answer this`, why),
      ...d.returned.map(id => witem(by[id], false, added.has(id) ? badge("swin", `swapped in from rank ${by[id].rank}`) : null,
                                    reps[id] ? badge("rep", `repeats ${reps[id]}`) : null)));
  }
  if (removed.length) main.push(el("div", {class: "cut"}, "Swapped out by diversify"),
    ...removed.map(x => witem(by[x.id], true, badge("rep", `repeated ${x.repeats}`))));
  const below = cur.passages.filter(a => !ret.has(a.id) && !gone.has(a.id)), rest = below.map(a => witem(a, true));
  main.push(el("div", {class: "cut"}, k === 0 ? `The closest ${unit}, not returned` : `k = ${k}: ${unit} below the line are not returned`),
            ...rest.slice(0, 3));
  if (rest.length > 3) main.push(el("details", {class: "rest"},
    el("summary", {}, `Show ${rest.length - 3} more (down to rank ${below[below.length - 1].rank} of ${cur.candidates})`),
    ...rest.slice(3)));
  $("#answer").replaceChildren(...main);

  const seg = el("div", {class: "seg", role: "group", "aria-label": "Diversify"},
    [false, true].map(v => el("button", {type: "button", "aria-pressed": String(v === div),
      onclick: () => { if (div !== v) { div = v; ask(cur.q, true); } }}, v ? "Diversify on" : "Diversify off",
      el("small", {}, v ? "swap repeats" : "flag repeats (default)"))));
  const timing = cur.reranker_ms ? `BM25 and reranker ${fix(cur.reranker_ms / 1000, 1)} s for ${cur.candidates} ${unit} on CPU`
                                 : "Reranker scores cached";
  if (D) {
    const g = cur.gold;
    const goldbox = g
      ? el("div", {class: "goldbox"}, el("b", {}, g.split === "heldout" ? "Held-out test query. " : "Calibration query. "),
          g.split === "heldout" ? "" : `It is one of the ${D.calibration} that fitted this offset. `,
          `BEIR judges ${g.relevant_in_pool.length} of the top ${cur.candidates} relevant. F1 of this answer: `,
          el("b", {}, fix(d.f1, 2)), ".")
      : el("div", {class: "goldbox"}, el("b", {}, "A new question. "),
          "It has no judgments, so there is no score; the decision comes from the probabilities alone.");
    $("#signals").replaceChildren(
      el("h3", {}, "Decision signals"),
      el("p", {class: "sub"}, `${D.name} offset, c = ${fix(D.offset, 2)} (refitted on ${D.calibration} labelled queries)`),
      stat("Answerability", `P(at least one ${one} is relevant)`, fix(d.answerability, 3)),
      stat(`Expected relevant ${unit}`, `sum of the ${cur.candidates} probabilities`, fix(d.expected_count, 2)),
      stat("Return count", "argmax of expected F1; 0 = abstain", `k = ${k}`),
      stat("Answer margin", "expected F1 of answering minus abstaining", d.answer_margin === null ? "n/a" : signed(d.answer_margin)),
      el("div", {class: "chart"}, el("div", {class: "label"}, "Expected F1 by list length"), f1chart(d.f1_curve, k)),
      el("p", {class: "note"}, `With the TREC DL offset (c = ${fix(C.offsets.trec_dl, 2)}) this question gets `,
         el("b", {}, `k = ${d.trec_k}`), ` (answerability ${fix(d.trec_answerability, 2)}).`),
      goldbox,
      el("div", {class: "foot"}, `${timing}; head and decision ${fix(d.head_ms, 0)} ms.`));
    return;
  }
  $("#signals").replaceChildren(
    el("h3", {}, "Decision signals"), el("p", {class: "sub"}, `TREC DL offset, c = ${fix(C.offsets.trec_dl, 2)} (the released model)`), seg,
    stat("Answerability", "P(at least one passage is relevant)", fix(d.answerability, 3)),
    stat("Expected relevant passages", `sum of the ${cur.candidates} probabilities`, fix(d.expected_count, 2)),
    stat("Return count", "argmax of expected F1; 0 = abstain", `k = ${k}`),
    stat("Answer margin", "expected F1 of answering minus abstaining", d.answer_margin === null ? "n/a" : signed(d.answer_margin)),
    stat("Repeated passages", sw ? "returned repeats left after diversify" : "returned passages that near-duplicate one above",
         d.near_duplicates.length ? String(d.near_duplicates.length) : (k > 1 ? "none" : "n/a")),
    stat("Expected F1 of this list", sw ? `original list ${fix(d.expected_f1_original, 3)}` : "of the top k",
         fix(d.expected_f1, 3)),
    el("div", {class: "chart"}, el("div", {class: "label"}, "Expected F1 by list length (reranker order)"), f1chart(d.f1_curve, k)),
    el("p", {class: "note"}, "Diversify is off by default: on TREC DL 2021\u201323 it added ", el("b", {}, "0.11"),
       " distinct relevant answers per query and cost ", el("b", {}, "0.004"), " F1 (results/diversity)."),
    el("div", {class: "foot"}, `${timing}; head and decision ${fix(d.head_ms, 0)} ms.`));
}

function renderAll() {
  const d = cur.decision, k = d.k, S = cur.sources, A = cur.passages;
  const src = a => el("span", {class: "swin"}, S[a.source].name);
  const main = [];
  const C = d.f1_curve, best1 = C.slice(1).reduce((b, v, i) => v > C[b] ? i + 1 : b, 1);
  if (k === 0) main.push(banner("hand", "!", "No results returned",
    `Why none? Returning nothing has expected F1 ${fix(C[0], 2)}; the best list (${best1} result${best1 > 1 ? "s" : ""}) only ${fix(C[best1], 2)}. `
    + "No candidate is likely enough to be relevant; try rephrasing the question or ask a person."));
  else main.push(banner("ok", "\u2713", k === 1 ? "1 result selected" : `${k} results selected`,
    `Why ${k}? ${k} result${k > 1 ? "s give" : " gives"} the best predicted balance of precision and recall (expected F1 ${fix(C[k], 2)}). `
    + (k < C.length - 1 ? `Adding result ${k + 1} lowers it to ${fix(C[k + 1], 2)}` : "")
    + (k > 1 ? `; stopping at ${k - 1} gives ${fix(C[k - 1], 2)}.` : `; returning nothing gives ${fix(C[0], 2)}.`)
    + ` ${cur.candidates} candidates evaluated across ${Object.keys(S).length} collections.`),
    ...A.slice(0, k).map(a => witem(a, false, src(a))));
  const rest = A.slice(k).map(a => witem(a, true, src(a)));
  main.push(el("div", {class: "cut"}, k === 0 ? "The closest results, not shown as an answer" : `k = ${k}: results below the line are not returned`),
            ...rest.slice(0, 3));
  if (rest.length > 3) main.push(el("details", {class: "rest"},
    el("summary", {}, `Show ${rest.length - 3} more (of ${cur.candidates} candidates)`), ...rest.slice(3)));
  $("#answer").replaceChildren(...main);
  const g = cur.gold;
  const goldbox = g
    ? el("div", {class: "goldbox"}, el("b", {}, `Labelled ${S[g.source].name.toLowerCase()} question`
        + (g.split === "calibration" ? " (calibration). " : " (held out). ")),
        `${g.relevant.length ? g.relevant.length + " judged relevant" : "Nothing judged relevant"}. F1 of this answer: `,
        el("b", {}, fix(d.f1, 2)), ".")
    : el("div", {class: "goldbox"}, el("b", {}, "A new question. "),
        "It has no labels, so there is no score; the decision comes from the probabilities alone.");
  $("#signals").replaceChildren(
    el("h3", {}, "Decision signals"), el("p", {class: "sub"}, `Over ${cur.candidates} candidates from ${Object.keys(S).length} collections`),
    stat("Answerability", "P(at least one result is relevant)", fix(d.answerability, 3)),
    stat("Expected relevant results", `sum of the ${cur.candidates} probabilities`, fix(d.expected_count, 2)),
    stat("Return count", "argmax of expected F1; 0 = no answer", `k = ${k}`),
    stat("Answer margin", "expected F1 of answering minus not answering", signed(d.answer_margin)),
    el("div", {class: "chart"}, el("div", {class: "label"}, "Expected F1 by list length"), f1chart(d.f1_curve, k)),
    compareFixed(d, k, A, g),
    el("div", {class: "label"}, "Answerability per collection"),
    ...Object.values(S).map(x => stat(x.name, `offset c = ${fix(x.offset, 2)}, ${x.candidates} candidates`, fix(x.answerability, 3))),
    goldbox,
    el("div", {class: "foot"}, `Search and reranking ${fix(cur.reranker_ms / 1000, 1)} s on CPU; heads ${fix(d.head_ms, 0)} ms.`));
}

function compareFixed(d, k, A, g) {           // the same query under fixed list lengths and under DecisionRanker
  const rel = g ? new Set(g.relevant.map(i => g.source + "|" + i)) : null;
  const actual = n => {
    if (!rel) return "";
    const ret = A.slice(0, n).map(a => a.source + "|" + a.id), hit = ret.filter(x => rel.has(x)).length;
    return fix(!ret.length && !rel.size ? 1 : !ret.length || !rel.size ? 0 : 2 * hit / (ret.length + rel.size), 2);
  };
  const row = (name, n, strong) => el("tr", {class: strong ? "dr" : ""}, el("td", {}, name), el("td", {}, String(n)),
    el("td", {}, fix(d.f1_curve[n], 2)), rel ? el("td", {}, actual(n)) : null);
  return el("div", {class: "cmp"}, el("div", {class: "label"}, "Compare with fixed k"),
    el("table", {}, el("tr", {}, el("th", {}, "Policy"), el("th", {}, "Returned"), el("th", {}, "Predicted F1"),
                         rel ? el("th", {}, "Actual F1") : null),
      row("Fixed top-1", 1), row("Fixed top-5", 5), row("DecisionRanker", k, true)));
}

async function ask(q, quiet) {
  q = q.trim().replace(/\s+/g, " ");
  if (!q) return;
  $("#q").value = q;
  remember(q);
  const mine = ++seq, web = mode === "web" || isDom(mode), all = mode === "all";
  if (!quiet) waiting(q);
  try {
    const r = await fetch(all ? "/api/search?q=" + encodeURIComponent(q) : isDom(mode) ? `/api/col?d=${mode}&q=${encodeURIComponent(q)}`
                        : mode === "web" ? `/api/web?q=${encodeURIComponent(q)}&diversify=${div ? 1 : 0}`
                        : "/api/ask?q=" + encodeURIComponent(q));
    const data = await r.json();
    if (mine !== seq) return;
    if (!r.ok) return failed(data.error || r.statusText);
    cur = data;
    all ? renderAll() : web ? renderWeb() : render();
  } catch (e) {
    if (mine === seq) failed("The server did not answer: is it still running? (" + e.message + ")");
  }
}

function setMode(m) {
  mode = m;
  seq++;
  cur = null;
  const web = m === "web", D = isDom(m) ? DOM[m] : null;
  if (m === "all") {
    const ex = [...C.heldout.slice(0, 2), ...Object.values(DOM).map(x => x.examples[0])];
    $("#helpex").hidden = true;
    $("#webex").hidden = false;
    $("#webex").replaceChildren(el("span", {class: "label"}, "Try"),
      ...ex.map(q => el("button", {type: "button", class: "chip", onclick: () => ask(q)}, q)));
    $("#q").placeholder = "Ask anything: a product question, a health question, a finance question, a scientific claim";
    $("#demo").textContent = `${C.model} (a frozen Ettin-400m reranker and a 51.4M-parameter head), answering live on this `
      + `computer's CPU from ${1 + Object.keys(DOM).length} collections: a fictional e-bike help centre we wrote and `
      + `${Object.values(DOM).map(x => x.beir).join(", ")}. CS-GY 6913 Project 16.`;
    $("#foot").textContent = "Offsets: " + [`help centre c = ${fix(C.offsets.help_centre, 2)}`,
      ...Object.values(DOM).map(x => `${x.name.toLowerCase()} c = ${fix(x.offset, 2)}`)].join(", ")
      + `, each refitted on labelled queries of its collection; the released TREC DL offset is ${fix(C.offsets.trec_dl, 2)}.`;
    return;
  }
  $("#tabs").querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.mode === m)));
  $("#helpex").hidden = web || !!D;
  $("#webex").hidden = !(web || D);
  $("#webex").replaceChildren(el("span", {class: "label"}, D ? "Held-out test queries" : "Try"),
    ...(D ? D.examples : WEBQ).map(q => el("button", {type: "button", class: "chip", onclick: () => ask(q)}, q)));
  $("#q").placeholder = D ? `Ask the ${D.name.toLowerCase()} collection, e.g. ${D.examples[0]}`
                      : web ? "Ask anything, e.g. how much does a dental implant cost"
                            : "Ask a question, e.g. how long does a full charge take";
  if (D) {
    $("#demo").textContent = `${D.blurb}: BM25's top ${D.depth}, ordered by the frozen Ettin-400m reranker and decided by `
      + `${C.model} with an offset refitted on ${D.calibration} labelled queries. Live on this computer's CPU. CS-GY 6913 Project 16.`;
    $("#foot").textContent = `Offsets: ${D.name} c = ${fix(D.offset, 2)} (refitted at start-up on ${D.calibration} labelled `
      + `queries), TREC DL c = ${fix(C.offsets.trec_dl, 2)} (the released model). Documents BEIR does not judge relevant count as not relevant.`;
    return;
  }
  $("#demo").textContent = web
    ? `Web passages: BM25's top ${C.web_depth} from the course corpus (MS MARCO passages), ordered by the frozen Ettin-400m `
      + `reranker and decided by ${C.model} with the released TREC DL offset. Shown on this computer only.`
    : C.replay
    ? `REPLAY: recorded answers of ${C.model} (a frozen Ettin-400m reranker and a 51.4M-parameter head) to the `
      + `${C.heldout.length + C.calibration.length} labelled questions of the demo collection, a fictional help centre we wrote `
      + `(${C.articles} articles). No model runs in this mode; start it without --replay for live answers. CS-GY 6913 Project 16.`
    : `${C.model} (a frozen Ettin-400m reranker and a 51.4M-parameter head), answering live on this computer's CPU. `
      + `Demo collection: a fictional e-bike help centre we wrote (${C.articles} articles). CS-GY 6913 Project 16.`;
  $("#foot").textContent = web
    ? `Offset: TREC DL c = ${fix(C.offsets.trec_dl, 2)} (the released model). Web results repeat often: on TREC DL `
      + "2021\u201323, 44.5% of the returned lists contain a near-duplicate."
    : `Offsets: help-centre c = ${fix(C.offsets.help_centre, 2)} (refitted at start-up on the `
      + `${C.calibration.length} calibration questions), TREC DL c = ${fix(C.offsets.trec_dl, 2)} (the released model). `
      + `The head and the ranking are the released model's; only the offset differs.`;
}

$("#f").addEventListener("submit", e => { e.preventDefault(); ask($("#q").value); });
$("#tabs").append(...[["help", "Help centre", `${C.articles} articles`],
  ...Object.entries(DOM).map(([k, D]) => [k, D.name, `${D.beir}, ${D.size.toLocaleString()} ${D.unit}`]),
  ["web", "Web passages", "course corpus, with diversify"]]
  .map(([m, name, sub]) => el("button", {type: "button", "data-mode": m, "aria-pressed": String(m === mode),
    onclick: () => { if (mode !== m) { setMode(m); $("#q").value = ""; remember(""); welcome(); } }}, name, el("small", {}, sub))));
$("#heldout").append(...C.heldout.map(q => el("button", {type: "button", class: "chip", onclick: () => ask(q)}, q)));
$("#calib").append(...C.calibration.map(q => el("button", {type: "button", class: "chip", onclick: () => ask(q)}, q)));
if (C.replay) { mode = "help"; $("#demo").classList.add("replay"); }
$("#tabs").hidden = true;                                   // one search box; ?mode= still opens a single collection
setMode(mode);
if (params.get("bare") === "1") { $("#helpex").hidden = true; $("#webex").hidden = true; }   // screenshots: no example rows
const q0 = params.get("q");
if (q0) ask(q0); else welcome();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
