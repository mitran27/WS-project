"""DecisionRanker Search: a local Flask page that searches several collections with one model (paper Appendix D).

    python main.py serve                          # then open http://localhost:8000
    python main.py serve --port 5000 --domains help,science

Every collection runs the same pipeline on this computer's CPU: a first stage (BM25, or every article for the small
help centre), the frozen Ettin-400m reranker, and DecisionRanker's head and decision. The order is always the
reranker's; k, the list length with the highest expected F1, decides how much to return, and k = 0 abstains.
Each collection except the web passages refits the one offset on its own labelled queries (domains.py), and the
page can show the released TREC DL offset instead. Diversify (off by default) swaps a returned repeat for the next
distinct candidate. Calibration pools are scored once and cached; a new question takes about 3 s on the help centre,
10 s on web passages and 16 s on the BEIR collections. The page and its data stay on this computer.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from collections import OrderedDict

import torch
from flask import Flask, jsonify, render_template, request

from decisionranker.app.answer_engine import score_decision
from decisionranker.app.domains import all_domains, record
from decisionranker.model import KMAX, DecisionRanker

MAXQ = 300           # longest question accepted, in characters
KEEP = 64            # new questions kept in memory per collection
SHOW = KMAX + 5      # candidates sent to the page (plus any diversify swapped in)


def norm(q: str) -> str:
    return " ".join(q.split())


class Engine:
    """DecisionRanker v1 and the available collections; one lock serialises the model."""

    def __init__(self, keys: set | None = None) -> None:
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        self.m = DecisionRanker.load()
        self.released = self.m.offset
        self.domains, self.unavailable = {}, {}
        for d in all_domains():
            if keys and d.key not in keys:
                continue
            miss = d.missing()
            if miss:
                self.unavailable[d.key] = {"name": d.name, "missing": [str(p) for p in miss]}
                print(f"  {d.name}: not available here (missing {', '.join(map(str, miss))})", file=sys.stderr)
                continue
            d.load()
            self.domains[d.key] = d
        self.offsets = {"released": self.released}
        self.cache = {k: OrderedDict() for k in self.domains}
        for k, d in self.domains.items():
            if d.own_offset:
                pools = d.calibration_pools(self.m)
                self.offsets[k] = self.m.recalibrate(pools, f"{d.name} ({len(pools)} labelled queries)")
                self.m.offset = self.released
            if k == "help":                                       # its 24 labelled questions are already scored
                for q, (H, R) in d.cached.items():
                    self.cache[k][norm(q)] = (d.ids, d.titles, d.texts, H, R)
        record(self.offsets, list(self.domains.values()))
        self.fixed = {k: len(c) for k, c in self.cache.items()}
        self.lock = threading.Lock()
        print("  loading the frozen reranker ...", file=sys.stderr)
        self.m.score("warm up", ["a short passage", "another one"])

    def config(self) -> dict:
        doms = [d.info() for d in self.domains.values()]
        for x in doms:
            x["offset"] = self.offsets.get(x["key"], self.released)
        return {"domains": doms, "unavailable": self.unavailable, "released": self.released,
                "model": f'{self.m.info["name"]} {self.m.info["version"]}'}

    def pool(self, key: str, q: str) -> tuple:
        d, cache = self.domains[key], self.cache[key]
        with self.lock:
            if q in cache:
                return cache[q], 0.0
            t0 = time.perf_counter()
            ids, titles, texts = d.candidates(q)
            H, R = self.m.score(q, texts) if ids else (None, None)
            ms = 1000 * (time.perf_counter() - t0)
            cache[q] = (ids, titles, texts, H, R)
            while len(cache) > self.fixed[key] + KEEP:
                del cache[next(k for i, k in enumerate(cache) if i >= self.fixed[key])]
            return cache[q], ms

    def decide(self, H, R, ids, texts, offset: float, diversify: bool) -> dict:
        with self.lock:
            keep, self.m.offset = self.m.offset, offset
            try:
                if not ids:
                    return self.m.decide(H, R, [], None)
                return self.m.decide(H, R, ids, None, texts=texts, diversify=diversify)
            finally:
                self.m.offset = keep

    def search(self, key: str, q: str, which: str, diversify: bool) -> dict:
        d = self.domains[key]
        (ids, titles, texts, H, R), ms = self.pool(key, q)
        names = ["domain", "released"] if d.own_offset else ["released"]
        which = which if which in names else names[0]
        value = lambda n: self.offsets[key] if n == "domain" else self.released    # noqa: E731
        o = self.decide(H, R, ids, texts, value(which), diversify)
        other = None
        if len(names) == 2:
            n = names[1 - names.index(which)]
            x = self.decide(H, R, ids, texts, value(n), False)
            other = {"name": n, "value": value(n), "k": x["return_count"], "answerability": x["answerability"]}
        k = o["return_count"]
        row = {i: j for j, i in enumerate(ids)}
        bodies = d.bodies(ids, titles, texts)
        shown = [r for r in o["ranking"] if r["rank"] <= SHOW or r["id"] in o["returned"]]
        g = d.gold(q)
        gold = None if g is None else {"split": g[1], "relevant": g[0], "f1": score_decision(o, g[0])["f1"]}
        print(f'  {key}: k = {k}{" diversified" if diversify else ""}  '
              f'{f"{ms / 1000:.1f} s" if ms else "cached"}  {q}', file=sys.stderr, flush=True)
        return {"domain": key, "q": q, "candidates": len(ids), "reranker_ms": round(ms), "diversify": diversify,
                "offset": {"name": which, "value": value(which)}, "other": other, "gold": gold,
                "results": [{"rank": r["rank"], "id": r["id"], "title": titles[row[r["id"]]], "text": bodies[row[r["id"]]],
                             "score": r["score"], "p": r["p_relevant"]} for r in shown],
                "decision": {"k": k, "answerability": o["answerability"], "expected_count": o["expected_count"],
                             "expected_f1": o["expected_f1"], "expected_f1_original": o["expected_f1_by_k"][k],
                             "f1_curve": o["expected_f1_by_k"], "answer_margin": o["answer_margin"],
                             "returned": o["returned"], "near_duplicates": o.get("near_duplicates", []),
                             "diversified": o.get("diversified"), "head_ms": o.get("head_ms", 0.0)}}


def create_app(engine: Engine) -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        return render_template("search.html", config=engine.config())

    @app.get("/api/search")
    def search():
        key = request.args.get("domain", "help")
        q = norm(request.args.get("q", ""))
        if key in engine.unavailable:
            miss = ", ".join(engine.unavailable[key]["missing"])
            return jsonify(error=f"{engine.unavailable[key]['name']} is not available on this computer (missing {miss})."), 503
        if key not in engine.domains:
            return jsonify(error=f"Unknown collection: {key}"), 404
        if not q:
            return jsonify(error="Type a question first."), 400
        if len(q) > MAXQ:
            return jsonify(error=f"Questions are limited to {MAXQ} characters."), 400
        try:
            return jsonify(engine.search(key, q, request.args.get("offset", "domain"), request.args.get("diversify") == "1"))
        except Exception as ex:                                            # shown on the page; the server keeps going
            return jsonify(error=f"{type(ex).__name__}: {ex}"), 500

    @app.get("/favicon.ico")
    def favicon():
        return "", 204

    return app


def main(argv: list | None = None) -> None:
    ap = argparse.ArgumentParser(prog="main.py serve", description="DecisionRanker Search on a local web page (Flask).")
    ap.add_argument("--host", default="127.0.0.1", help="interface to listen on (default: this computer only)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--domains", default="", help="comma-separated subset of help,web,science,health,finance")
    a = ap.parse_args(argv)
    keys = {k.strip() for k in a.domains.split(",") if k.strip()} or None
    print("DecisionRanker Search: preparing the collections ...", file=sys.stderr)
    app = create_app(Engine(keys))
    logging.getLogger("werkzeug").setLevel(logging.WARNING)                # Engine.search logs each question
    shown = "localhost" if a.host in ("127.0.0.1", "localhost") else a.host
    print(f"\nDecisionRanker Search: http://{shown}:{a.port}   (Ctrl-C stops it)\n", file=sys.stderr, flush=True)
    app.run(host=a.host, port=a.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
