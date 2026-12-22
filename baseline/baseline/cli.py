"""Command line for the baseline study.

    baseline run all --models all       BM25 pools + reranking + evaluation, everything
    baseline run msmarco beir --models cross
    baseline nevir --models all
    baseline dense scifact nfcorpus msmarco-dev --models bi
    baseline latency --models all       per-query latency on TREC DL 2019
    baseline evaluate all
    baseline report                     write baseline/baseline/RESULTS.md
    baseline comparison 02-transfer-robustness   run what is missing for one comparison folder

Collections: msmarco-dev, trec-dl19, trec-dl20, the five BEIR sets, bright-<task>,
freshstack-<topic>, or the groups msmarco, beir, bright, freshstack, all.
Models: keys from baseline/encoders.py, or the groups all, bi, cross.
"""

from __future__ import annotations

import argparse

from baseline import datasets, runner
from baseline.encoders import BI, CROSS, ENCODERS, LATE, Encoder, available


def _models(names: list[str]) -> list[str]:
    """Expand groups (all, bi, cross, ours); groups skip our own models until they are trained."""
    ours = [k for k in ENCODERS if ENCODERS[k].trained_on == "ours"]
    groups = {"all": available(BI + CROSS), "bi": available(BI), "cross": available(CROSS), "late": available(LATE),
              "ours": available(ours)}
    out: list[str] = []
    for n in names:
        out += groups.get(n, [n])
    unknown = [m for m in out if m not in ENCODERS]
    if unknown:
        raise SystemExit(f"unknown models: {unknown}; choose from {list(ENCODERS)}")
    missing = [m for m in out if not ENCODERS[m].available]
    if missing:
        raise SystemExit(f"not trained yet: {missing}; run `baseline train` first")
    return list(dict.fromkeys(out))


def _batch(key: str) -> int:
    return 32 if ENCODERS[key].params_m > 100 else 64


def cmd_run(args) -> None:
    from baseline.evaluate import evaluate_collection
    names = datasets.expand(args.collections)
    cols = {}
    for n in names:                                  # BM25 pools first, so failures surface early
        cols[n] = datasets.load(n)
        runner.bm25_candidates(cols[n])
        runner.log(f"[{n}] {len(cols[n].queries)} queries, BM25 pools ready")
    for key in _models(args.models):
        todo = [n for n in names if not (cols[n].dir / "runs" / f"{key}.run").exists()]
        if not todo:
            continue
        enc = Encoder(key, batch_size=_batch(key))
        for n in todo:
            runner.rerank(cols[n], enc, runner.bm25_candidates(cols[n]))
            evaluate_collection(cols[n])
        del enc
    if args.maxp:
        for key in _models(args.maxp):
            todo = [n for n in names if cols[n].family == "bright-long"
                    and not (cols[n].dir / "runs" / f"{key}.maxp.run").exists()]
            if todo:
                enc = Encoder(key, batch_size=_batch(key))
                for n in todo:
                    runner.rerank_maxp(cols[n], enc, runner.bm25_candidates(cols[n]))
                    evaluate_collection(cols[n])
                del enc
    for n in names:
        evaluate_collection(cols[n])
    if not args.no_report:
        from baseline.report import build
        print(build())


def cmd_train(args) -> None:
    from baseline.train import train
    for key in args.keys:
        if (ENCODERS[key].trained_on != "ours"):
            raise SystemExit(f"{key} is a published model, not one of ours")
        if ENCODERS[key].available and not args.force:
            print(f"{key} already trained; pass --force to retrain")
            continue
        train(key, steps=args.steps)


def cmd_dense(args) -> None:
    from baseline.evaluate import evaluate_collection
    names = datasets.expand(args.collections)
    for key in _models(args.models):
        if ENCODERS[key].kind != "bi":
            continue
        enc = Encoder(key, batch_size=128)
        for n in names:
            col = datasets.load(n)
            runner.bm25_candidates(col)
            runner.dense_retrieve(col, enc)
            evaluate_collection(col)


def cmd_nevir(args) -> None:
    for key in _models(args.models):
        runner.nevir(Encoder(key, batch_size=_batch(key)))


def cmd_latency(args) -> None:
    col = datasets.load(args.collection)
    for key in _models(args.models):
        runner.latency(col, Encoder(key), n_queries=args.queries)


def cmd_pools(args) -> None:
    """BM25 pools only (CPU); model scoring happens on a GPU machine."""
    for n in datasets.expand(args.collections):
        col = datasets.load(n)
        runner.bm25_candidates(col)
        runner.log(f"[{n}] {len(col.queries)} queries, BM25 pools ready")


def cmd_evaluate(args) -> None:
    from baseline.evaluate import evaluate_collection
    for n in datasets.expand(args.collections):
        evaluate_collection(datasets.load(n))


def cmd_comparison(args) -> None:
    from baseline.plan import COMPARISONS, run_comparison, todo
    if args.plan:
        import json
        print(json.dumps({k: len(v) for k, v in todo(COMPARISONS[args.name]).items()}))
        return
    run_comparison(args.name)


def cmd_fetch(args) -> None:
    from baseline.fetch import fetch
    fetch(args.sources)


def cmd_report(args) -> None:
    from baseline.report import build
    print(build())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="baseline", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("collections", nargs="+")
    s.add_argument("--models", nargs="+", default=["all"])
    s.add_argument("--no-report", action="store_true")
    s.add_argument("--maxp", nargs="+", help="also rank long documents by MaxP with these models")
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("train", help="train our own encoders (ours-modernbert-{bi,ce}, ours-qwen3-{bi,ce}, the seeds -s14/-s15, ft-*)")
    s.add_argument("keys", nargs="+"); s.add_argument("--steps", type=int)
    s.add_argument("--force", action="store_true"); s.set_defaults(fn=cmd_train)
    s = sub.add_parser("dense"); s.add_argument("collections", nargs="+")
    s.add_argument("--models", nargs="+", default=["bi"]); s.set_defaults(fn=cmd_dense)
    s = sub.add_parser("nevir"); s.add_argument("--models", nargs="+", default=["all"]); s.set_defaults(fn=cmd_nevir)
    s = sub.add_parser("latency"); s.add_argument("--models", nargs="+", default=["all"])
    s.add_argument("--collection", default="trec-dl19"); s.add_argument("--queries", type=int, default=30)
    s.set_defaults(fn=cmd_latency)
    s = sub.add_parser("evaluate"); s.add_argument("collections", nargs="+"); s.set_defaults(fn=cmd_evaluate)
    s = sub.add_parser("pools", help="build BM25 candidate pools only (CPU)")
    s.add_argument("collections", nargs="+"); s.set_defaults(fn=cmd_pools)
    s = sub.add_parser("fetch", help="download external data at pinned revisions (beir-extra, msmarco-full, msmarco-doc)")
    s.add_argument("sources", nargs="+", choices=["beir-extra", "msmarco-full", "msmarco-doc"]); s.set_defaults(fn=cmd_fetch)
    s = sub.add_parser("report"); s.set_defaults(fn=cmd_report)
    from baseline.plan import COMPARISONS
    s = sub.add_parser("comparison", help="run what is still missing for one comparison folder")
    s.add_argument("name", choices=list(COMPARISONS)); s.add_argument("--plan", action="store_true",
                                                                      help="only list what is missing")
    s.set_defaults(fn=cmd_comparison)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
