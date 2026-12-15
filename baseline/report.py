"""Write one RESULTS.md per comparison folder (baseline/comparisons/<name>/) plus an index.

Every table is rebuilt from `work/baseline/*/eval.json`, `work/baseline/latency/`,
`work/baseline/nevir/` and the trained models' `training.json`, so rerunning
`baseline report` after any run refreshes every folder.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from baseline.datasets import BEIR, BRIGHT, BRIGHT_LONG, FRESHSTACK, REPO, WORK
from baseline.encoders import BI as _ALL_BI, CROSS as _ALL_CROSS, ENCODERS, available
from rerank.eval import metrics

BI = available(_ALL_BI)
CROSS = available(_ALL_CROSS)
SYSTEMS = ["bm25"] + BI + CROSS
PUBLISHED = ["bm25"] + [s for s in BI + CROSS if ENCODERS[s].trained_on != "ours"]
OURS = [s for s in BI + CROSS if ENCODERS[s].trained_on == "ours" and not ENCODERS[s].finetuned_from]
FT = [s for s in BI + CROSS if ENCODERS[s].finetuned_from]
BASE = REPO / "baseline"
COMPARISONS = BASE / "comparisons"
MSMARCO = ["msmarco-dev", "trec-dl19", "trec-dl20"]
LONG = [f"bright-long-{t}" for t in BRIGHT_LONG]
BRIGHT_NAMES = [f"bright-{t}" for t in BRIGHT]
FRESH = [f"freshstack-{t}" for t in FRESHSTACK]
BEIR_SHORT = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "trec-covid": "TREC-COVID",
              "webis-touche2020": "Touché", "dbpedia-entity": "DBPedia"}


# ------------------------------------------------------------------- helpers

def _eval(name: str) -> dict:
    p = WORK / name / "eval.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _get(name: str, system: str, metric: str):
    return _eval(name).get(system, {}).get(metric)


def _fmt(v, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def _mean(values):
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals and len(vals) == len(values) else None


def _group(system: str, names: list[str], metric: str):
    return _mean([_get(n, system, metric) for n in names])


def _nevir(system: str):
    p = WORK / "nevir" / f"{system}.json"
    return json.loads(p.read_text())["pairwise_accuracy"] if p.exists() else None


def _label(system: str) -> str:
    if system == "bm25":
        return "BM25"
    s = ENCODERS[system]
    kind = "bi" if s.kind == "bi" else "cross"
    if s.finetuned_from:
        return f"{system} ({kind}, {s.params_m}M, fine-tuned by us)"
    if s.trained_on == "ours":
        return f"{system} (ours, {kind}, {s.params_m}M)"
    return f"{system} ({kind}, {s.params_m}M, {s.trained_on})"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    if not rows:
        return ["No results yet.", ""]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def _bold_best(rows: list[list[str]], first_col: int = 1) -> list[list[str]]:
    for c in range(first_col, len(rows[0]) if rows else 0):
        vals = [float(r[c]) if r[c] not in ("—", "", "n/a") and not r[c].startswith("n/a") else None for r in rows]
        present = [v for v in vals if v is not None]
        if present:
            best = max(present)
            for r, v in zip(rows, vals):
                if v == best:
                    r[c] = f"**{r[c]}**"
    return rows


# ------------------------------------------------------------------ sections

def sec_in_domain(systems: list[str]) -> list[str]:
    rows = [[_label(s)] + [_fmt(_get(c, s, m)) for c, m in [
        ("msmarco-dev", "mrr@10"), ("msmarco-dev", "map"),
        ("trec-dl19", "ndcg@10"), ("trec-dl19", "ndcg@100"), ("trec-dl19", "map"),
        ("trec-dl20", "ndcg@10"), ("trec-dl20", "ndcg@100"), ("trec-dl20", "map")]] for s in systems]
    return ["## MS MARCO and TREC DL (1M course subset)", ""] + _table(
        ["System", "Dev MRR@10", "Dev MAP", "DL19 nDCG@10", "DL19 nDCG@100", "DL19 MAP",
         "DL20 nDCG@10", "DL20 nDCG@100", "DL20 MAP"], _bold_best(rows))


def sec_beir(systems: list[str]) -> list[str]:
    rows = []
    for s in systems:
        vals = [_get(b, s, "ndcg@10") for b in BEIR]
        rows.append([_label(s)] + [_fmt(v) for v in vals] + [_fmt(_mean(vals))])
    return ["## BEIR (nDCG@10)", ""] + _table(["System"] + [BEIR_SHORT[b] for b in BEIR] + ["Average"],
                                              _bold_best(rows))


def sec_bright(systems: list[str]) -> list[str]:
    groups = {"StackExchange": BRIGHT[:7], "Coding": BRIGHT[7:9], "Theorem": BRIGHT[9:]}
    rows = []
    for s in systems:
        per = {t: _get(f"bright-{t}", s, "ndcg@10") for t in BRIGHT}
        rows.append([_label(s)] + [_fmt(_mean([per[t] for t in g])) for g in groups.values()]
                    + [_fmt(_mean(list(per.values())))])
    return ["## BRIGHT (nDCG@10, excluded ids removed)", ""] + _table(
        ["System"] + list(groups) + ["Average (12)"], _bold_best(rows))


def sec_freshstack(systems: list[str]) -> list[str]:
    rows = []
    for s in systems:
        a = [_get(n, s, "alpha-ndcg@10") for n in FRESH]
        c = [_get(n, s, "coverage@20") for n in FRESH]
        r = [_get(n, s, "recall@50") for n in FRESH]
        rows.append([_label(s), _fmt(_mean(a)), _fmt(_mean(c)), _fmt(_mean(r))] + [_fmt(v) for v in a])
    return ["## FreshStack (official nugget metrics, average of 5 domains)", ""] + _table(
        ["System", "α-nDCG@10", "Coverage@20", "Recall@50"] + [f"α-nDCG@10 {t}" for t in FRESHSTACK],
        _bold_best(rows))


def sec_nevir(systems: list[str]) -> list[str]:
    rows = [[_label(s), _fmt(_nevir(s))] for s in systems if s != "bm25"]
    return ["## NevIR negation (pairwise accuracy; random = 0.25)", ""] + _table(
        ["System", "Pairwise accuracy"], _bold_best(rows))


def sec_robustness(systems: list[str]) -> list[str]:
    bm_id = _group("bm25", ["trec-dl19", "trec-dl20"], "ndcg@10")
    bm_ood = _group("bm25", list(BEIR), "ndcg@10")
    rows = []
    for s in [x for x in systems if x != "bm25"]:
        idv, ood = _group(s, ["trec-dl19", "trec-dl20"], "ndcg@10"), _group(s, list(BEIR), "ndcg@10")
        gi = None if idv is None or bm_id is None else idv - bm_id
        go = None if ood is None or bm_ood is None else ood - bm_ood
        ratio = None if gi in (None, 0) or go is None else go / gi
        rows.append([_label(s), _fmt(idv), _fmt(ood), _fmt(gi), _fmt(go), _fmt(ratio, 2)])
    by_group = []
    for label, pick in [("MS MARCO-only training", lambda s: ENCODERS[s].trained_on == "MS MARCO only"),
                        ("Broad training", lambda s: ENCODERS[s].trained_on == "broad")]:
        for kind in ("bi", "cross"):
            members = [s for s in systems if s != "bm25" and pick(s) and ENCODERS[s].kind == kind]
            vals = []
            for s in members:
                idv, ood = _group(s, ["trec-dl19", "trec-dl20"], "ndcg@10"), _group(s, list(BEIR), "ndcg@10")
                if None not in (idv, ood, bm_id, bm_ood) and idv != bm_id:
                    vals.append((ood - bm_ood) / (idv - bm_id))
            by_group.append([f"{label}, {kind}-encoders", str(len(members)),
                             _fmt(float(np.mean(vals)) if vals and len(vals) == len(members) else None, 2)])
    return (["## Robustness: in-domain vs out-of-domain", "",
             "Gain over BM25 on the same pools. In-domain = mean nDCG@10 over DL19 and DL20; out-of-domain = "
             "BEIR average nDCG@10. A transfer ratio near 1 means the in-domain gain carries over.", ""]
            + _table(["System", "In-domain nDCG@10", "BEIR nDCG@10", "Gain in-domain", "Gain on BEIR",
                      "Transfer ratio"], rows)
            + ["### By training data and architecture", ""]
            + _table(["Group", "Models", "Mean transfer ratio"], by_group))


def sec_bootstrap(collections: list[str], systems: list[str]) -> list[str]:
    bi = [s for s in systems if s in BI]
    ce = [s for s in systems if s in CROSS]
    rows = []
    for c in collections:
        ev = _eval(c)
        m = "mrr@10" if c == "msmarco-dev" else "ndcg@10"
        b = [(ev[s][m], s) for s in bi if s in ev]
        x = [(ev[s][m], s) for s in ce if s in ev]
        if not b or not x:
            continue
        sb, sc = max(b)[1], max(x)[1]
        r = metrics.paired_bootstrap({q: v[m] for q, v in ev[sb]["per_query"].items()},
                                     {q: v[m] for q, v in ev[sc]["per_query"].items()})
        rows.append([c, m, f"{sc} vs {sb}", f"{r['mean_diff']:+.3f}", f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]"])
    return ["## Best cross-encoder vs best bi-encoder (paired bootstrap, 95% interval)", ""] + _table(
        ["Collection", "Metric", "Cross vs bi", "Mean difference", "95% interval"], rows)


def sec_first_stage() -> list[str]:
    rows = []
    for c in MSMARCO + list(BEIR):
        ev = _eval(c)
        dense = {k: v for k, v in ev.items() if k.startswith("dense-")}
        if dense:
            rows.append([c, _fmt(ev.get("bm25", {}).get("recall@100"))]
                        + [f"{k[6:]} {_fmt(v.get('recall@100'))} (nDCG@10 {_fmt(v.get('ndcg@10'))})"
                           for k, v in sorted(dense.items())])
    return ["## Recall@100: BM25 vs dense retrieval over the whole corpus", ""] + _table(
        ["Collection", "BM25", "Dense bi-encoders"], rows)


def sec_documents(systems: list[str]) -> list[str]:
    from baseline.plan import COMPARISONS
    planned = {m for spec in COMPARISONS.values() for m in spec.get("maxp", [])}   # MaxP runs only for these
    rows = []
    for s in systems:
        firstp = _group(s, LONG, "ndcg@10")
        maxp = None if s == "bm25" else _group(f"{s}.maxp", LONG, "ndcg@10")
        rows.append([_label(s), _fmt(firstp), "n/a" if maxp is None and s not in planned else _fmt(maxp)])
    return ["## BRIGHT long documents (8 tasks, nDCG@10)", "",
            "FirstP truncates each document to the model's input limit. MaxP scores the first four "
            "200-word windows and keeps the best; it is run for one or two models of each kind (n/a for the "
            "rest), since each document costs four model passes.", ""] + _table(["System", "FirstP", "MaxP"], _bold_best(rows))


def sec_efficiency(systems: list[str]) -> list[str]:
    rows = []
    # Fine-tuned models keep their source's architecture and input limit: their cost is the source's row.
    for s in [x for x in systems if x != "bm25" and not ENCODERS[x].finetuned_from]:
        p = WORK / "latency" / f"{s}.json"
        d = json.loads(p.read_text()) if p.exists() else {}
        mem = d.get("peak_gpu_mb", d.get("gpu_driver_mb"))
        stored = "n/a" if ENCODERS[s].kind == "cross" else _fmt(d.get("ms_mean_precomputed"), 1)
        rows.append([_label(s), d.get("device", "—"), _fmt(d.get("ms_mean"), 1), _fmt(d.get("ms_p95"), 1),
                     stored, "—" if mem is None else str(mem)])
    return ["## Reranking 100 BM25 candidates, one query at a time (TREC DL 2019)", "",
            "Models we fine-tuned (comparison 07) keep the released architecture and input limit, so they cost "
            "the same as the released row. Cross-encoders read each query with each passage, so passage "
            "vectors cannot be stored (n/a).", ""] + _table(
        ["System", "Device", "ms / query", "p95 ms", "ms with stored passage vectors", "GPU memory (MB)"], rows)


def sec_controlled() -> list[str]:
    bi_key, ce_key = "ours-modernbert-bi", "ours-modernbert-ce"
    checks = [("MS MARCO dev MRR@10", ["msmarco-dev"], "mrr@10"),
              ("TREC DL19 nDCG@10", ["trec-dl19"], "ndcg@10"), ("TREC DL20 nDCG@10", ["trec-dl20"], "ndcg@10"),
              ("BEIR average nDCG@10", list(BEIR), "ndcg@10"),
              ("BRIGHT average nDCG@10", BRIGHT_NAMES, "ndcg@10"),
              ("FreshStack average α-nDCG@10", FRESH, "alpha-ndcg@10"),
              ("BRIGHT documents, FirstP nDCG@10", LONG, "ndcg@10")]
    rows = []
    for label, names, m in checks:
        b, c = _group(bi_key, names, m), _group(ce_key, names, m)
        rows.append([label, _fmt(b), _fmt(c), "—" if b is None or c is None else f"{c - b:+.3f}"])
    b, c = _nevir(bi_key), _nevir(ce_key)
    rows.append(["NevIR pairwise accuracy", _fmt(b), _fmt(c), "—" if b is None or c is None else f"{c - b:+.3f}"])
    return ["## Same backbone, same data: bi-encoder vs cross-encoder", "",
            "Both are ModernBERT-base trained by us on the same 15,761 MS MARCO training queries with the "
            "same BM25 hard negatives. Only the architecture differs.", ""] + _table(
        ["Measure", "Bi-encoder (ours)", "Cross-encoder (ours)", "Cross − bi"], rows)


def sec_ours_vs_published() -> list[str]:
    targets = [("MS MARCO dev MRR@10", ["msmarco-dev"], "mrr@10"), ("TREC DL19 nDCG@10", ["trec-dl19"], "ndcg@10"),
               ("TREC DL20 nDCG@10", ["trec-dl20"], "ndcg@10"), ("BEIR average nDCG@10", list(BEIR), "ndcg@10"),
               ("BRIGHT average nDCG@10", BRIGHT_NAMES, "ndcg@10"),
               ("FreshStack average α-nDCG@10", FRESH, "alpha-ndcg@10")]
    rows = []
    for label, names, m in targets:
        pub = [(v, s) for s in PUBLISHED if s != "bm25" and (v := _group(s, names, m)) is not None]
        best = max(pub) if pub else None
        rows.append([label, "—" if best is None else f"{best[0]:.3f} ({best[1]})"]
                    + [_fmt(_group(s, names, m)) for s in ["ours-modernbert-bi", "ours-modernbert-ce", "ours-qwen3-ce"]])
    return ["## Our encoders against the best published model", ""] + _table(
        ["Measure", "Best published", "ours-modernbert-bi", "ours-modernbert-ce", "ours-qwen3-ce"], rows)


def sec_training(keys: list[str] | None = None) -> list[str]:
    rows = []
    for key in keys or [k for k in ENCODERS if ENCODERS[k].trained_on == "ours"]:
        p = Path(ENCODERS[key].repo) / "training.json"
        if p.exists():
            t = json.loads(p.read_text())
            rows.append([key, t["recipe"]["base"], str(t["steps"]), (_fmt(t["start_val_mrr@10"]) if t.get("start_val_mrr@10") is not None else "n/a (new head)"),
                         f"{t['best_val_mrr@10']:.3f}", f"{t['seconds'] / 60:.0f} min", t["device"]])
    return ["## Training summary", ""] + _table(
        ["Model", "Base", "Steps", "Validation MRR@10 before", "Best validation MRR@10", "Training time",
         "Device"], rows)


FT_MEASURES = [("Dev MRR@10", ["msmarco-dev"], "mrr@10"), ("DL19 nDCG@10", ["trec-dl19"], "ndcg@10"),
               ("DL20 nDCG@10", ["trec-dl20"], "ndcg@10"), ("BEIR nDCG@10", list(BEIR), "ndcg@10"),
               ("BRIGHT nDCG@10", BRIGHT_NAMES, "ndcg@10"), ("FreshStack α-nDCG@10", FRESH, "alpha-ndcg@10"),
               ("BRIGHT docs FirstP", LONG, "ndcg@10")]


def sec_finetuned() -> list[str]:
    """Each published model as released vs fine-tuned by us on LayaRanker's training split."""
    rows = []
    for ft in FT:
        src = ENCODERS[ft].finetuned_from
        before = [_group(src, n, m) for _, n, m in FT_MEASURES] + [_nevir(src)]
        after = [_group(ft, n, m) for _, n, m in FT_MEASURES] + [_nevir(ft)]
        rows.append([f"{src} as released"] + [_fmt(v) for v in before])
        rows.append([f"{ft} (fine-tuned)"] + [_fmt(v) for v in after])
        rows.append(["  change"] + ["—" if a is None or b is None else f"{a - b:+.3f}"
                                    for b, a in zip(before, after)])
    header = ["Model"] + [label for label, _, _ in FT_MEASURES] + ["NevIR"]
    return (["## As released vs fine-tuned on our training split", "",
             "Each published model is trained further on exactly the data our models use (the 15,761 MS MARCO "
             "training queries of the 1M subset, the same BM25 hard negatives, 2,000 steps, checkpoint chosen "
             "on the same validation queries), keeping its own head, pooling, prefixes and input limit. "
             "Gains in-domain with losses out of domain mean the extra training narrowed the model.", ""]
            + _table(header, rows))


def sec_ft_bootstrap() -> list[str]:
    rows = []
    for ft in FT:
        src = ENCODERS[ft].finetuned_from
        for c, m in [("msmarco-dev", "mrr@10"), ("trec-dl19", "ndcg@10"), ("trec-dl20", "ndcg@10")]:
            ev = _eval(c)
            if ft in ev and src in ev:
                r = metrics.paired_bootstrap({q: v[m] for q, v in ev[src]["per_query"].items()},
                                             {q: v[m] for q, v in ev[ft]["per_query"].items()})
                rows.append([ft, c, m, f"{r['mean_diff']:+.3f}", f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]"])
    return ["## Fine-tuned minus released (paired bootstrap, 95% interval)", ""] + _table(
        ["Model", "Collection", "Metric", "Mean difference", "95% interval"], rows)


def sec_three_way() -> list[str]:
    """Best as released vs best fine-tuned vs our own models, per measure."""
    rows = []
    for label, names, m in FT_MEASURES:
        rel = [(v, s) for s in PUBLISHED if s != "bm25" and (v := _group(s, names, m)) is not None]
        ft = [(v, s) for s in FT if (v := _group(s, names, m)) is not None]
        ours = [(v, s) for s in OURS if (v := _group(s, names, m)) is not None]
        rows.append([label] + ["—" if not x else f"{max(x)[0]:.3f} ({max(x)[1]})" for x in (rel, ft, ours)])
    return ["## Best as released vs best fine-tuned vs best of ours", ""] + _table(
        ["Measure", "Best as released", "Best fine-tuned on our split", "Best trained from scratch by us"], rows)


def sec_bar_to_beat() -> list[str]:
    rows = []
    for c, m in [("msmarco-dev", "mrr@10"), ("trec-dl19", "ndcg@10"), ("trec-dl20", "ndcg@10")] + \
            [(b, "ndcg@10") for b in BEIR]:
        cand = [(v[m], s) for s, v in _eval(c).items() if m in v and not s.startswith("dense-")]
        if cand:
            v, s = max(cand)
            rows.append([c, m, _fmt(v), s])
    for label, names, m in [("BRIGHT (12-task average)", BRIGHT_NAMES, "ndcg@10"),
                            ("FreshStack (5-domain average)", FRESH, "alpha-ndcg@10"),
                            ("BRIGHT documents (8-task average)", LONG, "ndcg@10")]:
        scored = [(v, s) for s in SYSTEMS + [f"{x}.maxp" for x in SYSTEMS if x != "bm25"]
                  if (v := _group(s, names, m)) is not None]
        if scored:
            v, s = max(scored)
            rows.append([label, m, _fmt(v), s])
    nev = [(v, s) for s in BI + CROSS if (v := _nevir(s)) is not None]
    if nev:
        v, s = max(nev)
        rows.append(["NevIR", "pairwise accuracy", _fmt(v), s])
    return ["## Bar to beat for LayaRanker", "",
            "The best baseline on each collection's headline metric. The main project has to stay above these.",
            ""] + _table(["Collection", "Metric", "Best baseline", "Model"], rows)


# ------------------------------------------------------------------- build

FOLDERS = {
    "01-pretrained-bi-vs-cross": ("Published bi-encoders vs cross-encoders on MS MARCO",
                                  lambda: sec_in_domain(PUBLISHED) + sec_bootstrap(MSMARCO, PUBLISHED)),
    "02-transfer-robustness": ("Transfer and robustness: MS MARCO-trained encoders on other collections",
                               lambda: sec_beir(PUBLISHED) + sec_bright(PUBLISHED) + sec_freshstack(PUBLISHED)
                               + sec_nevir(PUBLISHED) + sec_robustness(PUBLISHED)
                               + sec_bootstrap(list(BEIR), PUBLISHED)),
    "03-first-stage-retrieval": ("First stage: bi-encoders vs BM25", sec_first_stage),
    "04-document-ranking": ("Document ranking: FirstP vs MaxP", lambda: sec_documents(SYSTEMS)),
    "05-trained-bi-vs-cross": ("Our own encoders: controlled bi vs cross, and an LLM reranker",
                               lambda: sec_controlled() + sec_ours_vs_published() + sec_training(OURS)),
    "06-efficiency": ("Efficiency: latency and GPU memory", lambda: sec_efficiency(SYSTEMS)),
    "07-finetuned-existing": ("Existing systems fine-tuned on our training data",
                              lambda: sec_finetuned() + sec_ft_bootstrap() + sec_three_way() + sec_training(FT)),
}


def build() -> Path:
    stamp = ("Generated by `baseline report` from `work/baseline/`. A dash means that run has not "
             "finished yet.")
    for folder, (title, make) in FOLDERS.items():
        d = COMPARISONS / folder
        d.mkdir(parents=True, exist_ok=True)
        (d / "RESULTS.md").write_text("\n".join([f"# {title}", "", stamp, ""] + make()))
    index = (["# Baseline results", "", stamp, "", "Each comparison has its own folder with its question, "
              "commands and results:", ""]
             + [f"- [{title}](comparisons/{folder}/RESULTS.md)" for folder, (title, _) in FOLDERS.items()]
             + [""] + sec_bar_to_beat())
    out = BASE / "RESULTS.md"
    out.write_text("\n".join(index))
    return out
