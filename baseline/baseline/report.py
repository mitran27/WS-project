"""Write one RESULTS.md per comparison folder (baseline/baseline/comparisons/<name>/) plus an index.

Every table is rebuilt from `work/baseline/*/eval.json`, `work/baseline/latency/`,
`work/baseline/nevir/` and the trained models' `training.json`, so rerunning
`baseline report` after any run refreshes every folder.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from baseline.datasets import (BEIR, BEIR_EXTRA, BRIGHT, BRIGHT_LONG, FRESHSTACK, MSMARCO_DOC, MSMARCO_FULL,
                               MSMARCO_TYPO, REPO, WORK)
from baseline.encoders import BI as _ALL_BI, CROSS as _ALL_CROSS, ENCODERS, LATE as _ALL_LATE, available
from decisionranker.eval import metrics

def _main_study(s: str) -> bool:                       # seeds: comparison 10; matched: 12; distillation: 13
    return not (ENCODERS[s].seed_of or ENCODERS[s].matched or ENCODERS[s].study)


BI = [s for s in available(_ALL_BI) if _main_study(s)]
CROSS = [s for s in available(_ALL_CROSS) if _main_study(s)]
SYSTEMS = ["bm25"] + BI + CROSS
PUBLISHED = ["bm25"] + [s for s in BI + CROSS if ENCODERS[s].trained_on != "ours"]
OURS = [s for s in BI + CROSS if ENCODERS[s].trained_on == "ours" and not ENCODERS[s].finetuned_from]
FT = [s for s in BI + CROSS if ENCODERS[s].finetuned_from]
OURS_MAIN = ["ours-modernbert-bi", "ours-modernbert-ce", "ours-qwen3-bi", "ours-qwen3-ce"]
BASE = Path(__file__).resolve().parent             # baseline/baseline
COMPARISONS = BASE / "comparisons"
MSMARCO = ["msmarco-dev", "trec-dl19", "trec-dl20"]
LONG = [f"bright-long-{t}" for t in BRIGHT_LONG]
BRIGHT_NAMES = [f"bright-{t}" for t in BRIGHT]
FRESH = [f"freshstack-{t}" for t in FRESHSTACK]
BEIR_SHORT = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "trec-covid": "TREC-COVID",
              "webis-touche2020": "Touché", "dbpedia-entity": "DBPedia", "fiqa": "FiQA", "arguana": "ArguAna",
              "scidocs": "SCIDOCS", "quora": "Quora", "nq": "NQ", "hotpotqa": "HotpotQA", "fever": "FEVER",
              "climate-fever": "C-FEVER"}
BEIR13 = list(BEIR) + list(BEIR_EXTRA)
FULL, DOC, TYPO = list(MSMARCO_FULL), list(MSMARCO_DOC), list(MSMARCO_TYPO)
# TREC DL 2019 nDCG@10 (x100) from the cross-encoder model cards (https://huggingface.co/cross-encoder/
# ms-marco-MiniLM-L12-v2, "Version 2 models" table, checked 15 Dec 2026). The cards do not state the candidate set;
# sentence-transformers' TREC DL evaluation script reranks the official top-1000, as comparison 08 does.
MODEL_CARD_DL19 = {"tinybert-ce": 69.84, "minilm-l6-ce": 74.30, "minilm-l12-ce": 74.31}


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
    kind = {"bi": "bi", "late": "late interaction"}.get(s.kind, "cross")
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


def sec_controlled(bi_key: str = "ours-modernbert-bi", ce_key: str = "ours-modernbert-ce",
                   backbone: str = "ModernBERT-base") -> list[str]:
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
    return [f"## Same backbone ({backbone}), same data: bi-encoder vs cross-encoder", "",
            f"Both are {backbone} trained by us on the same 15,761 MS MARCO training queries with the "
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
                    + [_fmt(_group(s, names, m)) for s in OURS_MAIN])
    return ["## Our encoders against the best published model", ""] + _table(
        ["Measure", "Best published"] + OURS_MAIN, rows)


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


# ------------------------------------------------- standard benchmarks, typos, seeds (comparisons 08-10)

def _per_query(name: str, system: str, metric: str) -> dict[str, float]:
    pq = _eval(name).get(system, {}).get("per_query", {})
    return {f"{name}:{q}": v[metric] for q, v in pq.items()}


def _pooled(names: list[str], system: str, metric: str = "ndcg@10"):
    """Mean over the queries of several collections together (DL19 and DL20 as one 97-query set)."""
    vals = {}
    for n in names:
        part = _per_query(n, system, metric)
        if not part:
            return None
        vals |= part
    return float(np.mean(list(vals.values()))) if vals else None


def sec_trec_full(systems: list[str]) -> list[str]:
    rows = []
    for s in systems:
        if s == "bm25":                          # the passage lists are in no rank order; BM25 has no MaxP
            rows.append([_label(s), "n/a", "n/a", "n/a", _fmt(_get(DOC[0], s, "ndcg@10")), "n/a",
                         _fmt(_get(DOC[1], s, "ndcg@10")), "n/a"])
            continue
        rows.append([_label(s)] + [_fmt(_get(c, s, "ndcg@10")) for c in FULL] + [_fmt(_pooled(FULL, s))]
                    + [_fmt(_get(c, x, "ndcg@10")) for c in DOC for x in (s, f"{s}.maxp")])
    return (["## TREC DL on the full MS MARCO collections (nDCG@10)", "",
             "Passages: every model reranks the official top-1000 of each judged query (43 and 54 queries), the protocol "
             "of sentence-transformers' TREC DL evaluation script (examples/training/ms_marco). That list is in no rank order, so it gives no "
             "BM25 row (Anserini's BM25 scores about 0.506 and 0.480 on the full collection). Documents: the official "
             "BM25 top-100 (43 and 45 queries); FirstP reads the start of each document, MaxP the best of its first "
             "four 200-word windows.", ""]
            + _table(["System", "DL19 passages", "DL20 passages", "Both (97 q)", "DL19 docs FirstP", "DL19 docs MaxP",
                      "DL20 docs FirstP", "DL20 docs MaxP"], _bold_best(rows)))


def sec_model_cards() -> list[str]:
    rows = []
    for s, card in MODEL_CARD_DL19.items():
        v = _get("trec-dl19-full", s, "ndcg@10")
        rows.append([s, f"{card:.2f}", "—" if v is None else f"{100 * v:.2f}",
                     "—" if v is None else f"{100 * v - card:+.2f}"])
    return (["## Reproducing the published TREC DL 2019 figures", "",
             "The official top-1000, queries, judgments and nDCG@10, as in sentence-transformers' evaluation script; a match within a few tenths shows "
             "the pipeline (inputs, truncation, scoring, evaluation) is the published one. Differences of that size "
             "come from fp16 inference on a T4.", ""]
            + _table(["Model", "Model card nDCG@10", "Measured here", "Difference"], rows))


def sec_beir13(systems: list[str]) -> list[str]:
    rows = []
    for s in systems:
        vals = [_get(b, s, "ndcg@10") for b in BEIR_EXTRA]
        rows.append([_label(s)] + [_fmt(v) for v in vals] + [_fmt(_mean(vals)),
                                                            _fmt(_group(s, BEIR13, "ndcg@10"))])
    return (["## Eight more BEIR sets (nDCG@10, BM25 top-100, at most 500 seeded test queries each)", "",
             "With the five sets of comparison 02, 13 of BEIR's 18 sets (the rest are licensed, unavailable, or "
             "CQADupStack's 12 forums). A document whose id equals the query's own is removed, as BEIR does.", ""]
            + _table(["System"] + [BEIR_SHORT[b] for b in BEIR_EXTRA] + ["Average (8)", "Average (13)"],
                     _bold_best(rows)))


def sec_rank_agreement(systems: list[str]) -> list[str]:
    """Kendall tau between the in-domain ranking of the models and their ranking elsewhere."""
    from scipy.stats import kendalltau
    models = [s for s in systems if s != "bm25"]
    base = {s: _group(s, ["trec-dl19", "trec-dl20"], "ndcg@10") for s in models}
    targets = [("TREC DL full collection (passages)", lambda s: _pooled(FULL, s)),
               ("TREC DL documents (FirstP)", lambda s: _pooled(DOC, s)),
               ("BEIR (13 sets)", lambda s: _group(s, BEIR13, "ndcg@10")),
               ("BRIGHT (12 tasks)", lambda s: _group(s, BRIGHT_NAMES, "ndcg@10")),
               ("FreshStack (5 domains)", lambda s: _group(s, FRESH, "alpha-ndcg@10")),
               ("NevIR", _nevir), ("Queries with a typo", lambda s: _pooled(TYPO, s))]
    rows = []
    for label, f in targets:
        pairs = [(base[s], v) for s in models if base[s] is not None and (v := f(s)) is not None]
        if len(pairs) >= 4:
            tau, p = kendalltau(*zip(*pairs))
            rows.append([label, str(len(pairs)), f"{tau:+.2f}", f"{p:.3f}"])
    return (["## Does the in-domain ranking of models carry over? (Kendall τ)", "",
             "τ between the models' order on TREC DL 2019+2020 (course subset) and their order on each other "
             "collection. Near 1: the in-domain winner wins there too; near 0: in-domain results say little.", ""]
            + _table(["Collection", "Models", "Kendall τ", "p"], rows))


def sec_typos(systems: list[str]) -> list[str]:
    clean = ["trec-dl19", "trec-dl20"]
    rows, drops = [], {"bi": [], "cross": []}
    for s in [x for x in systems if x != "bm25"]:
        a = _per_query(clean[0], s, "ndcg@10") | _per_query(clean[1], s, "ndcg@10")
        b = {k.replace("trec-dl19:", "trec-dl19-typo:").replace("trec-dl20:", "trec-dl20-typo:"): v
             for k, v in a.items()}
        t = _per_query(TYPO[0], s, "ndcg@10") | _per_query(TYPO[1], s, "ndcg@10")
        if not a or not t:
            rows.append([_label(s), _fmt(_pooled(clean, s)), "—", "—", "—", "—"])
            continue
        r = metrics.paired_bootstrap(b, t)
        ca = float(np.mean(list(a.values())))
        rows.append([_label(s), _fmt(ca), _fmt(float(np.mean(list(t.values())))), f"{r['mean_diff']:+.3f}",
                     f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]", f"{100 * r['mean_diff'] / ca:+.1f}%"])
        if not ENCODERS[s].finetuned_from:
            drops[ENCODERS[s].kind].append(r["mean_diff"] / ca)
    summary = [[k, str(len(v)), "—" if not v else f"{100 * np.mean(v):+.1f}%"] for k, v in drops.items()]
    return (["## One typo per query (TREC DL 2019+2020, 97 queries, same candidates)", "",
             "Each query gets one deterministic typo (swap, drop, repeat or neighbouring key, in one word of four "
             "or more letters; Zhuang & Zuccon 2021). The candidates stay the clean query's BM25 top-100, so the "
             "change is the reranker's own sensitivity. The nine BERT-size released models were scored with typos on "
             "CPU in fp32, everything else on a T4 in fp16; rescoring minilm-l12-ce's clean DL 2019 run in fp32 "
             "changes nDCG@10 by 0.0008 per query on average (0.7465 vs 0.7458), far below the typo effects.", ""]
            + _table(["System", "Clean nDCG@10", "With typo", "Change", "95% interval", "Relative"], rows)
            + ["### Mean relative change by architecture (released and our own models)", ""]
            + _table(["Architecture", "Models", "Mean relative change"], summary))


SEED_MEASURES = [("Dev MRR@10", ["msmarco-dev"], "mrr@10"), ("DL19 nDCG@10", ["trec-dl19"], "ndcg@10"),
                 ("DL20 nDCG@10", ["trec-dl20"], "ndcg@10"), ("BEIR (5) nDCG@10", list(BEIR), "ndcg@10"),
                 ("DL19+20 with typo", TYPO, "pooled")]


def _seed_value(key: str, names: list[str], m: str):
    return _pooled(names, key) if m == "pooled" else _group(key, names, m)


def sec_seeds() -> list[str]:
    rows, gaps = [], []
    for main in ("ours-modernbert-bi", "ours-modernbert-ce"):
        keys = [main] + [k for k in ENCODERS if ENCODERS[k].seed_of == main]
        vals = [[_seed_value(k, n, m) for k in keys] for _, n, m in SEED_MEASURES]
        for k, col in zip(keys, zip(*vals)):
            rows.append([k] + [_fmt(v) for v in col])
        rows.append([f"{main}: mean ± sd"] + ["—" if None in v else f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"
                                              for v in vals])
    bi = ["ours-modernbert-bi"] + [k for k in ENCODERS if ENCODERS[k].seed_of == "ours-modernbert-bi"]
    ce = ["ours-modernbert-ce"] + [k for k in ENCODERS if ENCODERS[k].seed_of == "ours-modernbert-ce"]
    for label, n, m in SEED_MEASURES:
        d = [None if None in (x := _seed_value(c, n, m), y := _seed_value(b, n, m)) else x - y for b, c in zip(bi, ce)]
        gaps.append([label] + [_fmt(v) for v in d]
                    + ["—" if None in d else f"{np.mean(d):+.3f} ± {np.std(d, ddof=1):.3f}"])
    return (["## Training seeds 13 (the main models), 14 and 15", "",
             "The ModernBERT pair retrained twice more with only the seed changed (initialisation, data order, "
             "negative sampling).", ""]
            + _table(["Model"] + [l for l, _, _ in SEED_MEASURES], rows)
            + ["### Cross − bi, paired by seed", ""]
            + _table(["Measure", "Seed 13", "Seed 14", "Seed 15", "Mean ± sd"], gaps))


# ------------------------------------------------------------- matched supervision (comparison 12)

MATCHED_MEASURES = [("Dev MRR@10", ["msmarco-dev"], "mrr@10"), ("DL19+20 nDCG@10", ["trec-dl19", "trec-dl20"], "pooled"),
                    ("BEIR (5)", list(BEIR), "ndcg@10"), ("BRIGHT (12)", BRIGHT_NAMES, "ndcg@10"),
                    ("FreshStack α-nDCG@10", FRESH, "alpha-ndcg@10"), ("NevIR", [], "nevir")]
MATCHED_SEEDS = (13, 14, 15)


def _matched_value(key: str, names: list[str], m: str):
    return _nevir(key) if m == "nevir" else _seed_value(key, names, m)


def _matched_keys(kind: str, lr: str) -> list[str]:
    if lr == "original":
        main = f"ours-modernbert-{kind}"
        return [main] + [k for k in ENCODERS if ENCODERS[k].seed_of == main]
    return [f"matched-{kind}-{lr}-s{s}" for s in MATCHED_SEEDS]


def _seed_mean_per_query(keys: list[str], names: list[str], metric: str) -> dict[str, float]:
    per = {}
    for k in keys:
        d = {}
        for n in names:
            d |= _per_query(n, k, metric)
        per[k] = d
    if not per or not all(per.values()):
        return {}
    common = set.intersection(*(set(d) for d in per.values()))
    return {q: float(np.mean([per[k][q] for k in keys])) for q in common}


def _seed_cell(v: list, sign: str = "") -> str:
    """mean ± sd over seeds; when only seed 13 exists (original recipes outside comparison 10's
    collections), that one value in brackets."""
    if None not in v:
        return f"{np.mean(v):{sign}.3f} ± {np.std(v, ddof=1):.3f}"
    return f"({v[0]:{sign}.3f}, seed 13)" if v[0] is not None and all(x is None for x in v[1:]) else "—"


def sec_matched() -> list[str]:
    rows, gaps, tests = [], [], []
    recipes = [("original", "comparison 05/10 recipes"), ("lr3", "matched, lr 3e-5"), ("lr5", "matched, lr 5e-5")]
    for lr, label in recipes:
        for kind in ("bi", "ce"):
            keys = _matched_keys(kind, lr)
            vals = [[_matched_value(k, n, m) for k in keys] for _, n, m in MATCHED_MEASURES]
            rows.append([f"{label}: {'bi' if kind == 'bi' else 'cross'}"] + [_seed_cell(v) for v in vals])
        bi, ce = _matched_keys("bi", lr), _matched_keys("ce", lr)
        row = [label]
        for _, n, m in MATCHED_MEASURES:
            d = [None if None in (x := _matched_value(c, n, m), y := _matched_value(b, n, m)) else x - y
                 for b, c in zip(bi, ce)]
            row.append(_seed_cell(d, "+"))
        gaps.append(row)
        for name, cols, metric in (("TREC DL 2019+2020 nDCG@10", ["trec-dl19", "trec-dl20"], "ndcg@10"),
                                   ("MS MARCO dev MRR@10", ["msmarco-dev"], "mrr@10")):
            a, b = _seed_mean_per_query(bi, cols, metric), _seed_mean_per_query(ce, cols, metric)
            if a and b:
                r = metrics.paired_bootstrap(a, b)                       # cross − bi
                tests.append([label, name, f"{r['mean_diff']:+.3f}", f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]",
                              str(r["queries"])])
    header = [l for l, _, _ in MATCHED_MEASURES]
    return (["## Bi vs cross under matched supervision", "",
             "Our ModernBERT-base pair retrained so that only the architecture differs: both draw the same 8 queries "
             "per step and the same group of 1 judged positive + 7 BM25 negatives per query, minimise the same "
             "listwise softmax cross-entropy over that group (the bi-encoder scores it by cosine / 0.05, with no "
             "in-batch negatives), and share steps (2,000), schedule, validation and checkpoint choice. Two learning "
             "rates (the cross-encoder's original 3e-5 and the bi-encoder's original 5e-5), three seeds each. The "
             "first rows repeat the original recipes of comparisons 05 and 10 (different batches, negatives and "
             "losses) for reference. Values are mean ± sd over seeds 13, 14, 15. The original recipes' seeds 14 and 15 were "
             "scored only on MS MARCO and BEIR (comparison 10), so their BRIGHT, FreshStack and NevIR cells give the "
             "seed-13 value of comparison 05 in brackets.", ""]
            + _table(["Recipe: model"] + header, rows)
            + ["### Cross − bi, paired by seed (mean ± sd)", ""]
            + _table(["Recipe"] + header, gaps)
            + ["### Cross − bi on seed-averaged per-query scores (95% paired bootstrap interval)", ""]
            + _table(["Recipe", "Collection", "Difference", "95% interval", "Queries"], tests))


# ------------------------------------------------------------------ distillation (comparison 13)

def _distill_keys(size: str, kind: str) -> list[str]:
    return [k for k in ENCODERS if ENCODERS[k].study == "student" and k.startswith(f"distill-{size}-{kind}-")]


def _best_published(kind: str, names: list[str], m: str):
    pool = [s for s in PUBLISHED if s != "bm25" and (s in CROSS if kind == "cross" else s in BI)]
    vals = [(v, s) for s in pool if (v := _matched_value(s, names, m)) is not None]
    return max(vals) if vals else (None, "—")


def sec_distill() -> list[str]:
    header = [l for l, _, _ in MATCHED_MEASURES]
    groups = [("Teacher: Ettin-400m (published, 400M)", ["ettin-reranker-400m"]),
              ("Distilled ModernBERT-large cross (395M)", _distill_keys("large", "ce")),
              ("Distilled ModernBERT-large bi (395M)", _distill_keys("large", "bi")),
              ("Distilled ModernBERT-base cross (149M)", _distill_keys("base", "ce")),
              ("Distilled ModernBERT-base bi (149M)", _distill_keys("base", "bi")),
              ("Label-trained ModernBERT-base cross (comparison 05/10)", _matched_keys("ce", "original")),
              ("Label-trained ModernBERT-base bi (comparison 05/10)", _matched_keys("bi", "original"))]
    rows = []
    for label, keys in groups:
        vals = [[_matched_value(k, n, m) for k in keys] for _, n, m in MATCHED_MEASURES]
        rows.append([f"{label}, {len(keys)} seed{'s' if len(keys) > 1 else ''}"]
                    + [_seed_cell(v) if len(v) > 1 else _fmt(v[0]) for v in vals])
    for kind in ("cross", "bi"):
        best = [_best_published(kind, n, m) for _, n, m in MATCHED_MEASURES]
        rows.append([f"Best published {kind}-encoder of each column"] + [f"{_fmt(v)} ({k})" for v, k in best])
    tests = []
    contrasts = [("base cross: distilled − label-trained", _distill_keys("base", "ce"), _matched_keys("ce", "original")),
                 ("base bi: distilled − label-trained", _distill_keys("base", "bi"), _matched_keys("bi", "original")),
                 ("large cross − base cross (distilled)", _distill_keys("large", "ce"), _distill_keys("base", "ce")),
                 ("large cross − teacher", _distill_keys("large", "ce"), ["ettin-reranker-400m"]),
                 ("base cross − base bi (distilled)", _distill_keys("base", "ce"), _distill_keys("base", "bi")),
                 ("large cross − large bi (distilled)", _distill_keys("large", "ce"), _distill_keys("large", "bi"))]
    for name, cols, metric in (("TREC DL 2019+2020 nDCG@10", ["trec-dl19", "trec-dl20"], "ndcg@10"),
                               ("MS MARCO dev MRR@10", ["msmarco-dev"], "mrr@10")):
        for label, a_keys, b_keys in contrasts:
            a, b = _seed_mean_per_query(a_keys, cols, metric), _seed_mean_per_query(b_keys, cols, metric)
            if a and b:
                r = metrics.paired_bootstrap(b, a)                       # a − b
                tests.append([label, name, f"{r['mean_diff']:+.3f}", f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]",
                              str(r["queries"])])
        for kind in ("cross", "bi"):
            ref = max(((v, s) for s in PUBLISHED if s != "bm25" and (s in CROSS if kind == "cross" else s in BI)
                       and (v := _pooled(cols, s, metric)) is not None), default=(None, None))[1]
            student = _distill_keys("large", "ce" if kind == "cross" else "bi")
            a, b = _seed_mean_per_query(student, cols, metric), _seed_mean_per_query([ref], cols, metric) if ref else {}
            if a and b:
                r = metrics.paired_bootstrap(b, a)
                tests.append([f"large {kind} (distilled) − best published {kind} ({ref})", name,
                              f"{r['mean_diff']:+.3f}", f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]", str(r["queries"])])
    return (["## Distilling Ettin-400m into our own encoders", "",
             "ModernBERT-base and ModernBERT-large students, each as a bi-encoder and as a cross-encoder, trained for one "
             "pass over 58,199 MS MARCO training queries on the teacher's scores for 32 BM25 candidates per query "
             "(16 sampled per step), with the same listwise KL loss and the same groups for both architectures. "
             "Selection on the same 200 validation queries as every trained model. Base: mean ± sd over seeds 13-15; "
             "large: seed 13. The label-trained rows are the comparison 05/10 models (seed-13 value in brackets where "
             "only seed 13 was scored).", ""]
            + _table(["Model"] + header, rows)
            + ["### Paired differences on seed-averaged per-query scores (95% bootstrap interval)", ""]
            + _table(["Contrast", "Collection", "Difference", "95% interval", "Queries"], tests))


# ------------------------------------------------------------------- build

LATE = available(_ALL_LATE)
LATE_GROUPS = [  # (label, collections, metric, pooled over queries?)
    ("MS MARCO dev, MRR@10", ["msmarco-dev"], "mrr@10", True),
    ("TREC DL 2019+2020, 100 candidates", ["trec-dl19", "trec-dl20"], "ndcg@10", True),
    ("TREC DL 2019+2020, full collection (top 1,000)", FULL, "ndcg@10", True),
    ("TREC DL documents, FirstP", DOC, "ndcg@10", True),
    ("BEIR, 13 sets (mean)", BEIR13, "ndcg@10", False),
    ("BRIGHT, 12 tasks (mean)", BRIGHT_NAMES, "ndcg@10", False),
    ("FreshStack (mean, alpha-nDCG@10)", FRESH, "alpha-ndcg@10", False),
    ("BRIGHT long documents, FirstP (mean)", LONG, "ndcg@10", False),
    ("TREC DL 2019+2020 with one typo", TYPO, "ndcg@10", True),
]


def _late_value(system: str, names: list[str], metric: str, pooled: bool):
    return _pooled(names, system, metric) if pooled else _group(system, names, metric)


def sec_late(late: list[str] | None = None) -> list[str]:
    """Late interaction against the best published bi-encoder and cross-encoder of each row."""
    late = late if late is not None else LATE
    pub = [s for s in PUBLISHED if s != "bm25"]
    rows = []
    for label, names, metric, pooled in LATE_GROUPS:
        best = {}
        for kind, members in (("bi", [s for s in pub if s in BI]), ("cross", [s for s in pub if s in CROSS])):
            vals = [(v, s) for s in members if (v := _late_value(s, names, metric, pooled)) is not None]
            best[kind] = max(vals) if vals else (None, "—")
        for m in late:
            v = _late_value(m, names, metric, pooled)
            rows.append([label, _fmt(v), f"{_fmt(best['bi'][0])} ({best['bi'][1]})",
                         f"{_fmt(best['cross'][0])} ({best['cross'][1]})"])
    nv = [[m, _fmt(_nevir(m)), _fmt(max((v for s in pub if s in BI and (v := _nevir(s)) is not None), default=None)),
           _fmt(max((v for s in pub if s in CROSS and (v := _nevir(s)) is not None), default=None))] for m in late]
    tests = []
    for m in late:                                # paired bootstrap on the 97 TREC DL queries
        a = _per_query("trec-dl19", m, "ndcg@10") | _per_query("trec-dl20", m, "ndcg@10")
        for kind, members in (("best bi-encoder", [s for s in pub if s in BI]), ("best cross-encoder", [s for s in pub if s in CROSS])):
            vals = [(v, s) for s in members if (v := _pooled(["trec-dl19", "trec-dl20"], s)) is not None]
            if not a or not vals:
                continue
            ref = max(vals)[1]
            b = _per_query("trec-dl19", ref, "ndcg@10") | _per_query("trec-dl20", ref, "ndcg@10")
            common = sorted(set(a) & set(b))
            r = metrics.paired_bootstrap({q: b[q] for q in common}, {q: a[q] for q in common})   # second − first
            tests.append([f"{m} − {ref} ({kind})", f"{r['mean_diff']:+.3f}", f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]",
                          str(len(common))])
    return (["## Late interaction (ColBERTv2) against the best bi-encoder and cross-encoder", "",
             "ColBERTv2 encodes query and passage separately, like a bi-encoder, but keeps one 128-d vector per token "
             "and scores by MaxSim: each query token's best match in the passage, summed. Passage token vectors can be "
             "stored, so it sits between the two architectures in cost. It reranks the same candidates as every other "
             "model. Best = best published model of that architecture on that row.", ""]
            + _table(["Collection", "ColBERTv2", "Best bi-encoder", "Best cross-encoder"], rows)
            + ["### NevIR (negation, pairwise accuracy)", ""]
            + _table(["System", "Accuracy", "Best bi-encoder", "Best cross-encoder"], nv)
            + ["### Paired difference on TREC DL 2019+2020 (nDCG@10, 95% bootstrap interval)", ""]
            + _table(["Comparison", "Difference", "95% interval", "Queries"], tests)
            + sec_efficiency(late))


FOLDERS = {
    "01-pretrained-bi-vs-cross": ("Published bi-encoders vs cross-encoders on MS MARCO",
                                  lambda: sec_in_domain(PUBLISHED) + sec_bootstrap(MSMARCO, PUBLISHED)),
    "02-transfer-robustness": ("Transfer and robustness: MS MARCO-trained encoders on other collections",
                               lambda: sec_beir(PUBLISHED) + sec_bright(PUBLISHED) + sec_freshstack(PUBLISHED)
                               + sec_nevir(PUBLISHED) + sec_robustness(PUBLISHED)
                               + sec_bootstrap(list(BEIR), PUBLISHED)),
    "03-first-stage-retrieval": ("First stage: bi-encoders vs BM25", sec_first_stage),
    "04-document-ranking": ("Document ranking: FirstP vs MaxP", lambda: sec_documents(SYSTEMS)),
    "05-trained-bi-vs-cross": ("Our own encoders: controlled bi vs cross on an encoder and on an LLM backbone",
                               lambda: sec_controlled() + sec_controlled("ours-qwen3-bi", "ours-qwen3-ce", "Qwen3-0.6B")
                               + sec_ours_vs_published() + sec_training(OURS)),
    "06-efficiency": ("Efficiency: latency and GPU memory", lambda: sec_efficiency(SYSTEMS)),
    "07-finetuned-existing": ("Existing systems fine-tuned on our training data",
                              lambda: sec_finetuned() + sec_ft_bootstrap() + sec_three_way() + sec_training(FT)),
    "08-standard-benchmarks": ("Standard benchmarks: TREC DL on the full collections and 13 BEIR sets",
                               lambda: sec_model_cards() + sec_trec_full(PUBLISHED + OURS) + sec_beir13(PUBLISHED + OURS)
                               + sec_bootstrap(FULL + DOC + list(BEIR_EXTRA), PUBLISHED + OURS)
                               + sec_rank_agreement(PUBLISHED + OURS)),
    "09-query-typos": ("Robustness to query typos", lambda: sec_typos(PUBLISHED + OURS + FT)),
    "10-training-seeds": ("How much is seed noise? Our ModernBERT pair over three training seeds",
                          lambda: sec_seeds() + sec_training([k for k in ENCODERS if ENCODERS[k].seed_of])),
    "11-late-interaction": ("Late interaction: ColBERTv2 as a third architecture", lambda: sec_late()),
    "12-matched-supervision": ("Bi vs cross with matched supervision",
                               lambda: sec_matched() + sec_training([k for k in ENCODERS if ENCODERS[k].matched])),
    "13-distillation": ("Distilling Ettin-400m into our own bi- and cross-encoders",
                        lambda: sec_distill() + sec_training([k for k in ENCODERS if ENCODERS[k].study == "student"])),
}


def build() -> Path:
    found = sorted(q.parent.name for q in WORK.glob("*/eval.json")) if WORK.exists() else []
    if not found:                                     # a fresh checkout has no logs: never overwrite the supplied reports
        raise SystemExit(f"baseline report: no run logs under {WORK} (*/eval.json), so the supplied "
                         f"comparisons/*/RESULTS.md are left unchanged. To read them: python baseline/run.py")
    stamp = "Generated by `baseline report` from `work/baseline/`."
    for folder, (title, make) in FOLDERS.items():
        d = COMPARISONS / folder
        d.mkdir(parents=True, exist_ok=True)
        body = make()
        dash = any("| - |" in line or "| – |" in line for line in body)
        note = stamp + (" A dash means that run has not finished yet." if dash else "")
        (d / "RESULTS.md").write_text("\n".join([f"# {title}", "", note, ""] + body))
    index = (["# Baseline results", "", stamp, "", "Each comparison has its own folder with its question, "
              "commands and results:", ""]
             + [f"- [{title}](comparisons/{folder}/RESULTS.md)" for folder, (title, _) in FOLDERS.items()]
             + [""] + sec_bar_to_beat())
    out = BASE / "RESULTS.md"
    out.write_text("\n".join(index))
    return out
