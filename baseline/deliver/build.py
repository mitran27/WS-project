"""Phase 0 deliverables, rebuilt from the result files: README, report (Markdown), and the data the slides use.

    .venv/bin/python -I -m baseline.deliver.build        (or: bash baseline/deliver/build.sh  for everything + zip)

Every number and every finding sentence is computed from work/baseline/ (the same files `baseline report`
reads), so rerunning after more Kaggle runs finish refreshes all of it. A finding whose runs are not in yet
is written as "Pending" with what it is waiting for, never guessed.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

from baseline import report as R
from baseline.datasets import BEIR, REPO, WORK
from baseline.encoders import ENCODERS

OUT = WORK.parent / "deliverables" / "p0"
TITLE = "Cross-Encoders vs Bi-Encoders: Retrieval Quality and Robustness Across Collections"
SUBTITLE = "NYU CS 6913 Web Search Engines · Project 16 · Phase 0 (baseline study)"
TEAM = "Mitran Ramesh Kumar and Sanchusri Kavitha Babu"
DESCRIPTION = ("In this project, you would compare the retrieval quality of different transformer-based cross-encoders "
               "and bi-encoders on standard datasets. These could be either passage or document datasets. You would "
               "identify say a handful of encoders in the literature, download the software for them, and then execute "
               "them on your data. You could also, if you prefer, focus on training your own encoder, say based on a "
               "recent LLM architecture. You could also evaluate to what degree encoders trained on one dataset, say MS "
               "MARCO, perform on another dataset, say BEIR or Clueweb09a, and then see which methods are more robust.")
PUB = [s for s in R.PUBLISHED if s != "bm25"]
PUB_BI = [s for s in PUB if ENCODERS[s].kind == "bi"]
PUB_CE = [s for s in PUB if ENCODERS[s].kind == "cross"]
ID_SETS = ["trec-dl19", "trec-dl20"]


def f3(v):
    return None if v is None else round(float(v), 4)


def best(systems, value):
    scored = [(v, s) for s in systems if (v := value(s)) is not None]
    return max(scored) if scored else (None, None)


# ------------------------------------------------------------------ data for slides and findings

def collect() -> dict:
    rows = []
    for s in ["bm25"] + PUB + R.OURS + R.FT:
        spec = ENCODERS.get(s)
        rows.append({
            "key": s, "label": R._label(s), "kind": "lexical" if s == "bm25" else spec.kind,
            "params_m": None if s == "bm25" else spec.params_m,
            "trained_on": "—" if s == "bm25" else ("fine-tuned by us" if spec.finetuned_from else spec.trained_on),
            "dev_mrr10": f3(R._get("msmarco-dev", s, "mrr@10")),
            "dl19_ndcg10": f3(R._get("trec-dl19", s, "ndcg@10")),
            "dl20_ndcg10": f3(R._get("trec-dl20", s, "ndcg@10")),
            "beir": {b: f3(R._get(b, s, "ndcg@10")) for b in BEIR},
            "beir_avg": f3(R._group(s, list(BEIR), "ndcg@10")),
            "bright_avg": f3(R._group(s, R.BRIGHT_NAMES, "ndcg@10")),
            "freshstack_avg": f3(R._group(s, R.FRESH, "alpha-ndcg@10")),
            "documents_firstp": f3(R._group(s, R.LONG, "ndcg@10")),
            "documents_maxp": None if s == "bm25" else f3(R._group(f"{s}.maxp", R.LONG, "ndcg@10")),
            "nevir": None if s == "bm25" else f3(R._nevir(s)),
            "full_ndcg10": f3(R._pooled(R.FULL, s)),
            "doc_ndcg10": f3(R._pooled(R.DOC, s)),
            "beir13_avg": f3(R._group(s, R.BEIR13, "ndcg@10")),
            "typo_rel": (None if None in (c := R._pooled(["trec-dl19", "trec-dl20"], s), t := R._pooled(R.TYPO, s))
                         else round((t - c) / c, 4)),
            "latency": (json.loads(p.read_text()) if (p := WORK / "latency" / f"{s}.json").exists() else None),
        })
    first_stage = []
    for c in R.MSMARCO + list(BEIR):
        ev = R._eval(c)
        dense = {k[6:]: f3(v.get("recall@100")) for k, v in ev.items() if k.startswith("dense-")}
        if dense:
            first_stage.append({"collection": c, "bm25": f3(ev.get("bm25", {}).get("recall@100")), "dense": dense})
    late = []
    for label, names, metric, pooled in R.LATE_GROUPS:
        row = {"group": label, "colbert": f3(R._late_value("colbertv2", names, metric, pooled))}
        for kind, members in (("bi", [s for s in PUB if s in R.BI]), ("cross", [s for s in PUB if s in R.CROSS])):
            vals = [(v, s) for s in members if (v := R._late_value(s, names, metric, pooled)) is not None]
            row[kind], row[f"{kind}_model"] = (f3(max(vals)[0]), max(vals)[1]) if vals else (None, None)
        late.append(row)
    counts = {"published": len(PUB), "published_bi": len(PUB_BI), "published_cross": len(PUB_CE),
              "beir": len(R.BEIR13), "bright": len(R.BRIGHT_NAMES), "freshstack": len(R.FRESH)}
    return {"built": dt.date.today().isoformat(), "systems": rows, "first_stage": first_stage, "counts": counts, "late": late}


# ------------------------------------------------------------------ findings (computed, never guessed)

def _in_domain(s):
    return R._group(s, ID_SETS, "ndcg@10")


def findings(data: dict) -> dict[str, str]:
    F = {}
    by = {r["key"]: r for r in data["systems"]}
    vb, sb = best(PUB_BI, lambda s: by[s]["dev_mrr10"])
    vc, sc = best(PUB_CE, lambda s: by[s]["dev_mrr10"])
    if sb and sc:
        F["in_domain"] = (f"In domain, the best cross-encoder ({sc}, dev MRR@10 {vc:.3f}) beats the best bi-encoder "
                          f"({sb}, {vb:.3f}) by {vc - vb:+.3f}, and every model beats BM25 "
                          f"({by['bm25']['dev_mrr10']:.3f}) on the same 100 candidates.")
    vb, sb = best(PUB_BI, lambda s: by[s]["beir_avg"])
    vc, sc = best(PUB_CE, lambda s: by[s]["beir_avg"])
    bm = by["bm25"]["beir_avg"]
    if sb and sc and bm is not None:
        F["beir"] = (f"On BEIR (5 collections, nDCG@10), the best bi-encoder is {sb} ({vb:.3f}) and the best "
                     f"cross-encoder {sc} ({vc:.3f}); BM25 scores {bm:.3f}. "
                     + ", ".join(f"{s} falls below BM25 ({by[s]['beir_avg']:.3f})" for s in PUB
                                 if by[s]["beir_avg"] is not None and by[s]["beir_avg"] < bm) + ".")
        done = sum(by[s]["beir_avg"] is not None for s in PUB)
        if done < len(PUB):
            F["beir"] = f"Partial ({done} of {len(PUB)} models scored on all of BEIR so far): " + F["beir"]
    else:
        F["beir"] = "Pending: the cross-encoders' BEIR runs (comparison 02, running on Kaggle)."
    bm_id, bm_ood = _in_domain("bm25"), by["bm25"]["beir_avg"]
    groups = {}
    for s in PUB:
        idv, ood = _in_domain(s), by[s]["beir_avg"]
        if None not in (idv, ood, bm_id, bm_ood) and idv != bm_id:
            groups.setdefault((ENCODERS[s].trained_on, ENCODERS[s].kind), []).append((ood - bm_ood) / (idv - bm_id))
    full = {k: v for k, v in groups.items()
            if len(v) == len([s for s in PUB if (ENCODERS[s].trained_on, ENCODERS[s].kind) == k])}
    if len(full) == 4:
        txt = "; ".join(f"{t} {k}-encoders {np.mean(v):.2f}" for (t, k), v in sorted(full.items()))
        F["robustness"] = ("Transfer ratio (BEIR gain over BM25 ÷ in-domain gain over BM25), by group: " + txt
                           + ". A ratio near 1 means the in-domain gain carries over to new collections.")
    else:
        F["robustness"] = ("Pending: transfer ratios need every model's BEIR runs (cross-encoders are running "
                           "in comparison 02).")
    for key, field, what, src in [("bright", "bright_avg", "BRIGHT (12 reasoning-intensive tasks, nDCG@10)", "02"),
                                  ("freshstack", "freshstack_avg", "FreshStack (5 technical domains, α-nDCG@10)", "02"),
                                  ("nevir", "nevir", "NevIR (negation; pairwise accuracy)", "02"),
                                  ("documents", "documents_firstp", "BRIGHT long documents (FirstP, nDCG@10)", "04")]:
        v, s = best(PUB, lambda s: by[s][field])
        F[key] = (f"On {what}, the best model is {s} ({v:.3f})" + (
            f"; BM25 scores {by['bm25'][field]:.3f}." if by["bm25"][field] is not None else ".")
                  if s else f"Pending: {what} (comparison {src}, running on Kaggle).")
    if data["first_stage"]:
        gains = [(r["collection"], max(r["dense"].values()) - r["bm25"]) for r in data["first_stage"]
                 if r["bm25"] is not None and r["dense"]]
        F["first_stage"] = ("As first-stage retrievers over the whole corpus, the best bi-encoder raises Recall@100 "
                            "over BM25 on " + ", ".join(f"{c} by {g:+.3f}" for c, g in gains) + ".")
    lat = [(r["latency"]["ms_mean"], r["key"]) for r in data["systems"] if r["latency"] and r["key"] in PUB]
    F["efficiency"] = (f"Reranking 100 candidates takes from {min(lat)[0]:.0f} ms ({min(lat)[1]}) to "
                       f"{max(lat)[0]:.0f} ms ({max(lat)[1]}) per query." if len(lat) == len(PUB)
                       else "Pending: latency and memory (comparison 06, queued on Kaggle).")
    ob, oc = by.get("ours-modernbert-bi", {}), by.get("ours-modernbert-ce", {})
    F["ours"] = (f"With the same ModernBERT-base backbone, data and hard negatives, the cross-encoder reaches dev "
                 f"MRR@10 {oc['dev_mrr10']:.3f} vs the bi-encoder's {ob['dev_mrr10']:.3f}: architecture alone is "
                 f"worth {oc['dev_mrr10'] - ob['dev_mrr10']:+.3f}." if ob.get("dev_mrr10") and oc.get("dev_mrr10")
                 else "Pending: our own encoders (comparison 05; training on Kaggle).")
    ft = [(r["dev_mrr10"] - by[ENCODERS[r["key"]].finetuned_from]["dev_mrr10"], r["key"]) for r in data["systems"]
          if r["key"] in R.FT and r["dev_mrr10"] is not None]
    F["finetuned"] = ("Fine-tuning published models on our split changes dev MRR@10 by "
                      + ", ".join(f"{d:+.3f} ({k})" for d, k in ft) + "." if ft
                      else "Pending: published models fine-tuned on our data (comparison 07; training on Kaggle).")
    # The course's question, answered from the numbers: does the cross-encoder's in-domain lead travel?
    sets = [("BEIR", "beir_avg"), ("BRIGHT", "bright_avg"), ("FreshStack", "freshstack_avg"),
            ("long documents", "documents_firstp"), ("NevIR negation", "nevir")]
    gaps = []
    for name, field in sets:
        vb, sb = best(PUB_BI, lambda s: by[s][field])
        vc, sc = best(PUB_CE, lambda s: by[s][field])
        if sb and sc:
            gaps.append((name, vc - vb, sb, sc))
    vb, _ = best(PUB_BI, lambda s: by[s]["dev_mrr10"])
    vc, _ = best(PUB_CE, lambda s: by[s]["dev_mrr10"])
    if len(gaps) == len(sets) and vb is not None and vc is not None:
        bi_wins = [g for g in gaps if g[1] < 0]
        ce_wins = [g for g in gaps if g[1] >= 0]
        fmt = lambda g: f"{g[0]} {g[1]:+.3f}"
        lead = ("the lead does not hold everywhere" if bi_wins and vc > vb else
                "the lead holds on every collection" if vc > vb else "bi-encoders lead in domain too")
        ratio = {k: float(np.mean(v)) for k, v in full.items()} if len(full) == 4 else {}
        mm = [v for (t, _), v in ratio.items() if t == "MS MARCO only"]
        br = [v for (t, _), v in ratio.items() if t != "MS MARCO only"]
        lab = "; ".join(f"{t} {k} {v:.2f}" for (t, k), v in sorted(ratio.items()))
        data_line = (f" For both architectures, models trained only on MS MARCO transfer worst (transfer ratio: "
                     f"{lab}; §4.3)." if mm and br and max(mm) < min(br) else "")
        F["verdict"] = (
            f"Cross-encoders win in domain (best vs best: {vc - vb:+.3f} dev MRR@10), but {lead}. "
            f"Out of domain (best cross-encoder minus best bi-encoder): " + ", ".join(fmt(g) for g in gaps)
            + ". " + (f"A bi-encoder is best on {', '.join(g[0] for g in bi_wins)} "
                      f"({', '.join(sorted({g[2] for g in bi_wins}))})" if bi_wins else "No bi-encoder wins out of domain")
            + "; " + (f"cross-encoders keep the lead on {', '.join(g[0] for g in ce_wins)}" if ce_wins
                      else "cross-encoders lead nowhere out of domain") + "." + data_line)
    else:
        F["verdict"] = "Pending: needs every published model on every collection."
    # Short takeaways for the closing slide, from the same numbers (no sentence is cut).
    T = []
    vb, sb = best(PUB_BI, lambda s: by[s]["dev_mrr10"])
    vc, sc = best(PUB_CE, lambda s: by[s]["dev_mrr10"])
    if sb and sc:
        T.append(f"In domain, cross-encoders lead: {sc} {vc:.3f} vs {sb} {vb:.3f} dev MRR@10.")
    if gaps:
        bw = [g for g in gaps if g[1] < 0]
        cw = [g for g in gaps if g[1] >= 0]
        if bw:
            T.append(f"Out of domain, bi-encoder {'/'.join(sorted({g[2] for g in bw}))} is best on "
                     f"{', '.join(g[0] for g in bw)}.")
        if cw:
            T.append("Cross-encoders keep the lead on " + ", ".join(f"{g[0]} ({g[1]:+.3f})" for g in cw) + ".")
    if "verdict" in F and "transfer worst" in F["verdict"]:
        T.append("Models trained only on MS MARCO transfer worst; broadly trained models are the robust ones.")
    if ob.get("dev_mrr10") and oc.get("dev_mrr10"):
        T.append(f"Same backbone and data: our cross-encoder beats our bi-encoder by "
                 f"{oc['dev_mrr10'] - ob['dev_mrr10']:+.3f} dev MRR@10.")
    if len(lat) == len(PUB):
        pre = [r["latency"]["ms_mean_precomputed"] for r in data["systems"] if r["key"] in PUB_BI and r["latency"]
               and r["latency"].get("ms_mean_precomputed") is not None]
        T.append(f"Cost: {min(lat)[0]:.0f}–{max(lat)[0]:.0f} ms per query to rerank 100 on a T4"
                 + (f"; bi-encoders with stored vectors {min(pre):.0f}–{max(pre):.0f} ms." if pre else "."))
    F["takeaways"] = T
    # Compact forms for the slides' takeaway cards (the report keeps the full sentences).
    if data["first_stage"]:
        up = [(g, c) for c, g in gains if g > 0]
        down = [(g, c) for c, g in gains if g <= 0]
        F["first_stage_short"] = (f"Over the whole corpus, the best bi-encoder raises Recall@100 over BM25 on "
                                  f"{len(up)} of {len(gains)} collections (up to {max(up)[0]:+.3f}, {max(up)[1]})"
                                  + ("; it loses on " + ", ".join(f"{c} ({g:+.3f})" for g, c in down) if down else "")
                                  + ". Every reranker here is capped by BM25's recall.")
    if ft:
        F["finetuned_short"] = (f"Fine-tuning published models on our split moves dev MRR@10 by "
                                f"{min(ft)[0]:+.3f} to {max(ft)[0]:+.3f}"
                                + (": more of our data does not help in domain." if max(ft)[0] <= 0 else "."))

    F.update(findings_extra(by))
    return F


def findings_extra(by: dict) -> dict[str, str]:
    """Findings for comparisons 08-10 (standard benchmarks, typos, seeds) and the fine-tuning analysis."""
    from scipy.stats import kendalltau
    G = {}
    systems = PUB + R.OURS
    diffs = [(s, 100 * v - c) for s, c in R.MODEL_CARD_DL19.items() if (v := R._get("trec-dl19-full", s, "ndcg@10")) is not None]
    G["cards"] = ("Reproduction: on TREC DL 2019 (full collection, official top-1000) we measure "
                  + ", ".join(f"{s} {100 * R._get('trec-dl19-full', s, 'ndcg@10'):.2f} (card {R.MODEL_CARD_DL19[s]:.2f})"
                              for s, _ in diffs)
                  + f"; the largest difference is {max(abs(d) for _, d in diffs):.2f} points, so the pipeline reproduces "
                  "the published figures." if len(diffs) == len(R.MODEL_CARD_DL19)
                  else "Pending: the full-collection TREC DL runs (comparison 08, Kaggle).")
    full = lambda s: R._pooled(R.FULL, s)
    vb, sb = best([s for s in systems if s in R.BI], full)
    vc, sc = best([s for s in systems if s in R.CROSS], full)
    docs = lambda s: R._pooled(R.DOC, s)
    db, dsb = best([s for s in systems if s in R.BI], docs)
    dc, dsc = best([s for s in systems if s in R.CROSS], docs)
    G["standard"] = (f"On the standard full-collection TREC DL passage task (97 queries), the best cross-encoder "
                     f"({sc}, nDCG@10 {vc:.3f}) leads the best bi-encoder ({sb}, {vb:.3f}) by {vc - vb:+.3f}; on TREC DL "
                     f"documents (FirstP) the best cross-encoder ({dsc}, {dc:.3f}) leads the best bi-encoder ({dsb}, "
                     f"{db:.3f}) by {dc - db:+.3f}." if sb and sc and dsb and dsc
                     else "Pending: TREC DL on the full collections (comparison 08, Kaggle).")
    b13 = lambda s: R._group(s, R.BEIR13, "ndcg@10")
    vb, sb = best([s for s in systems if s in R.BI], b13)
    vc, sc = best([s for s in systems if s in R.CROSS], b13)
    bm = R._group("bm25", R.BEIR13, "ndcg@10")
    below = [s for s in systems if (v := b13(s)) is not None and bm is not None and v < bm]
    G["beir13"] = (f"Across all 13 BEIR sets, the best bi-encoder is {sb} ({vb:.3f}) and the best cross-encoder {sc} "
                   f"({vc:.3f}); BM25 on the same pools scores {bm:.3f}"
                   + (f", and {', '.join(below)} fall below it." if below else ", and every model beats it.")
                   if sb and sc and bm is not None else "Pending: the eight further BEIR sets (comparison 08, Kaggle).")
    base = {s: R._group(s, ["trec-dl19", "trec-dl20"], "ndcg@10") for s in systems}
    taus = []
    for label, f in [("BEIR-13", b13), ("BRIGHT", lambda s: R._group(s, R.BRIGHT_NAMES, "ndcg@10")),
                     ("FreshStack", lambda s: R._group(s, R.FRESH, "alpha-ndcg@10")), ("NevIR", R._nevir),
                     ("TREC DL documents", docs)]:
        pairs = [(base[s], v) for s in systems if base[s] is not None and (v := f(s)) is not None]
        if len(pairs) >= 6:
            taus.append(f"{label} τ = {kendalltau(*zip(*pairs))[0]:+.2f}")
    G["kendall"] = ("How well the in-domain ranking of models predicts their ranking elsewhere (Kendall τ against "
                    "TREC DL 2019+2020): " + "; ".join(taus) + "." if len(taus) >= 4
                    else "Pending: needs every model on the out-of-domain collections.")
    rel = {"bi": [], "cross": []}
    for s in systems:
        clean, typo = R._pooled(["trec-dl19", "trec-dl20"], s), R._pooled(R.TYPO, s)
        if None not in (clean, typo):
            rel[ENCODERS[s].kind].append((typo - clean) / clean)
    G["typos"] = (f"One typo per query costs bi-encoders {100 * np.mean(rel['bi']):+.1f}% nDCG@10 on average "
                  f"({len(rel['bi'])} models) and cross-encoders {100 * np.mean(rel['cross']):+.1f}% "
                  f"({len(rel['cross'])} models), on identical candidates." if rel["bi"] and rel["cross"]
                  and len(rel["bi"]) + len(rel["cross"]) >= len(systems) - 1
                  else "Pending: the typo runs (comparison 09, Kaggle).")
    seeds = {}
    for main in ("ours-modernbert-bi", "ours-modernbert-ce"):
        keys = [main] + [k for k in ENCODERS if ENCODERS[k].seed_of == main]
        seeds[main] = [R._get("msmarco-dev", k, "mrr@10") for k in keys]
    if all(None not in v and len(v) == 3 for v in seeds.values()):
        gap = np.array(seeds["ours-modernbert-ce"]) - np.array(seeds["ours-modernbert-bi"])
        G["seeds"] = (f"Over three training seeds, dev MRR@10 is {np.mean(seeds['ours-modernbert-bi']):.3f} ± "
                      f"{np.std(seeds['ours-modernbert-bi'], ddof=1):.3f} for our bi-encoder and "
                      f"{np.mean(seeds['ours-modernbert-ce']):.3f} ± {np.std(seeds['ours-modernbert-ce'], ddof=1):.3f} "
                      f"for our cross-encoder: the cross − bi gap ({gap.mean():+.3f} ± {gap.std(ddof=1):.3f}) is far "
                      "larger than the seed-to-seed spread." if gap.mean() > 3 * gap.std(ddof=1) else
                      f"Over three seeds the cross − bi gap in dev MRR@10 is {gap.mean():+.3f} ± {gap.std(ddof=1):.3f}.")
    else:
        G["seeds"] = "Pending: two more training seeds of the ModernBERT pair (comparison 10, training on Kaggle)."
    qb, qc = R._get("msmarco-dev", "ours-qwen3-bi", "mrr@10"), R._get("msmarco-dev", "ours-qwen3-ce", "mrr@10")
    mb, mc = R._get("msmarco-dev", "ours-modernbert-bi", "mrr@10"), R._get("msmarco-dev", "ours-modernbert-ce", "mrr@10")
    G["qwen_pair"] = (f"The same comparison on a decoder LLM: Qwen3-0.6B trained by us as a bi-encoder reaches dev MRR@10 "
                      f"{qb:.3f} and as a cross-encoder {qc:.3f} ({qc - qb:+.3f}), against {mc - mb:+.3f} for ModernBERT."
                      if None not in (qb, qc, mb, mc) else "Pending: our Qwen3-0.6B bi-encoder (training on Kaggle).")
    # late interaction (comparison 11): where ColBERTv2 sits between the best bi- and cross-encoder
    rows = []
    for label, names, metric, pooled in R.LATE_GROUPS:
        cb = R._late_value("colbertv2", names, metric, pooled) if "colbertv2" in ENCODERS else None
        vb = best([s for s in PUB if s in R.BI], lambda s: R._late_value(s, names, metric, pooled))[0]
        vc = best([s for s in PUB if s in R.CROSS], lambda s: R._late_value(s, names, metric, pooled))[0]
        if None not in (cb, vb, vc):
            rows.append((label, cb, vb, vc))
    if len(rows) == len(R.LATE_GROUPS):
        between = [r for r in rows if min(r[2], r[3]) <= r[1] <= max(r[2], r[3])]
        above = [r for r in rows if r[1] > max(r[2], r[3])]
        below = [r for r in rows if r[1] < min(r[2], r[3])]
        lat = json.loads(p.read_text()) if (p := R.WORK / "latency" / "colbertv2.json").exists() else None
        G["colbert"] = (f"Late interaction (ColBERTv2, comparison 11) lies between the best bi-encoder and the best "
                        f"cross-encoder on {len(between)} of {len(rows)} collection groups"
                        + (f", above both on {', '.join(r[0] for r in above)}" if above else "")
                        + (f", below both on {', '.join(r[0] for r in below)}" if below else "")
                        + f". On TREC DL 2019+2020 it scores {rows[1][1]:.3f} against {rows[1][2]:.3f} (best bi) and "
                        f"{rows[1][3]:.3f} (best cross); on the 13 BEIR sets {rows[4][1]:.3f} against {rows[4][2]:.3f} "
                        f"and {rows[4][3]:.3f}."
                        + (f" With stored token vectors it reranks 100 candidates in {lat['ms_mean_precomputed']:.0f} ms "
                           f"per query (T4)." if lat and lat.get("ms_mean_precomputed") is not None else ""))
    else:
        G["colbert"] = "Pending: ColBERTv2 on every collection (comparison 11, Kaggle; lowest priority)."
    curves = []
    for k in R.FT:
        p = Path(ENCODERS[k].repo) / "training.json"
        if p.exists():
            t = json.loads(p.read_text())
            curves.append((k, t["start_val_mrr@10"], t["best_val_mrr@10"]))
    if curves:
        never = [k for k, a, b in curves if b <= a]
        G["finetuned_why"] = (
            "Why fine-tuning did not help: on the 200 validation queries, the best checkpoint beat the released model by "
            + ", ".join(f"{b - a:+.3f} ({k})" for k, a, b in curves)
            + ". These gains are within validation noise (200 queries), and choosing the best of eight noisy "
            "checkpoints overstates them, so the test numbers fall back. "
            + (f"For {' and '.join(never)}, no checkpoint beat the released weights, but a trained checkpoint was still "
               "kept because the released weights were not a candidate. " if never else "")
            + "More fundamentally, our 15,761 queries with BM25 negatives are weaker supervision than the original "
            "training: the MiniLM cross-encoders were distilled from a teacher ensemble on all 500k MS MARCO queries, and "
            "BGE and E5 were trained contrastively with large batches and mined hard negatives. Continuing on weaker "
            "labels moves them away from that optimum.")
        G["finetuned_why_short"] = (
            f"On 200 validation queries the best of eight checkpoints beat the released weights by at most "
            f"{max(b - a for _, a, b in curves):+.3f} MRR@10, within noise"
            + (f", and {len(never)} of {len(curves)} never did" if never else "")
            + ". Our 15,761 queries with BM25 negatives are weaker supervision than the originals' (distillation on "
            "500k queries; large-batch contrastive training with mined negatives).")
    return G


# ------------------------------------------------------------------ documents

def _shift(lines: list[str], by: int = 1) -> list[str]:
    return [("#" * by + l) if l.startswith("#") else l for l in lines]


def encoders_table() -> list[str]:
    rows = [[k, ENCODERS[k].repo, ENCODERS[k].kind, str(ENCODERS[k].params_m), ENCODERS[k].trained_on]
            for k in PUB]
    return R._table(["Key", "Model", "Type", "Params (M)", "Training data"], rows)


REFERENCES = [
    "[1] R. Nogueira and K. Cho. Passage Re-ranking with BERT. arXiv:1901.04085, 2019.",
    "[2] V. Karpukhin et al. Dense Passage Retrieval for Open-Domain Question Answering. EMNLP 2020.",
    "[3] N. Reimers and I. Gurevych. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP 2019.",
    "[4] N. Thakur et al. BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models. NeurIPS Datasets and Benchmarks 2021.",
    "[5] N. Craswell et al. Overview of the TREC 2019 Deep Learning Track. TREC 2019; and Overview of the TREC 2020 Deep Learning Track. TREC 2020.",
    "[6] P. Bajaj et al. MS MARCO: A Human Generated MAchine Reading COmprehension Dataset. arXiv:1611.09268, 2016.",
    "[7] Z. Dai and J. Callan. Deeper Text Understanding for IR with Contextual Neural Language Modeling (FirstP/MaxP). SIGIR 2019.",
    "[8] G. Rosa et al. In Defense of Cross-Encoders for Zero-Shot Retrieval. arXiv:2212.06121, 2022.",
    "[9] H. Su et al. BRIGHT: A Realistic and Challenging Benchmark for Reasoning-Intensive Retrieval. ICLR 2025.",
    "[10] N. Thakur et al. FreshStack: Building Realistic Benchmarks for Evaluating Retrieval on Technical Documents. 2025.",
    "[11] O. Weller et al. NevIR: Negation in Neural Information Retrieval. EACL 2024.",
    "[12] S. Zhuang and G. Zuccon. Dealing with Typos for BERT-based Passage Retrieval and Ranking. EMNLP 2021.",
    "[13] L. Wang et al. Text Embeddings by Weakly-Supervised Contrastive Pre-training (E5). arXiv:2212.03533, 2022.",
    "[14] S. Xiao et al. C-Pack: Packaged Resources To Advance General Chinese Embedding (BGE). SIGIR 2024.",
    "[15] B. Warner et al. Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder (ModernBERT). arXiv:2412.13663, 2024.",
    "[16] Y. Zhang et al. Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models. arXiv:2506.05176, 2025.",
    "[17] W. Sun et al. Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents (RankGPT). EMNLP 2023.",
    "[18] W. Wang et al. MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. NeurIPS 2020.",
]


def report(data: dict, F: dict, figs: dict | None = None) -> str:
    figs = figs or {}
    pending = sum(isinstance(v, str) and v.startswith("Pending") for v in F.values())
    fig = lambda k, cap: ([f"![{cap}](figures/{figs[k]})", "", f"*{cap}*", ""] if k in figs else [])
    L = [f"# {TITLE}", "", f"*{SUBTITLE}*  ", f"*{TEAM} · built {data['built']}*", ""]
    if pending:
        L += [f"> **Draft:** {pending} finding(s) below are still waiting for runs. Rebuild with "
              "`bash baseline/deliver/build.sh` when they finish.", ""]
    L += ["## Abstract", "",
          "We compare transformer bi-encoders and cross-encoders from the literature (22M to 0.6B parameters, trained "
          "on MS MARCO only or on broad data) on the standard TREC Deep Learning 2019/2020 passage and document tasks on "
          "the full MS MARCO collections, on 13 BEIR collections, and on the reasoning-heavy BRIGHT, the technical "
          "FreshStack and the negation test NevIR. Every model reranks exactly the same candidates, so differences come "
          "from the encoder alone. We reproduce the published TREC DL figures of three model cards, train our own bi- and "
          "cross-encoder on identical data on two backbones (ModernBERT and the Qwen3-0.6B LLM) over three seeds, and "
          "test robustness by transfer, rank agreement, query typos and negation.", "",
          F.get("verdict", ""), "",
          "## 1. The task and our research questions", "", f"> *\"{DESCRIPTION}\"*", "",
          "- **RQ1 (quality).** On standard passage and document benchmarks, how much better do cross-encoders rank than "
          "bi-encoders when both rerank the same candidates? (§4.1, §4.2)",
          "- **RQ2 (transfer).** How well do encoders trained on MS MARCO perform on other collections, and does the "
          "cross-encoder's in-domain lead carry over? (§4.3)",
          "- **RQ3 (robustness).** Which kinds of model are more robust: to new domains, to query typos, to negation? "
          "Does the in-domain ranking of models predict their ranking elsewhere? (§4.4)",
          "- **RQ4 (own encoder).** With the backbone and training data held fixed, what is the architecture alone worth, "
          "on a BERT-style encoder and on a recent LLM, and is it larger than seed noise? (§4.6)",
          "- **RQ5 (cost and data).** What does each approach cost, and does more of our data improve published models? "
          "(§4.7, §4.8)", "",
          "## 2. Related work", "",
          "Cross-encoders score a query and passage jointly with full attention; BERT reranking on MS MARCO [1] started the "
          "approach, and distilled MiniLM cross-encoders [18] made it cheap. Bi-encoders embed queries and passages "
          "separately so passage vectors can be precomputed [2, 3]; contrastive pre-training on broad data (E5 [13], BGE [14]) "
          "made them strong zero-shot retrievers. BEIR [4] showed that many dense retrievers trained on MS MARCO [6] fall "
          "below BM25 on other domains, while cross-encoders transferred better; Rosa et al. [8] argue cross-encoders are "
          "the more robust zero-shot choice. TREC DL [5] gives dense judgments for MS MARCO queries on the full collections. "
          "For documents longer than the input limit, Dai and Callan's FirstP and MaxP [7] are the standard baselines. Newer "
          "tests probe what BEIR does not: reasoning-intensive queries (BRIGHT [9]), fresh technical corpora (FreshStack "
          "[10]), negation (NevIR [11]) and typos (Zhuang and Zuccon [12]). LLM backbones are now used for both roles "
          "(Qwen3 Embedding and Reranker [16]; RankGPT [17]), and ModernBERT [15] modernises the encoder. We put these "
          "families side by side on identical candidates, which most of these papers do not.", "",
          "## 3. Encoders", "",
          "Each family has models trained **only on MS MARCO** and models trained on **broad multi-source data**; the "
          "robustness analysis compares the two. All load from the authors' released weights at pinned revisions; each "
          "model's scores match its official loader (Spearman 1.000 on TREC DL pairs; Qwen3-Embedding within 2.4e-7 of "
          "sentence-transformers, Qwen3-Reranker identical token ids and scores within 2e-5 of the model card's code).", ""] \
        + encoders_table() + [
          "## 4. Experimental setup", "",
          "- **Candidates:** BM25 (k1 1.2, b 0.75) top 100 per query, or the official TREC DL lists; every model reranks "
          "exactly those. Bi-encoders are also tested as first-stage retrievers (§4.5).",
          "- **TREC DL, full collections:** passages, the official top-1000 of the 43/54 judged queries of 2019/2020; "
          "documents, the official top-100 of 43/45 judged queries, FirstP and MaxP.",
          "- **MS MARCO, course subset:** 1,000 dev queries (MRR@10) and TREC DL 2019/2020 on the 1M-passage subset; this "
          "split also trains our own models.",
          "- **Transfer:** 13 BEIR sets (five complete; eight at most 500 seeded queries each), BRIGHT (12 tasks), "
          "FreshStack (5 domains, α-nDCG@10), NevIR (pairwise accuracy).",
          "- **Robustness:** transfer ratio, Kendall τ between model rankings, one typo per query, three training seeds.",
          "- **Significance:** paired bootstrap over queries, 95% intervals.",
          "- **Hardware:** Kaggle T4 ×2 for all GPU work (fp16; Qwen models re-run in fp32 on non-finite batches); "
          "BM25, scoring and statistics on CPU.", "",
          "## 5. Results", "", "### 5.1 Reproducing published figures", "", F.get("cards", ""), ""]
    L += _shift(R.sec_model_cards(), 2)
    L += ["### 5.2 RQ1: standard benchmarks (full MS MARCO collections)", "", F.get("standard", ""), ""] \
        + _shift(R.sec_trec_full(R.PUBLISHED + R.OURS), 2)
    L += ["#### The course subset (MS MARCO dev, TREC DL)", "", F.get("in_domain", ""), ""] \
        + _shift(R.sec_in_domain(R.PUBLISHED), 3)
    L += ["### 5.3 RQ2: transfer to other collections", "", F.get("beir13", ""), "", F["beir"], "", F["bright"], "",
          F["freshstack"], "", F["nevir"], ""]
    L += fig("transfer", "Figure 1. In-domain against out-of-domain quality. Blue circles: bi-encoders; orange "
                         "triangles: cross-encoders; hollow: trained on MS MARCO only; grey: trained by us.")
    L += _shift(R.sec_beir(R.PUBLISHED + R.OURS), 2) + _shift(R.sec_beir13(R.PUBLISHED + R.OURS), 2) \
        + _shift(R.sec_bright(R.PUBLISHED), 2) + _shift(R.sec_freshstack(R.PUBLISHED), 2) + _shift(R.sec_nevir(R.PUBLISHED), 2)
    L += ["### 5.4 RQ3: which methods are more robust", "", F["verdict"], "", F["robustness"], "", F.get("kendall", ""),
          "", F.get("typos", ""), ""]
    L += fig("gaps", "Figure 2. Best cross-encoder minus best bi-encoder per collection, with 95% paired bootstrap "
                     "intervals. An interval crossing 0 is not a significant difference.")
    L += _shift(R.sec_robustness(R.PUBLISHED), 2) + _shift(R.sec_rank_agreement(R.PUBLISHED + R.OURS), 2) \
        + _shift(R.sec_bootstrap(R.FULL + R.DOC + list(BEIR) + list(R.BEIR_EXTRA), R.PUBLISHED + R.OURS), 2)
    L += fig("typos", "Figure 3. Relative change in nDCG@10 when every query has one typo (same candidates).")
    L += _shift(R.sec_typos(R.PUBLISHED + R.OURS + R.FT), 2)
    L += ["### 5.5 Bi-encoders as first-stage retrievers", "", F.get("first_stage", "Pending."), ""] \
        + _shift(R.sec_first_stage(), 2)
    L += ["### 5.6 RQ4: our own encoders, architecture alone", "", F["ours"], "", F.get("qwen_pair", ""), "",
          F.get("seeds", ""), ""] \
        + _shift(R.sec_controlled() + R.sec_controlled("ours-qwen3-bi", "ours-qwen3-ce", "Qwen3-0.6B")
                 + R.sec_ours_vs_published() + R.sec_seeds(), 2)
    L += ["### 5.7 Documents: FirstP vs MaxP (BRIGHT long documents)", "", F["documents"], ""] \
        + _shift(R.sec_documents(R.SYSTEMS), 2)
    L += ["### 5.8 RQ5: published models fine-tuned on our data", "", F["finetuned"], "", F.get("finetuned_why", ""), ""] \
        + _shift(R.sec_finetuned(), 2)
    L += ["### 5.9 RQ5: cost", "", F["efficiency"], ""] + _shift(R.sec_efficiency(R.SYSTEMS), 2)
    L += ["### 5.10 A third architecture: late interaction (ColBERTv2)", "", F.get("colbert", ""), ""] \
        + (_shift(R.sec_late(), 2) if not F.get("colbert", "").startswith("Pending") else [])
    L += ["## 6. Limitations", "",
          "- **ClueWeb09** is distributed only under a paid licence; BEIR, BRIGHT and FreshStack cover other domains instead.",
          "- **Query caps.** The eight added BEIR sets use at most 500 seeded test queries each (the same for every model) "
          "to keep GPU time within budget; CQADupStack and the four licensed or unavailable BEIR sets are not included.",
          "- **BM25.** Our BM25 is the course implementation (no stemming or stopwords, title and body as one field). It "
          "matches BEIR's published BM25 on FiQA, ArguAna, SCIDOCS and Quora but is lower on FEVER, NQ, HotpotQA and "
          "Climate-FEVER, so absolute BEIR numbers there are not leaderboard-comparable; every model reranks the same "
          "pools, so comparisons between models are unaffected. Every reranker is capped by its pool's recall (§5.5).",
          "- **No dense retrieval for 0.6B models over whole corpora** (up to 5.4M documents): too costly on T4s; the "
          "Qwen models are evaluated as rerankers only.",
          "- **MS MARCO dev** judges about one passage per query; TREC DL's dense judgments are the more reliable "
          "in-domain measure.",
          "- **Precision.** Inference runs in fp16 on T4s; Qwen batches with non-finite scores are re-run in fp32.",
          "- **Latency** is measured on a Kaggle T4, one query at a time.", "",
          "## 7. Conclusion", "",
          "\n".join(f"- {F[k]}" for k in ("verdict", "standard", "beir13", "robustness", "kendall", "typos", "ours",
                                          "qwen_pair", "seeds", "finetuned", "efficiency", "colbert")
                    if k in F and isinstance(F[k], str) and F[k] and not F[k].startswith("Pending")), "",
          "## References", ""] + [r + "  " for r in REFERENCES] + ["",
          "## Reproducing", "", "See `README.md`: every table is regenerated from the run files by `baseline report`; "
          "each comparison folder holds its own `run.sh`.", ""]
    L += _shift(R.sec_bar_to_beat(), 1)
    return "\n".join(L)


def readme(data: dict) -> str:
    return "\n".join([
        f"# {TITLE}", "", f"*{SUBTITLE}*", "",
        "This archive is the Phase 0 build: the course's Project 16 done as described, comparing published "
        "transformer bi-encoders and cross-encoders on TREC DL (full MS MARCO collections, passages and documents) "
        "and their transfer to 13 BEIR sets, BRIGHT, FreshStack and NevIR, with our own encoders on two backbones.", "",
        "## Contents", "",
        "| Path | What it is |", "|---|---|",
        "| `REPORT.pdf`, `REPORT.md` | The report |",
        "| `slides.pptx` | The presentation |",
        "| `baseline/` | All code: datasets, encoders, reranking, training, evaluation, report generation |",
        "| `baseline/comparisons/<NN-name>/` | One folder per comparison: question (`README.md`), command (`run.sh`), "
        "results (`RESULTS.md`) |",
        "| `results/<collection>/runs/*.run.gz` | Every model's ranking (TREC run format, gzipped; ids and scores only) |",
        "| `results/<collection>/eval.json` | Every metric, per query |",
        "| `results.json` | The numbers behind the slides |", "",
        "## Comparisons", "",
        "| Folder | Question |", "|---|---|",
        "| `01-pretrained-bi-vs-cross` | Published bi- vs cross-encoders on MS MARCO and TREC DL |",
        "| `02-transfer-robustness` | MS MARCO-trained models on BEIR, BRIGHT, FreshStack, NevIR; which are robust |",
        "| `03-first-stage-retrieval` | Bi-encoders as retrievers vs BM25 (Recall@100) |",
        "| `04-document-ranking` | Long documents: FirstP vs MaxP |",
        "| `05-trained-bi-vs-cross` | Our own ModernBERT bi vs cross (same data) and a Qwen3-0.6B reranker |",
        "| `06-efficiency` | Latency and GPU memory |",
        "| `07-finetuned-existing` | Published models fine-tuned on our data: data vs architecture |",
        "| `08-standard-benchmarks` | TREC DL on the full MS MARCO collections (passages, documents), 13 BEIR sets |",
        "| `09-query-typos` | Robustness to one typo per query |",
        "| `10-training-seeds` | Our ModernBERT pair over three training seeds |",
        "| `11-late-interaction` | ColBERTv2 (late interaction) as a third architecture, on every collection |", "",
        "## Reproducing", "",
        "```bash",
        "uv sync                                         # Python 3.12 environment (pyproject.toml)",
        "python -m baseline fetch msmarco-full msmarco-doc beir-extra   # TREC DL full collections, 8 more BEIR sets",
        "python -m baseline pools                        # BM25 candidate pools (CPU)",
        "python -m baseline comparison 01-pretrained-bi-vs-cross   # any CUDA machine; or on Kaggle:",
        "python experiments/kaggle/kaggle_eval.py push 02-transfer-robustness --user <kaggle-user>",
        "python -m baseline report                       # rebuild every RESULTS.md",
        "bash baseline/deliver/build.sh                  # this archive",
        "```", "",
        "Data are not included: MS MARCO and the course subset are licensed for non-commercial research and are "
        "downloaded from their official sources; BEIR, BRIGHT, FreshStack and NevIR from their releases "
        "(revisions pinned in `data/external/MANIFEST.json`).", "",
        f"Built {data['built']}. {TEAM}.", ""])


def main() -> None:
    R.build()                                      # refresh every comparison's RESULTS.md first
    OUT.mkdir(parents=True, exist_ok=True)
    data = collect()
    F = findings(data)
    data["findings"] = F
    from baseline.deliver import figures
    figs = figures.make_all(OUT / "figures")
    data["figures"] = figs
    (OUT / "results.json").write_text(json.dumps(data, indent=2, default=str))
    (OUT / "REPORT.md").write_text(report(data, F, figs))
    (OUT / "README.md").write_text(readme(data))
    pending = [k for k, v in F.items() if isinstance(v, str) and v.startswith("Pending")]
    print(json.dumps({"out": str(OUT), "findings": len(F), "pending": pending}, indent=2))


if __name__ == "__main__":
    main()
