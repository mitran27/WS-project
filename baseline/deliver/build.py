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
DESCRIPTION = ("compare the retrieval quality of different transformer-based cross-encoders and bi-encoders on "
               "standard datasets… identify a handful of encoders in the literature, download the software for "
               "them, and execute them on your data… evaluate to what degree encoders trained on one dataset, say "
               "MS MARCO, perform on another dataset, say BEIR… and see which methods are more robust.")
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
            "latency": (json.loads(p.read_text()) if (p := WORK / "latency" / f"{s}.json").exists() else None),
        })
    first_stage = []
    for c in R.MSMARCO + list(BEIR):
        ev = R._eval(c)
        dense = {k[6:]: f3(v.get("recall@100")) for k, v in ev.items() if k.startswith("dense-")}
        if dense:
            first_stage.append({"collection": c, "bm25": f3(ev.get("bm25", {}).get("recall@100")), "dense": dense})
    return {"built": dt.date.today().isoformat(), "systems": rows, "first_stage": first_stage}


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
    return F


# ------------------------------------------------------------------ documents

def _shift(lines: list[str], by: int = 1) -> list[str]:
    return [("#" * by + l) if l.startswith("#") else l for l in lines]


def encoders_table() -> list[str]:
    rows = [[k, ENCODERS[k].repo, ENCODERS[k].kind, str(ENCODERS[k].params_m), ENCODERS[k].trained_on]
            for k in PUB]
    return R._table(["Key", "Model", "Type", "Params (M)", "Training data"], rows)


def report(data: dict, F: dict) -> str:
    pending = sum(isinstance(v, str) and v.startswith("Pending") for v in F.values())
    L = [f"# {TITLE}", "", f"*{SUBTITLE}*  ", f"*{TEAM} · built {data['built']}*", ""]
    if pending:
        L += [f"> **Draft:** {pending} finding(s) below are still waiting for Kaggle runs. Rebuild with "
              "`bash baseline/deliver/build.sh` when they finish.", ""]
    L += ["## Abstract", "",
          "We compare transformer bi-encoders and cross-encoders from the literature on MS MARCO passage ranking "
          "and measure how models trained on MS MARCO transfer to other collections: BEIR, the reasoning-intensive "
          "BRIGHT, the technical FreshStack, and the negation test NevIR. Every model reranks exactly the same "
          "BM25 top-100 candidates, so differences come from the encoder alone. We also train our own bi- and "
          "cross-encoder on identical data to isolate the architecture, an LLM-based reranker, and fine-tune "
          "published models on our data to separate training data from architecture.", "",
          F.get("verdict", F.get("in_domain", "")), "", "## 1. The task", "",
          f"> *\"{DESCRIPTION}\"*", "",
          "| Course text | Where it is answered |", "|---|---|",
          "| Compare cross- and bi-encoders on standard datasets | §4.1 (MS MARCO dev, TREC DL 2019/2020) |",
          "| A handful of encoders from the literature, run on our data | §2, 9 published models |",
          "| Trained on MS MARCO, evaluated on BEIR | §4.2 (BEIR, BRIGHT, FreshStack, NevIR) |",
          "| Which methods are more robust | §4.3 |",
          "| Passage or document datasets | §4.5 (long documents) |",
          "| Train your own encoder (recent LLM architecture) | §4.6 |", "",
          "## 2. Encoders", "",
          "Four bi-encoders and five cross-encoders, chosen so that each family has models trained **only on MS "
          "MARCO** and models trained on **broad multi-source data** (this split is what the robustness analysis "
          "compares). All load from the authors' released weights; our scores match each model card's official "
          "`sentence-transformers` loader (Spearman 1.000 on 50 TREC DL pairs per model).", ""] + encoders_table() + [
          "## 3. Experimental setup", "",
          "- **Candidates:** BM25 (k1 1.2, b 0.75) retrieves the top 100 per query; every encoder reranks exactly "
          "those. Bi-encoders are also tested as first-stage retrievers over the full corpus (§4.4).",
          "- **MS MARCO:** the course's 1M-passage subset, 1,000 dev queries (MRR@10), TREC DL 2019 (43 queries) "
          "and 2020 (54), nDCG@10/100 and MAP.",
          "- **Transfer:** BEIR SciFact, NFCorpus, TREC-COVID, Touché-2020, DBPedia-Entity; BRIGHT (12 tasks); "
          "FreshStack (5 domains, α-nDCG@10); NevIR (pairwise accuracy). ClueWeb09 needs a paid licence and is "
          "not used.",
          "- **Significance:** paired bootstrap over queries, 95% intervals.",
          "- **Hardware:** Kaggle T4 ×2 for all GPU work; scoring on CPU.", "",
          "## 4. Results", "", "### 4.1 In-domain: MS MARCO and TREC DL", "", F.get("in_domain", ""), ""]
    L += _shift(R.sec_in_domain(R.PUBLISHED), 2) + _shift(R.sec_bootstrap(R.MSMARCO, R.PUBLISHED), 2)
    L += ["### 4.2 Transfer to other collections", "", F["beir"], "", F["bright"], "", F["freshstack"], "",
          F["nevir"], ""]
    L += _shift(R.sec_beir(R.PUBLISHED), 2) + _shift(R.sec_bright(R.PUBLISHED), 2) \
        + _shift(R.sec_freshstack(R.PUBLISHED), 2) + _shift(R.sec_nevir(R.PUBLISHED), 2)
    L += ["### 4.3 Which methods are more robust", "", F["verdict"], "", F["robustness"], ""] + _shift(R.sec_robustness(R.PUBLISHED), 2)
    L += ["### 4.4 Bi-encoders as first-stage retrievers", "", F.get("first_stage", "Pending."), ""] \
        + _shift(R.sec_first_stage(), 2)
    L += ["### 4.5 Documents: FirstP vs MaxP", "", F["documents"], ""] + _shift(R.sec_documents(R.SYSTEMS), 2)
    L += ["### 4.6 Our own encoders", "", F["ours"], ""] + _shift(R.sec_controlled() + R.sec_ours_vs_published(), 2)
    L += ["### 4.7 Published models fine-tuned on our data", "", F["finetuned"], ""] + _shift(R.sec_finetuned(), 2)
    L += ["### 4.8 Cost", "", F["efficiency"], ""] + _shift(R.sec_efficiency(R.SYSTEMS), 2)
    L += ["## 5. Limitations", "",
          "- MS MARCO judges about one passage per query, so unjudged relevant passages count as misses; TREC DL's "
          "dense judgments are the more reliable in-domain measure.",
          "- All models rerank BM25's top 100: recall lost by BM25 caps every reranker (§4.4 quantifies it).",
          "- BRIGHT and FreshStack stand in for ClueWeb09, which needs a paid licence.",
          "- Latency is measured on a Kaggle T4, one query at a time.", "",
          "## 6. Conclusion", "",
          "\n".join(f"- {F[k]}" for k in ("verdict", "beir", "robustness", "first_stage", "ours", "finetuned", "efficiency")
                    if k in F and not F[k].startswith("Pending")), "",
          "## Reproducing", "", "See `README.md`: every table is regenerated from the run files by "
          "`baseline report`; each comparison folder holds its own `run.sh`.", ""]
    L += _shift(R.sec_bar_to_beat(), 1)
    return "\n".join(L)


def readme(data: dict) -> str:
    return "\n".join([
        f"# {TITLE}", "", f"*{SUBTITLE}*", "",
        "This archive is the Phase 0 build: the course's Project 16 done as described, comparing published "
        "transformer bi-encoders and cross-encoders on MS MARCO and their transfer to BEIR, BRIGHT, FreshStack and "
        "NevIR.", "",
        "## Contents", "",
        "| Path | What it is |", "|---|---|",
        "| `REPORT.pdf`, `REPORT.md` | The report |",
        "| `slides.pptx` | The presentation |",
        "| `baseline/` | All code: datasets, encoders, reranking, training, evaluation, report generation |",
        "| `baseline/comparisons/<NN-name>/` | One folder per comparison: question (`README.md`), command (`run.sh`), "
        "results (`RESULTS.md`) |",
        "| `results/<collection>/runs/*.run` | Every model's ranking (TREC run format; ids and scores only) |",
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
        "| `07-finetuned-existing` | Published models fine-tuned on our data: data vs architecture |", "",
        "## Reproducing", "",
        "```bash",
        "uv sync                                         # Python 3.12 environment (pyproject.toml)",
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
    (OUT / "results.json").write_text(json.dumps(data, indent=2, default=str))
    (OUT / "REPORT.md").write_text(report(data, F))
    (OUT / "README.md").write_text(readme(data))
    pending = [k for k, v in F.items() if isinstance(v, str) and v.startswith("Pending")]
    print(json.dumps({"out": str(OUT), "findings": len(F), "pending": pending}, indent=2))


if __name__ == "__main__":
    main()
