"""Does choosing the return length beat a fixed length? A post-hoc analysis of the locked DL19/20 predictions.

No model is trained or selected here. The fixed length is chosen on DL22+23 (the training years); the adaptive rows are
the locked offset and DecisionRanker predictions (seeds 13-15, step 100), regenerated exactly as the locked pass did.
Run from the repo root:  PYTHONPATH=inference:training:baseline python -m decisionranker.core.fixed_length
"""
import json
from pathlib import Path

import numpy as np
import torch

from decisionranker.heads import dense as D
from decisionranker.pipeline import heavy_apply as H

KMAX, SEEDS, OUT = 10, (13, 14, 15), Path("results/tables")


def f1_at(s, k: np.ndarray) -> np.ndarray:
    """Realized F1 of the top-k prefix per query (k = 0 abstains: F1 1 if the pool holds no relevant passage)."""
    out = []
    for i, ki in enumerate(k):
        n = float(s.n_rel[i]); hit = float(s.rel[i, :int(ki)].sum())
        out.append((1.0 if n == 0 else 0.0) if ki == 0 else 2 * hit / (ki + n))
    return np.array(out)


def policy_rows(sp, p_off, p_head, best_k):
    rows = {}
    for n in ("dl19", "dl20"):
        s = sp[n]; q = len(s.qids)
        k10 = np.full(q, 10); kb = np.full(q, best_k)
        k_off = np.array([D.cutoff(p_off[n][i][s.valid[i]].double().numpy()) for i in range(q)])
        f1_head = np.mean([f1_at(s, np.array([D.cutoff(ph[i][s.valid[i]].double().numpy()) for i in range(q)]))
                           for ph in p_head[n]], 0)
        k_head = np.mean([[D.cutoff(ph[i][s.valid[i]].double().numpy()) for i in range(q)] for ph in p_head[n]], 0)
        allk = np.stack([f1_at(s, np.full(q, k)) for k in range(KMAX + 1)], 1)
        rows[n] = {"fixed 10": (f1_at(s, k10), k10), f"fixed {best_k} (best on DL22+23)": (f1_at(s, kb), kb),
                   "offset + expected F1": (f1_at(s, k_off), k_off), "DecisionRanker + expected F1": (f1_head, k_head),
                   "oracle (best prefix per query)": (allk.max(1), allk.argmax(1))}
        rows[n]["_empty"] = (s.n_rel == 0).numpy()
    return rows


def main():
    sp, inp = {}, {}
    for n in ("dl22", "dl23", "dl19", "dl20"):
        sp[n], inp[n] = H.inputs(n)
    p_off = {n: torch.sigmoid(inp[n]["off"]) * sp[n].valid for n in sp}
    p_head = {n: [H.apply("labels", s, 100, inp[n]) for s in SEEDS] for n in ("dl19", "dl20")}
    train_f1 = [np.concatenate([f1_at(sp[n], np.full(len(sp[n].qids), k)) for n in ("dl22", "dl23")]).mean()
                for k in range(KMAX + 1)]
    best_k = int(np.argmax(train_f1))
    rows = policy_rows(sp, p_off, p_head, best_k)
    names = [k for k in rows["dl19"] if not k.startswith("_")]
    empty = np.concatenate([rows[n]["_empty"] for n in ("dl19", "dl20")])
    rng = np.random.default_rng(13)
    base = {n: rows[n]["fixed 10"][0] for n in ("dl19", "dl20")}
    res = {"best_fixed_k_on_dl22_23": best_k, "train_f1_by_k": [round(float(x), 4) for x in train_f1],
           "queries": len(empty), "empty_pools": int(empty.sum()),
           "always_answerable_ans_brier": float(empty.mean()), "rows": {}}
    for name in names:
        f1 = np.concatenate([rows[n][name][0] for n in ("dl19", "dl20")])
        k = np.concatenate([rows[n][name][1] for n in ("dl19", "dl20")]).astype(float)
        d = {n: rows[n][name][0] - base[n] for n in ("dl19", "dl20")}
        bs = np.array([np.concatenate([x[rng.integers(0, len(x), len(x))] for x in d.values()]).mean() for _ in range(10000)])
        res["rows"][name] = {"f1": float(f1.mean()), "f1_dl19": float(rows["dl19"][name][0].mean()),
                             "f1_dl20": float(rows["dl20"][name][0].mean()),
                             "vs_fixed10": float(np.concatenate(list(d.values())).mean()),
                             "vs_fixed10_lo": float(np.quantile(bs, .025)), "vs_fixed10_hi": float(np.quantile(bs, .975)),
                             "mean_k": float(k.mean()), "share_k10": float((k == 10).mean()),
                             "false_abstain": int(((k == 0) & ~empty).sum()), "missed_empty": int(((k > 0) & empty).sum())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fixed_length.json").write_text(json.dumps(res, indent=1))
    L = ["# Fixed vs. chosen return length on DL19+20 (97 queries; post-hoc, no training or selection on DL19/20)", "",
         f"Best fixed length on DL22+23: k = {best_k}. Empty pools: {res['empty_pools']} of {res['queries']}; "
         f"always predicting 'answerable' scores answerability Brier {res['always_answerable_ans_brier']:.4f}.", "",
         "| policy | F1 | DL19 | DL20 | vs. fixed 10 [95% CI] | mean k | k = 10 | false abstain | missed empty |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, r in res["rows"].items():
        L.append(f"| {name} | {r['f1']:.3f} | {r['f1_dl19']:.3f} | {r['f1_dl20']:.3f} | {r['vs_fixed10']:+.3f} "
                 f"[{r['vs_fixed10_lo']:+.3f}, {r['vs_fixed10_hi']:+.3f}] | {r['mean_k']:.2f} | {100 * r['share_k10']:.0f}% | "
                 f"{r['false_abstain']} | {r['missed_empty']} |")
    (OUT / "fixed_length.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
