"""The diversity head on the development years: the study fixed in results/diversity/plan.md.

    PYTHONPATH=inference:training:baseline python -m decisionranker.core.diversity_study

Reads the cached DL21-23 pools (frozen Ettin-400m scores, pair vectors, grades), the passage texts, NIST's
near-duplicate classes and the held-out-year predictions of the v2 recipe (J58, step 100, seeds 13-17). DL19/20 are
never loaded. For each test year, the diversity head, tau and lambda are fitted on the two other years with the
predictions of the same fold model on those years. Writes results/diversity/{results.json, results.md}.
The head failed the plan's rule, so the released model does not use it; it reports near-duplicates in its returned
list with the TF-IDF rule (cosine above 0.8), whose precision and recall against NIST's classes are measured here, and
offers arm D (heads.diversity.replace, tau refitted on all three years) as an off-by-default diversify switch. Arm P
(added after the plan, selects nothing) runs arm D with NIST's own classes: the ceiling of any duplicate detector.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from decisionranker.decision import expected_f1_curve
from decisionranker.heads import diversity as D

YEARS = ("dl21", "dl22", "dl23")
SEEDS = tuple(range(13, 18))
TOP, KMAX, DUP, GUARD = 30, 10, 0.8, 0.005
LAMS = tuple(round(0.1 * i, 1) for i in range(11))
TAUS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
ARMS = {"A": "original order", "B": "TF-IDF suppression", "C": "greedy rule, TF-IDF, lambda 0.5",
        "D": "replace a repeat (tau fitted)", "E": "diversity head (lambda fitted)",
        "P": "replace a repeat, NIST's own classes (a perfect detector, tau of D)"}
NAMES = ("distinct", "repeated", "f1", "ndcg10", "k")
FEAT = Path("work/features/ettin-reranker-400m-v1-L512")
OUT = Path("results/diversity")
W10 = 1.0 / np.log2(np.arange(2, 12))


# ------------------------------------------------------------------------------------------------------ data
def load() -> dict:
    group = {}
    for line in Path("work/trecdl/neardupes.txt").read_text().splitlines():
        g, pid = line.split(maxsplit=2)[:2]
        group[pid] = g
    dev = torch.load("work/t58/dev3.pt", weights_only=True)
    data = {}
    for y in YEARS:
        sc = np.load(FEAT / y / "scores.npy")
        V = np.load(FEAT / y / "vectors.npy", mmap_mode="r")
        rows = {}
        with open(FEAT / y / "pairs.tsv") as f:
            for n, r in enumerate(csv.DictReader(f, delimiter="\t")):
                rows.setdefault(r["qid"], []).append((n, r["pid"], int(r["grade"])))
        texts = dict(s.split("\t", 1) for s in (Path("work/trecdl") / y / "passages.tsv").read_text().split("\n") if s)
        pools = []
        for i, rr in enumerate(rows.values()):
            rr = sorted(rr, key=lambda t: t[1], reverse=True)
            rr = sorted(rr, key=lambda t: -round(float(sc[t[0]]), 6))          # the frozen order (decide.ranking)
            n = np.array([t[0] for t in rr])
            pids = [t[1] for t in rr]
            grade = np.array([t[2] for t in rr])
            assert np.array_equal(sc[n].astype(np.float32), dev[y]["r"][i].numpy())     # same pools as the predictions
            assert np.array_equal(grade >= 2, dev[y]["rel"][i].numpy())
            tx = [texts[p] for p in pids]
            X = D.pair_features(tx[:TOP], np.asarray(V[n[:TOP]]), sc[n[:TOP]], context=tx[TOP:])
            g = [group.get(p, p) for p in pids]
            same = np.array([[g[a] == g[b] for b in range(TOP)] for a in range(TOP)])
            pools.append({"grade": grade, "group": g, "n_rel": float(dev[y]["n_rel"][i]), "X": X, "same": same})
        data[y] = pools
    return data


def predictions(fold: str) -> dict:
    """Probabilities of the fold model that held `fold` out, on every year: {year: [seeds, queries, 100]}."""
    zs = [np.load(f"work/t58/outputs/J58-{s}-{fold}.npz") for s in SEEDS]
    return {y: np.stack([z[f"{y}_100"] for z in zs]).astype(np.float64) for y in YEARS}


# ------------------------------------------------------------------------------------------------------ the head
def pairs(pools: list) -> tuple:
    iu = np.triu_indices(TOP, 1)
    X = np.concatenate([q["X"][iu] for q in pools])
    y = np.concatenate([q["same"][iu] for q in pools]).astype(int)
    return X, y


def fit_head(pools: list) -> dict:
    X, y = pairs(pools)
    mu, sd = X.mean(0), X.std(0).clip(min=1e-9)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit((X - mu) / sd, y)
    return {"features": list(D.FEATURES), "mean": mu.tolist(), "scale": sd.tolist(), "coef": lr.coef_[0].tolist(),
            "intercept": float(lr.intercept_[0]), "pairs": int(len(y)), "positives": int(y.sum())}


# ------------------------------------------------------------------------------------------------------ the arms
def padded(S: np.ndarray) -> np.ndarray:
    full = np.zeros((100, 100))
    full[:TOP, :TOP] = S
    return full


def suppress(S: np.ndarray) -> np.ndarray:
    keep, later = [], []
    for i in range(TOP):
        (later if any(S[i, j] > DUP for j in keep) else keep).append(i)
    return np.array(keep + later + list(range(TOP, 100)))


def measure(order: np.ndarray, k: int, q: dict) -> list:
    sel, g = order[:k], q["grade"]
    hits = int((g[sel] >= 2).sum())
    f1 = (1.0 if q["n_rel"] == 0 else 0.0) if k == 0 else 2 * hits / (k + q["n_rel"])
    gain = g.clip(min=0).astype(float)
    ideal = np.sort(gain)[::-1][:10] @ W10
    return [len({q["group"][i] for i in sel if g[i] >= 2}), float(len({q["group"][i] for i in sel}) < k), f1,
            float(gain[order[:10]] @ W10 / ideal) if ideal > 0 else 0.0, k]


def run_arm(arm: str, pools: list, P: np.ndarray, Dl: list | None = None, param: float | None = None) -> np.ndarray:
    """Per-query measures [queries, 5], averaged over seeds. P [seeds, queries, 100] in the frozen order."""
    out = np.zeros((len(pools), len(NAMES)))
    for s in range(P.shape[0]):
        for i, q in enumerate(pools):
            p = P[s, i]
            k = int(np.argmax(expected_f1_curve(p, max_k=KMAX)))
            S = q["X"][..., 0]
            if arm == "A" or param is None and arm in "DEP":
                o = np.arange(100)
            elif arm == "B":
                o = suppress(S)
            elif arm == "C":
                o = D.diversify(p, padded(S), np.arange(100), 0.5, TOP)
            elif arm == "D":
                o = D.replace(p, S, k, param, TOP)
            elif arm == "P":
                o = D.replace(p, q["same"].astype(float), k, param, TOP)
            else:
                o = D.diversify(p, padded(Dl[i]), np.arange(100), param, TOP)
            out[i] += measure(o, k, q)
    return out / P.shape[0]


def choose(arm: str, grid: tuple, pools: list, P: np.ndarray, Dl: list | None) -> float | None:
    """The rule of plan.md: most distinct relevant classes with F1 and nDCG@10 within GUARD of arm A (training years)."""
    base = run_arm("A", pools, P).mean(0)
    best, value = None, base[0]
    for x in grid:
        m = run_arm(arm, pools, P, Dl, x).mean(0)
        if m[2] >= base[2] - GUARD and m[3] >= base[3] - GUARD and m[0] > value + 1e-12:
            best, value = x, m[0]
    return best


def stop_k(p: np.ndarray, d: np.ndarray, order: np.ndarray, c: float) -> int:
    gain = np.concatenate([[0.0], np.cumsum(D.new_relevant(p, padded(d), order[:KMAX]))])
    return int(np.argmax(gain - c * np.arange(KMAX + 1)))


def stopping(pools: list, P: np.ndarray, Dl: list, lam: float, c: float) -> np.ndarray:
    out = np.zeros((len(pools), len(NAMES)))
    for s in range(P.shape[0]):
        for i, q in enumerate(pools):
            p = P[s, i]
            o = D.diversify(p, padded(Dl[i]), np.arange(100), lam or 0.0, TOP)
            out[i] += measure(o, stop_k(p, Dl[i], o, c), q)
    return out / P.shape[0]


def fit_cost(pools: list, P: np.ndarray, Dl: list, lam: float) -> float:
    """c with the same mean k as arm A on these pools (bisection; mean k falls as c rises)."""
    target = run_arm("A", pools, P)[:, 4].mean()
    lo, hi = 0.0, 1.0
    for _ in range(30):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if stopping(pools, P, Dl, lam, c)[:, 4].mean() > target else (lo, c)
    return (lo + hi) / 2


# ------------------------------------------------------------------------------------------------------ study
def interval(diff: dict, draws: int = 10_000, seed: int = 13) -> list:
    """Year-stratified paired bootstrap of the mean over all test queries: [mean, lo, hi]."""
    rng = np.random.default_rng(seed)
    total = sum(len(v) for v in diff.values())
    bs = sum(v[rng.integers(0, len(v), (draws, len(v)))].sum(1) for v in diff.values()) / total
    mean = sum(v.sum() for v in diff.values()) / total
    return [float(mean), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def run() -> dict:
    data = load()
    res = {"plan": "results/diversity/plan.md", "seeds": list(SEEDS), "folds": {}, "per_query": {}}
    per = {a: {} for a in list(ARMS) + ["E_stop"]}
    for y in YEARS:
        train = [t for t in YEARS if t != y]
        P = predictions(y)
        tp = sum((data[t] for t in train), [])
        tP = np.concatenate([P[t] for t in train], axis=1)
        head = fit_head(tp)
        Dl = {t: [D.same_class(q["X"], head)[:TOP, :TOP] for q in data[t]] for t in YEARS}
        tD = sum((Dl[t] for t in train), [])
        tau = choose("D", TAUS, tp, tP, None)
        lam = choose("E", LAMS, tp, tP, tD)
        c = fit_cost(tp, tP, tD, lam)
        Xh, yh = pairs(data[y])
        flag = Xh[:, 0] > DUP
        tp_ = int((flag & (yh == 1)).sum())
        dh = np.concatenate([d[np.triu_indices(TOP, 1)] for d in Dl[y]])
        res["folds"][y] = {"train": train, "tau": tau, "lambda": lam, "stop_cost": c,
                           "head": {k: head[k] for k in ("coef", "intercept", "pairs", "positives")},
                           "pairs_auc": {"head": float(roc_auc_score(yh, dh)),
                                         "tfidf_cos": float(roc_auc_score(yh, Xh[:, 0])),
                                         "vector_cos": float(roc_auc_score(yh, Xh[:, 1]))},
                           "pairs_brier": float(np.mean((dh - yh) ** 2)), "pairs_positive_rate": float(yh.mean()),
                           "tfidf_rule": {"pairs": int(len(yh)), "same_class": int(yh.sum()), "flagged": int(flag.sum()),
                                          "precision": tp_ / max(int(flag.sum()), 1), "recall": tp_ / max(int(yh.sum()), 1)}}
        for a in ARMS:
            per[a][y] = run_arm(a, data[y], P[y], Dl[y], {"D": tau, "E": lam, "P": tau}.get(a))
        per["E_stop"][y] = stopping(data[y], P[y], Dl[y], lam, c)
        print(y, res["folds"][y]["tau"], res["folds"][y]["lambda"], round(c, 4), res["folds"][y]["pairs_auc"], flush=True)

    allq = {a: np.concatenate([per[a][y] for y in YEARS]) for a in per}
    res["arms"] = {a: dict(zip(NAMES, allq[a].mean(0).tolist())) for a in per}
    res["arms_by_year"] = {a: {y: dict(zip(NAMES, per[a][y].mean(0).tolist())) for y in YEARS} for a in per}
    res["contrasts"] = {}
    for a, b in (("E", "A"), ("E", "D"), ("D", "A"), ("P", "A"), ("C", "A"), ("B", "A"), ("E_stop", "A")):
        res["contrasts"][f"{a} - {b}"] = {m: interval({y: per[a][y][:, j] - per[b][y][:, j] for y in YEARS})
                                          for j, m in enumerate(NAMES)}
    ea, ed = res["contrasts"]["E - A"], res["contrasts"]["E - D"]
    checks = {"E - A distinct: lower end above 0": ea["distinct"][1] > 0,
              "E - D distinct: mean above 0": ed["distinct"][0] > 0,
              "E - A F1: mean at least -0.005": ea["f1"][0] >= -GUARD,
              "E - A nDCG@10: mean at least -0.005": ea["ndcg10"][0] >= -GUARD}
    res["rule"] = {"checks": checks, "pass": all(checks.values())}

    # the head refitted on all three years (for the record; not released, the rule failed)
    every = sum((data[y] for y in YEARS), [])
    final = fit_head(every)
    Pall = np.concatenate([predictions(y)[y] for y in YEARS], axis=1)
    Dall = [D.same_class(q["X"], final)[:TOP, :TOP] for q in every]
    final["lambda"] = choose("E", LAMS, every, Pall, Dall)
    res["head_all_years"] = final
    # the replace rule refitted on all three years: the released diversify switch (heads.diversity.TAU)
    res["replace_all_years"] = {"tau": choose("D", TAUS, every, Pall, None), "released_tau": D.TAU}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    (OUT / "results.md").write_text(report(res))
    return res


def report(r: dict) -> str:
    L = ["# Diversity head on DL21-23 (plan: plan.md)", "",
         "211 test-year queries (each year tested once, everything fitted on the other two), seeds 13-17 averaged per "
         "query. k is fixed by the released expected-F1 rule; the arms only change which passages fill it.", "",
         "| Arm | Distinct relevant classes | Lists with a repeat | F1 | nDCG@10 | Mean k |", "|---|---:|---:|---:|---:|---:|"]
    for a, name in list(ARMS.items()) + [("E_stop", "diversity head, stopping by expected new classes")]:
        m = r["arms"][a]
        L.append(f"| {a}: {name} | {m['distinct']:.3f} | {100 * m['repeated']:.1f}% | {m['f1']:.4f} | "
                 f"{m['ndcg10']:.4f} | {m['k']:.2f} |")
    L += ["", "| Contrast | Distinct relevant classes | F1 | nDCG@10 | Mean k |", "|---|---|---|---|---|"]
    for c, v in r["contrasts"].items():
        f = lambda x, d: f"{x[0]:+.{d}f} [{x[1]:+.{d}f}, {x[2]:+.{d}f}]"   # noqa: E731
        L.append(f"| {c} | {f(v['distinct'], 3)} | {f(v['f1'], 4)} | {f(v['ndcg10'], 4)} | {f(v['k'], 2)} |")
    L += ["", "Rule (plan.md): " + ("PASS" if r["rule"]["pass"] else "FAIL")]
    L += [f"- {k}: {'yes' if v else 'no'}" for k, v in r["rule"]["checks"].items()]
    L += ["", "| Test year | tau (D) | lambda (E) | Head AUC | TF-IDF cosine AUC | Vector cosine AUC | Head Brier | "
          "Same-class pairs | TF-IDF > 0.8: precision | recall |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for y, f in r["folds"].items():
        a = f["pairs_auc"]
        L.append(f"| {y} | {f['tau']} | {f['lambda']} | {a['head']:.3f} | {a['tfidf_cos']:.3f} | {a['vector_cos']:.3f} | "
                 f"{f['pairs_brier']:.4f} | {100 * f['pairs_positive_rate']:.2f}% | {f['tfidf_rule']['precision']:.3f} | "
                 f"{f['tfidf_rule']['recall']:.3f} |")
    h = r["head_all_years"]
    L += ["", f"Pairs: all pairs within the first 30 candidates. The head refitted on all three years ({h['pairs']:,} "
          f"pairs, {h['positives']:,} same-class) would use lambda {h['lambda']}; it is not released because the rule failed. "
          f"Arm D refitted on all three years uses tau {r['replace_all_years']['tau']}: the released, off-by-default diversify "
          f"switch (tau {r['replace_all_years']['released_tau']}). Arm P is a ceiling for any duplicate detector, not a method."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    out = run()
    print(open(OUT / "results.md").read())
