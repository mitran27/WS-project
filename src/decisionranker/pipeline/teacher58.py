"""Teacher-data scale-up for DecisionRanker's pretraining (after the locked test; DL19/20 are never loaded).

The cross-year study found one change worth pursuing: pretraining the head's body on the LLM teachers' count
distributions instead of human counts. That body saw 11,991 pools. Jev and Gemini also answered the 46,201 other
MS MARCO training pools of qtrain58 (Jev on 46,189, Gemini on 26,395), so this study encodes those pools with the
same frozen Ettin-400m and asks whether more teacher data helps.

Protocol (fixed before any output was produced):
  Bodies (pretraining set, target; two passes at batch 32 unless stated, as in the paper):
    L12    11,991 qtrain pools, human counts                    the paper's body
    M12    11,991 qtrain pools, Jev+Gemini mixture              the cross-year winner
    M12x   M12 with as many updates as M38                       is it the data or the extra updates?
    M38    qtrain + the 26,395 new pools both teachers answered, mixture
    L38    the same pools as M38, human counts                   data-scale control for M38
    J58    qtrain + the 46,189 new pools Jev answered, Jev        more pools, one teacher
    L58    the same pools as J58, human counts                   data-scale control for J58
  Adaptation: the paper's recipe (squared log-count loss, 50 readout-only steps, then the whole head), steps
  50/100/300, primary step 100, seeds 13-17.
  Evaluation: leave one TREC year out over DL21, DL22 and DL23 (train on two years, score the third; 211 held-out
  queries), every calibration refitted on the training years only.
  Rule: a body improves on M12 if, at step 100, its pooled count MAE is below M12's, it beats the training-years
  offset on count MAE in all three folds, and on the pooled held-out queries F1 >= offset - 0.005, passage
  Brier <= 1.02 x offset and answerability Brier <= offset + 0.005. Among bodies that pass (M12 included), the lowest
  pooled MAE is the development recipe for DecisionRanker v2, trained on all three years; the locked v1 stays the
  paper's headline model.

Steps (run from the repo root):
  python -m decisionranker.pipeline.teacher58 build     # features -> work/t58/pretrain.pt (where the features are)
  python -m decisionranker.pipeline.teacher58 run       # GPU: pretrain, leave-one-year-out, final fits
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

TAG = "ettin-reranker-400m-v1-L512"
OUT = Path("work/t58")
YEARS = ("dl21", "dl22", "dl23")
FOLDS = tuple((tuple(y for y in YEARS if y != t), t) for t in YEARS)
BODIES = ("L12", "M12", "M12x", "M38", "L38", "J58", "L58")
SEEDS = (13, 14, 15, 16, 17)
STOPS = (50, 100, 300)


def digest(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


# ----------------------------------------------------------------------------------------------- build (CPU)
def build():
    from decisionranker.config import load_config
    from decisionranker.core.store import Cache
    from decisionranker.data.splits import normalize, split_spec
    from decisionranker.students import student as S
    cfg = load_config("src/decisionranker/configs/pilot.toml")
    cal = torch.load(OUT / "dev3.pt", weights_only=True)["calibration"]
    mu, sd = float(cal[4]), float(cal[5])
    feats = cfg.work / "features" / TAG

    w, teacher, drop = S.train_set(cfg, TAG, "qtrain", mu, sd, True)          # exactly as prepare.py
    assert drop == 1 and len(w.qids) == 11991, (drop, len(w.qids))
    tg = {}
    for a in ("jev", "gemini"):
        with np.load(cfg.work / "teachers" / a / "qtrain.npz") as f:
            by = {q: i for i, q in enumerate(f["qid"])}
            tg[a] = torch.from_numpy(f["probs"][[by[q] for q in w.qids]]).float()
    tg["mix"] = (tg["jev"] + tg["gemini"]) * .5
    assert torch.equal(teacher, tg["mix"])
    q12 = dict(x=w.vec, z=w.z, m=w.valid, count=w.count, labels=F.one_hot(w.count, 10).float(), **tg)

    with np.load(cfg.work / "teachers" / "jev" / "qtrain58.npz") as a, np.load(cfg.work / "teachers" / "gemini" / "qtrain58.npz") as b:
        qid, pid, offs, jp, gp = a["qid"], a["pid"], a["offs"], a["probs"], b["probs"]
        assert np.array_equal(qid, b["qid"]) and np.array_equal(pid, b["pid"])
    with np.load(cfg.work / "teachers" / "jev" / "qtrain.npz") as f:
        old = set(f["qid"].tolist())
    cache = Cache(feats / "qtrain58")
    queries = split_spec(cfg, "qtrain58").queries()
    calib = {normalize(t) for t in split_spec(cfg, "calib").queries().values()}
    keep, rows, dropped = [], [], 0
    for i, q in enumerate(qid.tolist()):
        if q in old or not np.isfinite(jp[i]).all():
            continue
        if normalize(queries.get(q, "")) in calib:
            dropped += 1; continue
        rw = cache.by_qid.get(q)
        pos = {cache.pids[j]: j for j in rw}
        rows.append(np.array([pos[p] for p in pid[offs[i]:offs[i + 1]].tolist()])); keep.append(i)
    w58 = S.Windows(cache, [str(qid[i]) for i in keep], rows, mu, sd, split_spec(cfg, "qtrain58").threshold, True)
    j = torch.from_numpy(jp[keep]).float(); g = torch.from_numpy(gp[keep]).float()
    gok = torch.isfinite(g).all(1)
    mix = torch.where(gok[:, None], (j + torch.nan_to_num(g)) * .5, torch.full_like(j, float("nan")))
    q58 = dict(x=w58.vec, z=w58.z, m=w58.valid, count=w58.count, labels=F.one_hot(w58.count, 10).float(),
               jev=j, gemini=g, mix=mix, mix_ok=gok)
    info = {"q12": len(w.qids), "q58": len(keep), "q58_mix": int(gok.sum()), "calib_dropped": dropped,
            "q58_mean_count": float(w58.count.float().mean()), "q12_mean_count": float(w.count.float().mean())}
    torch.save({"q12": q12, "q58": q58, "info": info}, OUT / "pretrain.pt")
    (OUT / "build.json").write_text(json.dumps(info, indent=1))
    print(info, flush=True)


# ------------------------------------------------------------------------------------------------- run (GPU)
def pretrain(W, model, x, z, m, y, steps, seed):
    """W.pretrain(model, arm, seed, large=True) with the pool set and the number of updates as arguments."""
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    model.train()
    for step, idx in enumerate(W.batches(len(y), 32, steps, seed), 1):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=W.gpu):
            logits = model(x[idx], z[idx], m[idx], True)
        loss = F.cross_entropy(logits, y[idx])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step in (1, steps // 2, steps):
            assert torch.isfinite(loss)
            print("pre", step, steps, round(loss.item(), 5), round(time.monotonic() - W.start, 1), flush=True)


def adapt_final(C, W, pre, seed, train, data, offs, width, depth):
    """crossyear.adapt for the L-log recipe, also returning the weights at each stop."""
    torch.manual_seed(seed)
    model = W.Attention(1024, width, depth).to(W.device)
    model.load_state_dict(pre)
    reps = list(model.inp.parameters()) + list(model.body.parameters())
    readout = list(model.delta.parameters()) + list(model.shift.parameters())
    for v in reps: v.requires_grad_(False)
    opt = torch.optim.AdamW([dict(params=reps, lr=3e-6), dict(params=readout, lr=3e-5)], weight_decay=.01)
    res, states = {}, {}
    for step, idx in enumerate(W.batches(len(train["m"]), 8, STOPS[-1], seed), 1):
        if step == STOPS[0] + 1:
            for v in reps: v.requires_grad_(True)
        opt.zero_grad(set_to_none=True)
        b = {k: v[idx] for k, v in train.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=W.gpu):
            delta, c = C.forward(model, None, b)
        loss = C.loss_fn(b["off"] + delta, c, b, "L-log")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step in STOPS:
            for name, p in C.predict(model, None, data, offs, "L-log").items():
                res[f"{name}_{step}"] = p
            states[step] = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    return res, states


def run(args):
    from decisionranker.pipeline import crossyear as C
    from decisionranker.pipeline import worker as W
    W.smoke, W.gpu = args.smoke, not (args.cpu or args.smoke)
    W.device = "cuda" if W.gpu else "cpu"
    if W.gpu:
        print(torch.cuda.get_device_name(), torch.__version__, flush=True)
        torch.set_float32_matmul_precision("high")
    dev = torch.load(OUT / "dev3.pt", weights_only=True)
    pt = torch.load(OUT / "pretrain.pt", weights_only=True)
    lim = (lambda v: v[:96]) if args.smoke else (lambda v: v)
    data = {n: {k: lim(v).to(W.device) for k, v in dev[n].items()} for n in YEARS}
    q12 = {k: lim(v).to(W.device) for k, v in pt["q12"].items()}
    q58 = {k: lim(v).to(W.device) for k, v in pt["q58"].items()}
    data["qtrain"] = {"x": q12["x"][:1]}
    W.data, W.start = {"qtrain": q12}, time.monotonic()
    A, B = dev["calibration"][0], dev["calibration"][1]
    ref = {n: A * data[n]["r"] + B for n in YEARS}

    ok = q58["mix_ok"]
    cat = lambda a, b, k: torch.cat([a[k], b[k]])                                    # noqa: E731
    sets = {
        "12": {k: q12[k] for k in ("x", "z", "m")},
        "38": {k: torch.cat([q12[k], q58[k][ok]]) for k in ("x", "z", "m")},
        "58": {k: cat(q12, q58, k) for k in ("x", "z", "m")},
    }
    target = {"L12": ("12", q12["labels"]), "M12": ("12", q12["mix"]), "M12x": ("12", q12["mix"]),
              "M38": ("38", torch.cat([q12["mix"], q58["mix"][ok]])),
              "L38": ("38", torch.cat([q12["labels"], q58["labels"][ok]])),
              "J58": ("58", cat(q12, q58, "jev")), "L58": ("58", cat(q12, q58, "labels"))}
    steps = {b: 2 * ((len(target[b][1]) + 31) // 32) for b in target}
    steps["M12x"] = steps["M38"]
    if args.smoke:
        steps = {b: 3 for b in steps}
    out = OUT / ("smoke" if args.smoke else "outputs"); out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps({"steps": steps, "pools": {b: len(target[b][1]) for b in target},
                                               "info": pt["info"]}, indent=1))
    width, depth = (32, 1) if args.smoke else (1024, 4)
    digests = {}

    # replica check: this pretrain() is worker.pretrain() for the paper's body
    if not args.smoke:
        torch.manual_seed(13); m1 = W.Attention(1024, width, depth).to(W.device); W.pretrain(m1, "labels", 13, True)
        torch.manual_seed(13); m2 = W.Attention(1024, width, depth).to(W.device)
        pretrain(W, m2, sets["12"]["x"], sets["12"]["z"], sets["12"]["m"], q12["labels"], steps["L12"], 13)
        digests["replica"] = [digest(m1.state_dict()), digest(m2.state_dict())]
        print("replica", digests["replica"], "same" if digests["replica"][0] == digests["replica"][1] else "DIFFERENT",
              "| wave-1 archived labels-13: e27b11ccb4c06b3d", flush=True)
        del m1, m2

    for body in (args.bodies or BODIES):
        s, y = target[body]
        for seed in (args.seeds or SEEDS):
            if all((out / f"{body}-{seed}-{t}.npz").exists() for _, t in FOLDS) and (out / f"final-{body}-{seed}.npz").exists():
                continue
            torch.manual_seed(seed)
            model = W.Attention(1024, width, depth).to(W.device)
            pretrain(W, model, sets[s]["x"], sets[s]["z"], sets[s]["m"], y, steps[body], seed)
            pre = {k: v.detach().clone() for k, v in model.state_dict().items()}
            digests[f"{body}-{seed}"] = digest(pre)
            print("pretrained", body, seed, digests[f"{body}-{seed}"], flush=True)
            del model
            for tr, ev in list(FOLDS) + [(YEARS, "final")]:
                offset = C.fit_offset(torch.cat([ref[n] for n in tr]), torch.cat([data[n]["rel"] for n in tr]),
                                      torch.cat([data[n]["judged"] for n in tr]))
                offs = {n: ref[n] + offset for n in YEARS}
                train = {k: torch.cat([data[n][k] for n in tr]) for k in ("x", "z", "m", "rel", "judged", "n_rel")}
                train["off"] = torch.cat([offs[n] for n in tr])
                if ev == "final":
                    res, states = adapt_final(C, W, pre, seed, train, data, offs, width, depth)
                    torch.save(states[100], out / f"final-{body}-{seed}.pt")
                    np.savez(out / f"final-{body}-{seed}.npz", offset=np.array(offset), **res)
                else:
                    res = C.adapt(pre, "L-log", seed, train, data, offs, width, depth)
                    np.savez(out / f"{body}-{seed}-{ev}.npz", offset=np.array(offset), **res)
                print("fit", body, seed, "->", ev, "offset", round(offset, 4), round(time.monotonic() - W.start, 1), flush=True)
            (out / "digests.json").write_text(json.dumps(digests, indent=1))
    (out / "digests.json").write_text(json.dumps(digests, indent=1))
    print("done", round(time.monotonic() - W.start, 1), flush=True)


def package(body: str = "J58", seed: int = 13, dest: Path = Path("checkpoints/decisionranker-v2")) -> dict:
    """The development model of the pre-registered rule (teacher58_eval: lowest passing MAE at step 100), adapted on all
    three development years: v1's folder layout and constants, the new head and its offset. Not tested on DL19/20."""
    from decisionranker.model import FOLDER, Head
    state = torch.load(OUT / "outputs" / f"final-{body}-{seed}.pt", map_location="cpu", weights_only=True)
    state = {k: v.float() for k, v in state.items() if not k.startswith("count.")}
    head = Head()
    head.load_state_dict(state)
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), dest / "head.pt")
    with np.load(OUT / "outputs" / f"final-{body}-{seed}.npz") as z:
        offset = float(z["offset"])
    verdict = json.loads(Path("paper/results/tables/teacher58.json").read_text())
    info = json.loads((FOLDER / "model.json").read_text())
    info["version"] = "2.0-dev (18 Dec 2026): development model, not tested on DL 2019-20"
    info["head"].update(sha256=hashlib.sha256((dest / "head.pt").read_bytes()).hexdigest(),
                        source=f"work/t58/outputs/final-{body}-{seed}.pt (step 100; count classifier dropped)")
    info["calibration"].update(offset=offset, domain="TREC DL 2021-23 judged BM25 top-100 pools (MS MARCO v2 passages); "
                                                     "Platt A, B from MS MARCO calib queries")
    info["training"] = {
        "pretraining": "MS MARCO pools: the 11,991 qtrain pools and 46,189 further training pools (up to 32 candidates):"
                       " cross-entropy on Jev's distribution over the capped count of answering passages (0..9+) "
                       "through a count classifier that is discarded afterwards; two passes at batch 32, AdamW 1e-4",
        "adaptation": "TREC DL 2021-23 (211 queries, top-100): v1's recipe (passage BCE on judged rows + log-count "
                      "error + answerability NLL; output layers only for 50 steps, then the body); checkpoint 100",
        "selection": "pre-registered leave-one-year-out rule over DL 2021/22/23 (src/decisionranker/pipeline/teacher58.py;"
                     f" table paper/results/tables/teacher58.md); bodies passing: {verdict.get('passing')}; winner "
                     f"{verdict.get('winner')}. No DL 2019-20 data loaded."}
    info["evaluation"] = {"locked_test": "none: the locked test was spent on v1",
                          "development": "paper/results/tables/teacher58.md (leave one year out, seeds 13-17)",
                          "row": f"{body}@100", "results": verdict.get("verdict", {}).get(f"{body}@100")}
    (dest / "model.json").write_text(json.dumps(info, indent=1) + "\n")
    return {"folder": str(dest), "offset": offset, "sha256": info["head"]["sha256"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("build", "run", "package"))
    ap.add_argument("--cpu", action="store_true"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--bodies", nargs="+"); ap.add_argument("--seeds", nargs="+", type=int)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.step == "package":
        print(package())
    else:
        build() if a.step == "build" else run(a)


if __name__ == "__main__":
    main()
