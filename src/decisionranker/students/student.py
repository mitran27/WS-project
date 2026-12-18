"""Round-2 distillation experiment (reply.md, round 2): a frozen *count student* trained on the API teachers' count
distributions, used as a count prior on the dense decision rule.

Students (all predict a 10-way count distribution, bin 9 = "9 or more", for a pool's top-32 window):
  g0-<arm>   score-only MLP: 32 standardised raw scores + 32 validity bits -> 64 GELU -> 10      (4,810 parameters)
  g2-<arm>   candidate attention on frozen pair vectors: [h_i, z(r_i)] -> 64, one 4-head block (FFN 256), masked
             mean + log valid length -> 10
Arms (identical pools, updates, batches and seeds; only the target differs):
  teacher    the Jev/Gemini 50/50 mixture where both answered on identical windows (soft cross-entropy = forward KL)
  labels     one-hot capped judged count on the same window (human labels only)
  shuffled   the teacher targets permuted across pools (does query pairing matter?)
Training: qtrain (MS MARCO train queries), AdamW 1e-3, decay 0.01, 64 pools per batch, 1,000 updates, seeds 13-15.
The one training query whose normalised text matches calib is excluded from every arm.

Use as a count prior (answer 3 of the review): for a pool, S = student's capped expectation, R = the reference's
capped expectation on the same 32 rows; logit' = shift3 logit + w * [log1p(S) - log1p(R)] on every valid row, with w
fitted from 0 on DL22/23 (the heads' three human losses, years weighted equally, + 0.001 w^2). w = 0 is the reference.
Selection on DL21 (count MAE strictly below shift3's and the offset guards); test DL19/20, never used before.
Output work/student/<backbone>/{results.json, tables.md}.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
from torch import nn

from decisionranker.config import Config
from decisionranker.data.splits import normalize, split_spec
from decisionranker.heads import dense as D
from decisionranker.core.decide import fit_platt_raw
from decisionranker.core.store import Cache

SEEDS, UPDATES, BATCH, LR = (13, 14, 15), 1000, 64, 1e-3
WIN = 32
ARMS = ("teacher", "labels", "shuffled")


# ----------------------------------------------------------------------------------------------------- data
class Windows:
    """Top-32 windows of one split as compact tensors: vectors (float16), standardised score, validity, capped count."""

    def __init__(self, cache: Cache, qids: list, rows: list, r_mu: float, r_sd: float, thr: int, vectors: bool) -> None:
        n = len(qids)
        self.qids = qids
        self.dim = cache.dim
        self.z = torch.zeros(n, WIN)
        self.valid = torch.zeros(n, WIN, dtype=torch.bool)
        self.count = torch.zeros(n, dtype=torch.long)
        self.vec = torch.zeros(n, WIN, cache.dim, dtype=torch.float16) if vectors else None
        for i, rw in enumerate(rows):
            k = min(len(rw), WIN)
            rw = rw[:k]
            self.z[i, :k] = torch.from_numpy(((cache.r[rw] - r_mu) / r_sd).astype(np.float32))
            self.valid[i, :k] = True
            self.count[i] = min(int((cache.grades[rw] >= thr).sum()), 9)
            if vectors:
                self.vec[i, :k] = torch.from_numpy(cache.rows(rw).astype(np.float16))


def teacher_windows(cfg: Config, split: str) -> tuple:
    """Mixture distribution and ordered window pids per qid, only where both teachers answered on identical windows."""
    # NpzFile decompresses an entire array on each lookup. Read each field once per split.
    with np.load(cfg.work / "teachers" / "jev" / f"{split}.npz") as a, np.load(
        cfg.work / "teachers" / "gemini" / f"{split}.npz"
    ) as b:
        qids, pids, offs = a["qid"], a["pid"], a["offs"]
        for f, values in (("qid", qids), ("pid", pids), ("offs", offs)):
            if not np.array_equal(values, b[f]):
                raise ValueError(f"{split}: teacher files disagree on {f}")
        mix = (a["probs"] + b["probs"]) / 2
    ok = np.isfinite(mix).all(1)
    out = {}
    for i, q in enumerate(qids):
        if ok[i]:
            out[str(q)] = (pids[offs[i]:offs[i + 1]].tolist(), mix[i].astype(np.float32))
    return out


def train_set(cfg: Config, tag: str, split: str, r_mu: float, r_sd: float, vectors: bool) -> tuple:
    cache = Cache(cfg.work / "features" / tag / split)
    tw = teacher_windows(cfg, split)
    queries = split_spec(cfg, split).queries()
    calib_text = {normalize(t) for t in split_spec(cfg, "calib").queries().values()}
    qids, rows, targets, dropped = [], [], [], 0
    for q, (pids, dist) in tw.items():
        if normalize(queries.get(q, "")) in calib_text:
            dropped += 1
            continue
        rw = cache.by_qid.get(q)
        if rw is None:
            continue
        pos = {cache.pids[j]: j for j in rw}
        if not all(p in pos for p in pids):
            continue
        qids.append(q); rows.append(np.array([pos[p] for p in pids])); targets.append(dist)
    w = Windows(cache, qids, rows, r_mu, r_sd, split_spec(cfg, split).threshold, vectors)
    return w, torch.from_numpy(np.stack(targets)), dropped


def api_window(cache: Cache, q: str) -> np.ndarray:
    """The rows the API teachers saw (decisionranker.teachers.llmteach.pools_for): stable top 32 by raw score in original row order,
    best first. Students, the reference count and teacher agreement all use this window (review round 3, item 1)."""
    rw = cache.by_qid[q]
    top = rw[np.argsort(-cache.r[rw], kind="stable")[:WIN]]
    return top[np.argsort(-cache.r[top], kind="stable")]


def eval_windows(cfg: Config, tag: str, s: D.Split, r_mu: float, r_sd: float, vectors: bool) -> dict:
    """The student's view of a split (the API window) plus `win`, the same rows as a mask over the Split's columns
    (canonical report order, which final decisions keep)."""
    cache = Cache(cfg.work / "features" / tag / s.name)
    n = len(s.qids)
    x = {"z": torch.zeros(n, WIN), "valid": torch.zeros(n, WIN, dtype=torch.bool)}
    if vectors:
        x["vec"] = torch.zeros(n, WIN, cache.dim)
    win = torch.zeros_like(s.valid)
    for i, q in enumerate(s.qids):
        top = api_window(cache, q)
        k = len(top)
        x["z"][i, :k] = torch.from_numpy(((cache.r[top] - r_mu) / r_sd).astype(np.float32))
        x["valid"][i, :k] = True
        if vectors:
            x["vec"][i, :k] = torch.from_numpy(cache.rows(top).astype(np.float32))
        pos = {p: j for j, p in enumerate(s.pids[i])}
        for j in top:
            win[i, pos[cache.pids[j]]] = True
    x["win"] = win
    return x


# ----------------------------------------------------------------------------------------------------- models
class G0(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * WIN, 64), nn.GELU(), nn.Linear(64, 10))

    def forward(self, x):
        return self.net(torch.cat([x["z"] * x["valid"], x["valid"].float()], 1))


class G2(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(dim + 1), nn.Linear(dim + 1, 64), nn.GELU())
        self.block = nn.TransformerEncoderLayer(64, 4, 256, dropout=0.0, batch_first=True, norm_first=True)
        self.out = nn.Linear(65, 10)

    def forward(self, x):
        v = x["valid"]
        h = self.inp(torch.cat([x["vec"].float(), (x["z"] * v).unsqueeze(-1)], -1))
        h = self.block(h, src_key_padding_mask=~v)
        m = v.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.out(torch.cat([pooled, torch.log1p(v.sum(1, keepdim=True).float())], 1))


def make(kind: str, dim: int) -> nn.Module:
    return G0() if kind == "g0" else G2(dim)


def batch_of(w: Windows, idx: torch.Tensor, vectors: bool) -> dict:
    x = {"z": w.z[idx], "valid": w.valid[idx]}
    if vectors:
        x["vec"] = w.vec[idx]
    return x


def fit_student(kind: str, arm: str, w: Windows, teach: torch.Tensor, seed: int, log) -> nn.Module:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if arm == "teacher":
        y = teach
    elif arm == "labels":
        y = nn.functional.one_hot(w.count, 10).float()
    else:
        y = teach[torch.from_numpy(np.random.default_rng(1000 + seed).permutation(len(teach)))]
    m = make(kind, w.dim)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    t0 = time.time()
    for step in range(1, UPDATES + 1):
        idx = torch.from_numpy(rng.choice(len(teach), BATCH, replace=False))   # same batches for every arm of a seed
        loss = -(y[idx] * torch.log_softmax(m(batch_of(w, idx, kind == "g2")), 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step in (1, UPDATES // 2, UPDATES):
            log(f"  {kind}-{arm} s{seed} step {step}: soft CE {float(loss):.4f} ({time.time() - t0:.0f}s)")
    return m.eval()


@torch.no_grad()
def predict(m: nn.Module, x: dict, bs: int = 256) -> torch.Tensor:
    n = len(x["z"])
    return torch.cat([torch.softmax(m({k: v[i:i + bs] for k, v in x.items()}), 1) for i in range(0, n, bs)])


# ----------------------------------------------------------------------------------------------------- prior
def capped_mean(dist: torch.Tensor) -> torch.Tensor:
    return D.tail(dist).sum(1)


def prior_term(student_dist: torch.Tensor, ref_logit: torch.Tensor, win: torch.Tensor) -> torch.Tensor:
    R = capped_mean(D.count_pmf(torch.sigmoid(ref_logit) * win))
    return (torch.log1p(capped_mean(student_dist)) - torch.log1p(R)).unsqueeze(1)


def fit_w(ref: dict, terms: dict, splits: dict) -> float:
    w = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=100)

    def closure():
        opt.zero_grad()
        tot = 0.001 * (w ** 2).sum()
        for n in D.TRAIN:
            s = splits[n]
            lg = ref[n] + w * terms[n]
            ls = D.losses(D.outputs(lg, s.valid), lg, s, torch.arange(len(s.qids)))
            tot = tot + (ls["pass"] + D.W_COUNT * ls["count"] + D.W_ANS * ls["ans"]) / len(D.TRAIN)
        tot.backward()
        return tot
    opt.step(closure)
    return float(w.detach())


# ----------------------------------------------------------------------------------------------------- driver
def run(cfg: Config, tag: str, kinds: tuple = ("g0", "g2"), train_split: str = "qtrain") -> dict:
    out = cfg.work / "student" / tag
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
    t0 = time.time()
    log(f"== count-student experiment on {tag}, trained on {train_split} ({time.strftime('%F %T')})")
    calib = Cache(cfg.work / "features" / tag / "calib")
    A, B = fit_platt_raw(calib.r, (calib.grades >= split_spec(cfg, "calib").threshold).astype(np.float32))
    names = D.TRAIN + (D.SELECT,) + D.TEST + (D.GUARD,)
    splits = {n: D.Split(cfg, tag, n) for n in names}
    ref0 = {n: A * s.r + B for n, s in splits.items()}
    d = D.fit_offset(ref0, splits)
    d3 = D.fit_shift3(ref0, splits)
    ref_off = {n: v + d for n, v in ref0.items()}
    ref = {n: v + d3 for n, v in ref0.items()}
    sig = lambda lg: {n: torch.sigmoid(v) * splits[n].valid for n, v in lg.items()}
    tr_cache = Cache(cfg.work / "features" / tag / train_split)
    r_mu, r_sd = float(tr_cache.r.mean()), float(tr_cache.r.std())
    need_vec = "g2" in kinds
    w, teach, dropped = train_set(cfg, tag, train_split, r_mu, r_sd, need_vec)
    log(f"offset {d:+.4f}, shift3 {d3:+.4f}; {train_split}: {len(w.qids)} paired pools "
        f"({dropped} excluded for calib overlap)")
    views = {n: eval_windows(cfg, tag, s, r_mu, r_sd, need_vec) for n, s in splits.items()}
    wins = {n: v.pop("win") for n, v in views.items()}
    seeds = {"offset": [sig(ref_off)], "shift3": [sig(ref)]}
    info = {}
    for kind in kinds:
        for arm in ARMS:
            row = f"{kind}-{arm}"
            cache = out / f"student_v3apiwin_{train_split}_{row}.pt"   # v3: API window, exact ans. loss
            if cache.exists():
                dists = torch.load(cache)
            else:
                dists = []
                for sd in SEEDS:
                    m = fit_student(kind, arm, w, teach, sd, log)
                    dists.append({n: predict(m, views[n]) for n in names})
                torch.save(dists, cache)
            per_seed, ws = [], []
            for dd in dists:
                terms = {n: prior_term(dd[n], ref[n], wins[n]) for n in names}
                wv = fit_w(ref, terms, splits)
                ws.append(wv)
                per_seed.append(sig({n: ref[n] + wv * terms[n] for n in names}))
            seeds[row] = per_seed
            info[row] = {"w": ws, "seldev_teacher_mse": None}
            log(f"{row}: prior weights {', '.join(f'{x:+.3f}' for x in ws)}")
    # imitation on seldev (diagnostic): mean squared error of the 9 tail probabilities vs the teacher mixture
    sd_t = teacher_windows(cfg, D.GUARD)
    idx = [i for i, q in enumerate(splits[D.GUARD].qids) if q in sd_t]
    tgt = D.tail(torch.from_numpy(np.stack([sd_t[splits[D.GUARD].qids[i]][1] for i in idx])))
    for row in info:
        dd = torch.load(out / f"student_v3apiwin_{train_split}_{row}.pt")
        info[row]["seldev_teacher_mse"] = float(np.mean([float(((D.tail(x[D.GUARD][idx]) - tgt) ** 2).mean()) for x in dd]))
    # ------------------------------------------------------------- selection (DL21) and test (DL19/20)
    M = ("count_ae", "pass_brier", "ans_brier", "f1")
    per = {row: {k: D.seed_metrics([p[k] for p in pl], splits[k]) for k in D.TEST + (D.SELECT, D.GUARD)}
           for row, pl in seeds.items()}
    sel = {row: {k: D.summary(per[row][k]) for k in (D.SELECT, D.GUARD)} for row in per}
    so = sel["offset"]
    res = {"backbone": tag, "train_split": train_split, "pools": len(w.qids), "excluded_calib_overlap": dropped,
           "offset": d, "shift3": d3, "students": info, "rows": {}}
    pool = lambda m: {x: np.concatenate([m[k][x] for k in D.TEST]) for x in m[D.TEST[0]]}
    for row, ms in per.items():
        r = {k: D.summary(ms[k]) for k in D.TEST}
        pooled = pool(ms)
        r["pooled"], r["dl21"], r["seldev"] = D.summary(pooled), sel[row][D.SELECT], sel[row][D.GUARD]
        r["guards_ok"] = bool(sel[row][D.SELECT]["pass_brier"] <= D.TOL_PASS * so[D.SELECT]["pass_brier"]
                              and sel[row][D.SELECT]["ans_brier"] <= so[D.SELECT]["ans_brier"] + D.TOL_ANS
                              and sel[row][D.GUARD]["weak_brier"] <= D.TOL_PASS * so[D.GUARD]["weak_brier"])
        r["promoted_vs_shift3"] = bool(r["guards_ok"] and sel[row][D.SELECT]["count_mae"] < sel["shift3"][D.SELECT]["count_mae"])
        for refname in ("shift3",) + ((row.rsplit("-", 1)[0] + "-labels",) if row.endswith("-teacher") else ()):
            bp = pool(per[refname])
            r[f"vs_{refname}"] = {m: D.bootstrap(pooled[m], bp[m]) for m in M}
        res["rows"][row] = r
    res["seconds"] = round(time.time() - t0, 1)
    (out / f"results_{train_split}.json").write_text(json.dumps(res, indent=2))
    (out / f"tables_{train_split}.md").write_text(tables(res))
    log(f"== done in {res['seconds']}s -> {out}/tables_{train_split}.md")
    return res


def tables(res: dict) -> str:
    """Validation-only unless RERANK_OPEN_TEST=1 (review round 3: lock choices before reading DL19/20)."""
    import os
    open_test = os.environ.get("RERANK_OPEN_TEST") == "1"
    ci = lambda x: f"{x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
    L = [f"# Count-student experiment: {res['backbone']} (trained on {res['train_split']}, {res['pools']} pools)", "",
         f"shift3 {res['shift3']:+.4f}. Students (API window) feed a count prior (weight fitted on DL22/23). "
         "Selection DL21 with the offset guards." + (" Test DL19+20 pooled, seed-averaged per query, 95% paired bootstrap."
                                                   if open_test else " Test columns sealed."), ""]
    hdr = "| row | seldev teacher MSE | prior w (seeds) | DL21 MAE | DL21 F1 | guards | beats shift3 on DL21 |"
    hdr += " test MAE | test F1 | ΔMAE vs shift3 | ΔMAE vs labels |" if open_test else ""
    L += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    for row, r in res["rows"].items():
        st = res["students"].get(row, {})
        line = (f"| {row} | {st.get('seldev_teacher_mse') or float('nan'):.4f} | "
                f"{', '.join(f'{x:+.2f}' for x in st.get('w', [])) or '-'} | {r['dl21']['count_mae']:.3f} | "
                f"{r['dl21']['f1']:.3f} | {'ok' if r['guards_ok'] else 'fail'} | {r['promoted_vs_shift3']} |")
        if open_test:
            k = next((x for x in r if x.endswith('-labels')), None)
            line += (f" {r['pooled']['count_mae']:.3f} | {r['pooled']['f1']:.3f} | {ci(r['vs_shift3']['count_ae'])} | "
                     f"{ci(r[k]['count_ae']) if k else '-'} |")
        L.append(line)
    return "\n".join(L) + "\n"
