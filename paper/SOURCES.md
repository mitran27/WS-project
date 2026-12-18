# Where every number in the paper comes from

Paths are relative to the repository root. Under `work/`, the scripts, manifests, result tables and model card are committed; feature caches, checkpoints, `.pt` files and teacher responses stay out of git, as does `experiments/`. The code archive adds `experiments/` and the Part I release (no passage text). Part I code is on the `feature/baseline` branch.

| Paper item | Source | Notes |
|---|---|---|
| Part I numbers (abstract, Section 4, Part I tables, transfer figure, Discussion) | `work/deliverables/wsfinal-p0-baseline-20261215/` (REPORT.md, results.json, figures in `work/deliverables/p0/figures/`) | Results table generated from results.json; 12 half-way roundings replaced by REPORT.md's full-precision values; ColBERTv2 typo change = 0.6437 / 0.7309 − 1 |
| Label-density table: qtrain | `src/rerank/data/splits.py` sampler; counts in `docs/history/replan.md` §2 | 12,000 pools: 2,482 with none, 9,466 with one, 52 with two (mean 0.80) |
| Label-density table: seldev, DL21–23 | `work/round3/local.pt` (`splits[*]['n_rel']`) | Recomputed 18 Dec: 0.875 / 16.59 / 7.84 / 6.89; none 167 / 2 / 3 / 12 |
| Label-density table: DL19, DL20 | `docs/history/replan.md` §2 (judged subpools) | 22.44, 12.89 |
| Backbone-screen table | `work/q/pick.json` (`rerank qpick`) | MRR@10 and pairs/s per backbone |
| Phase 1 table and text | `work/hpc_out/q9-ettin400/report/ettin-reranker-400m-v1-L512/tables.md` | T1, T2, secondary tests; Laya distillation; independent-head count MAE |
| Section 5.5 and Appendix A (DL21) | `docs/review/ask.md` §3a (CPU heads, from `work/dense/ettin-reranker-400m-v1-L512/tables.md`) and §3b (GPU grid, `work/round3/gpu_validation.pt`) | Earlier student run: §3b rows g2-jev, g2-gemini, wide-mix |
| Students (DL21 MAE, imitation error) | `work/student/ettin-reranker-400m-v1-L512/tables_qtrain.md` | v3 run; G2 mix 8.844 (the older run's 8.847 is superseded) |
| Locked-test table and all test contrasts | `work/round4/locked_results.md` / `.json` | Locked by `work/round4/manifest.json` (18 Dec 01:41 EST, 23 SHA-256 hashes; re-checked 18 Dec: all match) |
| Reliability figure, ECE, Brier (micro) | `work/final/decisionranker/calibration.json`, `reliability_dl19_dl20.pdf` | `rerank qfinal calib` |
| Learned ranking, +0.011 nDCG@10 | `work/hpc_out/q8-ettin400-bgem3/drank/ettin-reranker-400m-v1-L512+bge-reranker-v2-m3-L512/tables.md` | Row rank-ffn, pooled DL19+20 vs frozen Ettin: +0.0107 [+0.0010, +0.0207] |
| Teachers: about 101,000 requests | `work/teachers/{jev,gemini}/*.jsonl` | Jev 60,400 + Gemini 40,597 = 100,997; the 12,000 qtrain rows each teacher reuses in `qtrain58.jsonl` (`"from": "qtrain"`) are not counted twice |
| Teachers: $19.83 | OpenRouter key usage at the end of collection | The local tally `work/teachers/api_spend.json` ($19.80) leaves out smoke tests |
| Section 5.8, exactness (1.2e-7, 53 pools) | One-off check, 18 Dec: `DecisionRanker.decide` vs `work/round4/heavy_apply.py` on cached DL21 features | Not saved to a file |
| Section 5.8, live scoring and CPU cost | `work/final/decisionranker/live_check.json` | `rerank qfinal check` |
| Section 5.8, A100 latency | `work/hpc_out/q0-ettin400-latency/latency/ettin-reranker-400m-v1-L512.json` | 168.4 / 83.2 / 34.0 ms at depth 100 / 50 / 20 |
| Section 5.8, examples | `work/final/decisionranker/demo_log.txt` (local) | The committed `demo_log_redacted.txt` drops the passage text |
| Model constants (A, B, offset, mu, sd, head size, sha256) | `work/final/decisionranker/model.json` | `rerank qfinal build` |
