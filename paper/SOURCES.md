# Where every number in the paper comes from

Paths are relative to the repository root. Result files the paper cites are in `paper/results/`. Feature caches, checkpoints, `.pt` files and teacher responses are too large or hold MS MARCO text, so they stay in the local, git-ignored `work/` folder. Planning and review documents (`docs/...`) are on the `feature/experiments` branch.

| Paper item | Source | Notes |
|---|---|---|
| Part I numbers (abstract, Section 4, Part I tables, transfer figure, Discussion) | `paper/results/part1/` (REPORT.md, results.json; the 15 Dec Part I release) and `src/baseline/comparisons/*/RESULTS.md` | Results table generated from results.json; 12 half-way roundings replaced by REPORT.md's full-precision values; ColBERTv2 typo change = 0.6437 / 0.7309 − 1 |
| Label-density table: qtrain | `src/decisionranker/data/splits.py` sampler; counts in `docs/history/replan.md` §2 (feature/experiments branch) | 12,000 pools: 2,482 with none, 9,466 with one, 52 with two (mean 0.80) |
| Label-density table: seldev, DL21–23 | `work/round3/local.pt` (`splits[*]['n_rel']`) | Recomputed 18 Dec: 0.875 / 16.59 / 7.84 / 6.89; none 167 / 2 / 3 / 12 |
| Label-density table: DL19, DL20 | `docs/history/replan.md` §2 (judged subpools; feature/experiments branch) | 22.44, 12.89 |
| Backbone-screen table | `paper/results/tables/backbone_screen.json` (`python main.py qpick`) | MRR@10 and pairs/s per backbone |
| Phase 1 table and text | `paper/results/tables/phase1.md` | T1, T2, secondary tests; Laya distillation; independent-head count MAE |
| Section 5.5 and Appendix A (DL21) | `docs/review/ask.md` §3a (feature/experiments branch; CPU heads, from `paper/results/tables/phase2_dense.md`) and §3b (GPU grid, `work/round3/gpu_validation.pt`) | Earlier student run: §3b rows g2-jev, g2-gemini, wide-mix |
| Students (DL21 MAE, imitation error) | `paper/results/tables/students.md` | v3 run; G2 mix 8.844 (the older run's 8.847 is superseded) |
| Locked-test table and all test contrasts | `paper/results/locked_test/locked_results.md` / `.json` | Locked by `paper/results/locked_test/manifest.json` (18 Dec 01:41 EST, 23 SHA-256 hashes; re-checked 18 Dec: all match. The hashes name the files as they were at commit 6893d6f, before the code moved into `src/`) |
| Reliability figure, ECE, Brier (micro) | `paper/results/model/calibration.json`, `reliability_dl19_dl20.pdf` | `python main.py evaluate` |
| Learned ranking, +0.011 nDCG@10 | `paper/results/tables/learned_ranking.md` | Row rank-ffn, pooled DL19+20 vs frozen Ettin: +0.0107 [+0.0010, +0.0207] |
| Teachers: about 101,000 requests | `work/teachers/{jev,gemini}/*.jsonl` | Jev 60,400 + Gemini 40,597 = 100,997; the 12,000 qtrain rows each teacher reuses in `qtrain58.jsonl` (`"from": "qtrain"`) are not counted twice |
| Teachers: $19.83 | OpenRouter key usage at the end of collection | The local tally `paper/results/tables/teacher_spend.json` ($19.80) leaves out smoke tests |
| Section 5.9, exactness (1.2e-7, 53 pools) | One-off check, 18 Dec: `DecisionRanker.decide` vs `src/decisionranker/pipeline/heavy_apply.py` on cached DL21 features | Not saved to a file |
| Section 5.9, live scoring and CPU cost | `paper/results/model/live_check.json` | `python main.py check` |
| Section 5.9, A100 latency | `paper/results/tables/latency_a100.json` | 168.4 / 83.2 / 34.0 ms at depth 100 / 50 / 20 |
| Section 5.9, examples | `work/final/decisionranker/demo_log.txt` (local) | `paper/results/model/demo_log_redacted.txt` is the same log without passage text |
| Model constants (A, B, offset, mu, sd, head size, sha256) | `paper/results/model/model.json` | `python main.py build` |
| Return-length table (Table 7), always-answerable Brier 2/97 | `paper/results/tables/fixed_length.md` / `.json` | `PYTHONPATH=src python -m decisionranker.core.fixed_length`; post hoc on the locked predictions (same `heavy_apply` path, seeds 13–15, step 100); fixed k chosen on DL22+23 |
| Section 5.8 and Table 8 (cross-year study), abstract and conclusion sentences on teacher pretraining | `paper/results/tables/crossyear.md` / `.json` | `python train.py crossyear` (GPU part on one Shadeform H100, 18 Dec, ~6 min + 2 min for seeds 16–18, about $2.30); raw outputs and logs in `work/crossyear/` (local). Pretrained bodies matched `work/crossyear/reference_digests.json` for all six seed/arm pairs |
| Section 3, judged depth 67% / 50% / 37% | `paper/results/model/calibration.json` (DL19+20: 6,543 judged of 9,700) and `work/round3/numeric.pt` (DL22 3,797 of 7,600; DL23 3,009 of 8,200) | One-off count, 18 Dec |
| Part I recipe sizes (64,000 / 8,000 and 16,000 / 2,000 query draws) | `src/baseline/train.py` `RECIPES` | steps × queries per micro-batch × accumulation |
| Part I per-year best pairs (MiniLM-L12 vs BGE-base 2019, vs E5-base 2020) | `paper/results/part1/REPORT.md`, "Best cross-encoder vs best bi-encoder" | Pairs chosen per collection before bootstrapping (`src/baseline/report.py` `sec_bootstrap`) |
