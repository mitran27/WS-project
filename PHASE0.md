# Phase 0: the baseline study (Project 16 as described)

*Target build for Deliverable 1. It must stand as the full course project by itself; LayaRanker (Phase 1+) builds on top of it.*

> *"compare the retrieval quality of different transformer-based cross-encoders and bi-encoders on standard datasets… identify a handful of encoders in the literature, download the software for them, and execute them on your data… evaluate to what degree encoders trained on one dataset, say MS MARCO, perform on another dataset, say BEIR… and see which methods are more robust."*

## What Phase 0 delivers

| Course text | Comparison folder (`baseline/comparisons/`) | State 27 Nov |
|---|---|---|
| A handful of bi- and cross-encoders from the literature, run on our data | `01-pretrained-bi-vs-cross`: 4 bi + 5 cross on MS MARCO dev, DL19, DL20 | **done** |
| Trained on MS MARCO, tested on BEIR (and more): which is more robust | `02-transfer-robustness`: BEIR (5), BRIGHT (12), FreshStack (5), NevIR | bi-encoders on BEIR done; 168 runs + 9 NevIR left |
| Bi-encoders as retrievers vs BM25 | `03-first-stage-retrieval` | **done** |
| Passage *or document* datasets | `04-document-ranking`: BRIGHT long documents, FirstP vs MaxP | 72 runs + 24 MaxP left |
| Train your own encoder (recent LLM architecture) | `05-trained-bi-vs-cross`: ModernBERT bi vs cross (same data), Qwen3-0.6B reranker | training, then evaluation |
| Cost of each approach | `06-efficiency`: latency and GPU memory | 9 latency runs left |
| Training data vs architecture | `07-finetuned-existing`: 5 published models fine-tuned on our data | training, then evaluation |

## Compute: Kaggle T4 ×2, ≈ 20 of 30 GPU h

- **Account:** `mitranramesh2te`. It has internet, so notebooks can download models. `sanchukb` can't until its phone is verified.
- **Kaggle allows 2 GPU sessions per account.** Both are kept busy:

| Session | Script | Work | Estimate |
|---|---|---|---|
| 1 | `experiments/kaggle/train-chain.sh` | Train 3 ours + 5 fine-tunes (notebook `wsfinal-train-encoders`), install, then evaluate 05 and 07 | ≈ 12 GPU h |
| 2 | `experiments/kaggle/eval-chain.sh` | 02 → 04 → 06, one notebook at a time | ≈ 8 GPU h |

- **The Mac's part:** it only builds BM25 pools and data bundles, pushes notebooks, downloads outputs, and scores on CPU. It never uses the Mac GPU.
- **Logs:**
  - `work/baseline/kaggle/train-chain.log`, `work/baseline/kaggle/eval-chain.log`;
  - per-comparison `push-<comparison>.log`.

## Naming

| Thing | Name |
|---|---|
| Phase | `p0` = baseline study; `p1`+ = LayaRanker sprints (A100 run tags `lr-*`) |
| Kaggle notebooks | `wsfinal-eval-<NN>` (one per comparison), `wsfinal-train-encoders`, `wsfinal-train-existing` |
| Kaggle datasets (private) | `wsfinal-train-bundle`, `wsfinal-eval-<family>` (msmarco, beir, bright, freshstack, nevir, documents, corpora) |
| Notebook outputs on the Mac | `work/baseline/kaggle/outputs/wsfinal-eval-<NN>/`, `work/baseline/kaggle/output/` (training) |
| Run files | `work/baseline/<collection>/runs/<model>.run` (`.maxp.run` for MaxP) |
| Our trained models | `work/baseline/models/<key>/` (`ours-*`, `ft-*`) |
| **Phase 0 build** | **`wsfinal-p0-baseline-<YYYYMMDD>.zip`**: `baseline/` code, every comparison's `README.md` + `RESULTS.md`, `baseline/RESULTS.md`, run files and metrics. Packed with `zip -r -0`. No MS MARCO or course text, no model weights |
| A100 run downloads | `<stage-or-tag>.zip` or `.tar` (`zip -0` / `tar`), installed by `experiments/A100/install.sh` |

## Done when

1. Every cell of the seven `RESULTS.md` files is filled, with no dashes left.
2. `baseline/RESULTS.md` §10 holds the bar on every collection: the best score for each one, which LayaRanker must beat.
3. The `p0` zip is built.

## Building the deliverables

`bash baseline/deliver/build.sh` produces `work/deliverables/wsfinal-p0-baseline-<YYYYMMDD>.zip`. Run it again whenever more results land; it recomputes every number and finding.

| File in the zip | Contents |
|---|---|
| `README.md` | What the project is, what's in the archive, how to reproduce it |
| `REPORT.pdf`, `REPORT.md` | The report: task, encoders, setup, results §4.1–4.8, limitations, conclusion, the bar to beat |
| `slides.pptx` | 12 slides: the questions, the setup, the encoders, in-domain, TREC DL, BEIR, robustness, first stage, our models, cost, takeaways |
| `results.json` | The numbers behind the slides |
| `baseline/` | All the code, plus each comparison's `README.md`, `run.sh` and `RESULTS.md` |
| `results/<collection>/` | Run files (ids and scores) and `eval.json` |

The archive is uncompressed (`zip -0`) and holds no passage text, corpora or model weights. Generator sources: `baseline/deliver/` (`build.py`, `render_report.js`, `slides.js`, `build.sh`).

Findings still waiting for runs say "Pending" in the report and show a "Running on Kaggle" card in the slides; nothing is guessed.

## LayaRanker vs the baselines

`.venv/bin/python -I -m baseline.compare_lr [--runs <lr tags>]` scores every LayaRanker live run and every Phase 0 reranker on identical queries, judgments and BM25 pools (dev, DL19, DL20). It adds a paired bootstrap against the best baseline and writes `work/results/lr_vs_baselines.{md,json}`. These are reported sets, never used to choose a model.
