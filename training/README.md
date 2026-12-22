# Part II: training DecisionRanker

DecisionRanker keeps a frozen Ettin-400m cross-encoder (the best reranker in our screen) and adds a 51.4M-parameter head that attends over all candidates of a query. It outputs calibrated relevance probabilities, answerability, the expected number of relevant candidates, and the return count k that maximises the expected F1 (k = 0 abstains).

```bash
python training/reproduce.py                 # the training steps in the paper's order, and what each needs
python training/reproduce.py check           # are the cached teacher outputs present? (lists what is missing; exit 1 if any)
python training/reproduce.py all             # run them (the GPU steps expect an H100 or A100)
python training/check_weights.py --hf        # the released weights are exactly the training output (needs work/round3/)
```

**Prerequisite: the teacher caches.** `phase1`, `dense`, `prepare` and the grid read cached teacher outputs under `work/teachers/`, which are not distributed because they hold or derive from MS MARCO text. `reproduce.py all` checks for them first and stops with the rebuild command if any is missing: `python train.py teachers` for Jev and Gemini (paid OpenRouter API, key in `OPENROUTER_API_KEY`; our whole collection, including the 46k extra pools of the post-test study, cost $19.83, and spending stops at `RERANK_API_MAX_USD`, default 18), `python main.py qteach laya qtrain calib seldev` for Laya (GPU), and `python main.py qrrteach` for the screened rerankers (CPU).

`check_weights.py` rebuilds the released head from the training run's output (`work/round3/replay_h100/heavy-labels-13.pt`, step 100). It loads it into the head architecture (4 attention blocks, width 1024, 8 heads, 51,439,620 parameters) and compares every tensor with `checkpoints/decisionranker/head.pt` and with the Hugging Face copy. All three are identical.

| Step | What it trains | Hardware |
|---|---|---|
| `phase1` | Heads on MS MARCO labels (paper Section 5.4) | CPU or GPU |
| `teachers` | Count answers from the LLM teachers Jev and Gemini Decision (cached; paid API) | API |
| `dense` | Heads on dense TREC DL 2022–23 labels, selected on DL 2021 | CPU |
| `students` | Small count students distilled from the teachers | CPU |
| `prepare`, `grid`, `validate` | Every candidate head, and the pre-registered selection | GPU, then CPU |
| `head` | The selected head (seeds 13–15; the release is seed 13, step 100) | GPU |
| `crossyear`, `teacher58` | Development studies after the locked test; DecisionRanker v2 | GPU, then CPU |

The training code is in [`decisionranker/`](decisionranker) here (`train/`, `teachers/`, `students/`, `pipeline/`); the model, its decision and the heads are in [`inference/decisionranker`](../inference/decisionranker). Nothing trains on or selects with TREC DL 2019/2020, the locked test.

## What a fresh checkout can rerun

- **Without the cached data:** `python training/reproduce.py check` (it lists the missing teacher caches), and every
  script in `results/` that reads only the JSON files shipped there. `python inference/run.py` checks the published
  weights against the paper's decisions.
- **With the training output** (`work/round3/`, from `python train.py head` and `python main.py build`):
  `python training/check_weights.py`, which rebuilds the released head and compares every tensor.
- **With the cached features** (`work/features/`, built by `python main.py encode` on a GPU): `prepare`, `grid`,
  `validate`, `head` and `dense`. `prepare` creates `work/round3/`. `dense` reports DL21 selection only; DL19/20 are
  loaded only with `RERANK_OPEN_TEST=1`, the locked test step.
- **Not rebuilt by a command here:** `work/crossyear/dev_inputs.pt` and `work/t58/dev3.pt`, the DL21-23 inputs of the
  development studies, were assembled from the cached features during the cluster runs. Without them `crossyear`
  and `teacher58` cannot run; their outputs are in `results/tables/` (`crossyear.md`, `teacher58.md`). `crossyear`
  trains seeds 13-18 by default, the six seeds its evaluator reads.
- **Distillation (Part I, comparison 13)** reads `work/baseline/distill` (override with `BASELINE_DISTILL_DIR`),
  built by `python -m baseline.distill_data`.
