# Part II: training DecisionRanker

DecisionRanker keeps a frozen Ettin-400m cross-encoder (the best reranker in our screen) and adds a 51.4M-parameter head that attends over all candidates of a query. It outputs calibrated relevance probabilities, answerability, the expected number of relevant candidates, and the return count k that maximises the expected F1 (k = 0 abstains).

```bash
python part2_training/reproduce.py                 # the training steps in the paper's order, and what each needs
python part2_training/reproduce.py check           # are the cached teacher outputs present?
python part2_training/reproduce.py all             # run them (the GPU steps expect an H100 or A100)
python part2_training/check_weights.py --hf        # the released weights are exactly the training output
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

The code is in [`src/decisionranker`](../src/decisionranker): `model.py` (the model and its decision), `heads/`, `teachers/`, `students/` and `pipeline/` (GPU training and the locked test). Nothing trains on or selects with TREC DL 2019/2020, the locked test.
