# DecisionRanker: deciding how many ranked results to return

CS-GY 6913 Web Search Engines (Prof. Torsten Suel), Fall 2026 · Project 16, Part II
Mitran Ramesh Kumar and Sanchusri Kavitha Babu

DecisionRanker turns a frozen cross-encoder into a decision model. Ettin-400m (`cross-encoder/ettin-reranker-400m-v1`, revision `5dca362`) scores the BM25 top 100 of the course corpus and fixes the ranking. A 51.4M-parameter self-attention head then reads every candidate's pair vector at once and returns, for each query:

- a calibrated probability that each passage is relevant;
- the probability that any candidate is relevant (answerability);
- the expected number of relevant candidates;
- a return count k* in 0–10 that maximises expected F1, where k* = 0 means abstain.

The returned list is always a prefix of the reranker's ranking. The report (`paper/main.pdf`, Part II) covers the design, the experiments and the results. Our proposal called this system LayaRanker-Q, and the planning documents keep that name. The old project plan is in `docs/history/original-plan.md`.

## Using the final model

```bash
uv sync                                    # Python 3.12 environment (pyproject.toml)
python -m rerank index                     # BM25 index of the course corpus (see Data)
python -m rerank qfinal ask "how many moons does neptune have"
python -m rerank qfinal ask --json "how many moons does neptune have"   # the full response as JSON
```

In Python, call `DecisionRanker.load()` from `rerank.q.serve`, then `.predict(query, passages, ids)`. The model folder `work/final/decisionranker/` holds:
- the head, `head.pt`;
- `model.json`: the backbone revision, the calibration constants and the domain they were fitted on, the training record, the locked evaluation rows and the head's SHA-256;
- a model card;
- the calibration report.

It runs on a CPU. On an Apple M5 a query with 100 candidates takes about 9 s, of which the head takes 27 ms.

## Code

| Path | What it is |
|---|---|
| `src/rerank/q/serve.py` | DecisionRanker, the final model, and the `qfinal` actions (`build`, `ask`, `check`, `calib`) |
| `src/rerank/decision.py` | The exact expected F1 of every prefix (Poisson-binomial), from which the return count is chosen |
| `src/rerank/q/dense.py` | Phase 2: heads on dense TREC DL labels (fit on DL22/23, selected on DL21) and the calibration baselines |
| `src/rerank/q/student.py`, `src/rerank/q/apiteach.py` | Count students, and the LLM decision teachers (via OpenRouter) |
| `src/rerank/q/` (other modules) | Phase 1: heads trained on MS MARCO, distillation, RLCD, reports |
| `src/rerank/data/` | BM25, query splits, TREC DL 2021–23, external collections |
| `work/round3/` | GPU training of the 1024-wide heads (`worker.py` trains DecisionRanker's head), validation scoring, and the selection protocol |
| `work/round4/` | The locked test: `manifest.json` (23 SHA-256 hashes), `locked_test.py`, `locked_results.md` |
| `work/final/decisionranker/` | The model card, `model.json`, the calibration report and the reliability figure (the weights are in the model archive, not in git) |
| `experiments/` | GPU launchers: NYU cluster jobs, Modal, Kaggle (in the code archive; kept out of git) |
| `paper/` | The report's LaTeX source; `SOURCES.md` maps every number in the report to its file |
| `proposal.md`, `findings.md` | The proposal and the lab notebook |
| `docs/history/` | The planning documents, in the order they were written |
| `docs/review/` | Four rounds of review of the experimental protocol (`ask*.md`, `reply*.md`) |

`baseline/` is the copy of the Part I code that `rerank.data.extra` imports for the external collections. The Part I study itself is on the baseline branch.

## Reproducing

```bash
python -m rerank index; python -m rerank splits; python -m rerank retrieve <splits>
bash experiments/A100/jobs/qcache.sh ettin400        # reranker scores and pair vectors -> work/features/
python -m rerank qpick                               # backbone screen
python -m rerank qheads; python -m rerank qext; python -m rerank q-report     # Phase 1
python -m rerank qapi jev <splits>; python -m rerank qapi gemini <splits>    # LLM decision teachers
python -m rerank qdense ettin-reranker-400m-v1-L512 --teachers jev gemini jev+gemini
python -m rerank qstudent ettin-reranker-400m-v1-L512 --kinds g0 g2
python work/round3/prepare.py
python work/round3/worker.py --kinds heavy --arms labels    # DecisionRanker's head (H100)
python work/round3/score_gpu.py                      # DL21 validation only
python work/round4/locked_test.py                    # checks the 23 hashes, then tests once on DL19/20
python -m rerank qfinal build; python -m rerank qfinal check; python -m rerank qfinal calib
```

## Data

The data is not included. Put the course data in `data/`, at the paths listed in `configs/pilot.toml`:
- the 1M-passage MS MARCO subset, `collection_subset.tsv`;
- its queries and qrels;
- the official MS MARCO training files.

`rerank trecdl` reads TREC DL 2021–23 from the MS MARCO v2 passage release. Passage text never enters the repository, and result files hold only ids and numbers.

## Use of AI tools

As the course syllabus requires, we disclose that we used Claude Code (Anthropic) throughout the project:
- to write and debug most of the code;
- to run and monitor experiments on Kaggle, the NYU cluster and rented GPUs;
- to analyse results;
- to draft the report, which we then reviewed and edited.

A second LLM agent reviewed our experimental protocol in four written rounds (`docs/review/`). The design decisions, the choice of what to run and what to report, and the final text were ours.
