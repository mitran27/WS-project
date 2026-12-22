# DecisionRanker: A Calibrated Decision Layer for Rerankers

**Mitran Ramesh Kumar, Sanchusri Kavitha Babu**
CS-GY 6913 Web Search Engines (Prof. Torsten Suel), NYU Tandon, Fall 2026 · Project 16

[Paper (PDF)](Project16_Report.pdf) · Code supplement and number sources: `paper/SUPPLEMENT.md`, `paper/SOURCES.md` on the `paper` branch · [Model card](results/model/README.md)

Results at a glance: [results/README.md](results/README.md), also as [results/README.pdf](results/README.pdf) for any viewer. The paper PDF contains every result.

A reranker sorts candidates but makes no decision: it cannot say whether any result answers the query or where the answer list should end. **DecisionRanker** keeps a frozen cross-encoder's ranking and adds a 51.4M-parameter self-attention head that reads all candidates of a query at once. For every query it returns:

- a calibrated probability that each passage is relevant;
- the probability that any candidate is relevant (answerability);
- the expected number of relevant candidates;
- a return count k in 0–10 that maximises the exact expected F1, where k = 0 abstains;
- the answer margin, the expected F1 that answering gains over abstaining (the signal for selective answering);
- with the passage texts, flags for returned passages that repeat one above them;
- optionally (`diversify=True` or `python main.py ask --diversify`, off by default), the returned list with each repeat swapped for the next distinct candidate.

By default the returned list is a prefix of the reranker's ranking.

The project has two parts:

- **Part I** is the course's bi-encoder vs. cross-encoder study. It compares eleven published encoders, ColBERTv2 and our own encoders on identical candidates, in domain and on BEIR, BRIGHT, FreshStack and NevIR.
- **Part II** is DecisionRanker.

## Results

**Part II: locked test on TREC DL 2019 + 2020** (97 queries; nothing trained on or selected with them). One locked reporting pass, after partial test exposure that the paper discloses, against 23 SHA-256 hashes fixed beforehand:

| Model | Count MAE ↓ | Return-count F1 ↑ | Passage Brier ↓ | Answerability Brier ↓ | ECE ↓ |
|---|---|---|---|---|---|
| Platt scaling on MS MARCO | 14.39 | 0.315 | 0.193 | 0.101 | 0.210 |
| Platt + one TREC DL offset | **8.79** | **0.507** | **0.131** | 0.023 | **0.067** |
| **DecisionRanker** (seeds 13–15) | 9.05 | 0.499 | 0.134 | **0.022** | 0.091 |

DecisionRanker turns the reranker into calibrated decisions. Against the reranker's MS MARCO calibration it cuts count error by 5.3 relevant passages per query [3.7, 6.9] and raises the F1 of the returned set by 0.18 [0.13, 0.24]. Its per-query return length beats the best fixed length of the training years by +0.034 F1 [0.010, 0.058], and ordering queries by its expected-F1 gain lowers the area under the risk–coverage curve from 0.496 to 0.356 ([paired contrasts](results/tables/vs_platt.md), [risk–coverage](results/tables/risk_coverage.md)). Most of this gain comes from fitting on dense TREC labels: on the test years the trained head is level with the one-parameter offset alone (MAE +0.26 [−0.38, +0.90]), and the head adds most on new collections (below). Across the development years the expected-F1 cutoff beats always returning ten by +0.063 [0.019, 0.109]. Abstention is hard to test on these years: only 2 of the 97 test pools are empty.

**Transfer to 13 unseen BEIR collections** (621 held-out questions; choices made on validation questions). Refitting one offset on 14 labelled questions per collection beats the best fixed list length by +0.167 F1 [0.125, 0.210] and the unadapted TREC offset by +0.062 [0.031, 0.093]. The candidate-aware head lowers count error by 0.049 [0.029, 0.072] and raises F1 by 0.009 [0.001, 0.016], and reranking the top 100 instead of the top 30 adds +0.039 nDCG@10 [0.027, 0.052] ([adaptation](results/unseen/adapt.json), [head](results/unseen/head_transfer.json), [depth](results/unseen/depth_compare.json), [all results](results/README.md)).

**After the test: LLM-teacher pretraining** (development years only; DL19/20 never loaded; arms and rule fixed before the run). Pretraining the head's body on the LLM teachers' count distributions lowered count MAE by 1.48 [0.65, 2.35] against a year-fitted offset within the prespecified F1 tolerance (DL22 → DL23 and back), and three fresh seeds repeated the result. Holding out each of DL21, DL22 and DL23 in turn (seven pre-registered bodies, five seeds each), every learned head lowered count MAE against the offset, by 0.82 to 0.91 passages per query, and the teacher-pretrained heads also kept F1 and answerability within the prespecified tolerances. The selected recipe is packaged as **DecisionRanker v2** (`checkpoints/decisionranker-v2`), ready for a test on fresh judged queries (paper, Section 5.7 and Appendix B; tables: [two years](results/tables/crossyear.md), [three years](results/tables/teacher58.md)).

**After the test: diversity** (DL21–23, plan fixed before the run). 44.5% of returned lists hold two passages of one NIST near-duplicate class. A learned diversity head adds 0.114 distinct relevant classes per query [0.057, 0.180], and replacing repeats found by text similarity, which separates the classes almost perfectly (AUC 1.00), does as well. Both cost a little F1, because a repeat of a relevant passage is usually relevant itself (the learned head missed its F1 guard). So DecisionRanker keeps its list by default and flags repeats, and the `diversify` switch gives applications that want distinct answers +0.11 distinct relevant answers per query for −0.004 F1 ([results](results/diversity/results.md), [plan](results/diversity/plan.md); a repository study, not in the paper).

**Part I.** In domain, cross-encoders win (best vs. best: +0.031 MRR@10 on MS MARCO dev, +0.036 nDCG@10 on full-collection TREC DL). They also lead on BEIR and NevIR negation. Broadly trained bi-encoders tie or win on BRIGHT and FreshStack. Models trained only on MS MARCO transfer worst, for both architectures.

Two controls with our own ModernBERT encoders separate architecture from supervision ([matched](baseline/baseline/comparisons/12-matched-supervision/RESULTS.md), [distilled](baseline/baseline/comparisons/13-distillation/RESULTS.md)):

- **Identical supervision.** Retrained with the same batches, negatives and loss, the cross-encoder still leads by +0.089 MRR@10 on dev [0.072, 0.106] and +0.060 nDCG@10 on TREC DL. The gap is an effect of the architecture.
- **Distillation from Ettin-400m.** Distilling the reranker on 58k MS MARCO queries lifts both architectures: +0.034 (cross) and +0.056 (bi) MRR@10 over the label-trained models. The distilled ModernBERT-large cross-encoder reaches 0.645 MRR@10 and 0.737 nDCG@10, level with the best published reranker (0.636, 0.743). It has the highest BEIR (5) mean of any model in the study, above its own teacher (0.545 vs. 0.519, [per collection](results/tables/distillation_beir.md)), but did not inherit the teacher's strength on BRIGHT and FreshStack.

<p align="center"><img src="results/model/reliability_dl19_dl20.png" width="820" alt="Reliability of DecisionRanker's probabilities on TREC DL 2019+2020"></p>

## Repository layout

Four code folders. Each is a path root (`PYTHONPATH=inference:training:baseline`; `main.py` and `train.py` set it themselves).

```text
baseline/               Part I: bi- vs cross-encoders
  run.py, README.md       entry point (comparisons, report)
  baseline/               the Part I package (one folder per comparison under comparisons/)
training/               Part II training
  reproduce.py            every training step; check_weights.py (rebuilt = released = HF)
  decisionranker/train/       trainer, losses, calibration fitting
  decisionranker/teachers/    LLM decision teachers (OpenRouter) and reranker teachers
  decisionranker/students/    count students distilled from the teachers
  decisionranker/pipeline/    GPU training of the final head, validation, the locked test, cross-year study
inference/              the model and the application
  run.py, screenshots.py  entry point (weights from Hugging Face, answer engine, --serve, --replay)
  decisionranker/model.py     DecisionRanker: frozen reranker + head + calibration + decision
  decisionranker/decision.py  exact expected F1 of every prefix (Poisson-binomial)
  decisionranker/app/         the search page (one box over four collections)
  decisionranker/heads/ core/ data/ eval/ models/ configs/   heads, features, BM25, splits, metrics, backbones
results/                every number in the paper: scripts and their JSON/Markdown outputs
Project16_Report.pdf    the paper (LaTeX source, figures, SOURCES.md, SUPPLEMENT.md: `paper` branch)
main.py, train.py       use the model / run every training step  (python main.py -h, python train.py)
```

## Setup

```bash
uv sync --extra baseline          # Python 3.12; or: pip install -e ".[baseline]"
```

The data is not included. Put the course data in `data/`, at the paths in `inference/decisionranker/configs/pilot.toml`:

- the 1M-passage MS MARCO subset;
- its queries and qrels;
- the official MS MARCO training files.

`python main.py trecdl` reads TREC DL 2021–23 from the MS MARCO v2 release, and `python main.py baseline fetch` downloads the Part I collections at pinned revisions. Outputs go to `work/` and model weights to `checkpoints/`, both kept out of git. Passage text never enters the repository.

## Using DecisionRanker

The trained head is on Hugging Face at [Mitrannyu/decisionranker](https://huggingface.co/Mitrannyu/decisionranker). Download it into `checkpoints/decisionranker/` (206 MB):

```bash
hf download Mitrannyu/decisionranker --local-dir checkpoints/decisionranker --exclude "v2-dev/*"
```

The same weights are in the separate `Project16_DecisionRanker_model.zip`, or you can build them with `python main.py build`. The v2 development head (paper Section 5.7) is in the repository's `v2-dev/` folder: download it with `--include "v2-dev/*"` and load `checkpoints/decisionranker/v2-dev`. Then:

```bash
python main.py index                                        # BM25 index of the course corpus (once)
python main.py ask "how many moons does neptune have"       # ranked list, probabilities, answerability, k
python main.py ask --json "how many moons does neptune have"
```

```python
from decisionranker.model import DecisionRanker             # with inference/ and training/ on the path
m = DecisionRanker.load("checkpoints/decisionranker")
out = m.predict(query, passages, ids)                        # ranking, p_relevant, answerability, return_count
```

It runs on a CPU. On an Apple M5, a query with 100 candidates takes about 9 s, of which the head takes 27 ms. On an A100, the reranker takes 168 ms.

### Example application: a support answer engine

`inference/decisionranker/app` puts DecisionRanker in front of a fictional help centre that we wrote (56 articles for an e-bike maker). The return count decides each page:
- k = 0 hands the question to a person;
- k = 1 shows the one article as the answer;
- k ≥ 2 shows the top k articles and keeps the rest for the support team.

Only the offset is refitted, with `recalibrate` on 14 labelled questions. On 10 held-out questions this raised the F1 of the returned set from 0.71 to 0.82, and it also produced one wrong answer to an unanswerable question (paper, Section 5.8 and code supplement on the `paper` branch). `python inference/run.py` (CPU, about 3 minutes the first time) downloads the weights if needed, scores the help centre and checks all 20 held-out decisions against `results/answer_engine/outputs.json`.

To try it in a browser, run `python main.py serve` and open http://127.0.0.1:8000. The page answers any question live on the CPU, in about 3 s on an Apple M5, and has a switch that shows the TREC DL offset instead of the help-centre one. A second mode, web passages, answers from BM25's top 100 over the course corpus (about 10 s a question; it needs the corpus and its index) and shows the diversify switch, since web results repeat often.

A third mode, `python main.py serve --replay`, serves the live model's recorded answers to the 24 labelled questions (`inference/decisionranker/app/replay.json`), so the page runs on any computer without the weights; it says on the page that it is a replay. The paper's screenshots are of the live model (`python inference/screenshots.py`).


<p align="center"><img src="inference/screenshots/app-bike.png" width="820" alt="The answer engine running DecisionRanker live on a held-out help-centre question: one article returned, the rest below the cutoff"></p>

More screenshots, from the science, health and finance collections and a question with no answer: [inference/README.md](inference/README.md#screenshots).

## Training and reproducing the paper

```bash
python main.py retrieve <splits>; python main.py --backbone ettin400 encode <split>   # pools, cached reranker features
python train.py phase1       # Phase 1: heads trained on MS MARCO
python train.py teachers     # LLM decision teachers
python train.py dense        # Phase 2: heads on dense TREC DL 2022-23 labels, selected on DL 2021
python train.py students     # count students
python train.py prepare && python train.py grid && python train.py validate   # candidate heads (GPU) and the selection
python train.py head                                                           # the selected head, steps 50/100/300 (GPU)
python main.py build && python main.py evaluate                                # package it; the reliability figure
python train.py crossyear                                                      # after the test: DL22 <-> DL23 study
python train.py teacher58                                                      # three held-out years, more teacher data; v2
python train.py matched; python train.py distill                               # Part I: identical supervision; distillation (GPU)
python main.py baseline report                                                 # Part I: every results table
```

The code supplement (`paper/SUPPLEMENT.md` on the `paper` branch) lists the DL21 model selection results, encoder identifiers, examples and reproduction instructions. `paper/SOURCES.md` there maps every number in the paper to its file. The locked test's hashes name the files as they were at commit `6893d6f`, before the code moved into its current folders. Check that commit out to verify them.

## Use of AI tools

As the course syllabus requires, we disclose that we used Claude Code (Anthropic) throughout the project, to:

- write and debug most of the code;
- run and monitor experiments on Kaggle, the NYU cluster and rented GPUs;
- analyse results;
- draft the paper, which we then reviewed and edited.

A second LLM agent reviewed our experimental protocol in four written rounds. Those rounds and our planning history (`docs/`) and the lab notebook (`findings.md`) are on the `feature/experiments` branch. The design decisions, the choice of what to run and what to report, and the final text were ours.
