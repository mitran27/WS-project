# DecisionRanker | Materials accompanying the report

The [report](main.pdf) presents the results. This guide gives the selection details and reproducibility checks. [SOURCES.md](SOURCES.md) maps individual claims to artifacts. Run commands from the project root after the [setup steps](../README.md#setup).

Some scripts cite the longer draft by appendix letter. Its A, C and D correspond to the selection, replay and encoder sections below. Its B, F and H are now in Appendix A of the PDF. Its E and G are in Appendix B, with the extra application examples below.

## Inspect the results

| Report | Supporting material |
|---|---|
| Section 4 and Table 6 | [Part I report](../results/part1/REPORT.md), [matched supervision](../results/tables/matched_supervision.md), [distillation](../results/tables/distillation.md) and [BEIR by collection](../results/tables/distillation_beir.md) |
| Table 7 | [Candidate depth replay](../results/depth/depth_replay.json) and [reranker timing measurements](../results/tables/latency_a100.json) |
| Section 5 and Figure 5 | [Locked comparison](../results/locked_test/locked_results.md), [fixed lengths](../results/tables/fixed_length.md) and [risk versus coverage](../results/tables/risk_coverage.md) |
| Table 8 | [BEIR adaptation](../results/unseen/adapt.json), [alternative offsets and label budgets](../results/unseen/adapt2.json), [head comparisons](../results/unseen/head_compare.json) |
| Table 10 | [Three-year results](../results/tables/teacher58.md), [earlier two-year study](../results/tables/crossyear.md) and [diversity experiment](../results/diversity/results.md) |

## DL21 selection details

The model was chosen on DL21 using seeds 13–15. Eligibility required passage Brier at most 0.1494, answerability Brier at most 0.0437 and weak-label Brier on the MS MARCO selection queries at most 1.02 times the offset's. The selected candidate had the lowest eligible count MAE below both the offset and Shift3. Step 300 reduced MAE further but exceeded the passage Brier limit. Step 0 reproduces the offset. The teacher mixture uses equal weights for Jev and Gemini Decision.

| Candidate | Step | Count MAE | Passage Brier | Answerability Brier | Decision |
|---|---:|---:|---:|---:|---|
| Platt, MS MARCO | — | 12.469 | 0.2226 | 0.0850 | Ineligible |
| Offset | — | 9.393 | 0.1465 | 0.0387 | Reference |
| Shift3 | — | 8.964 | 0.1501 | 0.0417 | Ineligible |
| Score statistics shift, GLM | — | 10.188 | 0.1834 | 0.0378 | Ineligible |
| Seven CPU heads | 0 | 9.393 | 0.1465 | 0.0387 | Same as offset |
| Attention 512 × 2, labels | 300 | 8.637 | 0.1484 | 0.0379 | Eligible |
| Attention 512 × 3, labels + Gemini | 300 | 8.696 | 0.1492 | 0.0379 | Eligible |
| Attention 512 × 3, 12 GPU runs | 100–500 | 8.75–9.88 | 0.150–0.171 | — | Ineligible |
| 1024 × 4, no pretraining | 50 | 8.829 | 0.1478 | 0.0386 | Eligible |
| 1024 × 4, no pretraining | 100 | 8.866 | 0.1508 | — | Ineligible |
| 1024 × 4, no pretraining | 300 | 8.749 | 0.1542 | — | Ineligible |
| 1024 × 4, labels | 50 | 8.812 | 0.1464 | 0.0398 | Eligible |
| **DecisionRanker, 1024 × 4, labels** | **100** | **8.583** | **0.1449** | **0.0391** | **Selected** |
| 1024 × 4, labels | 300 | 8.203 | 0.1513 | 0.0374 | Ineligible |
| 1024 × 4, teacher mixture | 50–300 | 8.72–9.19 | 0.151–0.158 | — | Ineligible |
| G2 / G0, teacher mixture | — | 8.844 / 8.936 | — | — | Eligible |
| G2 / G0, labels | — | 9.735 / 9.649 | — | — | Ineligible |
| G2 / G0, shuffled teacher | — | 10.381 / 10.363 | — | — | Ineligible |

Dashes denote entries without a separate value in the selection summary. The seven CPU variants cover the FFN, 256 × 2 attention and five 512 × 3 variants using labels, Jev, two teacher mixtures or omitting the count loss. The twelve GPU rows use four targets at steps 100, 300 and 500. Other eligible students scored 8.836 (Jev), 8.946 (Gemini) and 8.875 (width 256).

The [locked-test manifest](../results/locked_test/manifest.json) records hashes at commit `6893d6f`, before the repository reorganisation. The paper describes earlier partial exposure to DL19/20 and the subsequent reporting freeze.

## Encoders and training controls

[Encoder definitions](../baseline/baseline/encoders.py) pin the published weights. Section 5.2 reports how [the six-model screen](../results/tables/backbone_screen.json) selected the Part II backbone. For the matched study, both architectures used the same listwise softmax loss. The bi-encoder used cosine similarity divided by 0.05 without in-batch negatives. For distillation the models matched the teacher distribution with KL loss in a single pass. The 20 runs used the same 200 validation queries for checkpoint selection.

| Model key | Hugging Face model | Parameters, millions | Training group |
|---|---|---:|---|
| msmarco-minilm-bi | sentence-transformers/msmarco-MiniLM-L6-cos-v5 | 23 | MS MARCO only |
| bge-small | BAAI/bge-small-en-v1.5 | 33 | Broad |
| bge-base | BAAI/bge-base-en-v1.5 | 109 | Broad |
| e5-base | intfloat/e5-base-v2 | 109 | Broad |
| qwen3-embedding-0.6b | Qwen/Qwen3-Embedding-0.6B | 596 | Broad |
| tinybert-ce | cross-encoder/ms-marco-TinyBERT-L2-v2 | 4 | MS MARCO only |
| minilm-l6-ce | cross-encoder/ms-marco-MiniLM-L6-v2 | 23 | MS MARCO only |
| minilm-l12-ce | cross-encoder/ms-marco-MiniLM-L12-v2 | 33 | MS MARCO only |
| bge-reranker-base | BAAI/bge-reranker-base | 278 | Broad |
| gte-reranker-modernbert | Alibaba-NLP/gte-reranker-modernbert-base | 149 | Broad |
| qwen3-reranker-0.6b | Qwen/Qwen3-Reranker-0.6B | 596 | Broad |
| colbertv2 | colbert-ir/colbertv2.0 | 110 | MS MARCO only |
| ettin-reranker-400m | cross-encoder/ettin-reranker-400m-v1 | Approx. 400 | Part II backbone |

## Interpreting transfer results

The BEIR comparison scores one collection at a time. The merged application is a demonstration. Calibration, validation and held-out query IDs are disjoint within each collection. TREC-COVID supplied 36 held-out queries and Touché supplied 35. The other 11 supplied 50 each. The reported scores apply to the exported candidate pools. Some indexes store postings only for terms in the Part I query sample. ArguAna also retained the query document in 45 of 50 held-out pools. Changing the pool construction requires regenerating cached scores and repeating calibration and evaluation.

The teacher column in Table 8 is the Jev/Gemini mixture adapted for 100 steps, averaged over seeds 13–15. J58 in Table 10 is a separate Jev-only development model. M12x uses the smaller teacher sample for as many updates as the 38k run. The three-year study did not use DL19/20. Its intervals use year-stratified paired resampling.

## Replay and reproduction

The following commands inspect the saved encoder results and replay the 24 recorded help-centre queries without loading a model.

```bash
python baseline/run.py
python inference/run.py --replay
```

For the CPU check, run `python inference/run.py` with access to the released head and frozen backbone. It compares the selected length and F1 for ten held-out help-centre questions under two offsets. Agreement on 20 decisions measures reproducibility. It does not count correct answers. The live merged page also requires the relevant BEIR data and BM25 indexes.

The [recorded outputs](../results/answer_engine/outputs.json) include the paper's screenshots: the [error-code example](figs/app-bike.png), [science](figs/app-science.png), [health](figs/app-health.png), [finance](figs/app-finance.png) and the [no-answer example](figs/app-noanswer.png). These illustrations were chosen after inspecting the outputs, as examples whose decision is exactly right; the averages are in the paper's tables. For the unsupported Garmin question, refitting returned two app-pairing articles with probabilities 0.50 and 0.46. A passage can be related to a question without answering it.

See the [training guide](../training/README.md) and [full commands](../README.md#training-and-reproducing-the-paper) for retraining. The course data and teacher caches are excluded from the code archive. Run `python training/reproduce.py check` to identify missing caches. Recollecting Jev and Gemini outputs requires paid API calls. The original teacher collection cost $19.83. The matched, distilled and three-year GPU studies together cost about $42.
