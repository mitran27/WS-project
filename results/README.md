# Results

Every number in the paper comes from a file in this folder. `paper/SOURCES.md` maps each table, figure and sentence to its file and the command that produced it.

## Key results

### Part I: bi-encoders vs. cross-encoders

- **Cross-encoders lead in domain.** Comparing the best of each kind, they lead by +0.031 MRR@10 on MS MARCO dev (BGE-reranker-base 0.636 vs. E5-base 0.604) and by +0.036 nDCG@10 on TREC DL. See [part1/REPORT.md](part1/REPORT.md).
- **The gap comes from the architecture.** We trained both models with identical batches, negatives and loss. Our ModernBERT cross-encoder still leads its bi-encoder twin by +0.089 MRR@10 (0.603 vs. 0.514). See [tables/matched_supervision.md](tables/matched_supervision.md).
- **Our own encoder reaches the published state of the art.** We distilled Ettin-400m into a ModernBERT-large cross-encoder. It scores 0.645 MRR@10 on MS MARCO dev; the best published cross-encoder we tested scores 0.636 and the teacher 0.656. See [tables/distillation.md](tables/distillation.md).
- **Training data predicts transfer.** Out of domain, broadly trained bi-encoders tie or win on BRIGHT and FreshStack. Cross-encoders keep BEIR and the NevIR negation test (+0.282). See [part1/REPORT.md](part1/REPORT.md) and the figures in [part1/figures/](part1/figures/).

### Part II: DecisionRanker

- **Far better decisions than the reranker's own calibration.** On the locked test (TREC DL 2019–20, 97 queries), DecisionRanker is compared with the reranker calibrated on MS MARCO:
  - the F1 of the returned set rises from 0.315 to 0.499;
  - count error falls from 14.4 to 9.05 relevant passages per query;
  - answerability Brier falls from 0.101 to 0.022.

  See [locked_test/locked_results.md](locked_test/locked_results.md) and [tables/vs_platt.md](tables/vs_platt.md).
- **Choosing the list length per query pays.** It beats the best fixed length of the training years by +0.034 F1 [0.010, 0.058]. See [tables/fixed_length.md](tables/fixed_length.md).
- **Better selective answering.** The area under the risk–coverage curve falls from 0.496 (Platt) to 0.356. See [tables/risk_coverage.md](tables/risk_coverage.md).
- **LLM teachers improve the head.** The head pretrained on the Jev teacher's counts lowers count error by 0.91 [0.11, 1.74] passages per query across three held-out years. It stays within the pre-set F1 and answerability tolerances. See [tables/teacher58.md](tables/teacher58.md).
- **Transfer to 13 unseen BEIR collections** (621 held-out questions):
  - refitting one offset on 14 labelled questions beats the best fixed length by +0.167 F1 [0.125, 0.210];
  - the head lowers count error and raises F1 (+0.009 [0.001, 0.016]);
  - reranking the top 100 instead of the top 30 adds +0.039 nDCG@10.

  See [unseen/adapt.json](unseen/adapt.json), [unseen/head_transfer.json](unseen/head_transfer.json) and [unseen/depth_compare.json](unseen/depth_compare.json).
- **A working application.** The released model reproduces all 20 held-out help-centre decisions of the paper. Its head adds 27 ms per query on a laptop CPU. See [answer_engine/outputs.json](answer_engine/outputs.json) and the model card [model/README.md](model/README.md).

## Folder map

| Folder | Contents |
|---|---|
| [part1/](part1/) | Part I report, results and figures |
| [locked_test/](locked_test/) | The single locked test on TREC DL 2019–20, with its hash manifest |
| [tables/](tables/) | Every Part II table: comparison with Platt, fixed lengths, risk–coverage, teachers, the three-year study, the Part I controls |
| [unseen/](unseen/) | Transfer to 13 unseen BEIR collections, with the scripts that produce each JSON |
| [depth/](depth/) | Candidate-depth replay (20, 50 or 100 BM25 candidates) |
| [model/](model/) | Model card, calibration constants and live checks of the released model |
| [answer_engine/](answer_engine/) | Decisions of the released model on the help centre |
| [diversity/](diversity/) | Pre-registered diversity study (plan and results) |

## Studies that shaped the design

The paper's Table 10 (Appendix C) lists every Part II variant and the evidence that decided it.

- [tables/phase1.md](tables/phase1.md): Phase 1 on MS MARCO labels.
  - Attending over all candidates lowered the Brier score by 0.019 against a pooled head, so the final head keeps candidate attention.
  - MS MARCO has about one judged positive per query, which is too few to teach counts. Phase 2 therefore trains on dense TREC labels.
- [tables/phase2_dense.md](tables/phase2_dense.md) and [tables/students.md](tables/students.md): the Phase 2 candidates and count students, selected on DL21.
- [tables/crossyear.md](tables/crossyear.md): an earlier two-year study, extended to three years in [tables/teacher58.md](tables/teacher58.md).
- [tables/learned_ranking.md](tables/learned_ranking.md): learned reranking and fusion with a second reranker. The final model keeps the frozen ranking as a guarantee.
- [diversity/](diversity/): a learned diversity head. It is shipped as a switch that is off by default.
