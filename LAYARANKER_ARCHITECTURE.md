# LayaRanker: architecture after the 26 Nov audit fixes

*26 Nov 2026. Plan of record: `findings.md` §22. Full briefing: `LAYARANKER_PLAN.md`. Budget: 500 A100 h, ≈ 22 spent, plan 404.5.*

## Inference

```
Query q + candidate pool (N = 100)
  ├─ default: exact BM25 top 100 (k1 1.2, b 0.75)
  └─ hybrid bridge (Sprint 5, gated): BM25 fused with Part 1's best bi-encoder
  ▼
STAGE 1 · pair encoder, all 100 candidates
  Laya (ModernBERT-large, convaiinnovations/laya @ 1c5edc17)
  · "q [SEP] p_i", ≤ 256 tokens (query ≤ 64; passage p99 176)
  · LoRA r16 (α 32, dropout 0.05) or full fine-tuning (Sprint 2 gate)
  · [INT] cross-passage tokens inside the encoder (gated, Sprint 3)
  ▼ pooled H ∈ R^[N × 1024]
Projection 1024 → 256 (+ normalized exact BM25 feature: gated, Sprint 3, leak-safe)
  ▼
Permutation-invariant candidate self-attention
  · [SET] ⊕ h_1..h_N, NO position embeddings → reordering the pool changes no score
  · 4 heads, width 256, FFN 1024, padding masked; 1 block (2 gated, Sprint 3)
  ├─────────────────────────────┐
  ▼                             ▼
Ordinal head                    Set head on [SET]
· logit s_i                     · P(any relevant in pool)
· θ1 < θ2 < θ3                  · trained on additive, teacher-filtered empty pools
· P(g_i ≥ k) = σ(s_i − θ_k)
  └──────────────┬──────────────┘
  ▼
Calibration (fitted on binary MS MARCO calib only; nothing reads DL19/DL20)
· Platt (a, b) → P(g ≥ 2)
· θ1, θ3 anchored post hoc to target grade shares (teacher quantiles / DL21 shares)
  ▼
Expected-F1 decision layer → typed `rank` decision
· order by E[g_i] = Σ_k P(g_i ≥ k)
· cutoff m* = argmax_m E[F1(m)]
· abstain (m* = 0) when P(any) < τ
```

**Removed:**
- packed stage 2, because ModernBERT's 128-token local attention hides the query from most packed passages;
- the 8B LLM teacher;
- 512 tokens;
- the 4B decoder;
- LoRA rank 64, which measured worse.

## Training

- **Data:**
  - `train500`, 500,923 queries over the full 8.8M collection;
  - 308,826 queries have their positive in the BM25 top 100;
  - inserted positives (with their exact BM25 score) cover the other 192,094.
- **Step:** 8 queries × groups of 16 passages, plus extra empty pools added for ≈ 15% of queries.
- **Loss:** listwise CE + 0.5 × per-passage BCE + 0.5 × [SET] BCE; distillation adds listwise KL + MarginMSE.
- **Teacher:** bge-reranker-large + gte-reranker-modernbert + MiniLM-L12, mean of the sigmoids. It scores all 100 passages per query if the throughput test fits about 12 h, otherwise a subset of 32.
- **Negatives:** BM25 top 100, plus dense negatives from Part 1's best bi-encoder. Groups holding an inserted positive always get dense negatives, so a low BM25 score never gives the positive away.
- **RLCD (Sprint 5, one run):** Gaussian logit noise, a proper-score reward and REINFORCE. It is kept only if Brier score or decision F1 improves.
- **Length:** finals run 40k steps with full fine-tuning (62.6k if LoRA wins). Every run writes a resume checkpoint every 500 steps.

## Audit fixes: status

| # | Problem | Fix | Status |
|---|---|---|---|
| 1 | Inserted positives raise a full pass by +62% | Finals capped at 40k steps (62.6k only with LoRA) | plan |
| 2 | Teacher pair count | `rerank teacher bench` sizes the job; `score` takes `--depth`, shards and resumes; no LLM teacher | **code done**, not yet run |
| 3 | Packed stage 2 vs local attention | Cut; one fixed screen (query repeated per passage) only if reserve hours remain | plan |
| 4 | BM25 feature leaks inserted positives | `ImpactIndex.score_pid` gives exact BM25 (equal to search on 2,400 checks) + dense negatives in those groups | **code done**; `rerank insertpos` build was interrupted |
| 5 | False negatives in empty pools | Empty pools *added* to the batch; `finetune.empty_teacher_filter` removes likely-relevant passages | **code done**, CPU-checked |
| 6 | Unidentified ordinal thresholds | `anchor_grades` sets θ1, θ3 to target shares; Platt on calib only | **code done**, synthetic check |
| 7 | Naive bootstrap over 2 seeds | `rerank gate`: seeds averaged per qid, qids resampled, both seeds must improve, gain ≥ 0.005 | **code done** |
| 8 | Checkpoint/resume | `resume.pt` every `ckpt_every` steps; resumed losses bit-identical to an uninterrupted run | **code done**, CPU-checked |
| 9 | OOD checked too late | 15-min probes (SciFact, FiQA, ArguAna, NevIR) after R0, R2, R3, R4; diagnostic only | plan; job to build |

## Sprints (A100 h)

| Sprint | Dates | Hours | Work |
|---|---|---|---|
| 0 | Nov 26–28 | 13.5 | 500k scale runs |
| 1 | Nov 28–Dec 1 | 15 | Teacher, dense negatives |
| 2 | Dec 1–3 | 31 | Recipe; LoRA vs full fine-tuning |
| 3 | Dec 3–5 | 44 | [INT], 2 blocks, BM25 feature, group sizes |
| 4 | Dec 5–9 | 265 | Finals |
| 5 | Dec 8–11 | 11 | Hybrid, RLCD |
| 6 | Dec 10–13 | 25 | Evaluation |
| **Total** | | **404.5** | |

## Remaining to do

1. Run `rerank insertpos`.
2. Add `val` to the evaluated splits; add a teacher bench row.
3. Set `BUDGET_HOURS=500`.
4. Download the teacher models in `go.sh`.
5. Push to Torch.
