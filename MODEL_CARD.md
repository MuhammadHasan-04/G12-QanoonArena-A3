# MODEL_CARD.md — Group G12, training type A1

## Adapter
| Item | Value |
| --- | --- |
| Download link (Hugging Face or Google Drive) | https://drive.google.com/file/d/1mac6_ObiYRFIHReql1u3xN4fW_IQvfjl/view?usp=sharing |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from harness/config.yaml) |
| Method | QLoRA SFT (4-bit NF4 base, LoRA on q/k/v/o/gate/up/down projections) |
| Adapter hash (from the run manifest `adapter_hash`) | `64cdcd95ffa3` |

## Training data
| Item | Value |
| --- | --- |
| Source | `python -m harness.build_sft_data --out data_sft.jsonl` on the train split |
| Number of SFT examples | 1851 (limit 2000) |
| Leakage check passed (paste the output line) | `OK: no overlap with evaluation questions.` |
| A2 only: number of preference pairs | – |
| A2 only: how the rejected answers were made | – |

**Repeatable steps.** (1) `python -m harness.build_sft_data --out data_sft.jsonl` builds every gold
turn of `harness/data/train.jsonl` in the bot's exact prompt (fixed system prompt, the 5 BM25
documents, earlier turns as M0 memory) with the gold reply as JSON `{answer, citations, abstain}`.
(2) `python -m harness.leakage_check data_sft.jsonl`. (3) Run `notebooks/finetune_qlora.ipynb`
sections 1–4 and 6 with `GROUP="G12"`, `TRAIN_TYPE="A1"`: prompt–completion format, shuffled with
seed 13, loss on the answer only. No test or other groups' questions are used.

## Settings (must match harness/config.yaml)
| Setting | Value |
| --- | --- |
| Epochs | 2 |
| LoRA r / alpha / dropout | 16 / 32 / 0.05 |
| Learning rate (SFT) | 2e-4, cosine schedule, 3% warm-up |
| Batch | 1 per device × 8 gradient accumulation = 8 |
| DPO beta and learning rate (A2) | – |
| Max sequence length | 2048 |
| Seed | 13 |

## Cost
| Item | Value |
| --- | --- |
| GPU | Kaggle Tesla T4 (single GPU used for training) |
| Training time (wall clock) | 307.3 min (5h 7min), 464 steps, 1851 examples, final loss 0.1426 |
| GPU-hours | 5.12 |

## Training curves
![SFT training loss](report/sft_loss.png)

## Results on the practice set (mean of 3 seeds)
| Version | Score | Accuracy | Citation F1 |
| --- | --- | --- | --- |
| M0+A0 | 62.36 [55.08, 69.36] | 0.65 [0.56, 0.74] | 0.52 [0.42, 0.63] |
| M0+A1 | 61.94 [56.75, 67.43] | 0.56 [0.46, 0.65] | 0.52 [0.42, 0.63] |
| M2+A0 | 89.27 [83.99, 94.01] | 0.84 [0.77, 0.91] | 0.91 [0.84, 0.96] |
| M2+A1 | 90.89 [86.74, 94.69] | 0.84 [0.77, 0.91] | 0.92 [0.87, 0.97] |

Training alone (A1 vs A0) moves the score only marginally (+0.74, 95% CI crosses zero); the fact
memory (M2) is what drives the gain (+27.95 points, 95% CI [+21.82, +33.61]). Combining both
(M2+A1) is the best configuration but the memory×training interaction is not significant
(+1.87, 95% CI [-5.52, +9.77]): A1 does not add much once M2 is already in place.

## Known failure cases
From `report/ERRORS_draft.csv` (60 sampled dev turns across all 4 configs), M0+A1 (no memory,
with training) has 21 of the sampled errors, dominated by:
1. **E3 — memory not carried across turns (15/21).** Example: a follow-up question depends on
   a fact from an earlier turn (a correction, a changed date, a different section), but A1
   alone has no mechanism to carry that fact forward, so it re-answers as if the session had
   no history.
2. **E5 — retrieved the right section but cited the wrong one (5/21).** BM25 alone, without
   the memory's `retrieval_hint` (which repeats section IDs and legal-term synonyms), still
   surfaces the correct chunk, but the model's own citation choice is off.
3. **E1 — retrieval miss (1/21).** The correct section simply never appears in the retrieved
   set.

This matches the result above: training alone barely moves the score, because its failures are
almost entirely about carrying information across turns — the problem M2 (fact memory) is built
to solve, not something SFT on single-turn examples fixes.

See `ERRORS.csv` (reviewed, derived from `report/ERRORS_draft.csv`) for the full list with
session/turn references.
