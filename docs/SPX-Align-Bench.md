# SPX Align Bench

This internal benchmark covers **35.3 hours** from **391 recordings**, split into **6,883 segments** with **320,991 scored units**. Each unit is a Mandarin character or an English word. All systems received the same audio and transcript for each segment.

[Recording counts](evaluation/counts.csv) · [Recompute scores and intervals](evaluation/reproduce.py)

## Overall ranking

![SPX Align Bench ranked by hit rate at 80 ms](assets/spx-align-bench.png)

| Rank | Configuration | 80 ms ↑ | 95% CI | 20 ms F1 ↑ | Missing ↓ | Over 1 s ↓ | Drift ↓ |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **SPX Balanced** | **85.16%** | 84.49–85.89 | 37.77 | 0 | 542 | 7 |
| 2 | **SPX Pro** | 85.07% | 84.39–85.80 | 37.68 | 0 | 597 | 8 |
| 3 | **SPX Fast** | 84.84% | 84.13–85.61 | 37.64 | 0 | 658 | 8 |
| 4 | Nemotron Ultra V2 | 75.99% | 74.69–77.51 | 34.00 | 166 | 1,444 | 18 |
| 5 | Qwen Ultra + Local Head | 75.93% | 74.14–77.63 | 30.85 | 0 | 2,412 | 33 |
| 6 | Zyphra FuseAlign 60k | 68.52% | 66.81–70.31 | 25.41 | 13,872 | 3,832 | 45 |
| 7 | Cohere 2B (split) | 62.14% | 60.73–63.63 | 20.57 | 0 | 742 | 6 |
| 8 | Cohere Nano 450M (split) | 61.41% | 60.21–62.77 | 20.30 | 0 | 938 | 16 |
| 9 | Cohere 2B | 58.71% | 57.40–60.05 | 20.08 | 17,946 | 257 | 4 |
| 10 | Qwen3 ForcedAligner 0.6B | 57.89% | 56.19–59.80 | 22.22 | 32,506 | 1,029 | 3 |
| 11 | Qwen3 ASR 1.7B (attention) | 10.09% | 9.85–10.38 | 4.41 | 4,515 | 1,655 | 31 |

[Download scores, hit counts and run sources](spx-align-bench.csv) · [Cross-dataset comparisons](BENCHMARKS.md) · [All scores (CSV)](bench.csv)

## What the scores measure

- **80 ms hit rate** counts a unit only when its start and end are both within 80 ms of the reference. Missing units count as misses.
- **20 ms F1** scores starts and ends separately. Each matched endpoint within 20 ms contributes one true positive. F1 equals twice the true positives divided by the total number of predicted and reference endpoints, on a 0–100 scale.
- **Missing** counts reference units without a valid interval. **Over 1 s** counts units with either endpoint more than one second off.
- **Drift** counts segments where at least half the reference units, with a minimum of four, have midpoints displaced by more than one second in the same direction.

Whisper, SenseVoice, GLM and MiMo supplied automatic timestamps. Qwen was excluded from the reference. After lexical filtering and language-specific bias correction, we selected the largest group of at least three teachers whose starts and ends each spanned at most 160 ms. Ties favored the smallest combined spread. SenseVoice required CTC confidence of at least 0.30 when available.

Robust Bayesian fusion produced the reference. We kept intervals at least 5 ms long, with posterior bands no wider than 220 ms at either endpoint and both boundaries at least 250 ms from the clip edges. The results measure agreement with automatic references. Edge cases and words with substantial disagreement are underrepresented.

SPX used a single checkpoint, the general profile and batches of eight across RTX 4090 and RTX 4080 SUPER GPUs. We checked the segment and reference-unit counts for archived external predictions or per-segment results. The Qwen3 ASR row scores timestamps extracted from attention. Cohere rows marked “split” use presegmented input. Different hardware can affect borderline cases.

## How much does the preset affect accuracy?

We used NumPy multinomial sampling with seed 58084 to resample whole recordings 4,000 times, keeping all segments from each recording together. The overall intervals above use percentages. The paired intervals below use differences in percentage points on the same resampled recordings.

| Comparison | Difference | 95% paired interval |
| --- | ---: | ---: |
| Balanced minus Fast | +0.322 | +0.262 to +0.381 |
| Pro minus Fast | +0.226 | +0.177 to +0.274 |
| Pro minus Balanced | −0.096 | −0.131 to −0.060 |

Balanced led Fast by 0.322 percentage points and Pro by 0.096 points at 80 ms. It also had the fewest errors over one second among the three presets. Compare drift together with missing intervals, since unaligned units can reduce the drift count.

## Recompute the tables

Run `python docs/evaluation/reproduce.py` from the repository root with NumPy installed. The script groups segments by recording, checks the scores against the published CSV and computes paired intervals from anonymous counts. Recreating the reference timestamps requires the original recordings and teacher predictions.
