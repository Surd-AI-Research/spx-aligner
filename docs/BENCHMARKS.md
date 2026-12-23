# Benchmark results

[SPX Align Bench](SPX-Align-Bench.md) · [All scores (CSV)](bench.csv) · [Dataset rankings](rankings.csv) · [TIMIT scores](fa-timit.csv)

For subtitles, compare the 80 ms hit rate. For precise cuts, compare boundary F1 at 20 ms. The two metrics can favor different systems. On THCHS-30, SPX Pro leads at 80 ms (96.98%), while Cohere leads at 20 ms (54.45 F1).

- **80 ms hit rate** counts a unit only when its start and end are both within 80 ms of the reference. Missing units count as misses.
- **20 ms F1** scores starts and ends separately. Each matched endpoint within 20 ms contributes one true positive. F1 equals twice the true positives divided by the total number of predicted and reference endpoints, on a 0–100 scale.
- **Missing** counts reference units without a valid interval. **Over 1 s** counts units with either endpoint more than one second off.
- **Drift** counts segments where at least half the reference units, with a minimum of four, have midpoints displaced by more than one second in the same direction.

## Cross-system rankings

Each test uses the same clips and transcripts across the configurations shown. Rankings use unrounded scores within a test. Ties share a rank. Each row follows one configuration across both metrics. Cohere and Cohere Nano use presegmented input in these comparisons. WWBE stands for [Where Words Begin and End](https://huggingface.co/Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3).

THCHS-30 includes repeated readings by ten speakers. MELI includes previously seen speakers. Its 19 code-switching clips are a small sample. AMI is an existing regression set. ICSI spans 75 meeting groups and its subsets overlap. For Balanced, see [SPX Align Bench](SPX-Align-Bench.md) and [inference speed](SPEED.md).

### THCHS-30 · Mandarin reading (2,495 clips)

![THCHS-30 · Mandarin reading ranked by both endpoints within 80 ms](assets/thchs.png)

| 80 ms rank | Configuration | 80 ms ↑ | F1 rank | 20 ms F1 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 1 | **SPX Pro** | **96.98%** | 6 | 49.95 |
| 2 | **SPX Fast** | 96.95% | 7 | 49.84 |
| 3 | Qwen Ultra | 95.50% | 4 | 50.77 |
| 4 | Cohere | 92.35% | 1 | **54.45** |
| 5 | Nemotron Ultra V2 | 92.10% | 3 | 52.57 |
| 6 | Qwen3 ForcedAligner 0.6B | 90.69% | 5 | 49.95 |
| 7 | Cohere Nano | 88.23% | 2 | 53.15 |

### MELI · All languages (276 clips)

![MELI · All languages ranked by both endpoints within 80 ms](assets/meli.png)

| 80 ms rank | Configuration | 80 ms ↑ | F1 rank | 20 ms F1 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 1 | **SPX Pro** | **90.95%** | 1 | **72.05** |
| 2 | **SPX Fast** | 90.91% | 2 | 72.01 |
| 3 | Qwen Ultra | 89.61% | 4 | 64.69 |
| 4 | Nemotron Ultra V2 | 89.34% | 3 | 67.44 |
| 5 | Cohere | 85.79% | 5 | 54.72 |
| 6 | Cohere Nano | 84.85% | 6 | 54.52 |
| 7 | Qwen3 ForcedAligner 0.6B | 78.16% | 7 | 37.70 |

### MELI · Mandarin (126 clips)

![MELI · Mandarin ranked by both endpoints within 80 ms](assets/meli-mandarin.png)

| 80 ms rank | Configuration | 80 ms ↑ | F1 rank | 20 ms F1 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 1 | **SPX Fast** | **94.59%** | 1 | **73.49** |
| 2 | **SPX Pro** | 94.54% | 2 | 73.29 |
| 3 | Qwen Ultra | 92.81% | 4 | 66.87 |
| 4 | Nemotron Ultra V2 | 92.17% | 3 | 70.21 |
| 5 | Cohere | 87.03% | 5 | 41.15 |
| 6 | Cohere Nano | 85.12% | 6 | 40.36 |
| 7 | Qwen3 ForcedAligner 0.6B | 76.25% | 7 | 36.11 |

### MELI · English (131 clips)

![MELI · English ranked by both endpoints within 80 ms](assets/meli-english.png)

| 80 ms rank | Configuration | 80 ms ↑ | F1 rank | 20 ms F1 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 1 | **SPX Pro** | **87.97%** | 3 | 71.49 |
| 2 | **SPX Fast** | 87.80% | 4 | 71.24 |
| 3 | Nemotron Ultra V2 | 86.92% | 5 | 65.55 |
| 3 | Qwen Ultra | 86.92% | 6 | 63.28 |
| 5 | Cohere | 86.17% | 2 | 71.57 |
| 6 | Cohere Nano | 86.15% | 1 | **71.93** |
| 7 | Qwen3 ForcedAligner 0.6B | 81.90% | 7 | 40.11 |

### MELI · Code-switching (19 clips)

![MELI · Code-switching ranked by both endpoints within 80 ms](assets/meli-mixed.png)

| 80 ms rank | Configuration | 80 ms ↑ | F1 rank | 20 ms F1 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 1 | Nemotron Ultra V2 | **83.66%** | 3 | 57.63 |
| 2 | **SPX Fast** | 83.22% | 2 | 64.71 |
| 3 | **SPX Pro** | 83.01% | 1 | **65.14** |
| 4 | Qwen Ultra | 82.79% | 4 | 56.32 |
| 5 | Cohere Nano | 71.02% | 5 | 36.82 |
| 6 | Cohere | 70.81% | 6 | 36.17 |
| 7 | Qwen3 ForcedAligner 0.6B | 63.62% | 7 | 31.03 |

### AMI · English meetings (106 clips)

![AMI · English meetings ranked by both endpoints within 80 ms](assets/ami.png)

| 80 ms rank | Configuration | 80 ms ↑ | F1 rank | 20 ms F1 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 1 | **SPX Pro** | **85.67%** | 2 | 68.78 |
| 2 | **SPX Fast** | 85.59% | 1 | **68.95** |
| 3 | Nemotron Ultra V2 | 76.01% | 5 | 56.75 |
| 4 | Cohere | 73.78% | 3 | 65.70 |
| 5 | Cohere Nano | 72.73% | 4 | 64.46 |
| 6 | WWBE Long | 66.78% | 6 | 51.95 |
| 7 | Qwen Ultra | 64.09% | 8 | 44.64 |
| 8 | WWBE OnePass | 60.24% | 7 | 46.08 |
| 9 | Qwen3 ForcedAligner 0.6B | 53.54% | 9 | 35.32 |

### ICSI · English meetings (674 clips)

![ICSI · English meetings ranked by both endpoints within 80 ms](assets/icsi.png)

| 80 ms rank | Configuration | 80 ms ↑ | F1 rank | 20 ms F1 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 1 | Nemotron Ultra V2 | **87.31%** | 5 | 61.91 |
| 2 | Cohere | 86.59% | 1 | **67.85** |
| 3 | Cohere Nano | 86.32% | 2 | 67.84 |
| 4 | **SPX Pro** | 82.68% | 3 | 65.45 |
| 5 | WWBE OnePass | 82.39% | 6 | 61.77 |
| 6 | **SPX Fast** | 82.31% | 4 | 64.64 |
| 7 | WWBE Long | 82.04% | 7 | 61.49 |
| 8 | Qwen Ultra | 79.79% | 8 | 51.52 |
| 9 | Qwen3 ForcedAligner 0.6B | 70.34% | 9 | 39.92 |

### ICSI · Interruptions (225 clips)

![ICSI · Interruptions ranked by both endpoints within 80 ms](assets/icsi-interrupt.png)

| 80 ms rank | Configuration | 80 ms ↑ | F1 rank | 20 ms F1 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 1 | Nemotron Ultra V2 | **83.90%** | 7 | 59.00 |
| 2 | Cohere | 82.37% | 1 | **64.93** |
| 3 | Cohere Nano | 81.84% | 2 | 64.52 |
| 4 | WWBE OnePass | 81.30% | 6 | 60.30 |
| 5 | WWBE Long | 81.23% | 5 | 60.49 |
| 6 | **SPX Pro** | 80.24% | 3 | 62.07 |
| 7 | **SPX Fast** | 79.70% | 4 | 60.76 |
| 8 | Qwen Ultra | 77.02% | 8 | 50.58 |
| 9 | Qwen3 ForcedAligner 0.6B | 68.42% | 9 | 39.32 |

### ICSI · Over 30 seconds (224 clips)

![ICSI · Over 30 seconds ranked by both endpoints within 80 ms](assets/icsi-long.png)

| 80 ms rank | Configuration | 80 ms ↑ | F1 rank | 20 ms F1 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 1 | Nemotron Ultra V2 | **87.46%** | 5 | 61.83 |
| 2 | Cohere | 86.78% | 2 | 67.63 |
| 3 | Cohere Nano | 86.57% | 1 | **67.78** |
| 4 | **SPX Pro** | 81.60% | 3 | 65.15 |
| 5 | **SPX Fast** | 81.27% | 4 | 64.34 |
| 6 | WWBE OnePass | 80.74% | 6 | 60.78 |
| 7 | WWBE Long | 80.16% | 7 | 60.19 |
| 8 | Qwen Ultra | 78.27% | 8 | 50.04 |
| 9 | Qwen3 ForcedAligner 0.6B | 68.17% | 9 | 38.47 |

### ICSI · Monologues (74 clips)

![ICSI · Monologues ranked by both endpoints within 80 ms](assets/icsi-monologue.png)

| 80 ms rank | Configuration | 80 ms ↑ | F1 rank | 20 ms F1 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 1 | Cohere | **91.87%** | 2 | 72.00 |
| 2 | WWBE Long | 91.86% | 4 | 69.31 |
| 3 | WWBE OnePass | 91.74% | 3 | 69.44 |
| 4 | Cohere Nano | 91.62% | 1 | **72.03** |
| 5 | Nemotron Ultra V2 | 91.24% | 7 | 65.06 |
| 6 | Qwen Ultra | 88.04% | 8 | 56.22 |
| 7 | **SPX Pro** | 87.05% | 5 | 68.70 |
| 8 | **SPX Fast** | 86.65% | 6 | 67.81 |
| 9 | Qwen3 ForcedAligner 0.6B | 80.25% | 9 | 44.40 |

## TIMIT

These local FA-Bench runs cover 192 clean TIMIT clips and 768 variants with reverberation, noise, music or babble. The mean gives equal weight to clean and perturbed 20 ms F1. SPX ran on an RTX 4090 at batch size eight. The external rows use saved runs on the same material. TIMIT informed model selection.

![TIMIT local leaderboard](assets/timit.png)

| Rank | Configuration | Clean F1 | Perturbed F1 | Mean ↑ |
| ---: | --- | ---: | ---: | ---: |
| 1 | WWBE Standard | 89.55 | 86.54 | 88.05 |
| 2 | WWBE OnePass | 89.71 | 86.25 | 87.98 |
| 3 | WWBE Long | 88.18 | 84.85 | 86.52 |
| 4 | **SPX Pro** | 88.57 | 81.50 | 85.03 |
| 5 | **SPX Fast** | 88.25 | 80.86 | 84.55 |
| 6 | Cohere Nano | 75.22 | 72.82 | 74.02 |
| 7 | Cohere | 75.00 | 72.49 | 73.75 |
| 8 | Nemotron Ultra V2 | 73.12 | 67.87 | 70.50 |
| 9 | Nyra XLS-R | 71.72 | 68.92 | 70.32 |
| 10 | Qwen Ultra | 62.68 | 57.58 | 60.13 |
| 11 | Qwen3 ForcedAligner 0.6B | 41.38 | 38.36 | 39.87 |

## TIMIT by perturbation

Each column reports boundary F1 at 20 ms on 192 clips.

| Configuration | Reverb | Noise | Music | Babble |
| --- | ---: | ---: | ---: | ---: |
| WWBE Standard | 86.02 | 86.82 | 88.09 | 85.25 |
| WWBE OnePass | 82.90 | 88.25 | 88.73 | 85.13 |
| WWBE Long | 84.01 | 85.51 | 86.21 | 83.66 |
| SPX Pro | 79.46 | 83.63 | 83.50 | 79.39 |
| SPX Fast | 79.59 | 82.71 | 82.42 | 78.73 |
| Cohere Nano | 71.08 | 73.85 | 73.63 | 72.71 |
| Cohere | 69.17 | 73.15 | 74.52 | 73.12 |
| Nemotron Ultra V2 | 63.60 | 69.62 | 70.61 | 67.68 |
| Nyra XLS-R | 69.59 | 68.57 | 69.54 | 67.98 |
| Qwen Ultra | 52.96 | 57.20 | 60.76 | 59.39 |
| Qwen3 ForcedAligner 0.6B | 39.39 | 37.54 | 38.26 | 38.24 |

## Reconstructed Buckeye

The reconstructed Buckeye set covers 4,379 clips from six speakers. We ran this diagnostic separately on an RTX 4080 SUPER. We did not have the complete original Buckeye files. These results are separate from the official four-task FA-Bench ranking.

| Preset | Clean F1 | Perturbed F1 |
| --- | ---: | ---: |
| SPX Pro | 91.05 | 87.98 |
| SPX Fast | 90.75 | 87.35 |

## Regression tests

These groups test the current checkpoint against existing examples.

| Group | Clips | Fast 80 ms | Pro 80 ms | Fast F1 at 20 ms | Pro F1 at 20 ms | Over 1 s¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 2,022 | 93.94% | 94.07% | 75.57 | 76.48 | 230 / 233 |
| Mandarin | 135 | 94.65% | 94.85% | 71.99 | 72.58 | 13 / 14 |
| English | 1,811 | 94.20% | 94.34% | 76.49 | 77.49 | 201 / 204 |
| Code-switching | 76 | 89.33% | 89.33% | 70.83 | 71.06 | 16 / 15 |
| Conversations and meetings | 141 | 84.37% | 84.26% | 70.96 | 71.26 | 102 / 104 |
| Long utterances | 386 | 96.30% | 96.56% | 72.31 | 74.22 | 11 / 12 |
| Extended MELI | 343 | 91.15% | 91.31% | 71.02 | 71.49 | 117 / 117 |
| Extended TIMIT | 1,152 | 97.52% | 97.54% | 87.83 | 87.96 | 0 / 0 |

¹ Counts are Fast / Pro. Rows overlap. The overall set contains 38,918 units, with zero missing intervals and two drifted segments per preset.

## One-hour recordings

Three ICSI inputs each contain a continuous hour from a different meeting. The other two inputs concatenate shorter recordings to test long timelines in Mandarin and mixed speech. Throughput was measured on an RTX 4080 SUPER.

| One-hour input | Hours | Preset | 20 ms F1 | 80 ms | Over 1 s | Speed |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| ICSI meetings | 3 | Fast | 61.82 | 81.98% | 226 | 100.60× |
| ICSI meetings | 3 | Pro | 62.72 | 82.77% | 216 | 25.79× |
| Mandarin–English compilation | 1 | Fast | 71.32 | 90.90% | 68 | 145.00× |
| Mandarin–English compilation | 1 | Pro | 71.60 | 90.91% | 70 | 43.88× |
| Mandarin compilation | 1 | Fast | 47.10 | 96.78% | 5 | 153.63× |
| Mandarin compilation | 1 | Pro | 47.37 | 96.79% | 5 | 68.17× |

## Overlapping speech and low volume

We tested the same 96 clips per dataset in four conditions. The three modified conditions add 420 ms of silence to each end. Low volume reduces the signal by 18 dB. The second voice is 12 dB below the main speaker. Scores are 80 ms hit rates.

| Dataset | Preset | Original | Padded | Low volume | Second voice | Over 1 s¹ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ICSI | Fast | 83.22% | 83.30% | 83.26% | 73.86% | 85 → 240 |
| ICSI | Pro | 83.39% | 83.58% | 83.66% | 74.37% | 78 → 241 |
| THCHS-30 | Fast | 96.70% | 96.59% | 96.59% | 92.48% | 0 → 0 |
| THCHS-30 | Pro | 96.65% | 96.65% | 96.65% | 92.70% | 0 → 0 |
| MELI | Fast | 91.38% | 91.22% | 91.25% | 85.00% | 30 → 56 |
| MELI | Pro | 91.52% | 91.42% | 91.35% | 85.37% | 30 → 58 |

¹ Units with an endpoint error above one second, from the original condition to the added voice. On ICSI, Pro drops by 9.02 percentage points when another speaker is added.

## Automatic transcripts

The aligner received automatic transcripts. The matched score covers units that matched the reference text. The last column divides hits by all reference units, including words missed during recognition. One English clip was excluded from GLM recognition scoring.

| Transcript | Language | Clips | Matched units | Matched 80 ms | All 80 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen | All | 1,137 | 21,943 | 95.34% | 89.70% |
| Qwen | English | 530 | 10,138 | 92.64% | 84.17% |
| Qwen | Mixed | 39 | 936 | 87.82% | 81.07% |
| Qwen | Mandarin | 568 | 10,869 | 98.51% | 96.04% |
| GLM | All | 1,137 | 21,608 | 94.87% | 87.90% |
| GLM | English | 530 | 9,922 | 91.43% | 81.30% |
| GLM | Mixed | 39 | 921 | 87.51% | 79.49% |
| GLM | Mandarin | 568 | 10,765 | 98.67% | 95.27% |

## Warm throughput

[Timing logs and reproduction steps](SPEED.md#reproduce-the-measurements)

Throughput is audio seconds processed per second of wall time. The warm test used 96 predecoded recordings totaling 1,041 seconds. GPU medians use six runs on host A and four on host B. CPU results use four runs. Both exclude model loading and file I/O.

All three presets were retested on the same RTX 4090 with one worker and two CPU threads. The GPU was shared with other workloads. Each batch size had one warm-up pass followed by six timed passes. The 96 clips include 24 each for Mandarin, English, code-switching and meetings.

| Hardware | Preset | Batch 1 | Batch 8 |
| --- | --- | ---: | ---: |
| RTX 4090 | Fast | 357.36× | 583.69× |
| RTX 4090 | Balanced | 109.43× | 174.19× |
| RTX 4090 | Pro | 71.04× | 113.87× |
| i9-14900K, 5 threads | Fast | 13.93× | — |

Latency is per request, including all clips in that batch. Memory is the peak allocated by PyTorch on the GPU. Host A used PyTorch 2.9.1 with CUDA 12.8, host B used PyTorch 2.11.0 with CUDA 13.0. The CPU used five threads and FP32.

| Host | Preset | Batch | Runs | Speed | P50 ms | P95 ms | GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 A | Fast | 1 | 6 | 357.36× | 24.87 | 59.65 | 0.89 |
| RTX 4090 A | Fast | 8 | 6 | 583.69× | 109.44 | 354.17 | 3.61 |
| RTX 4090 A | Balanced | 1 | 6 | 109.43× | 81.26 | 197.36 | 0.92 |
| RTX 4090 A | Balanced | 8 | 6 | 174.19× | 388.07 | 1132.81 | 3.88 |
| RTX 4090 A | Pro | 1 | 6 | 71.04× | 129.32 | 310.23 | 0.92 |
| RTX 4090 A | Pro | 8 | 6 | 113.87× | 503.75 | 1831.68 | 3.88 |
| RTX 4090 B | Fast | 1 | 4 | 179.58× | 55.74 | 98.39 | 0.94 |
| RTX 4090 B | Fast | 8 | 4 | 465.53× | 128.75 | 413.95 | 3.58 |
| RTX 4090 B | Pro | 1 | 4 | 35.77× | 291.71 | 530.85 | 0.98 |
| RTX 4090 B | Pro | 8 | 4 | 84.93× | 704.90 | 2283.05 | 3.86 |
| i9-14900K | Fast | 1 | 4 | 13.93× | 669.61 | 1819.73 | — |

## End-to-end throughput

Here the timer includes model loading, file reads and serialization. Each run uses one GPU. 4090-A and 4090-B are separate RTX 4090 hosts. The 4080S is an RTX 4080 SUPER. Compare changes in worker count on the same host, manifest, batch size and order.

| Machine | Preset | Clips | Order | Batch | Workers | Speed ↑ |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| 4090-A | Fast | 4,582 | shuffled | 1 | 1 | 204.08× |
| 4090-A | Fast | 4,582 | shuffled | 1 | 4 | 484.47× |
| 4090-A | Fast | 4,582 | shuffled | 8 | 1 | 316.27× |
| 4090-A | Fast | 4,582 | shuffled | 8 | 3 | 631.48× |
| 4080S | Fast | 4,582 | shuffled | 1 | 1 | 188.02× |
| 4080S | Fast | 4,582 | shuffled | 1 | 3 | 368.35× |
| 4090-B | Fast | 1,137 | shuffled | 8 | 1 | 159.29× |
| 4090-B | Fast | 1,137 | shuffled | 8 | 4 | 320.71× |
| 4090-B | Fast | 1,137 | sorted | 8 | 1 | 235.97× |
| 4090-B | Fast | 1,137 | sorted | 8 | 4 | 397.01× |
| 4090-B | Pro | 1,137 | shuffled | 8 | 1 | 45.20× |
| 4090-B | Pro | 1,137 | shuffled | 8 | 4 | 119.93× |

## FLEURS · External systems only

This diagnostic measures how much of each word survives a cut. Whisper large-v3-turbo transcribed the slices. Scores are mean character error rate for Mandarin and mean word error rate for English. Lower is better.

All six systems produced valid slices for 124 of 349 Mandarin clips and 100 of 350 English clips. The table shows the four available external results. This test has no SPX score.

| Language | Configuration | Common clips | Error ↓ |
| --- | --- | ---: | ---: |
| English | Qwen3-FA 0.6B | 100 | 10.07% |
| English | Cohere Nano | 100 | 10.30% |
| English | FuseAlign | 100 | 11.37% |
| English | Cohere 2B | 100 | 11.41% |
| Mandarin | Qwen3-FA 0.6B | 124 | 13.28% |
| Mandarin | FuseAlign | 124 | 13.71% |
| Mandarin | Cohere Nano | 124 | 18.11% |
| Mandarin | Cohere 2B | 124 | 18.20% |

## FA-Bench public snapshot

The [FA-Bench leaderboard](https://www.olewave.com/en/leaderboard/fa-bench) ranks systems on four tasks. This saved snapshot from December 13, 2026 preserves the published ranks and rounded scores. Olewave lists its own system without a rank. SPX has local results for the two TIMIT tasks and no official four-task rank.

| Rank | System | Mean | TIMIT | TIMIT + noise | Buckeye | Buckeye + noise |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Quebec | 77.0 | 78.0 | 76.3 | 79.2 | 74.4 |
| — | Olewave Olign v1 | 75.9 | 82.4 | 74.7 | 77.5 | 68.9 |
| 2 | Cohere Transcribe 2.0 Nano | 71.4 | 75.3 | 72.9 | 71.1 | 66.4 |
| 3 | Cohere Transcribe 2.0 | 71.0 | 75.0 | 72.5 | 70.3 | 66.0 |
| 4 | nyra-FA | 68.8 | 68.3 | 66.3 | 73.1 | 67.4 |
| 5 | Montreal-FA | 65.8 | 68.5 | 64.9 | 70.6 | 59.4 |
| 6 | PocketSphinx | 64.8 | 64.5 | 59.4 | 72.8 | 62.7 |
| 7 | BFA | 63.0 | 70.5 | 60.0 | 66.3 | 55.1 |
| 8 | NeuFA | 59.9 | 60.0 | 49.3 | 71.2 | 58.9 |
| 9 | Charsiu | 56.3 | 59.7 | 53.2 | 62.7 | 49.7 |
| 10 | MAPS | 54.7 | 71.2 | 41.2 | 64.2 | 42.1 |
| 11 | Zyphra FuseAlign | 50.4 | 47.3 | 46.8 | 54.6 | 52.7 |
| 12 | rumblex | 50.4 | 47.7 | 47.8 | 53.6 | 52.3 |
| 13 | CrisperWhisper | 47.3 | 48.9 | 48.0 | 49.1 | 43.4 |
| 14 | Meta UnitY2 | 43.9 | 38.0 | 39.3 | 49.5 | 48.6 |
| 15 | Qwen3-FA | 40.2 | 41.6 | 38.6 | 42.6 | 38.0 |
| 16 | Meta MMS-FA | 34.5 | 35.3 | 35.0 | 34.4 | 33.2 |
| 17 | ElevenLabs-FA | 29.5 | 29.9 | 30.0 | 29.3 | 28.8 |
| 18 | WhisperX | 27.1 | 28.0 | 26.7 | 28.1 | 25.4 |
| 19 | TorchAudio | 26.5 | 27.3 | 25.5 | 27.5 | 25.6 |
| 20 | stable-ts | 25.1 | 19.7 | 21.0 | 30.1 | 29.7 |
| 21 | NVIDIA NeMo-FA | 15.5 | 15.7 | 15.8 | 15.1 | 15.6 |

## Supporting results

[Dataset breakdowns](metrics/independent.csv) · [Regression](metrics/regression.csv) · [Competing speech](metrics/stress.csv) · [Reconstructed Buckeye](metrics/reconstructed-proxy.csv) · [ASR transcripts](metrics/asr-text.csv) · [Review scores](metrics/asr-review.csv) · [Long recordings](LONG_AUDIO.md)

## Earlier evaluations

The [benchmark archive](bench.csv) includes BZNSYP, AliMeeting, additional MELI and TIMIT splits, reconstructed Buckeye, low-level speech, G.711 audio, long joins and historical baselines including MFA, FunASR and WhisperX.
