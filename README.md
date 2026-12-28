# SPX Aligner

[Quick start](#quick-start) · [Agent skill](#agent-skill) · [SPX Align Bench](#spx-align-bench) · [Dataset rankings](#dataset-rankings) · [TIMIT and Buckeye](#timit-and-buckeye) · [Inference speed](docs/SPEED.md) · [Complete results](docs/BENCHMARKS.md) · [Usage guide](docs/USAGE.md)

**SPX Aligner** is a forced alignment model by **SurdAI** for Mandarin, English and mixed speech. Give it audio and a transcript to get start and end times for each Chinese character and English word, even when speakers switch languages mid-sentence.

**Word timestamps** · **SRT and WebVTT** · **CPU and GPU**

![Fast on CPU assigns five intervals to the words in Meet me at the station.](docs/assets/word-timing.png)

Fast on CPU · Synthetic speech · Times in seconds

## Inference modes

All three presets share one set of weights. Change `--quality` on the command line or `quality` in Python.

| Preset | Option | How it works |
| --- | --- | --- |
| **Fast** | `fast` | Aligns each window in one pass. |
| **Balanced** | `balanced` | Combines three passes with small changes in playback speed. |
| **Pro** | `pro` | Uses a learned model to combine boundary predictions. |

**Fast processed 13.7 hours of audio in 78.1 seconds (631.48×)** on one RTX 4090. This end-to-end test used three workers, batches of eight and 4,582 clips.

[Compare throughput, latency and memory](docs/SPEED.md) · [Recompute the results](docs/evaluation/reproduce.py)

## Quick start

On Linux with Python 3.12, run these commands from the repository root. They install the package and download the [model files and sample audio](https://huggingface.co/SurdAI/spx-aligner).

```bash
python -m pip install .
hf download SurdAI/spx-aligner --local-dir ./spx-model \
  --include "model.json" "weights.safetensors" "config/*" "examples/SPX-M06.wav"
export SPX_MODEL="$PWD/spx-model"
spxalign --check
```

Align the included Mandarin–English sample on CPU. The result contains 11 intervals, with start and end times in seconds.

```bash
spxalign "$SPX_MODEL/examples/SPX-M06.wav" --text "明天的 design review，改到下午三点。" --language mixed --device cpu
```

Run `spxalign-demo` to listen word by word in your browser, or try the [Python example](examples/align.py) with `python examples/align.py`.

<details>
<summary>Python, subtitles and batch processing</summary>

```python
import os
from pathlib import Path
from spxalign import ForcedAligner
from spxalign.export import subtitles

model = Path(os.environ["SPX_MODEL"])
aligner = ForcedAligner(model, device="auto", quality="balanced")
text = "明天的 design review，改到下午三点。"
result = aligner.align(model / "examples" / "SPX-M06.wav", text, language="mixed")
for unit in result["words"]:
    print(f"{unit['start']:.3f}  {unit['end']:.3f}  {unit['word']}")
print(subtitles(result, format="srt"))
```

Enter only the words spoken in the recording. Omit event labels such as `[laugh]`. Set the language to `auto`, `en`, `zh` or `mixed`. JSON includes the original transcript in `text`. Use `csv` for word timings and `srt` or `vtt` for subtitles.

```bash
spxalign meeting.wav --text-file meeting.txt --language mixed --quality balanced --format srt --out meeting.srt
spxalign --jsonl jobs.jsonl --batch-size 8 --out aligned.jsonl
```

Each JSONL line needs `audio` and `text`. Optional fields are `id` and `language`. Paths are relative to the JSONL file.

```json
{"id":"meeting-1","audio":"meeting.wav","text":"我们周五做 design review。","language":"mixed"}
```

Batching can shift some boundaries. Use `--batch-size 1` to match single-file processing on the same hardware and software.

</details>

## Agent skill

Install the [SPX Aligner skill](skills/spx-aligner/SKILL.md) for Codex with Node.js and Git available on your machine.

```bash
npx -y skills add Surd-AI-Research/spx-aligner --skill spx-aligner -a codex -g -y
```

Open a new Codex session in the folder containing your recording and its UTF-8 transcript. Try either prompt.

> Use $spx-aligner to align voice.wav with script.txt. Save captions.srt and word timestamps in captions.json.

> 用 $spx-aligner 按 script.txt 的原稿给 voice.wav 打轴，字幕存到 captions.srt，每个汉字和英文单词的起止时间存到 captions.json。

The command installs the skill for your user account. On first use, setup installs Python dependencies in a separate environment and downloads the [model weights](https://huggingface.co/SurdAI/spx-aligner) (about 885 MB). Use Python 3.12 or Python with uv. To reuse local weights, set `SPX_MODEL` to their directory. Alignment runs locally.

<details>
<summary>Try the sample from a checkout without an agent</summary>

Run these commands from the repository root.

```bash
python skills/spx-aligner/scripts/setup_spx.py
python skills/spx-aligner/scripts/spx.py --sample --out demo --formats srt json
```

Open `demo.srt` for subtitles and `demo.json` for all 11 intervals. To use your files, replace `--sample` with `voice.wav --text-file script.txt` and choose a new output prefix.

</details>

## SPX Align Bench

![SPX Align Bench · 80 ms hit rates by system](docs/assets/spx-align-bench.png)

**35.3 hours · 391 recordings · 320,991 scored units**

Our internal benchmark compares predictions with automatic reference timestamps. Each reference requires agreement from at least three of four systems. We exclude boundaries within 250 ms of a clip edge.

| Rank | Configuration | 80 ms ↑ | 20 ms F1 ↑ | Missing ↓ | Over 1 s ↓ | Drift ↓ |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | **SPX Balanced** | **85.16%** | 37.77 | 0 | 542 | 7 |
| 2 | **SPX Pro** | 85.07% | 37.68 | 0 | 597 | 8 |
| 3 | **SPX Fast** | 84.84% | 37.64 | 0 | 658 | 8 |
| 4 | Nemotron Ultra V2 | 75.99% | 34.00 | 166 | 1,444 | 18 |
| 5 | Qwen Ultra + Local Head | 75.93% | 30.85 | 0 | 2,412 | 33 |
| 6 | Zyphra FuseAlign 60k | 68.52% | 25.41 | 13,872 | 3,832 | 45 |
| 7 | Cohere 2B (split) | 62.14% | 20.57 | 0 | 742 | 6 |
| 8 | Cohere Nano 450M (split) | 61.41% | 20.30 | 0 | 938 | 16 |
| 9 | Cohere 2B | 58.71% | 20.08 | 17,946 | 257 | 4 |
| 10 | Qwen3 ForcedAligner 0.6B | 57.89% | 22.22 | 32,506 | 1,029 | 3 |
| 11 | Qwen3 ASR 1.7B (attention) | 10.09% | 4.41 | 4,515 | 1,655 | 31 |

**80 ms** requires both ends of a unit to fall within 80 ms of the reference. **20 ms F1** scores the two ends separately. Missing intervals and errors over one second count units. Drift counts segments.

[Confidence intervals, error definitions and paired tests](docs/SPX-Align-Bench.md) · [Internal scores as CSV](docs/spx-align-bench.csv)

## Dataset rankings

These local comparisons cover Fast and Pro on the same clips and transcripts. For Balanced, see [SPX Align Bench](#spx-align-bench) and [inference speed](docs/SPEED.md).

![Hit rates for Fast, Pro and the strongest external system on THCHS-30, MELI, AMI and ICSI.](docs/assets/comparisons.png)

<details>
<summary>Compare all ten groups at 80 ms and 20 ms</summary>

### Both endpoints within 80 ms

Bold marks the highest hit rate in each row. Values are percentages.

| Dataset | Clips | Fast | Pro | Best external | Score |
| --- | ---: | ---: | ---: | --- | ---: |
| THCHS-30 / Mandarin reading | 2,495 | 96.95 | **96.98** | Qwen Ultra | 95.50 |
| MELI / All | 276 | 90.91 | **90.95** | Qwen Ultra | 89.61 |
| MELI / Mandarin | 126 | **94.59** | 94.54 | Qwen Ultra | 92.81 |
| MELI / English | 131 | 87.80 | **87.97** | Qwen Ultra | 86.92 |
| MELI / Code-switching | 19 | 83.22 | 83.01 | Nemotron Ultra V2 | **83.66** |
| AMI / English meetings | 106 | 85.59 | **85.67** | Nemotron Ultra V2 | 76.01 |
| ICSI / English meetings | 674 | 82.31 | 82.68 | Nemotron Ultra V2 | **87.31** |
| ICSI / Interruptions | 225 | 79.70 | 80.24 | Nemotron Ultra V2 | **83.90** |
| ICSI / Over 30 s | 224 | 81.27 | 81.60 | Nemotron Ultra V2 | **87.46** |
| ICSI / Monologues | 74 | 86.65 | 87.05 | Cohere | **91.87** |

### Boundary F1 at 20 ms

| Dataset | Clips | Fast | Pro | Best external | Score |
| --- | ---: | ---: | ---: | --- | ---: |
| THCHS-30 / Mandarin reading | 2,495 | 49.84 | 49.95 | Cohere | **54.45** |
| MELI / All | 276 | 72.01 | **72.05** | Nemotron Ultra V2 | 67.44 |
| MELI / Mandarin | 126 | **73.49** | 73.29 | Nemotron Ultra V2 | 70.21 |
| MELI / English | 131 | 71.24 | 71.49 | Cohere Nano | **71.93** |
| MELI / Code-switching | 19 | 64.71 | **65.14** | Nemotron Ultra V2 | 57.63 |
| AMI / English meetings | 106 | **68.95** | 68.78 | Cohere | 65.70 |
| ICSI / English meetings | 674 | 64.64 | 65.45 | Cohere | **67.85** |
| ICSI / Interruptions | 225 | 60.76 | 62.07 | Cohere | **64.93** |
| ICSI / Over 30 s | 224 | 64.34 | 65.15 | Cohere Nano | **67.78** |
| ICSI / Monologues | 74 | 67.81 | 68.70 | Cohere Nano | **72.03** |

</details>

### All configurations by dataset

Expand a dataset to see both rankings. Ranks use unrounded scores, so equal displayed scores can have different ranks.

Some subsets overlap. MELI includes 19 clips with both languages in one sentence. AMI is a regression set.

<details>
<summary>THCHS-30 · Mandarin reading (2,495 clips)</summary>

![THCHS-30 · Mandarin reading ranked by both endpoints within 80 ms](docs/assets/thchs.png)

| 80 ms rank | Configuration | 80 ms ↑ | F1 rank | 20 ms F1 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 1 | **SPX Pro** | **96.98%** | 6 | 49.95 |
| 2 | **SPX Fast** | 96.95% | 7 | 49.84 |
| 3 | Qwen Ultra | 95.50% | 4 | 50.77 |
| 4 | Cohere | 92.35% | 1 | **54.45** |
| 5 | Nemotron Ultra V2 | 92.10% | 3 | 52.57 |
| 6 | Qwen3 ForcedAligner 0.6B | 90.69% | 5 | 49.95 |
| 7 | Cohere Nano | 88.23% | 2 | 53.15 |

</details>

<details>
<summary>MELI · All languages (276 clips)</summary>

![MELI · All languages ranked by both endpoints within 80 ms](docs/assets/meli.png)

| 80 ms rank | Configuration | 80 ms ↑ | F1 rank | 20 ms F1 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 1 | **SPX Pro** | **90.95%** | 1 | **72.05** |
| 2 | **SPX Fast** | 90.91% | 2 | 72.01 |
| 3 | Qwen Ultra | 89.61% | 4 | 64.69 |
| 4 | Nemotron Ultra V2 | 89.34% | 3 | 67.44 |
| 5 | Cohere | 85.79% | 5 | 54.72 |
| 6 | Cohere Nano | 84.85% | 6 | 54.52 |
| 7 | Qwen3 ForcedAligner 0.6B | 78.16% | 7 | 37.70 |

</details>

<details>
<summary>MELI · Mandarin (126 clips)</summary>

![MELI · Mandarin ranked by both endpoints within 80 ms](docs/assets/meli-mandarin.png)

| 80 ms rank | Configuration | 80 ms ↑ | F1 rank | 20 ms F1 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 1 | **SPX Fast** | **94.59%** | 1 | **73.49** |
| 2 | **SPX Pro** | 94.54% | 2 | 73.29 |
| 3 | Qwen Ultra | 92.81% | 4 | 66.87 |
| 4 | Nemotron Ultra V2 | 92.17% | 3 | 70.21 |
| 5 | Cohere | 87.03% | 5 | 41.15 |
| 6 | Cohere Nano | 85.12% | 6 | 40.36 |
| 7 | Qwen3 ForcedAligner 0.6B | 76.25% | 7 | 36.11 |

</details>

<details>
<summary>MELI · English (131 clips)</summary>

![MELI · English ranked by both endpoints within 80 ms](docs/assets/meli-english.png)

| 80 ms rank | Configuration | 80 ms ↑ | F1 rank | 20 ms F1 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 1 | **SPX Pro** | **87.97%** | 3 | 71.49 |
| 2 | **SPX Fast** | 87.80% | 4 | 71.24 |
| 3 | Nemotron Ultra V2 | 86.92% | 5 | 65.55 |
| 3 | Qwen Ultra | 86.92% | 6 | 63.28 |
| 5 | Cohere | 86.17% | 2 | 71.57 |
| 6 | Cohere Nano | 86.15% | 1 | **71.93** |
| 7 | Qwen3 ForcedAligner 0.6B | 81.90% | 7 | 40.11 |

</details>

<details>
<summary>MELI · Code-switching (19 clips)</summary>

![MELI · Code-switching ranked by both endpoints within 80 ms](docs/assets/meli-mixed.png)

| 80 ms rank | Configuration | 80 ms ↑ | F1 rank | 20 ms F1 ↑ |
| ---: | --- | ---: | ---: | ---: |
| 1 | Nemotron Ultra V2 | **83.66%** | 3 | 57.63 |
| 2 | **SPX Fast** | 83.22% | 2 | 64.71 |
| 3 | **SPX Pro** | 83.01% | 1 | **65.14** |
| 4 | Qwen Ultra | 82.79% | 4 | 56.32 |
| 5 | Cohere Nano | 71.02% | 5 | 36.82 |
| 6 | Cohere | 70.81% | 6 | 36.17 |
| 7 | Qwen3 ForcedAligner 0.6B | 63.62% | 7 | 31.03 |

</details>

<details>
<summary>AMI · English meetings (106 clips)</summary>

![AMI · English meetings ranked by both endpoints within 80 ms](docs/assets/ami.png)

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

</details>

<details>
<summary>ICSI · English meetings (674 clips)</summary>

![ICSI · English meetings ranked by both endpoints within 80 ms](docs/assets/icsi.png)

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

</details>

<details>
<summary>ICSI · Interruptions (225 clips)</summary>

![ICSI · Interruptions ranked by both endpoints within 80 ms](docs/assets/icsi-interrupt.png)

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

</details>

<details>
<summary>ICSI · Over 30 seconds (224 clips)</summary>

![ICSI · Over 30 seconds ranked by both endpoints within 80 ms](docs/assets/icsi-long.png)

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

</details>

<details>
<summary>ICSI · Monologues (74 clips)</summary>

![ICSI · Monologues ranked by both endpoints within 80 ms](docs/assets/icsi-monologue.png)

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

</details>

[All tables on one page](docs/BENCHMARKS.md) · [Download all 160 ranked scores](docs/rankings.csv)

## TIMIT and Buckeye

![TIMIT mean boundary F1 on clean and perturbed clips](docs/assets/timit.png)

The local TIMIT score gives equal weight to clean and perturbed boundary F1 at 20 ms. We used these 192 clean clips and 768 variants during model selection.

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

<details>
<summary>TIMIT · All four perturbations</summary>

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

</details>

<details>
<summary>Buckeye · Reconstructed conversational speech</summary>

We reconstructed 4,379 clips from six speakers. These local scores are separate from the official Buckeye evaluation.

| Preset | Clean F1 | Perturbed F1 |
| --- | ---: | ---: |
| SPX Pro | 91.05 | 87.98 |
| SPX Fast | 90.75 | 87.35 |

</details>

[FA-Bench](https://www.olewave.com/en/leaderboard/fa-bench) · December 13, 2026 snapshot · SPX has no official four-task rank.

<details>
<summary>FA-Bench · All four tasks and 22 systems</summary>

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

</details>

[Download TIMIT results](docs/fa-timit.csv)

## Long recordings and difficult audio

<details>
<summary>One-hour recordings · Meetings, Mandarin and mixed speech</summary>

We aligned one continuous hour from each of three ICSI meetings and two one-hour recordings assembled from shorter clips.

| One-hour input | Hours | Preset | 20 ms F1 | 80 ms | Over 1 s |
| --- | ---: | --- | ---: | ---: | ---: |
| ICSI meetings | 3 | Fast | 61.82 | 81.98% | 226 |
| ICSI meetings | 3 | Pro | 62.72 | 82.77% | 216 |
| Mandarin–English compilation | 1 | Fast | 71.32 | 90.90% | 68 |
| Mandarin–English compilation | 1 | Pro | 71.60 | 90.91% | 70 |
| Mandarin compilation | 1 | Fast | 47.10 | 96.78% | 5 |
| Mandarin compilation | 1 | Pro | 47.37 | 96.79% | 5 |

</details>

<details>
<summary>Robustness · Padding, low volume and competing speech</summary>

96 clips per dataset. Modified clips include 420 ms of padding at each end. Low volume reduces gain by 18 dB. The second speaker is 12 dB quieter.

| Dataset | Preset | Original | Padded | Low volume | Second voice | Over 1 s¹ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ICSI | Fast | 83.22% | 83.30% | 83.26% | 73.86% | 85 → 240 |
| ICSI | Pro | 83.39% | 83.58% | 83.66% | 74.37% | 78 → 241 |
| THCHS-30 | Fast | 96.70% | 96.59% | 96.59% | 92.48% | 0 → 0 |
| THCHS-30 | Pro | 96.65% | 96.65% | 96.65% | 92.70% | 0 → 0 |
| MELI | Fast | 91.38% | 91.22% | 91.25% | 85.00% | 30 → 56 |
| MELI | Pro | 91.52% | 91.42% | 91.35% | 85.37% | 30 → 58 |

¹ Units over one second off, original → second voice.

</details>

<details>
<summary>Regression tests · All eight groups</summary>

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

</details>

<details>
<summary>ASR transcripts · Matched words and full-pipeline scores</summary>

Matched scores use only correctly recognized units. The last column includes all reference units, including recognition errors. One English clip was excluded from GLM recognition scoring.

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

</details>

[Full results and external comparisons](docs/BENCHMARKS.md) · [Download the benchmark archive](docs/bench.csv)

## How alignment works

A wav2vec 2.0 encoder tracks changes in the waveform. A second branch matches the transcript to mel features. The two branches predict boundaries on a shared 20 ms timeline. Local prediction heads refine them on a 5 ms grid.

For long recordings, the model first estimates where each passage belongs. It then aligns overlapping 24-second windows, spaced up to 12 seconds apart, and combines their predictions on the original timeline.

## Citation

```bibtex
@misc{surdai2026spxaligner,
  author = {Shuyang Fan and {SurdAI}},
  title  = {{SPX Aligner}: Forced Alignment for Mandarin, English, and Code-Switched Speech},
  year   = {2026},
  url    = {https://huggingface.co/SurdAI/spx-aligner}
}
```
