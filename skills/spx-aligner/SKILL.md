---
name: spx-aligner
description: Align an existing transcript to Mandarin, English or mixed speech locally with SPX Aligner. Use for forced alignment, subtitle timing (SRT/WebVTT), word or character timestamps (JSON/CSV), 有稿打轴、配音稿生成字幕、中英混说对齐、逐字高亮时间轴. Requires audio and the words spoken. Audio-only transcription needs ASR.
---

# SPX Aligner

Use the final recording and a matching script. If either is missing, ask for that input. For a demo, use the bundled model sample. SPX can assign plausible times to the wrong script. Do not infer transcript accuracy from successful alignment.

Keep the recording and text local. Use UTF-8 plain text, retaining punctuation. Exclude timecodes, speaker labels and unspoken directions from a working copy. Preserve the original and flag uncertain edits. For video or unsupported codecs, extract the speech track to a new WAV with FFmpeg if needed. Keep leading silence and account for any track offset when placing cues on a video timeline.

## Prepare once

Resolve `scripts/` relative to this SKILL.md. Run from the user's working directory with absolute script paths. Quote paths containing spaces. Use `python3` where appropriate.

```sh
python scripts/spx.py --check
```

If the runtime or weights are missing, use the following setup. It installs the pinned SPX release into a private environment and downloads [SurdAI's model](https://huggingface.co/SurdAI/spx-aligner) including about 885 MB of weights, plus Python dependencies. It uses uv with Python 3.12 when available, otherwise Python 3.11–3.13 with venv and pip. For an offline task, reuse an installed Python environment and local weights.

```sh
python scripts/setup_spx.py
```

To reuse a model folder containing `model.json`, `weights.safetensors` and `config/`, pass `--model "/path/to/model"` to setup. The helper remembers that path. For a single run, `--model` overrides `SPX_MODEL`, which overrides the saved location. Setup uses `~/.cache/spx-aligner` by default. Set `SPX_SKILL_HOME` consistently to use another location.

## Align and deliver

```sh
python scripts/spx.py voice.wav --text-file script.txt --out captions --formats srt json
python scripts/spx.py --sample --out demo --formats json srt
```

- Choose the requested formats in one call. Use `srt` for general subtitles, `vtt` for web captions, `json` for highlighting or cut points, and `csv` for a timing table. For short supplied text, `--text "Meet me at the station."` can replace `--text-file`.
- `--out` is a prefix without extension. Use a fresh prefix if files exist. Defaults are `--language auto --quality fast --device cpu`. Use `mixed` for explicit code-switching, `zh` or `en` for a single language. Other options include `--quality balanced`, `--quality pro` and `--device cuda`.
- Verify the output files and compare the first and last spoken units or cues with the script. JSON `words[].start` and `end` are seconds. Chinese characters and English words get separate intervals. Subtitle cues group them by pauses and length. SPX-M06 should have 11 intervals, including “design” and “review”.
- Return links to the files, interval or cue counts as appropriate, and any mismatch you found. For exact cuts, recommend spot-checking the audio around pauses and repeated phrases. Avoid printing the whole transcript.

For a batch of paired files, use the Python and model paths from `--check` with the native CLI. Each JSONL line contains `audio` (relative to the manifest), `text`, and optionally `id` and `language`. Use `--batch-size 1` for single-file behavior. Larger batches may shift boundaries.

```sh
"/path/to/python" -m spxalign --model "/path/to/model" --jsonl jobs.jsonl --device cpu --batch-size 1 --out aligned.jsonl
```
