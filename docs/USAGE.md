# SPX Aligner usage guide

[Quick start](../README.md#quick-start) · [Benchmark results](BENCHMARKS.md) · [Inference speed](SPEED.md)

Set `SPX_MODEL` to the directory containing `model.json` and `weights.safetensors`. Use `fast` for a single pass, `balanced` to combine three passes, or `pro` for learned fusion.

## Align the sample

```bash
spxalign --check
spxalign "$SPX_MODEL/examples/SPX-M06.wav" --text "明天的 design review，改到下午三点。" --quality balanced --format srt
spxalign-demo
```

Open the URL printed by `spxalign-demo`, select **SPX-M06** and start alignment. Click a character or word to play its audio. Supply the words as spoken and omit event labels such as `[laugh]`. The aligner can assign timestamps even if the transcript is wrong.

## Export subtitles

```bash
spxalign meeting.wav --text-file meeting.txt --format vtt --out meeting.vtt
```

Use `srt` or `vtt` for subtitles and `csv` for word timings. The default JSON output also includes the original transcript in `text`. Subtitle export preserves punctuation, including decimal points and currency symbols. It collapses repeated whitespace and breaks cues at pauses or length limits. Output paths must be new.

## Batch processing

```bash
spxalign --jsonl tasks.jsonl --batch-size 8 --bucket-size 96 --out aligned.jsonl
```

Use `--bucket-size` to group similar recordings within a block of up to 1,024 rows. The longest recording in each group is at most 1.5 times the length of the shortest. Output stays in input order.

Short clips use their own audio boundaries. English clips use a zero reference proportional to their own length in the normalization statistics, independent of other recordings in the batch. It does not extend the audio or change the time scale.

A long pause can split a repeated phrase or stretch a word across a gap. For these cases, the aligner can check the recording again. It updates only the disputed words if the surrounding timestamps agree within 80 ms. The updated words and their review scores come from the same pass. The JSON field `details.batch_retry` is true when a correction is applied.

For repeatable cuts, set `--batch-size 1`, omit `--bucket-size` and keep the device, precision and software fixed. In Python, `align_batch(..., batch_size=1)` uses the same window grouping as `align()`. For long recordings, use `ForcedAligner(model, window_batch_size=1)` to reduce memory. The default is four windows. Changing this setting can shift boundaries.

[Earlier batch-order measurements](metrics/queue-runs.csv) predate the current pause checks.

## Parallel processing and review

Each worker loads a complete model on the same visible GPU. Start with two workers and check available memory before increasing the count.

```bash
python tools/parallel_align.py --jsonl tasks.jsonl --workers 2 --batch-size 1 --threads 2 --quality fast --review --out scored.jsonl --stats
python tools/review_queue.py scored.jsonl --percent 10 --out listen.jsonl
```

The queue selects the highest `asr_review_score` values for transcript review. For boundary review, add `--metric review_score`. Each entry includes the input ID, one-based line number, zero-based word index, timestamps and score. Words omitted from the transcript have no interval to review.

## Extended silence

For recordings with several minutes of digital silence, see [long recordings and pauses](LONG_AUDIO.md). The optional tool skips the middle of long silent intervals during inference and restores timestamps to the original timeline.
