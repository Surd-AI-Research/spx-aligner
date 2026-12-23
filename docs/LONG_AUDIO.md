# Long recordings and pauses

[Usage guide](USAGE.md) · [Benchmark results](BENCHMARKS.md)

Start with the standard aligner. If the recording contains several minutes of silence, try the pause tool and compare the results. It preserves the original audio and maps every timestamp back to the original recording.

```bash
python tools/align_pauses.py input.wav --text-file transcript.txt --review --out restored.json
python tools/align_pauses.py input.wav --text-file transcript.txt --format srt --out restored.srt
```

The tool supports Fast, Balanced and Pro. It checks 40 ms frames of mono 16 kHz audio and skips the interior of digital silence lasting at least 120 seconds. At least 0.8 seconds remain at each end. A word spanning a removed interval causes an error. In that case, check the transcript and run the standard aligner.

Inspect `details.removed_pauses` and `details.inference_seconds` in the JSON output when a pause was removed. The optional `--quiet` flag also accepts frames whose peaks are at or below both −64 dBFS and 44 dB below the recording peak. Listen to the skipped intervals because faint speech can fall below these thresholds.

## Controlled pause tests

The coarse search considers a limited region around the expected position of each word. A long pause can move the right passage outside that region. Removing the middle of the pause reduces the distance the search must cover.

We tested Fast on minutes 20–25 of the five recordings below. Each condition used the same 3,816 reference units. Earlier development used the first five minutes of the same recordings. We inserted pauses between reference words and shifted the reference timestamps accordingly.

Each cell compares standard Fast with Fast using the pause tool.

| Condition | 20 ms F1 | 80 ms hit rate (%) | Units over 1 s | Time (s) |
| --- | ---: | ---: | ---: | ---: |
| Original | 61.48 → 61.48 | 85.17 → 85.17 | 12 → 12 | 10.85 → 10.72 |
| 15 s of silence | 61.74 → 61.74 | 85.06 → 85.06 | 11 → 11 | 10.99 → 11.21 |
| 6 min near the start | 39.60 → 61.79 | 54.90 → 85.01 | 1,359 → 12 | 12.63 → 11.23 |
| 6 min near the end | 38.97 → 61.99 | 54.90 → 84.83 | 1,340 → 11 | 12.19 → 11.10 |
| Two pauses of 4 and 3 min | 61.52 → 61.84 | 85.25 → 84.77 | 14 → 12 | 12.26 → 11.04 |
| 225 s at the start | 61.40 → 61.64 | 84.88 → 85.14 | 12 → 14 | 11.99 → 11.11 |
| 225 s at the end | 61.74 → 62.42 | 84.67 → 84.98 | 12 → 11 | 12.10 → 11.25 |
| 6 min of low noise with `--quiet` | 39.94 → 61.71 | 55.61 → 84.98 | 1,338 → 13 | 15.44 → 10.97 |

The tool recovered most of the lost accuracy after a single six-minute pause. With two pauses, the 80 ms hit rate fell by 0.48 percentage points. The low-noise test used white noise at about −82 dBFS. Each condition ran once on a warm RTX 4090 with review enabled and decoded audio in memory.

[Summary](metrics/silence-summary.csv) · [80 trials](metrics/silence-trials.csv)

## One-hour recordings

| Input | Preset | Units | 20 ms F1 | 80 ms hit rate | Over 1 s | Minutes with drift | Time (s) | Speed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ICSI meetings | Fast | 30,737 | 61.82 | 81.98% | 226 | 0 | 107.4 | 100.6× |
| ICSI meetings | Pro | 30,737 | 62.72 | 82.77% | 216 | 0 | 418.8 | 25.8× |
| Mandarin compilation | Fast | 7,079 | 47.10 | 96.78% | 5 | 0 | 23.4 | 153.6× |
| Mandarin compilation | Pro | 7,079 | 47.37 | 96.79% | 5 | 0 | 52.8 | 68.2× |
| Mandarin–English compilation | Fast | 7,679 | 71.32 | 90.90% | 68 | 0 | 24.8 | 145.0× |
| Mandarin–English compilation | Pro | 7,679 | 71.60 | 90.91% | 70 | 0 | 82.0 | 43.9× |

- We used the middle hour of each of three ICSI meetings. The audio retained all speakers. We ordered valid single-word NXT intervals by onset and kept the earlier word in an overlap. This excluded 1,831, 429 and 1,301 overlapping words respectively. Those voices are still audible.
- We joined 359 THCHS-30 clips for Mandarin. The MELI compilation used 116 English, 106 Mandarin and 18 code-switching clips. Gaps lasted about 0.22–1.4 seconds, with a 3.5-second pause every 24 clips. We kept complete words within the first hour.
- Metrics are weighted by reference units. A minute has drift if at least four units and at least half of its units have midpoint errors over one second in the same direction. [SPX Align Bench](SPX-Align-Bench.md) uses segments instead of minutes.
- We processed one recording at a time on an RTX 4080 SUPER with two CPU threads, automatic precision and review enabled. Each one-hour recording used 299 local windows. Timings exclude loading and file reads. The browser demo accepts recordings up to one hour.
- We compared Fast on each complete recording with the same final 30 minutes aligned separately. The difference in 80 ms hit rate was under 0.22 percentage points on each input.

[Summary](metrics/long-aggregate.csv) · [Fast by duration](metrics/long-fast.csv) · [Pro](metrics/long-pro.csv) · [Final 30 minutes](metrics/long-last30.csv)
