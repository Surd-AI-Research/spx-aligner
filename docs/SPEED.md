# SPX Aligner · Inference speed

[Model card](../README.md) · [Full benchmarks](BENCHMARKS.md)

## Throughput

These measurements predate the changes to per-clip normalization and pause handling. Timing depends on clip length, grouping and the number of recordings checked again.

**Throughput** is the number of audio seconds processed per second. The warm test excludes model loading and file reads.

We used one worker on a shared RTX 4090 with two CPU threads. Each preset ran on the same 96 predecoded clips, with 24 each for Mandarin, English, mixed speech and meetings. The table reports the median of six timed GPU passes after warm-up and four timed CPU passes.

| Hardware | Preset | Batch 1 | Batch 8 |
| --- | --- | ---: | ---: |
| RTX 4090 | Fast | 357.36× | 583.69× |
| RTX 4090 | Balanced | 109.43× | 174.19× |
| RTX 4090 | Pro | 71.04× | 113.87× |
| i9-14900K, 5 threads | Fast | 13.93× | — |

<details>
<summary>Warm throughput, latency and GPU memory on three hosts</summary>

Latency per batch. Memory shows peak PyTorch GPU allocation.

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

</details>

[RTX 4090 B measurements](metrics/speed-secondary.csv) · [CPU measurements](metrics/speed-cpu.csv)

## End-to-end throughput

**Fast reached 631.48×** with three workers and batches of eight on one RTX 4090. The two runs took 78.114 and 78.064 seconds to process 49,311.622 seconds of audio (4,582 clips). This test includes startup, RAM disk reads and JSON output. The table reports median throughput for each configuration.

<details>
<summary>All end-to-end runs · Process count, batch size and input order</summary>

4090-A and 4090-B are separate RTX 4090 hosts. 4080S denotes an RTX 4080 SUPER. Each row uses one GPU.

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

</details>

## One-hour recordings · RTX 4080 SUPER

Each ICSI input is a continuous hour from a different meeting. The other two inputs combine shorter recordings into one hour each.

| One-hour input | Hours | Preset | 20 ms F1 | 80 ms | Over 1 s | Speed |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| ICSI meetings | 3 | Fast | 61.82 | 81.98% | 226 | 100.60× |
| ICSI meetings | 3 | Pro | 62.72 | 82.77% | 216 | 25.79× |
| Mandarin–English compilation | 1 | Fast | 71.32 | 90.90% | 68 | 145.00× |
| Mandarin–English compilation | 1 | Pro | 71.60 | 90.91% | 70 | 43.88× |
| Mandarin compilation | 1 | Fast | 47.10 | 96.78% | 5 | 153.63× |
| Mandarin compilation | 1 | Pro | 47.37 | 96.79% | 5 | 68.17× |

## Reproduce the measurements

[96-clip fingerprints](evaluation/cohort.csv) · [Warm timings](evaluation/timings.csv) · [End-to-end runs](evaluation/end-to-end.csv) · [Recompute results](evaluation/reproduce.py)

Run `python docs/evaluation/reproduce.py` from the repository root to recalculate the warm RTX 4090 A results and the end-to-end table. Warm timings exclude the warm-up pass. Each request lists the peak allocation for its pass. Each clip fingerprint hashes mono 16 kHz little-endian float32 samples followed by the UTF-8 transcript.

### Try the bundled sample

After the [quick start](../README.md#quick-start), run this short CPU check from the repository root. The benchmark converts the audio to mono 16 kHz before timing.

```bash
python tools/benchmark.py --sample --device cpu --quality balanced --batch-size 1 --passes 1
```

### Benchmark your own audio

Create `tasks.jsonl` with one object per line. Each object needs `audio` and `text`. Paths are relative to the manifest. The optional `language` defaults to `auto`.

```json
{"audio":"sample.wav","text":"明天的 design review，改到下午三点。","language":"mixed"}
```

```bash
for preset in fast balanced pro; do
  python tools/benchmark.py tasks.jsonl --quality "$preset" --device cuda --threads 2 --batch-size 1 8 --passes 6 --seed 828105
done
```

The benchmark preloads audio, preserves batch membership and shuffles request order. Use a representative set of recordings to compare speed. Device load and software versions can affect the results.
