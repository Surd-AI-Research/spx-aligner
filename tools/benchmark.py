"""Measure warm alignment throughput on a sample or a JSONL manifest.

Example after installing the wheel
    python tools/benchmark.py tasks.jsonl --batch-size 1 8 --passes 6
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
from time import perf_counter_ns

import numpy as np
import soundfile as sf
import torch
from spxalign import (
    PRESETS,
    SAMPLE_FILE,
    SAMPLE_TEXT,
    ForcedAligner,
    __version__,
    normalize_quality,
)
from spxalign.model import audio16k


def manifest_rows(path):
    with path.open(encoding="utf-8-sig") as src:
        for line in src:
            if line.strip():
                item = json.loads(line)
                yield (
                    path.parent / item["audio"],
                    item["text"],
                    item.get("language", "auto"),
                )


def audio_set(rows, max_seconds):
    data = []
    digest = hashlib.sha256()
    seconds = 0.0
    for filename, text, language in rows:
        if seconds + sf.info(filename).duration > max_seconds:
            raise ValueError(
                "Input exceeds the configured memory budget. Reduce the manifest or increase --max-seconds."
            )
        wav = audio16k(filename)
        digest.update(len(wav).to_bytes(8, "little"))
        digest.update(wav.tobytes())
        digest.update(json.dumps([text, language], ensure_ascii=False).encode())
        data.append(((wav, 16000), text, language))
        seconds += len(wav) / 16000
    if not data:
        raise ValueError("Expected a non-empty JSONL manifest")
    return data, seconds, digest.hexdigest()


@torch.inference_mode()
def timing(engine, data, seconds, b, passes, seed):
    batches = [data[i : i + b] for i in range(0, len(data), b)]
    use_gpu = engine.device.type == "cuda"

    def run(group):
        signals, texts, langs = zip(*group)
        if use_gpu:
            torch.cuda.synchronize(engine.device)
        start = perf_counter_ns()
        result = engine.align_batch(signals, texts, langs, batch_size=b)
        if use_gpu:
            torch.cuda.synchronize(engine.device)
        dt = (perf_counter_ns() - start) * 1e-6
        if len(result) != len(group):
            raise RuntimeError("Missing recording output")
        h = hashlib.sha256()
        count = 0
        for row in result:
            v = np.array([(t["start"], t["end"]) for t in row["words"]], dtype="<f8")
            if (
                not v.size
                or not np.isfinite(v).all()
                or (np.diff(v.ravel()) < -1e-5).any()
            ):
                raise RuntimeError("Invalid alignment")
            h.update(len(v).to_bytes(8, "little"))
            h.update(v.tobytes())
            count += len(v)
        return dt, h.digest(), count

    warm = list(range(len(batches)))
    random.Random(seed - 1).shuffle(warm)
    first = [None] * len(batches)
    for k in warm:
        first[k] = run(batches[k])
    elapsed = []
    speed = []
    if use_gpu:
        torch.cuda.reset_peak_memory_stats(engine.device)
    for epoch in range(passes):
        order = list(range(len(batches)))
        random.Random(seed + epoch).shuffle(order)
        trial = []
        for k in order:
            dt, sha, count = run(batches[k])
            if (sha, count) != first[k][1:]:
                raise RuntimeError(
                    f"Timestamp difference in repeated identical request {k}"
                )
            trial.append(dt)
        elapsed.extend(trial)
        speed.append(1000 * seconds / sum(trial))
    return dict(
        batch=b,
        requests=len(batches),
        passes=passes,
        units=sum(r[2] for r in first),
        realtime_x=round(statistics.median(speed), 3),
        speeds=[round(t, 3) for t in speed],
        request_p50_ms=round(float(np.median(elapsed)), 3),
        request_p95_ms=round(float(np.percentile(elapsed, 95)), 3),
        allocated_GiB=round(torch.cuda.max_memory_allocated(engine.device) / 2**30, 3)
        if use_gpu
        else None,
        output_sha256=hashlib.sha256(b"".join(x[1] for x in first)).hexdigest(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("manifest", nargs="?", type=Path, help="Input JSONL file")
    source.add_argument(
        "--sample",
        action="store_true",
        help="Use the mixed-language example included with the model",
    )
    p.add_argument("--model", type=Path, default=os.getenv("SPX_MODEL"))
    p.add_argument("--device", default="auto")
    p.add_argument("--quality", type=normalize_quality, choices=PRESETS, default="fast")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--passes", type=int, default=4)
    p.add_argument("--batch-size", type=int, nargs="+", default=None)
    p.add_argument("--max-seconds", type=float, default=1800.0)
    p.add_argument("--seed", type=int, default=828105)
    args = p.parse_args()
    if args.batch_size is None:
        args.batch_size = [1] if args.sample else [1, 8]
    if args.model is None:
        p.error("Set SPX_MODEL or provide --model")
    if (
        min(args.passes, args.threads, *args.batch_size) < 1
        or max(args.batch_size) > 32
    ):
        p.error("Check passes, threads and batch sizes")
    torch.set_num_threads(args.threads)
    if args.sample:
        rows = [(args.model / "examples" / SAMPLE_FILE, SAMPLE_TEXT, "mixed")]
    else:
        rows = manifest_rows(args.manifest)
    try:
        data, seconds, digest = audio_set(rows, args.max_seconds)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        p.error(str(exc))
    # A single clip cannot establish throughput at batch size eight.
    args.batch_size = sorted({min(b, len(data)) for b in args.batch_size})
    engine = ForcedAligner(args.model, device=args.device, quality=args.quality)
    name = (
        torch.cuda.get_device_name(engine.device)
        if engine.device.type == "cuda"
        else "CPU"
    )
    scores = [
        timing(engine, data, seconds, b, args.passes, args.seed)
        for b in args.batch_size
    ]
    print(
        json.dumps(
            dict(
                version=__version__,
                checkpoint=engine.meta["sha256"],
                hardware=name,
                threads=args.threads,
                torch=str(torch.__version__),
                python=platform.python_version(),
                quality=args.quality,
                clips=len(data),
                seconds=round(seconds, 6),
                input_sha256=digest,
                seed=args.seed,
                measurement="warm, predecoded mono 16 kHz in memory",
                runs=scores,
            ),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
