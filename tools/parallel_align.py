"""Offline JSONL with fixed input groups in independent bounded workers.

Each worker loads a complete model. Use on long manifests with enough memory.
Keep the machine, input files, precision, software and device fixed to compare
outputs. No waveforms are transferred between processes.
"""

from __future__ import annotations

from collections import deque
import argparse
import contextlib
import json
import time
import os
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import sys


def _process(conn, model_dir, quality, threads, cap, profile, review, device):
    try:
        import torch
        from spxalign import ForcedAligner, __version__

        torch.set_num_threads(threads)
        if cap and device == "cuda":
            torch.cuda.set_per_process_memory_fraction(cap)
        aligner = ForcedAligner(
            model_dir, device=device, quality=quality, profile=profile, review=review
        )
        if __version__ != aligner.meta["version"]:
            raise RuntimeError("Use matching runtime and model versions")
        conn.send(("OK", os.getpid()))
        from spxalign.__main__ import _align_rows

        while True:
            task = conn.recv()
            if task is None:
                break
            _, batch_size, batch = task
            data = _align_rows(aligner, batch, batch_size, False)
            results = [
                dict(
                    id=key,
                    **d,
                    model=aligner.meta["version"],
                    runtime=__version__,
                    quality=quality,
                )
                for key, d in data
            ]
            conn.send(("OK", results))
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass
    except Exception as exc:
        with contextlib.suppress(Exception):
            conn.send(("ERR", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


def _receive(c, label):
    try:
        status, response = c.recv()
    except (OSError, EOFError):
        raise RuntimeError(f"{label}: worker exited without a response") from None
    if status != "OK":
        raise RuntimeError(f"{label}: {response}")
    return response


class StreamPool:
    def __init__(
        self,
        model_dir,
        quality="fast",
        threads=2,
        cap=None,
        profile="general",
        review=False,
        device="cuda",
    ):
        self.ctx = mp.get_context("spawn")
        self.options = (model_dir, quality, threads, cap, profile, review, device)
        self.channels = []
        self.workers = []

    def start(self, count):
        if not 1 <= count <= 4 or self.channels:
            raise ValueError("Choose one to four workers in a new pool")
        try:
            for _ in range(count):
                self._start()
            return [_receive(c, "Setup") for c in self.channels]
        except BaseException:
            self.close()
            raise

    def _start(self):
        a, b = self.ctx.Pipe()
        p = self.ctx.Process(target=_process, args=(b, *self.options), daemon=True)
        try:
            p.start()
        except BaseException:
            a.close()
            raise
        finally:
            b.close()
        self.workers.append(p)
        self.channels.append(a)

    def close(self):
        for c in self.channels:
            with contextlib.suppress(OSError):
                c.send(None)
            c.close()
        for p in self.workers:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
                p.join(timeout=3)
            if p.is_alive():
                p.kill()
                p.join()
            p.close()
        self.workers.clear()
        self.channels.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def ordered(self, rows, workers=None):
        """Return rows in original file order. Keep at most 6 groups per worker outstanding."""
        limit = workers if workers is not None else len(self.channels)
        if not 1 <= limit <= len(self.channels):
            raise ValueError("No available worker for that request")
        rows = iter(rows)
        idle = deque(self.channels[:limit])
        pending = {}
        output = {}
        next_item = 0
        dispatched = 0
        done = False
        while True:
            while not done and idle and dispatched < next_item + 6 * limit:
                row = next(rows, None)
                if row is None:
                    done = True
                    break
                channel = idle.popleft()
                channel.send(row)
                pending[channel] = dispatched, row[0]
                dispatched += 1
            if not pending:
                return
            for channel in wait(pending):
                pos, number = pending.pop(channel)
                output[pos] = _receive(channel, f"JSONL line {number}")
                idle.append(channel)
            while next_item in output:
                yield output.pop(next_item)
                next_item += 1


def tasks(path, language, size):
    """Preserve every consecutive group, including the last partial one."""
    from spxalign.__main__ import _batches

    for group in _batches(path, size, language):
        yield (group[0][0], size, group)


def deliver(pool, work, workers=None):
    for group in pool.ordered(work, workers):
        yield from group


def main():
    root = Path(__file__).resolve().parent.parent
    if (root / "src/spxalign/__init__.py").is_file():
        sys.path.insert(0, str(root / "src"))
    from spxalign import PRESETS, normalize_quality

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jsonl", required=True, type=Path, help="One JSON object per line"
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=os.getenv("SPX_MODEL")
        or next(
            (
                root / folder
                for folder in ("spx-model", "weights")
                if (root / folder / "model.json").is_file()
            ),
            None,
        ),
    )
    parser.add_argument(
        "--out", type=Path, help="New file. Defaults to standard output"
    )
    parser.add_argument(
        "--workers",
        type=int,
        choices=range(1, 5),
        default=2,
        help="Full model copies, default two",
    )
    parser.add_argument("--threads", type=int, default=2, help="CPU threads per copy")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--quality", type=normalize_quality, choices=PRESETS, default="fast"
    )
    parser.add_argument(
        "--language", choices=["auto", "en", "zh", "mixed"], default="auto"
    )
    parser.add_argument("--profile", choices=["general", "phone"], default="general")
    parser.add_argument("--review", action="store_true")
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Write throughput including setup to stderr",
    )
    parser.add_argument(
        "--gpu-fraction",
        type=float,
        help="Optional PyTorch memory fraction for each worker",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        choices=range(1, 9),
        default=1,
        help="Fixed consecutive group size per worker. Changing it can move timestamps.",
    )
    args = parser.parse_args()
    if args.batch_size > 1:
        print(
            "Fixed group size is active. Keep group membership unchanged for comparison.",
            file=sys.stderr,
        )
    if args.threads < 1:
        parser.error("Need at least one thread per worker")
    if not args.model:
        parser.error("Supply --model or set SPX_MODEL")
    if args.gpu_fraction is not None and (
        args.device != "cuda" or not 0 < args.gpu_fraction <= 1
    ):
        parser.error("--gpu-fraction must be in (0,1] and requires CUDA")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    from spxalign.__main__ import _output, _write
    from itertools import chain

    begin = time.perf_counter()
    try:
        seen = 0
        audio_seconds = 0.0
        with _output(args.out) as out:
            rows = tasks(args.jsonl, args.language, args.batch_size)
            head = next(rows, None)
            if head is None:
                raise ValueError("Empty JSONL input")
            with StreamPool(
                args.model,
                args.quality,
                args.threads,
                args.gpu_fraction,
                args.profile,
                args.review,
                args.device,
            ) as pool:
                pool.start(args.workers)
                ready = time.perf_counter()
                for item in deliver(pool, chain((head,), rows)):
                    _write(out, item)
                    if not seen:
                        first = time.perf_counter()
                    seen += 1
                    audio_seconds += item["seconds"]
                complete = time.perf_counter()
        elapsed = time.perf_counter() - begin
        if args.stats:
            print(
                json.dumps(
                    dict(
                        workers=args.workers,
                        batch_size=args.batch_size,
                        quality=args.quality,
                        device=args.device,
                        clips=seen,
                        audio_s=round(audio_seconds, 4),
                        load_s=round(ready - begin, 4),
                        first_output_s=round(first - begin, 4),
                        processing_s=round(complete - ready, 4),
                        total_s=round(elapsed, 4),
                        rtfx_including_load=round(audio_seconds / elapsed, 3),
                    )
                ),
                file=sys.stderr,
            )
    except (
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        TypeError,
        AssertionError,
    ) as exc:
        parser.exit(2, "parallel_align: " + (str(exc) or type(exc).__name__) + "\n")
    except KeyboardInterrupt:
        parser.exit(130, "parallel_align: interrupted\n")


if __name__ == "__main__":
    main()
