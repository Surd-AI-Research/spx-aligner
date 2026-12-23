"""Align one file with very long pauses, preserving times on the original audio.

Default: only exact digital silence lasting at least 120 seconds, preserving
at least 0.8 s at each end. The original media is never edited.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Pause:
    start: int
    stop: int


def gaps(x, quiet=False):
    """Report only the removed interior of >=120 s runs of 40 ms silent frames."""
    if x.ndim != 1 or x.dtype != np.float32:
        raise ValueError("Expected mono 16 kHz float32 audio")
    block = 640
    m = len(x) // block
    if m < 3000:
        return []
    # Bounded memory even on very long signals. An isolated nonzero sample breaks a run.
    peaks = np.empty(m, dtype=np.float32)
    for j in range(0, m, 2048):
        k = min(m, j + 2048)
        peaks[j:k] = np.abs(x[j * block : k * block].reshape(-1, block)).max(axis=1)
    if not np.isfinite(peaks).all() or peaks.max() == 0:
        return []
    limit = (
        min(10 ** (-64 / 20), float(peaks.max()) * 10 ** (-44 / 20)) if quiet else 0.0
    )
    silent = peaks <= limit
    edges = np.flatnonzero(np.diff(np.r_[False, silent, False]))
    return [
        Pause((int(a) + 20) * block, (int(b) - 20) * block)
        for a, b in edges.reshape(-1, 2)
        if b - a >= 3000
    ]


def compress(x, pauses):
    if not pauses:
        return x
    parts = []
    prev = 0
    for p in pauses:
        if not prev < p.start < p.stop < len(x):
            raise ValueError("Invalid pause boundaries")
        parts.append(x[prev : p.start])
        prev = p.stop
    parts.append(x[prev:])
    return np.concatenate(parts)


def restore(result, pauses, length):
    if not pauses:
        return result
    if any(
        p.stop <= p.start or p.start <= 0 or p.stop >= length for p in pauses
    ) or any(a.stop >= b.start for a, b in zip(pauses, pauses[1:])):
        raise ValueError("Invalid pause map")
    if (
        abs(
            result["seconds"]
            - (length - sum(p.stop - p.start for p in pauses)) / 16000.0
        )
        > 0.00001
    ):
        raise ValueError("Mismatched recording duration")
    removed = np.asarray([p.stop - p.start for p in pauses], dtype=np.int64)
    roll = np.r_[0, np.cumsum(removed)]
    split = (np.asarray([p.start for p in pauses]) - roll[:-1]) / 16000.0
    t = np.asarray([(word["start"], word["end"]) for word in result["words"]])
    left = np.searchsorted(split, t[:, 0], side="right")
    right = np.searchsorted(split, t[:, 1], side="left")
    if not (right == left).all():
        raise ValueError(
            "A word crosses a removed interval. Inspect the original audio"
        )
    lifted = np.round(t + (roll[left] / 16000.0)[:, None], 5)
    if not (
        np.isfinite(lifted).all()
        and (np.diff(lifted.ravel()) >= -0.00001).all()
        and (lifted[:, 1] > lifted[:, 0]).all()
        and lifted[0, 0] >= 0
        and lifted[-1, 1] <= length / 16000.0 + 0.00001
    ):
        raise ValueError("Invalid restored timestamps")
    pairs = [
        dict(word, start=float(a), end=float(b))
        for word, (a, b) in zip(result["words"], lifted, strict=True)
    ]
    meta = dict(result["details"])
    meta.update(
        seconds=length / 16000.0,
        inference_seconds=result["seconds"],
        removed_pauses=[
            dict(start=p.start / 16000.0, end=p.stop / 16000.0) for p in pauses
        ],
    )
    return dict(result, seconds=length / 16000.0, words=pairs, details=meta)


def align_recording(aligner, x, transcript, *, language="auto", quiet=False):
    p = gaps(x, quiet)
    z = compress(x, p)
    y = aligner.align((z, 16000), transcript, language)
    data = restore(y, p, len(x))
    if p:
        data["details"]["pause_policy"] = "quiet" if quiet else "digital"
    return data


def main():
    import argparse
    import os
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    if (root / "src/spxalign/__init__.py").is_file():
        sys.path.insert(0, str(root / "src"))
    from spxalign import ForcedAligner, PRESETS, __version__, normalize_quality
    from spxalign.__main__ import _output, _write
    from spxalign.model import audio16k
    from spxalign.export import word_csv, subtitles
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    text = parser.add_mutually_exclusive_group(required=True)
    text.add_argument("--text")
    text.add_argument("--text-file", type=Path)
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
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument(
        "--quality", type=normalize_quality, choices=PRESETS, default="fast"
    )
    parser.add_argument("--profile", choices=("general", "phone"), default="general")
    parser.add_argument(
        "--language", choices=("auto", "en", "zh", "mixed"), default="auto"
    )
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--format", choices=("json", "srt", "vtt", "csv"), default="json"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Opt in to removing very quiet audio. May discard faint speech. Inspect the JSON report.",
    )
    args = parser.parse_args()
    if args.model is None:
        parser.error("Set --model or SPX_MODEL")
    if args.threads < 1:
        parser.error("Choose a positive number of threads")
    if args.quiet:
        print(
            "Quiet mode may skip faint speech. Inspect the removed intervals against the original recording.",
            file=sys.stderr,
        )
    try:
        with _output(args.out) as target:
            torch.set_num_threads(args.threads)
            txt = (
                args.text_file.read_text(encoding="utf-8-sig")
                if args.text_file
                else args.text
            )
            x = audio16k(args.audio)
            model = ForcedAligner(
                args.model,
                device=args.device,
                quality=args.quality,
                profile=args.profile,
                review=args.review,
            )
            y = align_recording(model, x, txt, language=args.language, quiet=args.quiet)
            y.update(
                model=model.meta["version"], runtime=__version__, quality=args.quality
            )
            removed = y["details"].get("removed_pauses", [])
            print(
                f"Skipped {len(removed)} pause interiors, {sum(g['end'] - g['start'] for g in removed):.3f} s. Output uses original time.",
                file=sys.stderr,
            )
            if args.format == "json":
                _write(target, y)
            else:
                target.write(
                    word_csv(y) if args.format == "csv" else subtitles(y, args.format)
                )
    except (
        ValueError,
        OSError,
        RuntimeError,
        AssertionError,
        KeyError,
        TypeError,
    ) as exc:
        parser.exit(2, "align_pauses: " + (str(exc) or type(exc).__name__) + "\n")


if __name__ == "__main__":
    main()
