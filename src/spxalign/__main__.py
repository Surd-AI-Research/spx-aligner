"""Simple offline CLI. Explicit paths, non-destructive outputs, bounded batches."""

from __future__ import annotations
import argparse
import json
import os
import tempfile
import sys
from contextlib import contextmanager
from pathlib import Path

from . import PRESETS, __version__, normalize_quality
from .integrity import check_model


def _positive(x):
    n = int(x)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser():
    p = argparse.ArgumentParser(
        prog="spxalign",
        description="Align Mandarin, English or mixed speech to a transcript",
    )
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument(
        "audio", nargs="?", type=Path, help="Audio file readable by libsndfile"
    )
    p.add_argument(
        "--model",
        type=Path,
        default=os.environ.get("SPX_MODEL"),
        help="Local model directory, or set SPX_MODEL",
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--text-file", type=Path, help="UTF-8 text file")
    source.add_argument(
        "--jsonl",
        type=Path,
        help="One object per line with audio and text. Optional id and language.",
    )
    source.add_argument(
        "--check",
        action="store_true",
        help="Validate the local weights and config without GPU initialization",
    )
    p.add_argument("--language", choices=("auto", "zh", "en", "mixed"), default="auto")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    p.add_argument("--quality", type=normalize_quality, choices=PRESETS, default="fast")
    p.add_argument(
        "--precision", choices=("auto", "fp32", "bf16", "fp16"), default="auto"
    )
    p.add_argument("--profile", choices=("general", "phone"), default="general")
    p.add_argument(
        "--review",
        action="store_true",
        help="Add optional short-form Fast review scores",
    )
    p.add_argument(
        "--format",
        choices=("json", "srt", "vtt", "csv"),
        default="json",
        help="Single-clip output format. Batch output is always JSONL",
    )
    p.add_argument(
        "--batch-size",
        type=_positive,
        default=8,
        help="Maximum JSONL batch size, 1 to 32. Use 1 to reproduce one-file calls",
    )
    p.add_argument(
        "--bucket-size",
        type=_positive,
        default=None,
        metavar="N",
        help="Opt-in JSONL lookahead (up to 1024 rows). Group by language and duration within each block. Changes batch composition and may affect timestamps",
    )
    p.add_argument("--threads", type=_positive, default=4)
    p.add_argument(
        "--out", type=Path, help="New output file. The default is standard output"
    )
    return p


@contextmanager
def _output(path):
    if path is None:
        yield sys.stdout
        return
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to replace existing output {path}")
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, prefix=".spx-"
    ) as out:
        name = Path(out.name)
        try:
            yield out
            out.flush()
            os.fsync(out.fileno())
            out.close()
            # Atomic publication without overwriting a concurrent writer.
            os.link(name, path)
        finally:
            name.unlink(missing_ok=True)


def _write(out, obj):
    out.write(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    )


def _batches(path, batch_size, lang):
    items = []
    with path.open(encoding="utf-8-sig") as src:
        for i, line in enumerate(src, 1):
            if not line.strip():
                continue
            try:
                v = json.loads(line)
                if not isinstance(v, dict) or not all(
                    isinstance(v.get(k), str) and v[k].strip()
                    for k in ("text", "audio")
                ):
                    raise ValueError("expected audio and text strings")
                if not isinstance(v.get("id", i), (str, int)) or isinstance(
                    v.get("id", i), bool
                ):
                    raise ValueError("id must be a string or an integer")
                if v.get("language", lang) not in ("auto", "zh", "en", "mixed"):
                    raise ValueError("invalid language")
            except ValueError as exc:
                raise ValueError(f"JSONL line {i}: {exc}") from exc
            items.append(
                (
                    i,
                    v.get("id", i),
                    path.parent / v["audio"],
                    v["text"],
                    v.get("language", lang),
                )
            )
            if len(items) == batch_size:
                yield items
                items = []
    if items:
        yield items


def _bucket(rows, batch_size):
    """Read headers only. Sort stably, preserving a unique line key for repeats."""
    import soundfile as sf
    from .core import units
    from .longform import language

    decorated = []
    for row in rows:
        i, _, path, text, lang = row
        try:
            if lang == "auto":
                lang = language([w.text for w in units(text)])
            info = sf.info(path)
            if info.samplerate < 1 or info.frames < 1:
                raise ValueError("Bad audio header")
            seconds = info.frames / info.samplerate
        except (OSError, ValueError, RuntimeError, TypeError) as exc:
            raise ValueError(f"JSONL line {i}: {exc}") from exc
        decorated.append((lang, seconds, row))
    decorated.sort(key=lambda item: item[:2])
    current = []
    first, shortest = None, 0.0
    for lang, seconds, row in decorated:
        # Long recordings already use window batches. Decode each separately.
        if current and (
            len(current) == batch_size
            or lang != first
            or seconds > 29.9
            or seconds > shortest * 1.5
        ):
            yield current
            current = []
        if seconds > 29.9:
            yield [row]
        else:
            if not current:
                first, shortest = lang, seconds
            current.append(row)
    if current:
        yield current


def _align_rows(model, rows, batch_size, bucket=False):
    # The physical line, unlike the user-supplied id, is unique in a manifest.
    results = {}
    for group in _bucket(rows, batch_size) if bucket else (rows,):
        idx, _, files, texts, langs = zip(*group, strict=True)
        try:
            if batch_size == 1:
                values = [model.align(files[0], texts[0], langs[0])]
            else:
                values = model.align_batch(files, texts, langs, batch_size)
        except (ValueError, RuntimeError, OSError, TypeError) as e:
            lines = ", ".join(map(str, idx)) if bucket else f"{idx[0]}..{idx[-1]}"
            raise ValueError(f"JSONL lines {lines}: {e}") from e
        results.update(zip(idx, values, strict=True))
    for line, key, *_ in rows:
        yield key, results.pop(line)


def execute(a, out):
    if (a.check or a.jsonl) and a.format != "json":
        raise ValueError("--jsonl and --check require the default JSON format")
    if a.model is None:
        raise ValueError("Supply --model DIRECTORY or set SPX_MODEL")
    if a.batch_size > 32:
        raise ValueError("Maximum batch size is 32")
    if a.bucket_size is not None and (
        not a.jsonl or a.batch_size == 1 or not a.batch_size <= a.bucket_size <= 1024
    ):
        raise ValueError(
            "--bucket-size requires --jsonl with batch size >= 2 and batch size <= N <= 1024"
        )
    if a.audio and (a.jsonl or a.check):
        raise ValueError("No positional audio for --jsonl or --check")
    if a.check:
        _write(out, check_model(a.model))
        return
    if not a.audio and not a.jsonl:
        raise ValueError("Supply an audio file")
    import torch
    from . import ForcedAligner

    torch.set_num_threads(a.threads)
    model = ForcedAligner(
        a.model,
        device=a.device,
        quality=a.quality,
        precision=a.precision,
        profile=a.profile,
        review=a.review,
    )

    def decorate(d):
        return dict(
            d, model=model.meta["version"], runtime=__version__, quality=a.quality
        )

    if a.jsonl:
        seen = 0
        for rows in _batches(a.jsonl, a.bucket_size or a.batch_size, a.language):
            for key, v in _align_rows(
                model, rows, a.batch_size, a.bucket_size is not None
            ):
                _write(out, dict(id=key, **decorate(v)))
                seen += 1
        if not seen:
            raise ValueError("Empty JSONL input")
        return
    s = a.text_file.read_text(encoding="utf-8-sig") if a.text_file else a.text
    aligned = decorate(model.align(a.audio, s, a.language))
    if a.format == "json":
        _write(out, aligned)
    else:
        from .export import subtitles, word_csv

        out.write(
            word_csv(aligned) if a.format == "csv" else subtitles(aligned, a.format)
        )


def main():
    p = parser()
    a = p.parse_args()
    try:
        with _output(a.out) as out:
            execute(a, out)
    except (
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        TypeError,
        AssertionError,
    ) as e:
        p.exit(2, "spxalign: " + (str(e) or type(e).__name__) + "\n")


if __name__ == "__main__":
    main()
