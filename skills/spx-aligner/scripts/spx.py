"""Align one recording locally and export one or more formats in one pass."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
from setup_spx import PYTHON, VENV, model_path


def align(args, model):
    from spxalign import SAMPLE_FILE, SAMPLE_TEXT, __version__
    from spxalign.export import subtitles, word_csv
    from spxalign.transcript import ACTION_RE, units

    if args.sample:
        audio, text = model / "examples" / SAMPLE_FILE, SAMPLE_TEXT
    else:
        audio = args.audio
        text = args.text_file.read_text(encoding="utf-8-sig") if args.text_file else args.text
    if not audio.is_file():
        raise ValueError(f"Audio file missing: {audio}")
    if not units(text):
        raise ValueError("Supply a transcript containing the spoken words.")
    if ACTION_RE.search(text):
        raise ValueError("Remove non-speech labels such as [laugh] from a copy of the script.")
    prefix = args.out or audio.stem
    paths = {fmt: Path(f"{prefix}.{fmt}") for fmt in args.formats}
    for path in paths.values():
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output already exists: {path}. Choose a new --out prefix.")
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)

    import torch
    from spxalign import ForcedAligner

    torch.set_num_threads(4)
    engine = ForcedAligner(model, device=args.device, quality=args.quality)
    result = engine.align(audio, text, language=args.language)
    result.update(model=engine.meta["version"], runtime=__version__, quality=args.quality)
    words = result["words"]
    if not words or words[-1]["end"] > result["seconds"] + 0.001:
        raise ValueError("Empty or out-of-range word timeline.")
    if args.sample and [w["word"] for w in words] != "明 天 的 design review 改 到 下 午 三 点".split():
        raise ValueError("Unexpected SPX-M06 word sequence.")

    contents = {}
    for fmt in paths:
        if fmt == "json":
            contents[fmt] = json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n"
        elif fmt == "csv":
            contents[fmt] = word_csv(result)
        else:
            contents[fmt] = subtitles(result, format=fmt)
    for fmt, path in paths.items():
        with path.open("x", encoding="utf-8", newline="") as stream:
            stream.write(contents[fmt])
    print(json.dumps({
        "seconds": result["seconds"], "language": result["language"],
        "quality": args.quality, "device": str(engine.device), "intervals": len(words),
        "files": {fmt: str(path.resolve()) for fmt, path in paths.items()},
    }))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", nargs="?", type=Path)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--text-file", type=Path, help="UTF-8 transcript")
    src.add_argument("--text")
    src.add_argument("--sample", action="store_true", help="Run the SPX-M06 example")
    src.add_argument("--check", action="store_true", help="Verify the local model")
    p.add_argument("--model", default=os.getenv("SPX_MODEL"))
    p.add_argument("--out", help="Output prefix without extension (default: audio stem in cwd)")
    p.add_argument("--formats", choices=("srt", "vtt", "json", "csv"), nargs="+", default=["srt"])
    p.add_argument("--device", default="cpu", help="cpu, auto, cuda or cuda:N")
    p.add_argument("--quality", choices=("fast", "balanced", "pro"), default="fast")
    p.add_argument("--language", choices=("auto", "zh", "en", "mixed"), default="auto")
    args = p.parse_args()
    if (args.check or args.sample) and args.audio:
        p.error("Omit the audio path for --sample or --check.")
    if not (args.check or args.sample or args.audio):
        p.error("Supply an audio file along with the transcript.")
    model = model_path(args.model)
    if not (model / "model.json").is_file():
        p.error(f"No model in {model}. Run setup_spx.py or set SPX_MODEL.")
    try:
        from spxalign import check_model
    except ImportError:
        p.error("SPX runtime missing. Run setup_spx.py or use a Python with spx-aligner installed.")
    if args.check:
        print(json.dumps({"python": sys.executable, "model": str(model), **check_model(model)}))
    else:
        align(args, model)


if __name__ == "__main__":
    if PYTHON.is_file() and Path(sys.prefix).resolve() != VENV:
        sys.exit(subprocess.call([PYTHON, "-X", "utf8", __file__, *sys.argv[1:]]))
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        sys.exit(f"spx: {error}")
