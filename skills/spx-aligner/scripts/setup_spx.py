"""Prepare a private runtime. Only this command needs network access."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

REV = "ecdd6ac1c95f545676e791d6a09f1688462c2f2d"
PACKAGE = f"https://github.com/Surd-AI-Research/spx-aligner/archive/{REV}.zip"
MODEL_REV = "2d9afd9153b9978dc7bdf35e394658b730c42a05"
HOME = Path(os.environ.get("SPX_SKILL_HOME", Path.home() / ".cache/spx-aligner")).expanduser()
ROOT = HOME.resolve() / "0.1.0rc2"
VENV = ROOT / "venv"
BIN = VENV / ("Scripts" if os.name == "nt" else "bin")
PYTHON = BIN / ("python.exe" if os.name == "nt" else "python")
POINTER = ROOT / "model-path.txt"


def model_path(path):
    if not path and POINTER.is_file():
        path = POINTER.read_text(encoding="utf-8").strip()
    return Path(path or ROOT / "model").expanduser().resolve()


def run(*args):
    subprocess.run(args, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=os.getenv("SPX_MODEL"), help="Reuse local weights")
    args = p.parse_args()
    model = model_path(args.model or ROOT / "model")
    download = not args.model
    if not download and not (model / "model.json").is_file():
        p.error(f"Missing model.json in {model}. Supply a local model folder or unset SPX_MODEL.")
    ROOT.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv")
    if uv:
        if not PYTHON.exists():
            run(uv, "venv", "--python", "3.12", VENV)
        install = [uv, "pip", "install", "--python", PYTHON]
    else:
        if not PYTHON.exists():
            if not (3, 11) <= sys.version_info[:2] <= (3, 13):
                p.error("Use Python 3.12 or install uv to provision Python 3.12.")
            run(sys.executable, "-m", "venv", VENV)
        install = [PYTHON, "-m", "pip", "install"]
    run(*install, PACKAGE, "huggingface_hub>=0.34,<1")
    if download:
        run(BIN / ("hf.exe" if os.name == "nt" else "hf"), "download",
            "SurdAI/spx-aligner", "--revision", MODEL_REV, "--local-dir", model,
            "--include", "model.json", "weights.safetensors", "config/*", "examples/SPX-M06.wav")
    run(PYTHON, "-I", "-m", "spxalign", "--model", model, "--check")
    POINTER.write_text(str(model), encoding="utf-8")
    print(f"Ready. Model folder: {model}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
