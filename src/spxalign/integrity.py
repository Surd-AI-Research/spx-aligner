"""Check the exact public inference inputs, including independent hashes for text resources."""

import hashlib
import json
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


# The application accepts only the tested 0.1.0rc2 inference assets with verification enabled.
# Excludes the model file to avoid reading it twice during construction.
FILES = {
    "config/legacy/config.json": "d3ec255c063d9f95057b553b19c20135b259875834a4fe9deb218a6be25b4cf3",
    "config/qwen/teacher-source/merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "config/qwen/teacher-source/vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "config/qwen/vocab-map.json": "1dfcdbef42ca26910f0639675009ab068132a1cb565561c46c8b726f3507ce1f",
    "model.json": "f181f6b727dc7c17b6ec715abdfd388790e46540b4bfce6013f551cac0e5396d",
}
CHECKPOINT = "23f99a005d44db96edae02edea9e2415ff48c1f2889e5aa2a65629dab9842ec7"


def verify_metadata(folder, meta):
    root = Path(folder)
    for rel, expected in FILES.items():
        if digest(root / rel) != expected:
            raise ValueError("Unrecognized or corrupted SPX asset: " + rel)
    if meta.get("sha256") != CHECKPOINT:
        raise ValueError("Unexpected weights identifier")


def check_model(folder):
    """Verify the model bundle without initializing a GPU."""
    root = Path(folder)
    metadata = json.loads((root / "model.json").read_text(encoding="utf-8"))
    verify_metadata(root, metadata)
    if digest(root / "weights.safetensors") != CHECKPOINT:
        raise ValueError("Model checksum mismatch")
    return {
        "version": metadata["version"],
        "parameters": metadata["parameters"],
        "sha256": CHECKPOINT,
    }
