"""Run after the quick start with `python examples/align.py`."""

import json
import os
import sys
from pathlib import Path

from spxalign import ForcedAligner, SAMPLE_FILE, SAMPLE_TEXT
from spxalign.export import subtitles


def main():
    if len(sys.argv) not in (1, 3) or not os.environ.get("SPX_MODEL"):
        sys.exit("Set SPX_MODEL, then run python examples/align.py [AUDIO TEXT]")
    if len(sys.argv) == 1:
        path = Path(os.environ["SPX_MODEL"]) / "examples" / SAMPLE_FILE
        text = SAMPLE_TEXT
    else:
        path, text = sys.argv[1:]
    engine = ForcedAligner(os.environ["SPX_MODEL"], device="auto", quality="fast")
    result = engine.align(path, text, language="auto")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(subtitles(result, format="srt"))


if __name__ == "__main__":
    main()
