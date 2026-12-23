"""Rank words for human review from local SPX --review JSONL results.

Two streaming reads. Memory is proportional to the requested number of words
and the longest input line. No inference, no source audio and no network.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
from pathlib import Path
import sys

SCORES = ("asr_review_score", "review_score", "mismatch_score", "far_score")


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def words(path, key, digest):
    with path.open("rb") as file:
        for line, data in enumerate(file, 1):
            digest.update(data)
            if not data.strip():
                continue
            try:
                row = json.loads(data.decode("utf-8"))
                items = row["words"]
                duration = row["seconds"]
                if not isinstance(items, list) or not items or not number(duration):
                    raise ValueError
                if type(row.get("id")) not in (str, int, type(None)):
                    raise ValueError
                for i, w in enumerate(items):
                    a, b = w["start"], w["end"]
                    if (
                        not number(a)
                        or not number(b)
                        or not (0 <= a < b <= duration + 1e-5)
                    ):
                        raise ValueError
                    if not isinstance(w["word"], str) or not w["word"]:
                        raise ValueError
                    if not number(w.get(key)):
                        raise KeyError(key)
                    yield dict(
                        line=line,
                        id=row.get("id"),
                        index=i,
                        word=w["word"],
                        start=a,
                        end=b,
                        metric=key,
                        score=w[key],
                    )
            except (TypeError, ValueError, KeyError, OverflowError, RecursionError):
                raise ValueError(
                    f"Invalid result or missing {key} on line {line}. "
                    "Use JSONL from align --review."
                ) from None


def rank(path, metric, percent=10, count=None):
    if (
        metric not in SCORES
        or not 0 < percent <= 100
        or (count is not None and count < 1)
    ):
        raise ValueError("Invalid score or review budget")
    if not path.is_file():
        raise ValueError("Use a local JSONL file")
    first, second = hashlib.sha256(), hashlib.sha256()
    n = sum(1 for _ in words(path, metric, first))
    if not n:
        raise ValueError("Empty result file")
    limit = min(n, count if count is not None else (n * percent + 99) // 100)
    # nlargest keeps the earliest word first on equal scores.
    picked = heapq.nlargest(
        limit, words(path, metric, second), key=lambda row: row["score"]
    )
    if second.digest() != first.digest():
        raise ValueError("Results changed during review. Retry on a finished file")
    return n, picked


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jsonl", type=Path)
    ap.add_argument("--metric", choices=SCORES, default=SCORES[0])
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--percent", type=int, default=10, help="1 to 100, rounded up")
    group.add_argument("--count", type=int, help="Maximum number of words")
    ap.add_argument("--out", type=Path, help="New JSONL file. Default is stdout")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1] / "src"
    if (root / "spxalign/__main__.py").is_file():
        sys.path.insert(0, str(root))
    from spxalign.__main__ import _output, _write

    try:
        n, picked = rank(args.jsonl, args.metric, args.percent, args.count)
        with _output(args.out) as target:
            for pos, row in enumerate(picked, 1):
                _write(target, dict(rank=pos, **row))
        print(f"Selected {len(picked)} of {n} words by {args.metric}", file=sys.stderr)
    except (OSError, ValueError) as exc:
        ap.exit(2, f"review_queue: {exc}\n")


if __name__ == "__main__":
    main()
