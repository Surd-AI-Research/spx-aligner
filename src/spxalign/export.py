"""Render validated lexical alignments without loading the model."""

import csv
import io
import math
import re
from html import escape

from .transcript import units


def _stamp(seconds, separator):
    total_ms = int(math.floor(seconds * 1000 + 0.5))
    hh, tail = divmod(total_ms, 3_600_000)
    mm, tail = divmod(tail, 60_000)
    ss, ms = divmod(tail, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d}{separator}{ms:03d}"


def _timeline(result):
    last = 0.0
    for row in result["words"]:
        a, b = float(row["start"]), float(row["end"])
        word = row["word"]
        if (
            not isinstance(word, str)
            or not word.strip()
            or not math.isfinite(b)
            or not last - 0.00001 <= a < b
            or a < 0
        ):
            raise ValueError("Invalid word or nonmonotone timestamp in export")
        last = b
        yield " ".join(word.split()), a, b, row


def _closing_quotes(text, tokens):
    """Pair straight quotes in punctuation gaps, skipping apostrophes inside words."""
    opened = set()
    closing = set()
    previous = 0
    for token in tokens:
        for pos in range(previous, token.start_char):
            ch = text[pos]
            if ch not in ("'", '"'):
                continue
            if ch in opened or (pos == previous and pos and text[pos + 1] == " "):
                closing.add(pos)
                opened.discard(ch)
            else:
                opened.add(ch)
        previous = token.end_char
    return closing


def _caption_units(result):
    """Attach punctuation to the correct side of a cue without changing word times."""
    text = result.get("text")
    if text is None:
        # Older JSON and align_tokens results contain only spoken units.
        previous = ""
        for word, a, b, _ in _timeline(result):
            gap = (
                " "
                if re.search(r"[A-Za-z0-9]$", previous)
                and re.match(r"[A-Za-z0-9]", word)
                else ""
            )
            yield gap + word, a, b
            previous = word
        return

    text = " ".join(text.split())
    tokens = units(text)
    if len(tokens) != len(result["words"]):
        raise ValueError("Transcript and word list disagree")
    closing = _closing_quotes(text, tokens)
    left = 0
    start = None
    for i, (word, a, b, _) in enumerate(_timeline(result)):
        token = tokens[i]
        if token.text != word:
            raise ValueError("Transcript and word list disagree")
        if start is None:
            start = a
        right = len(text)
        if i + 1 < len(tokens):
            nxt = tokens[i + 1]
            gap = text[token.end_char : nxt.start_char]
            # Keep 9:30, 3.5%, SPX-F08 and similar expressions in one cue.
            if (
                re.fullmatch(r"[.,:/_@+‐‑–-]+", gap)
                and re.search(r"[A-Za-z0-9]$", word)
                and re.match(r"[A-Za-z0-9]", nxt.text)
            ):
                continue
            # Opening quotes, brackets and currency signs belong to the next cue.
            split = re.search(r"""[("'“‘（【《「『\[$¥￥€£]+ *$""", gap)
            right = token.end_char + split.start() if split else nxt.start_char
            while right in closing:
                right += 1
            if right < nxt.start_char and text[right] == " ":
                right = nxt.start_char
        yield text[left:right], start, b
        left = right
        start = None


def subtitles(result, format="srt"):
    """Return SRT or WebVTT text. Cues follow the aligned spoken words."""
    if format not in ("srt", "vtt"):
        raise ValueError("Expected srt or vtt")
    parts = ["WEBVTT\n\n"] if format == "vtt" else []
    separator = "." if format == "vtt" else ","
    count = 0
    line = ""
    start = end = 0.0

    def flush():
        nonlocal count, line
        if not line:
            return
        count += 1
        if format == "srt":
            parts.append(f"{count}\n")
        parts.append(
            f"{_stamp(start, separator)} --> {_stamp(end, separator)}\n{escape(line.strip(), quote=False)}\n\n"
        )
        line = ""

    for word, a, b in _caption_units(result):
        if line and (a - end > 0.58 or b - start > 4.8 or len(line) + len(word) > 40):
            flush()
        if not line:
            start = a
        line += word
        end = b
    flush()
    return "".join(parts)


def word_csv(result):
    """Export one CSV record per word, with empty cells for unavailable review scores."""
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    optional = ("review_score", "mismatch_score", "far_score", "asr_review_score")
    writer.writerow(["word", "start_s", "end_s", *optional])
    for word, start, end, row in _timeline(result):
        if word.startswith(("=", "+", "-", "@")):
            word = "'" + word
        writer.writerow([word, start, end, *(row.get(k, "") for k in optional)])
    return out.getvalue()
