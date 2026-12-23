"""Transcript units and original character spans shared by inference and export."""

import re
from dataclasses import dataclass

CJK = "㐀-鿿豈-\ufaff𠀀-\U0002ceaf"

WORD = f"[^\\W_{CJK}]+"

UNITS = re.compile(f"[{CJK}]|{WORD}(?:['’]{WORD})*", re.UNICODE)

# Match only known non-speech labels. Ordinary words and bracketed prose are valid.
_EVENT = (
    r"(?:laugh(?:s|ing|ter)?|cough(?:s|ing)?|sigh(?:s|ing)?|breath(?:ing)?|"
    r"inhale|exhale|gasp|snort|cry|giggle|sob|pant|chuckle|"
    r"clear(?:ing)?[\s_-]+throat|throat[\s_-]+clear(?:ing)?|"
    r"笑声|咳嗽|清嗓|清嗓子|叹气|吸气|呼气)"
)
ACTION_RE = re.compile(
    rf"\[\s*{_EVENT}\s*\]|【\s*{_EVENT}\s*】|［\s*{_EVENT}\s*］", re.I
)


@dataclass(frozen=True)
class Unit:
    text: str
    start_char: int
    end_char: int


def units(text):
    return [Unit(m.group().replace("’", "'"), *m.span()) for m in UNITS.finditer(text)]
