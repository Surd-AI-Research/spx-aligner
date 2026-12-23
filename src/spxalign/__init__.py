"""Offline timestamps from a known transcript. The model is loaded only on request."""

from typing import TYPE_CHECKING
from .integrity import check_model

__version__ = "0.1.0rc2"
__all__ = ["ForcedAligner", "check_model", "__version__"]

PRESETS = ("fast", "balanced", "pro")
SAMPLE_FILE = "SPX-M06.wav"
SAMPLE_TEXT = "明天的 design review，改到下午三点。"


def normalize_quality(value):
    """Accept the original name for the three-pass preset."""
    if value == "three":
        return "balanced"
    if value not in PRESETS:
        raise ValueError("Expected fast, balanced or pro")
    return value


if TYPE_CHECKING:
    from .model import ForcedAligner


def __getattr__(name):
    if name == "ForcedAligner":
        from .model import ForcedAligner

        return ForcedAligner
    raise AttributeError(name)
