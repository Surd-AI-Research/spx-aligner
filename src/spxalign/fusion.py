"""Reliability of the general head vs its speech-refined replacement. Both consume the same encoder call."""

from .meeting import combine_predictions
import numpy as np


def fuse_by_reliability(a, b, c, pa, pb, mode):
    # a is the original grid, b the speech-refined grid. c is the overlapping-speech grid.
    if mode == "a":
        return combine_predictions(a, c, pa, "micro")
    if mode == "b":
        return combine_predictions(b, c, pb, "micro")
    A = combine_predictions(a, c, pa, "micro")
    B = combine_predictions(b, c, pb, "micro")
    old = pa["absent"] + 0.5 * pa["overlap"]
    new = pb["absent"] + 0.5 * pb["overlap"]
    ambiguity = np.clip((max(old, new) - 0.065) / 0.145, 0.0, 1.0)
    sparse = np.clip((3.85 - pa["density"]) / 1.74, 0.0, 1.0)
    weight = 1.0 - ambiguity
    if mode == "coverage":
        w = weight
    elif mode == "activity":
        w = 1.0 - np.maximum(ambiguity, sparse)
    elif mode == "sparse":
        w = 1.0 - sparse
    elif mode == "half":
        w = 0.5
    elif mode == "decay":
        w = 0.87 * weight + 0.13
    else:
        # Distinct peak positions count as a high-risk ambiguity, even for short sentences.
        loc = np.abs(A[0].argmax(-1) - B[0].argmax(-1)).max(-1) * 0.02
        hard = np.clip((loc - 0.18) / 0.45, 0.0, 1.0)
        region = np.maximum(
            hard, np.maximum(np.r_[0.0, hard[:-1]], np.r_[hard[1:], 0.0])
        )
        if mode == "worst":
            w = 1.0 - region.max()
        elif mode == "guard":
            w = 1.0 - region
        elif mode == "isolate":
            w = 1.0 - region * np.maximum(ambiguity, sparse)
        elif mode == "stable":
            w = np.minimum(1.0 - region, weight)
        else:
            raise ValueError(mode)
    if np.ndim(w) == 0:
        if w == 1.0:
            return B
        if w == 0.0:
            return A
        return tuple(z + (x - z) * float(w) for z, x in zip(A, B))
    w = w.astype("f")
    return tuple(
        z + (x - z) * w.reshape(-1, *([1] * (x.ndim - 1))) for z, x in zip(A, B)
    )
