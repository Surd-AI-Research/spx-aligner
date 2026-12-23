"""Monotone character anchors with deletion/skip states, checkpointed backtrace and
a time band. No per-word x full-recording memory allocation is required."""

from numba import njit
import numpy as np
from .core import encode
from .core import character


@njit(cache=True)
def banded_ctc(lp, seq, width, rate, inside, skip, hold):
    n, t = len(seq), len(lp)
    block = 168
    # Each checkpoint keeps one score row. The traceback recomputes one block at a time.
    checkpoints = np.empty(((n + block - 1) // block, width), np.float32)
    arrows = np.empty((block, width), np.int32)
    origin = np.empty(n + 1, np.int32)
    for k in range(n + 1):
        origin[k] = max(0, min(t - width, int(k * t / n) - width // 2))
    row = np.zeros(width, np.float32)
    out = np.empty_like(row)
    align = np.full(n, -1, np.int32)
    last = -1
    for passno in range(1 + (n + block - 1) // block):
        if passno == 0:
            a, b = 0, n
        else:
            a = ((n - 1) // block - (passno - 1)) * block
            b = min(n, a + block)
            for j in range(width):
                row[j] = checkpoints[a // block, j]
        for k in range(a, b):
            if not passno and k % block == 0:
                for j in range(width):
                    checkpoints[k // block, j] = row[j]
            token = seq[k]
            cost = hold * inside[k]
            hi = -1e20
            pos = -1
            offset = origin[k + 1] - origin[k]
            # allow arbitrary leading silence and arbitrary untranscribed speech between words
            for q in range(-offset, width):
                i = q + offset - rate[k]
                hi -= cost
                if i >= 0 and i < width and row[i] >= hi:
                    hi = row[i]
                    pos = i
                if q < 0:
                    continue
                p = q + origin[k + 1]
                alt = hi + lp[p, token]
                d = q + offset
                if d < width and row[d] - skip >= alt:
                    alt = row[d] - skip
                    if passno:
                        arrows[k % block, q] = -1
                elif passno:
                    arrows[k % block, q] = pos
                out[q] = alt
            row, out = out, row
        if not passno:
            last = np.argmax(row)
        else:
            for k in range(b - 1, a - 1, -1):
                ptr = arrows[k % block, last]
                if ptr >= 0:
                    align[k] = last + origin[k + 1]
                    last = ptr
                else:
                    last += origin[k + 1] - origin[k]
    return align


def coarse_letters(
    words,
    logits,
    skip=4.85,
    hold=0.15,
    band_seconds=160.0,
    ratio=0.18,
    english=None,
    alpha=1.0,
):
    enc = encode if logits.shape[1] == 32 else character
    parts = [enc(w) for w in words]
    ends = np.cumsum([len(w) for w in parts])
    seq = np.asarray([t for w in parts for t in w], np.int32)
    is_inner = np.ones(len(seq), np.int32)
    is_inner[np.r_[0, ends[:-1]]] = 0
    rate = np.ones(len(seq), np.int32)
    rate[0] = 0
    rate[1:] += is_inner[1:] * (seq[1:] == seq[:-1])
    T = len(logits)
    # Retain normalized costs for short stripes only. Use a compact matrix for Mandarin vocabulary.
    vocab, inv = np.unique(seq, return_inverse=True)
    scores = np.empty((T, len(vocab)), dtype=np.float32)
    for pos in range(0, T, 4096):
        a = logits[pos : pos + 4096]
        z = a - a.max(axis=1, keepdims=True)
        z -= np.log(np.exp(z).sum(1, keepdims=True))
        raw = z[:, vocab] - np.clip(z[:, 0:1], -4.0, 0.0) * ratio
        if english is not None:
            ids = vocab < 32
            x = english[pos : pos + len(a)]
            x = x - x.max(axis=1, keepdims=True)
            x -= np.log(np.exp(x).sum(1, keepdims=True))
            en = x[:, vocab[ids]] - np.clip(x[:, 0:1], -4.0, 0.0) * ratio
            raw[:, ids] = (1.0 - alpha) * raw[:, ids] + alpha * en
        scores[pos : pos + len(z)] = raw.clip(-12.0, 1.0)
    m = min(T, max(512, round(2 * band_seconds * 50)))
    stamp = banded_ctc(scores, inv.astype(np.int32), m, rate, is_inner, skip, hold)
    keep = stamp >= 0
    if not keep.any():
        raise ValueError("Transcript has no acoustic matches in the supplied audio")
    t = np.arange(len(seq))
    time = np.interp(t, t[keep], stamp[keep]) * 0.020 + 0.0125
    starts = np.r_[0, ends[:-1]]
    est = np.column_stack([time[starts] - 0.035, time[ends - 1] + 0.045])
    return np.clip(est, 0.0, 0.020 * T)
