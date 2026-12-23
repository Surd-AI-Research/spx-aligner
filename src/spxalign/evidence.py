"""Acoustic support for the supplied spelling. No second recognizer is run at inference.
Compare a monotone local spelling path to both a blank and a free-acoustic alternative.
The score informs human review only. Its value cannot drop or re-time a word."""

import math, numpy as np
from numba import njit
from .core import character


@njit(cache=True)
def evidence_path(logits, spans, ids, counts):
    T, K = logits.shape
    p = np.empty_like(logits)
    top = np.zeros(T, np.int32)
    entropy = np.zeros(T, np.float32)
    for j in range(T):
        high = logits[j].max()
        z = 0.0
        for c in range(K):
            z += math.exp(logits[j, c] - high)
        l = math.log(z) + high
        best = -1e5
        for c in range(K):
            v = logits[j, c] - l
            p[j, c] = v
            entropy[j] -= math.exp(v) * v
            if c != 0 and c != 4 and v > best:
                best = v
                top[j] = c
    result = np.zeros((len(counts), 3 * 18), np.float32)
    for i in range(len(counts)):
        a, b = spans[i]
        n = counts[i]
        for band in range(3):
            margin = 0 if band == 0 else (3 if band == 1 else 9)
            j0 = max(0, min(T - 1, int(round(a * 50.0 - 0.625)) - margin))
            j1 = max(j0 + 1, min(T, int(round(b * 50.0 - 0.625)) + margin))
            out = result[i, band * 18 : (band + 1) * 18]
            # Max-sum with a skip for letters absent from the recording. No gap cost for blanks.
            d = np.zeros(n + 1, np.float32)
            for r in range(1, n + 1):
                d[r] = -4.0 * r
            per = np.full(n, -48.0, np.float32)
            odds = np.full(n, -48.0, np.float32)
            for t in range(j0, j1):
                time = 0.0125 + t * 0.02
                outside = max(0.0, max(a - time, time - b))
                v = 0.0
                tot = 0.0
                winner = p[t, top[t]]
                for j in range(n):
                    c = ids[i, j]
                    val = p[t, c]
                    odds[j] = max(odds[j], val - winner - outside * 13.0)
                    peak = val - outside * 13.0
                    per[j] = max(per[j], peak)
                    if c == top[t]:
                        v = 1.0
                    tot = max(tot, math.exp(val))
                for j in range(n - 1, -1, -1):
                    target = a + (b - a) * (j + 0.5) / n
                    bias = 0.75 * abs(time - target) / max(0.05, b - a)
                    c = ids[i, j]
                    val = p[t, c]
                    gain = (
                        0.66 * max(-12.0, val)
                        + 0.34 * (val - winner)
                        - outside * 13.0
                        - bias
                        + 2.5
                    )
                    d[j + 1] = max(d[j + 1], d[j] + gain)
                for j in range(n):
                    d[j + 1] = max(d[j + 1], d[j] - 4.0)
                active = math.exp(winner)
                out[0] += active * v
                out[1] += active * (1.0 - v)
                out[2] += tot
                out[3] += entropy[t]
                out[4] += math.exp(p[t, 0])
                out[5] = max(out[5], active * (1.0 - v))
            out[6] = d[n] / n
            out[7] = max(-6.0, per.min() / 4.0)
            out[8] = max(-6.0, per.mean() / 4.0)
            out[9] = max(-6.0, odds.mean() / 4.0)
            out[10] = max(-6.0, per[0] / 4.0)
            out[11] = max(-6.0, per[n - 1] / 4.0)
            out[12] = (per > -1.5).sum() / n
            out[13] = (per > -3.0).sum() / n
            out[14] = out[0] / max(out[1] + out[0], 1.0e-3)
            out[15] = (odds > -1.05).sum() / n
            out[16] = min(4.0, n / float(j1 - j0))
            out[17] = (per > -5).sum() / n
            out[0:3] /= n
            out[3:5] /= j1 - j0
    return result


def extra_evidence(words, point, logits):
    k = len(words)
    spans = np.ascontiguousarray(point, dtype="f")
    ids = np.zeros((k, 25), np.int32)
    counts = np.ones(k, np.int32)
    flag = np.zeros((k, 6), np.float32)
    for i, w in enumerate(words):
        seq = character(w)[:25] or [3]
        ids[i, : len(seq)] = seq
        counts[i] = len(seq)
        flag[i] = [
            float(any(c.isdigit() for c in w)),
            float("'" in w or "’" in w),
            float(w.isascii()),
            float(i > 0 and words[i - 1].casefold() == w.casefold()),
            float(i + 1 < k and words[i + 1].casefold() == w.casefold()),
            float(3 in seq),
        ]
    out = evidence_path(np.ascontiguousarray(logits, dtype="f"), spans, ids, counts)
    return np.ascontiguousarray(
        np.concatenate((out, flag), 1).clip(-6.0, 6.0), dtype="f"
    )
