"""Uncertainty-aware consensus under small perturbations of the time origin and tempo.
Every candidate is inverted exactly to input sample coordinates before fusion."""

from scipy.signal import resample_poly
from .core import project
import numpy as np

VOICES = (
    (1, 1, 0, 0),
    (1, 1, 121, 73),
    (1, 1, 271, 193),
    (1, 1, 1917, 911),
    (24, 25, 63, 157),
    (25, 24, 49, 347),
    (12, 13, 863, 541),
    (20, 19, 428, 703),
    (1, 1, 3557, 2655),
)


def transform(x, q):
    a, b, left, right = VOICES[q]
    if q == 0:
        return x, (1.0, 0.0)
    if len(x) * a / b + left + right > 479200:
        if a > b:
            a, b = b, a
        if len(x) * a / b + left + right > 479200:
            a, b = 39, 40
    y = x if a == b else resample_poly(x, a, b)
    y = np.pad(y, (left, right))
    assert len(y) < 480000
    return y, (a / b, left / 16000.0)


def variant(net, g, x, q):
    transformed = [transform(wav, q) for wav in x]
    waves = [v[0] for v in transformed]
    rows = [
        dict(
            text=r["text"],
            language=r["language"],
            words=r["words"],
            seconds=len(y) / 16000,
        )
        for r, y in zip(g, waves)
    ]
    for row, r, (_, (ratio, offset)) in zip(rows, g, transformed):
        if "prior_clock" in r:
            row.update(
                prior_clock=ratio * r["prior_clock"] + offset,
                prior_strength=r["prior_strength"],
            )
    result = net.once(rows, waves)
    out = []
    for (a, conf), (_, (ratio, offset)), w in zip(result, transformed, x):
        t = project(((np.asarray(a) - offset) / ratio), len(w) / 16000, 0.010)
        out.append((t, np.asarray(conf)))
    return out


def vote(samples, frames, base=1.5):
    if len(samples) < 2:
        return samples[0][0]
    times, cf = map(np.stack, zip(*samples))
    reliability = np.clip(cf, 0.0, 1.0) ** 1.1 + 0.11
    dist = times[:, None] - times[None, :]
    # Local margin at each scale, with support required for large moves of the entire word.
    pair = np.mean(np.exp(-0.5 * (dist / 0.17) ** 2), axis=-1, keepdims=True)
    within = 0.63 * np.exp(-0.5 * (dist / 0.028) ** 2) + 0.37 * np.exp(
        -0.5 * (dist / 0.084) ** 2
    )
    agreement = np.mean(0.62 * within + 0.38 * pair, axis=1)
    score = 2.55 * agreement + 0.62 * reliability
    score[0] += np.log(base) * 0.51
    chosen = np.take_along_axis(times, score.argmax(axis=0)[None], axis=0)[0]
    err = times - chosen[None]
    mass = np.exp(score - score.max(0))
    mass *= 0.86 * np.exp(-0.5 * (err / 0.05) ** 2) + 0.14 * np.exp(
        -0.5 * (err / 0.22) ** 2
    )
    mean = (times * mass).sum(0) / mass.sum(0).clip(min=1.0e-7)
    # A large correction needs agreement on surrounding words, not just one endpoint.
    alt = np.abs(times - mean).max(-1) < 0.16
    support = alt.mean(0)
    med = np.convolve(
        np.pad(support, (2, 2), mode="edge"),
        [0.12, 0.20, 0.36, 0.20, 0.12],
        mode="valid",
    )
    flag = (np.abs(mean - times[0]).max(-1) > 0.29) & (
        np.maximum(med, support) < 0.55
    )
    result = np.where(flag[:, None], times[0], mean)
    return project(result, frames / 16000, 0.010)


def merged_views(net, g, x):
    v = []
    try:
        for i in (0, 4, 5):
            net._skip_evidence = i != 0
            v.append(variant(net, g, x, i))
            if not i:
                original = getattr(net, "alignment_signals", None)
    finally:
        net._skip_evidence = False
    if original is not None:
        net.alignment_signals = original
    r = []
    for j, wav in enumerate(x):
        q = [a[j] for a in v]
        y = vote(q, len(wav))
        t, c = map(np.stack, zip(*q))
        cf = np.mean(c * np.exp(-0.5 * ((t - y) / 0.13) ** 2), axis=0)
        r.append((y, cf))
    return r


def learned_views(net, g, x, model, rule):
    """Keep the first view and its diagnostics on the original recording clock."""
    from .consensus import rescore_views, vote_views

    v, mode = rule.split("-")
    if int(v) not in (1, 3, 5):
        raise ValueError("Expected 1, 3 or 5 views")
    views = []
    f = []
    try:
        for i in (0, 4, 5, 1, 2)[: int(v)]:
            net._skip_evidence = i != 0
            views.append(variant(net, g, x, i))
            f.append(net.alignment_signals)
    finally:
        net._skip_evidence = False
    net.alignment_signals = f[0]
    t = []
    c = []
    feats = []
    for j in range(len(x)):
        t.append(np.stack([z[j][0] for z in views], axis=1))
        c.append(np.stack([z[j][1] for z in views], axis=1))
        feats.append(np.stack([z[j] for z in f], axis=1))
    post = rescore_views(model, t, c, feats)
    return [
        vote_views(a, b, d, len(w) / 16000.0, mode) for a, b, d, w in zip(t, c, post, x)
    ]
