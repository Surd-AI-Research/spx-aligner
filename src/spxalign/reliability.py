"""Transcript compatibility and alignment uncertainty. Statistics use no labels and no corpus identifiers."""

import numpy as np
import torch
from torch import nn
from numba import njit
import math


@njit(cache=True)
def alignment_stats(a, p, act):
    # Peak location, normalized probability mass at different resolutions, and alternative evidence.
    n, h, t = a.shape
    out = np.zeros((n, h, 15), np.float32)
    for i in range(n):
        for k in range(h):
            peak = -1e30
            runner = -1e30
            argmax = -1
            begin = -1e30
            j0 = min(t - 1, max(0, round((p[i, k] - 0.0125) * 50.0)))
            for j in range(t):
                v = a[i, k, j]
                d = abs(j - j0)
                if v > peak:
                    peak = v
                    argmax = j
                if d > 12:
                    runner = max(runner, v)
                if d <= 4:
                    begin = max(begin, v)
            total = mass2 = mass8 = mass32 = mass1 = moment = ent = near = inside = 0.0
            for j in range(t):
                v = a[i, k, j] - peak
                if v < -26.0:
                    continue
                q = math.exp(v)
                e = (0.0125 + 0.02 * j) - p[i, k]
                dist = abs(e)
                total += q
                if dist <= 0.025:
                    mass2 += q
                if dist <= 0.085:
                    mass8 += q
                if dist <= 0.245:
                    mass32 += q
                if dist <= 1.0:
                    mass1 += q
                if dist <= 0.185:
                    near += q * e
                if p[i, 0] - 0.04 <= 0.0125 + 0.02 * j <= p[i, 1] + 0.04:
                    inside += q
                moment += q * min(3.0, dist)
                ent -= q * v
            z = 1.0 / max(1.0e-7, total)
            out[i, k, 0] = min(12.0, max(-12.0, peak)) * 0.25
            out[i, k, 1] = max(-12.0, begin - peak) * 0.25
            out[i, k, 2] = max(-12.0, runner - peak) * 0.25
            out[i, k, 3] = min(3.0, max(-3.0, (argmax - j0) * 0.12))
            out[i, k, 4] = z * mass2
            out[i, k, 5] = z * mass8
            out[i, k, 6] = z * mass32
            out[i, k, 7] = z * mass1
            out[i, k, 8] = near * z * 20.0
            out[i, k, 9] = math.log1p(30 * moment * z) * 0.5
            out[i, k, 10] = (ent * z + math.log(max(1.0, total))) * 0.25
            out[i, k, 11] = max(-12.0, a[i, k, j0] - peak) * 0.25
            out[i, k, 12] = inside * z
            out[i, k, 13] = min(8.0, max(-8.0, act[i, j0])) * 0.25
            out[i, k, 14] = (
                min(8.0, max(-8.0, act[i, min(t - 1, max(0, j0 + 2 - 4 * k))])) * 0.25
            )
    return out.reshape(n, h * 15)


def observations(g, q, b, y, z, l, pred, pp, info):
    batch = []
    for ix, (r, coarse, raw, point, (e, fr), (cc, keys), (sp, act)) in enumerate(
        zip(g, q, b, y, z, l, pred)
    ):
        w = r["words"]
        n = len(w)
        en = r["language"] == "en"
        p = np.asarray(point, "f")
        a, b0 = p.T
        dur = b0 - a
        gap = np.r_[a[0], a[1:] - b0[:-1], float(r["seconds"]) - b0[-1]]
        pos = np.arange(n)
        letter = np.asarray(
            [any("a" <= c <= "z" for c in t.lower()) for t in w], dtype="f"
        )
        freq = np.array([min(10, len(t)) for t in w], "f")
        seq = [
            np.stack(
                (
                    gap[:-1].clip(0, 2),
                    gap[1:].clip(0, 2),
                    np.log1p(100 * gap[:-1].clip(0)) / 3.0,
                    np.log1p(100 * gap[1:].clip(0)) / 3.0,
                    dur * 3.0,
                    np.log(0.01 + dur),
                    dur * 9.0 / (freq + 0.5),
                    freq * 0.25,
                    letter,
                    np.ones(n) * float(en),
                    (pos == 0),
                    (pos == n - 1),
                    pos / max(1, n - 1),
                    np.ones(n) * math.log1p(r["seconds"]) / 3.0,
                    np.ones(n) * n / (r["seconds"] + 0.2) * 0.25,
                ),
                axis=1,
            ),
            (p - np.asarray(coarse)) * 18.0,
            (p - np.asarray(raw)) * 18.0,
        ]
        scores = pp[:, ix, :n]
        conf = scores[6:8] if en else scores[4:6]
        seq.extend(
            [
                (scores[0] - p) * 28.0,
                (scores[1] - p) * 28.0,
                (scores[2] - p) * 28.0,
                conf[0],
                conf[1] * (1.0 if en else 15.0),
            ]
        )
        seq.extend(
            list(info[:, ix, :n]) if info is not None else [np.zeros_like(p)] * 2
        )

        def stat(sc, ac):
            return alignment_stats(
                np.ascontiguousarray(sc, dtype="f"),
                p,
                np.ascontiguousarray(ac, dtype="f"),
            )

        ac = fr[:, :-1].T - fr[:, -1]
        seq.extend(
            (
                stat(sp, act),
                stat(e[1], ac),
                stat(e[2], ac),
                stat(keys[:, :2], keys[:, 2]),
            )
        )
        features = np.ascontiguousarray(np.concatenate(seq, 1), dtype=np.float32)
        assert np.isfinite(features).all(), features.shape
        batch.append(features.clip(-6.0, 6.0))
    return batch


class Context(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(
                width, width, 5, padding=dilation * 2, dilation=dilation, groups=width
            ),
            nn.Conv1d(width, width, 1),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Conv1d(width, width, 1),
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, x, mask):
        z = self.norm(x) * mask
        return (x + self.block(z.transpose(1, 2)).transpose(1, 2)) * mask


class Reliability(nn.Module):
    def __init__(self, dim=153, width=96, context=3):
        super().__init__()
        self.first = nn.Sequential(
            nn.Linear(dim, width), nn.SiLU(), nn.LayerNorm(width)
        )
        self.parts = nn.ModuleList([Context(width, 2**i) for i in range(context)])
        self.out = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 80),
            nn.SiLU(),
            nn.Dropout(0.11),
            nn.Linear(80, 7),
        )

    def forward(self, data, mask):
        mask = mask.unsqueeze(-1)
        x = self.first(data) * mask
        for l in self.parts:
            x = l(x, mask)
        return self.out(x).float()


def risk_scores(model, features):
    lens = [len(t) for t in features]
    dim = model.first[0].in_features
    x = np.zeros((len(lens), max(lens), dim), "f")
    for i, a in enumerate(features):
        x[i, : lens[i], :] = a[:, :dim]
    x = torch.as_tensor(x, device=next(model.parameters()).device)
    m = (
        torch.arange(x.size(1), device=x.device)[None]
        < torch.as_tensor(lens, device=x.device)[:, None]
    )
    prob = model(x, m).sigmoid().cpu().numpy()
    return [p[:n] for p, n in zip(prob, lens)]
