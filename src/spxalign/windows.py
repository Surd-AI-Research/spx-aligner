"""Score competing overlapping windows. No absolute recording id, transcript order from ASR only."""

from __future__ import annotations
import numpy as np
import torch
from torch import nn


def estimate_window(tokens, bins, anchors, baseline, seconds):
    # Layout = ordinary consensus, CTC/voice anchor, up to three strongest local candidates.
    n = len(tokens)
    w = np.zeros((n, 5, 2), "f")
    x = np.zeros((n, 5, 12), "f")
    valid = np.zeros((n, 5), bool)
    ev = np.zeros((n, 5, 153), "f")
    cols = max(len(k[4]) for window in bins for k in window)
    pri = np.zeros((n, 5, cols), "f")
    for i, items in enumerate(bins):
        loc = sorted(items, key=lambda p: -p[1])[:3]
        t = np.stack([a[0] for a in loc])
        q = np.array([a[1] for a in loc])
        edge = np.array([a[2] for a in loc])
        conf = np.stack([np.broadcast_to(a[3], (2,)) for a in loc])
        risk = np.stack(
            [np.pad(a[4], (0, cols - len(a[4])), constant_values=1.0) for a in loc]
        )
        signals = np.stack([a[5] for a in loc])
        k = len(q)
        valid[i, : 2 + k] = True
        weight = q * np.exp(-0.5 * (np.abs(t - baseline[i]).max(-1) / 0.065) ** 2)
        if weight.sum() < 1.0e-7:
            weight = q
        weight = weight / max(0.000001, weight.sum())
        w[i, : 2 + k] = np.vstack([baseline[i], anchors[i], t])
        x[i, 0, 0] = x[i, 1, 1] = 1.0
        x[i, 2 : 2 + k, 2] = 1.0
        x[i, 2 : 2 + k, 3:7] = np.column_stack(
            (conf, q, np.clip(edge, -1.0, 4.0) / 4.0)
        )
        x[i, 0, 3:7] = weight @ x[i, 2 : 2 + k, 3:7]
        x[i, : 2 + k, 7] = k / 3.0
        x[i, : 2 + k, 8:10] = np.ptp(t, axis=0)
        x[i, : 2 + k, 10] = min(len(tokens[i]), 12) / 7.0
        x[i, : 2 + k, 11] = n / seconds * 0.25
        pri[i, 2 : 2 + k] = risk
        pri[i, :2] = weight @ risk
        ev[i, 2 : 2 + k] = signals
        ev[i, 0] = weight @ signals
    prev = np.r_[0.0, baseline[:-1, 1]]
    after = np.r_[baseline[1:, 0], seconds]
    state = [x.clip(-4, 4), pri[:, :, :7]]
    for y in (
        w - w[:, :1],
        w - w[:, 1:2],
        np.stack((w[:, :, 0] - prev[:, None], after[:, None] - w[:, :, 1]), -1),
        np.diff(w, axis=-1),
    ):
        state += [
            (y * 13.0).clip(-3, 3),
            np.sign(y) * np.log1p(np.abs(y) * 10.0) * 0.45,
        ]
    d = np.abs(w[:, :, None, :] - w[:, None, :, :]).max(-1)
    for limit in [0.02, 0.08, 0.25, 0.9]:
        g = (d < limit) * valid[:, None, :]
        state.append(
            np.stack(
                (
                    g.sum(-1) / valid.sum(-1, keepdims=True),
                    (g * pri[:, None, :, 2]).sum(-1) / valid.sum(-1, keepdims=True),
                ),
                -1,
            )
        )
    allf = np.concatenate([*state, ev], -1).astype("f")
    assert np.isfinite(allf).all()
    return allf.clip(-12.0, 12.0), w, valid, pri


def window_tensor(bins, tokens, a, b, sec):
    return estimate_window(tokens, bins, a, b, sec)


class WindowContext(nn.Module):
    def __init__(self, dil, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(width, width * 2, 5, padding=2 * dil, dilation=dil),
            nn.GLU(dim=1),
            nn.Conv1d(width, width, 1),
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, x, m):
        y = self.norm(x) * m
        return (x + self.body(y.transpose(1, 2)).transpose(1, 2)) * m


class WindowScorer(nn.Module):
    def __init__(self, dim=194, width=80, levels=3):
        super().__init__()
        self.dim = dim
        self.embed = nn.Sequential(
            nn.Linear(dim, width),
            nn.SiLU(),
            nn.LayerNorm(width),
            nn.Dropout(0.08),
            nn.Linear(width, width),
        )
        self.aggregate = nn.Sequential(
            nn.Linear(width * 2, width), nn.SiLU(), nn.LayerNorm(width)
        )
        self.context = nn.ModuleList([WindowContext(2**i, width) for i in range(levels)])
        self.out = nn.Sequential(
            nn.Linear(width * 2, width),
            nn.SiLU(),
            nn.LayerNorm(width),
            nn.Dropout(0.09),
            nn.Linear(width, 9),
        )

    def forward(self, x, mask):
        v = self.embed(x[..., : self.dim])
        m = mask[:, :, :, None]
        avg = (v * m).sum(2) / m.sum(2).clamp_min(1)
        tok = self.aggregate(torch.cat((avg, v[:, :, 0, :]), -1))
        for layer in self.context:
            tok = layer(tok, m[:, :, 0, :])
        return self.out(torch.cat((v, tok.unsqueeze(2).expand_as(v)), -1)).float()


def choose_window(y, w, valid, pri, seconds, mode="keep"):
    # A strong anchor needs large expected improvement to replace the local prediction.
    from .core import project

    p = 1.0 / (1.0 + np.exp(-y[:, :, :8].clip(-35, 35)))
    u = (
        0.20 * (p[:, :, 0] + p[:, :, 1])
        + 0.90 * p[:, :, 2]
        + 0.54 * p[:, :, 3]
        + 0.35 * p[:, :, 4]
        + 1.6 * p[:, :, 5]
        + 0.12 * y[:, :, 8].clip(-2, 2)
    )
    u[:, 1] -= 0.23
    u = np.where(valid, u, -1.0e5)
    u[:, 0] += {"safe": 0.22, "mid": 0.10, "light": 0.035, "keep": 100.0}.get(
        mode, 0.12
    )
    best = u.argmax(-1)
    v = np.arange(len(best))
    base = w[:, 0, :]
    raw = w[v, best]
    if mode == "keep":
        t = base
    else:
        t = project(raw, seconds, 0.01)
    risk = pri[v, best].copy()
    risk[:, 0:2] = p[v, best, 0:2]
    risk[:, 2] = p[v, best, 2]
    risk[:, 4] = p[v, best, 5]
    return (
        np.asarray(t),
        risk,
        dict(
            reassigned=int((best > 0).sum()), coarse_recoveries=int((best == 1).sum())
        ),
    )


def score_windows(model, x, valid):
    d = next(model.parameters()).device
    return (
        model(
            torch.as_tensor(x[None], device=d), torch.as_tensor(valid[None], device=d)
        )[0]
        .detach()
        .cpu()
        .numpy()
    )


def gather_windows(system):
    from .reliability import risk_scores

    controls = getattr(system, "controls", None)
    if controls is None:
        controls = system.nn
    values = risk_scores(controls["risk79"], system.alignment_signals)
    if "review85" in controls:
        natural = risk_scores(controls["review85"], system.evidence_signals)
        values = [
            np.column_stack((r, s[:, 5])) for r, s in zip(values, natural, strict=True)
        ]
    return values


def merge_windows(engine, words, bins, estimate, merged, duration):
    system = engine.system
    controls = getattr(system, "controls", None)
    if controls is None:
        controls = system.nn
    data = estimate_window(words, bins, estimate, merged, duration)
    x, w, valid, pri = data
    engine.window_risk = pri[:, 0].copy()
    if "long89" in controls and getattr(engine, "is_english", False):
        y = score_windows(controls["long89"], x, valid)
        mode = getattr(system.cfg, "decision89", "keep")
        if mode == "adaptive":
            mode = (
                "light"
                if getattr(engine, "guide", 0.0) > 0.0
                and getattr(engine, "extra", None) is not None
                else "keep"
            )
        t, risk, stats = choose_window(y, w, valid, pri, duration, mode)
        engine.window_risk = risk
        return (merged if not stats["reassigned"] else t), stats
    return merged, {}
