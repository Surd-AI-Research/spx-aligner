"""Calibrate residual location probabilities on *inference* clocks, later than the local search."""

from .reliability import Context
from torch import nn
import numpy as np
import torch


def describe_residual(coarse, legacy, point, stats, local):
    # 153 deployment observations. Explicit displacements of the three broad-window optima.
    dn = (
        np.clip((np.asarray(local[3:6]) - point[None, :, :]) * 32.0, -3.0, 3.0)
        .transpose(1, 0, 2)
        .reshape(len(point), -1)
    )
    n = len(point)
    q = np.asarray(coarse)
    d0 = np.asarray(legacy) - point
    d1 = q - point
    adj = np.r_[0.0, point[1:, 0] - point[:-1, 1], 0.0]
    u = np.stack((adj[:-1], adj[1:]), axis=-1)
    offsets = [d0 * 40, d1 * 38, (abs(d1) - abs(d0)) * 32, u * 32, u * 8, u > 0.085]
    x = np.concatenate([stats, dn, *offsets], axis=-1).clip(-5.0, 5.0).astype("f")
    assert x.shape == (n, 171)
    return x


class ResidualCalibrator(nn.Module):
    def __init__(self, dim=171, width=96, mode="context"):
        super().__init__()
        self.mode = mode
        self.pre = nn.Sequential(
            nn.Linear(dim, width),
            nn.SiLU(),
            nn.LayerNorm(width),
            nn.Dropout(0.09),
            nn.Linear(width, width),
        )
        self.trunk = nn.ModuleList(
            [Context(width, 2**j) for j in range(0 if mode == "local" else 2)]
        )
        self.final = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 96),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(96, 2 * 47),
        )

    def forward(self, x, ok):
        mask = ok.unsqueeze(-1)
        h = self.pre(x) * mask
        for b in self.trunk:
            h = b(h, mask)
        return self.final(h).float().reshape(*x.shape[:2], 2, 47)


def select_correction(logits):
    import torch.nn.functional as F

    shape = logits.shape
    z = logits.reshape(-1, 47)
    p = z[:, :41].softmax(-1)

    def pool(n):
        return F.avg_pool1d(p[:, None], 2 * n + 1, 1, n)[:, 0] * (2 * n + 1)

    a = pool(4)
    b = pool(16)
    t = (torch.arange(41, device=p.device) - 20) * 0.005
    both = b.view(-1, 2, 41).amax(-1).flip(1).reshape(-1, 1)
    certain = z[:, 43].sigmoid()[:, None]
    reliability = z[:, 45].sigmoid()[:, None]

    def dec(w, reg):
        v = a + w * both * b - reg * (t / 0.06).square()
        raw = (torch.softmax(v / 0.021, -1) * t).sum(-1)
        return raw

    u = dec(2.0, 0.015)
    small = dec(0.8, 0.046)
    big = dec(5.0, 0.005)
    mean = (p * t).sum(-1)
    corr = torch.tanh(z[:, 46]) * 0.085
    shield = ((0.25 + certain) * reliability).squeeze(-1).clamp(0.05, 1.0)
    y = torch.stack([u, small, big, mean, corr, shield * u, shield * corr], dim=0)
    return y.view(len(y), *shape[:-1])


def predict_residual(m, features):
    x = [torch.as_tensor(t, device=next(m.parameters()).device) for t in features]
    a = nn.utils.rnn.pad_sequence(x, batch_first=True)
    ok = (
        torch.arange(a.shape[1], device=a.device)[None]
        < torch.tensor([len(t) for t in x], device=a.device)[:, None]
    )
    return select_correction(m(a, ok)).cpu().numpy()


def apply_corrections(t, action, posterior, method):
    from .core import smoothpaths

    h, scale = method.split("_")
    y = (t + action[int(h)][: len(t)] * float(scale)).astype("f")
    # Share a boundary only if the first pass detected a nearly continuous transition.
    return smoothpaths(y, posterior[6, : len(t)], 0.027)
