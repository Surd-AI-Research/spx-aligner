"""Hypothesis selection on a common absolute sample clock. No transcript edits at inference."""

import torch
from torch import nn
import numpy as np
from .reliability import Context
from .core import project


def vote_features(a, cf, raw, which):
    # a, cf: [utterance, unit, view, edge]. Views already have tempo/padding inverted.
    delta = a.unsqueeze(3) - a.unsqueeze(2)
    dst = delta.abs()
    own = (torch.arange(a.size(2), device=a.device) == 0).to(a.dtype)
    origin = own[None, None, :, None] + torch.zeros_like(a[..., :1])
    summ = [
        cf,
        origin,
        delta[:, :, :, 0, :].clamp(-0.1, 0.1) * 15.0,
        (delta * 15.0).clip(-2.0, 2.0).mean(-2),
    ]
    for scale in (0.020, 0.068, 0.22, 0.95):
        e = torch.exp(-0.5 * (dst / scale).square())
        summ += [e.mean(-2), e.prod(-1).mean(-1, keepdim=True)]
    x = torch.cat(summ, -1)
    if which == "prior":
        return x
    return torch.cat((raw, x), -1)


class Voter(nn.Module):
    def __init__(self, dim=153, width=80, which="full", blocks=2):
        super().__init__()
        self.which = which
        n = 19 + (dim if which != "prior" else 0)
        self.project = nn.Sequential(
            nn.Linear(n, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, width)
        )
        self.center = nn.Sequential(
            nn.Linear(width * 2, width), nn.SiLU(), nn.LayerNorm(width)
        )
        self.ctx = nn.ModuleList(Context(width, 2**i) for i in range(blocks))
        self.readout = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 64),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(64, 10),
        )

    def forward(self, features, a, cf, m):
        x = self.project(vote_features(a, cf, features, self.which))
        batch, n, v, c = x.shape
        x = self.center(torch.cat((x, x.mean(2, keepdim=True).expand_as(x)), -1))
        mask = m[:, None, :, None].expand(-1, v, -1, -1).reshape(batch * v, n, 1)
        x = x.transpose(1, 2).reshape(batch * v, n, c) * mask
        for layer in self.ctx:
            x = layer(x, mask)
        return self.readout(x).view(batch, v, n, 10).transpose(1, 2).float()


def rescore_views(net, times, cf, features):
    d = next(net.parameters()).device
    n = max(len(v) for v in times)

    def tensor(seq):
        out = np.zeros((len(seq), n, *seq[0].shape[1:]), dtype="f")
        for i, v in enumerate(seq):
            out[i, : len(v)] = v
        return torch.as_tensor(out, device=d)

    mask = (
        torch.arange(n, device=d)[None]
        < torch.tensor([len(t) for t in times], device=d)[:, None]
    )
    y = net(tensor(features), tensor(times), tensor(cf), mask)
    p = torch.cat((y[..., :8].sigmoid(), y[..., 8:].tanh()), -1).cpu().numpy()
    return [z[: len(v)] for v, z in zip(times, p)]


def vote_views(t, cf, out, duration, mode="blend"):
    # A mode-preserving barycenter. Never average timestamps between widely separated modes.
    p20 = out[:, :, :2]
    p80 = out[:, :, 2:4]
    p240 = out[:, :, 4:6]
    both = out[:, :, 6:7]
    reliable = out[:, :, 7:8]
    corr = out[:, :, 8:10]
    p = 0.54 * p20 + 0.46 * np.asarray(cf)
    delta = t[:, :, None, :] - t[:, None, :, :]
    close = 0.75 * np.exp(-0.5 * (delta / 0.030) ** 2) + 0.25 * np.exp(
        -0.5 * (delta / 0.115) ** 2
    )
    pair = np.exp(-0.5 * (delta / 0.168) ** 2).mean(-1, keepdims=True)
    agree = (0.62 * close + 0.38 * pair).mean(axis=2)
    prior = np.zeros((1, t.shape[1], 1), "f")
    prior[0, 0, 0] = 0.17
    score = (
        3.0 * p20 + 1.45 * p80 + 1.20 * p240 + 2.5 * both + 1.4 * reliable + 0.45 * p
    )
    scale = {
        "mild": 0.48,
        "blend": 1.0,
        "sharp": 1.55,
        "offset": 1.0,
        "delta": 0.68,
        "single": 0.0,
        "force": 1.0,
        "tame": 0.84,
    }[mode]
    key = score * scale + agree * (2.1 if mode != "force" else 0.56) + prior
    ref = np.take_along_axis(t, key.argmax(axis=1)[:, None, :], axis=1)
    w = np.exp(key - key.max(1, keepdims=True))
    w = w * (
        0.89 * np.exp(-0.5 * ((ref - t) / 0.047) ** 2)
        + 0.11 * np.exp(-0.5 * ((ref - t) / 0.183) ** 2)
    )
    w = w / w.sum(1, keepdims=True).clip(min=0.000001)
    coeff = {"single": 0.008, "offset": 0.016, "delta": 0.005, "tame": 0.010}.get(
        mode, 0.0
    )
    z = ((t + corr * coeff) * w).sum(1)
    if mode == "tame":
        far = np.abs(z - t[:, 0]).max(-1) > 0.285
        cover = (np.abs(z[:, None, :] - t).max(-1) < 0.150).mean(-1)
        z[far & (cover < 0.55)] = t[far & (cover < 0.55), 0]
    confidence = np.sum(w * (0.52 * p + 0.48 * p80), 1)
    return project(z, duration, 0.010), confidence
