"""Time preserving residual suppression. Predict a gain and a local complex filter as a second view.
No resampling, VAD or learned time warp. A frozen gate can leave clean and non-target routes untouched.
"""

import math
import torch, numpy as np
from torch import nn
import torch.nn.functional as F


class TemporalMixer(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.up = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GLU(-1))
        self.conv = nn.Conv1d(d, d, 7, padding=k * 3, dilation=k, groups=d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))

    def forward(self, x, valid):
        y = self.up(x) * valid
        y = self.conv(y.transpose(1, 2)).transpose(1, 2)
        return (x + 0.6 * self.ff(y)) * valid


class ResidualSuppressor(nn.Module):
    def __init__(self, channels=144):
        super().__init__()
        self.register_buffer("window", torch.hann_window(512))
        self.channels = channels
        # 64 equally spaced bands. Keep fine bins for phase-sensitive reconstruction.
        self.inp = nn.Sequential(
            nn.Linear(64 * 5, channels),
            nn.LayerNorm(channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
        )
        self.net = nn.ModuleList([TemporalMixer(channels, k) for k in [1, 2, 4, 7, 13, 1]])
        self.context = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, channels),
            nn.SiLU(),
            nn.Linear(channels, 66),
        )
        self.temporal = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, channels),
            nn.SiLU(),
            nn.Linear(channels, 64),
        )
        self.phase = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, channels),
            nn.SiLU(),
            nn.Linear(channels, 64 * 6),
        )
        nn.init.zeros_(self.phase[-1].weight)
        nn.init.zeros_(self.phase[-1].bias)

    def spec(self, x):
        return torch.stft(
            x.float(),
            512,
            160,
            window=self.window,
            return_complex=True,
            pad_mode="constant",
        )

    def power(self, z):
        b, f, t = z.shape
        return z[:, :256].abs().square().transpose(1, 2).reshape(b, t, 64, 4).sum(-1)

    def expand(self, v):
        return F.pad(
            F.interpolate(v, size=256, mode="linear", align_corners=False),
            (0, 1),
            mode="replicate",
        )

    def forward(self, z, mask, complex_branch=True):
        b, _, t = z.shape
        active = mask.float()[:, :, None]
        n = active.sum(1, keepdim=True).clamp_min(1.0)
        m = self.power(z) * active
        log = (
            (m / (m.sum(1, keepdim=True).mean(-1, keepdim=True) / n + 1.0e-8) + 1.0e-7)
            .log()
            .clamp(-13.0, 9.0)
        )
        mean = (log * active).sum(1, keepdim=True) / n
        dynamic = log - mean
        # Variability and derivatives help preserve short consonants around a stationary background.
        std = ((dynamic.square() * active).sum(1, keepdim=True) / n + 1.0e-4).sqrt()
        dif = F.pad(log[:, 1:] - log[:, :-1], (0, 0, 1, 0))
        inp = torch.cat(
            (
                log * 0.21,
                dynamic * 0.34,
                mean.expand_as(log) * 0.23,
                std.expand_as(log) * 0.42,
                dif * 0.31,
            ),
            -1,
        )
        x = self.inp(inp) * active
        for h in self.net:
            x = h(x, active)
        c = self.context((x * active).sum(1, keepdim=True) / n).float()
        gain = (self.temporal(x).float() + c[:, :, :64]).sigmoid()
        linear = 0.025 + 0.975 * self.expand(gain).transpose(1, 2)
        enhanced = linear * z
        if complex_branch:
            h = self.phase(x).float().reshape(b, t, 6, 64)
            # Predict a bounded complex residual, from this frame and its two immediate neighbours.
            h = (
                self.expand(h.reshape(-1, 6, 64))
                .view(b, t, 3, 2, 257)
                .permute(0, 2, 4, 1, 3)
                .contiguous()
            )
            h = torch.view_as_complex(0.27 * torch.tanh(h))
            past = F.pad(z[:, :, :-1], (1, 0))
            future = F.pad(z[:, :, 1:], (0, 1))
            enhanced = enhanced + linear.sqrt() * (
                h[:, 0] * past + h[:, 1] * z + h[:, 2] * future
            )
        return enhanced * mask[:, None], c[:, 0, 64:], gain

    def synth(self, z, size):
        return torch.istft(z, 512, 160, window=self.window, length=size)

    def apply_filter(self, x, parent, rule):
        # Never manufacture a new duration.
        old, raw = parent.apply_mask(x, "select")
        kind, scale, threshold = rule
        idx = [j for j, d in enumerate(raw) if d > threshold]
        if not idx:
            return old, raw
        new = [x[i] for i in idx]
        lengths = [len(w) for w in new]
        dev = self.window.device
        clean = nn.utils.rnn.pad_sequence(
            [torch.as_tensor(t, device=dev) for t in new], batch_first=True
        )
        z = self.spec(clean)
        samples = torch.tensor(lengths, device=dev)[:, None]
        valid = torch.arange(z.shape[-1], device=dev)[None, :] * 160 <= samples
        pred, logits, _ = self(z, valid, kind != "mask")
        out = self.synth(pred, clean.shape[1])
        out = out * (torch.arange(clean.shape[1], device=dev)[None, :] < samples)
        out = out * (
            (clean.square().mean(1, keepdim=True) + 1e-10)
            / (out.square().mean(1, keepdim=True) + 1.0e-10)
        ).sqrt().clamp(0.25, 8.0)
        flag = logits[:, 0].sigmoid().tolist()
        w = out.cpu().numpy()
        for j, i in enumerate(idx):
            v = (
                scale
                * min(1.0, (raw[i] - threshold) / max(0.03, 0.98 - threshold))
                * min(1.0, max(0.0, (flag[j] - 0.20) / 0.46))
            )
            if v > 0:
                old[i] = np.ascontiguousarray(
                    (1.0 - v) * old[i] + v * w[j, : lengths[j]], dtype="float32"
                )
        return old, raw
