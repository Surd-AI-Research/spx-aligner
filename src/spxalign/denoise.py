"""Clock-preserving noncausal subband masking. Separate detection and suppression."""

from torch import nn
import torch, numpy as np
from torch.nn import functional as F


class NoiseContext(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.h = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 2 * c), nn.GLU(-1))
        self.memory = nn.Conv1d(c, c, 7, padding=3 * d, dilation=d, groups=c)
        self.proj = nn.Sequential(
            nn.Linear(c, c), nn.SiLU(), nn.Dropout(0.05), nn.Linear(c, c)
        )

    def forward(self, x, active):
        h = self.h(x) * active
        return (x + self.proj(self.memory(h.transpose(1, 2)).transpose(1, 2))) * active


class SubbandDenoiser(nn.Module):
    def __init__(self, wide=112):
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(192, wide), nn.LayerNorm(wide), nn.SiLU(), nn.Linear(wide, wide)
        )
        self.trunk = nn.ModuleList([NoiseContext(wide, d) for d in (1, 2, 5, 9)])
        self.temporal = nn.Sequential(
            nn.LayerNorm(wide), nn.Linear(wide, wide), nn.SiLU(), nn.Linear(wide, 64)
        )
        self.stationary = nn.Sequential(
            nn.LayerNorm(wide), nn.Linear(wide, wide), nn.SiLU(), nn.Linear(wide, 68)
        )
        self.register_buffer("window", torch.hann_window(512))

    def waveform(self, x):
        return torch.stft(
            x, 512, 160, window=self.window, return_complex=True, pad_mode="constant"
        )

    def power(self, z):
        b, f, t = z.shape
        return z.abs().square()[:, :256, :].transpose(1, 2).reshape(b, t, 64, 4).sum(-1)

    def forward(self, p, valid):
        active = valid[:, :, None].float()
        n = active.sum(1, keepdim=True).clamp_min(1.0)
        a = p * active
        a = a / ((a.sum(1, keepdim=True) / n).mean(-1, keepdim=True) + 1.0e-7)
        log = (a + 1.0e-6).log().clamp(-12.0, 8.0)
        mean = (log * active).sum(1, keepdim=True) / n
        xx = torch.cat(
            [log * 0.21, (log - mean) * 0.35, mean.expand_as(log) * 0.20], -1
        )
        h = self.input(xx) * active
        for b in self.trunk:
            h = b(h, active)
        loc = self.temporal(h).float()
        stat = self.stationary(h.float().sum(1, keepdim=True) / n).float()
        direct = stat[..., :64] + loc
        return direct, stat[:, 0, -4:]

    def apply_mask(self, x, mode):
        length = [len(z) for z in x]
        d = self.window.device
        a = nn.utils.rnn.pad_sequence(
            [torch.as_tensor(z, device=d) for z in x], batch_first=True
        )
        z = self.waveform(a)
        feat = self.power(z)
        t = torch.arange(feat.size(1), device=d)
        valid = t[None] * 160 <= torch.tensor(length, device=d)[:, None]
        sub, info = self(feat, valid)
        duty = info[:, 0].sigmoid()
        if mode == "mild":
            gain = 0.55 * (duty - 0.3).div(0.54).clamp(0, 1)
        elif mode == "auto":
            gain = 0.84 * (duty - 0.42).div(0.38).clamp(0, 1)
        elif mode == "select":
            gain = 0.85 * (duty - 0.75).div(0.19).clamp(0, 1)
        elif mode == "safe":
            gain = 0.87 * (duty - 0.88).div(0.07).clamp(0, 1)
        elif mode == "all":
            gain = torch.ones_like(duty) * 0.81
        else:
            raise ValueError(mode)
        if not torch.any(gain):
            return list(x), duty.cpu().tolist()
        mask = 0.06 + 0.94 * sub.sigmoid()
        mag = 1.0 - gain[:, None, None] * (1.0 - mask)
        band = F.interpolate(
            mag.reshape(-1, 1, 64), size=256, mode="linear", align_corners=False
        )
        band = (
            F.pad(band, (0, 1), mode="replicate")
            .reshape(*mag.shape[:2], 257)
            .transpose(1, 2)
        )
        wave = torch.istft(z * band, 512, 160, window=self.window, length=a.shape[1])
        wave = (
            wave
            * (
                (a.square().mean(1, keepdim=True) + 1.0e-10)
                / (wave.square().mean(1, keepdim=True) + 1.0e-10)
            ).sqrt()
        )
        wave = wave.cpu().numpy()
        return [
            u if not c else np.ascontiguousarray(v[: len(u)])
            for u, v, c in zip(x, wave, gain.tolist())
        ], duty.cpu().tolist()
