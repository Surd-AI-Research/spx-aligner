"""SPX inference operations. No manifest, teacher, or network access is needed."""

from __future__ import annotations
import json
import copy
import math
import unicodedata
from contextvars import ContextVar
from functools import lru_cache
from hashlib import blake2b
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import isotonic_regression
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from transformers import Wav2Vec2Model
from tokenizers import Tokenizer, models, pre_tokenizers
from torchaudio.functional import melscale_fbanks
from numba import njit
from . import gating
from .transcript import ACTION_RE as ACTION_RE, units

runtime_device = ContextVar("spx_execution_device", default=torch.device("cpu"))
runtime_precision = ContextVar("spx_precision", default="auto")


def autocast():
    d = runtime_device.get()
    p = runtime_precision.get()
    dtype = torch.float16 if p == "fp16" else torch.bfloat16
    return torch.autocast(
        device_type=d.type,
        dtype=dtype,
        enabled=d.type == "cuda"
        and p in ("bf16", "fp16", "auto")
        and (p == "fp16" or torch.cuda.is_bf16_supported()),
    )


EVENTS = ("laugh", "cough", "breath", "sigh", "clear throat")

VOCAB = 16384

TEXT_WIDTH = 192

STRIDE = 0.02

CENTER = 0.0125


def unit_ids(text):
    result = []
    for u in units(text):
        word = u.text.casefold()
        parts = [
            "word:" + word,
            *word[:4],
            *[word[i : i + 2] for i in range(min(4, len(word) - 1))],
        ]
        ids = [
            1
            + int.from_bytes(blake2b(p.encode(), digest_size=4).digest(), "big")
            % (VOCAB - 1)
            for p in parts
        ]
        result.append(ids + [0] * (9 - len(ids)))
    return result


# All internal long-form windows belong to a single recording. Preserve the
# original window context while isolating different recordings in a batch.
within_recording = ContextVar("spx_within_recording", default=False)


class ClipGroupNorm(nn.GroupNorm):
    """Exclude right padding from the time statistics of each convolution channel."""

    frame_counts = None
    reference_tail = False

    def forward(self, x):
        counts = self.frame_counts
        if counts is None:
            return super().forward(x)
        # Autocast runs GroupNorm in FP32 even for BF16 convolution outputs.
        # Reuse the original affine parameters and normalize only valid frames.
        out = x.new_zeros(x.shape, dtype=self.weight.dtype)
        for i, count in enumerate(counts):
            clip = x[i : i + 1, :, :count]
            if self.reference_tail:
                # A fixed zero reference for channel statistics only. No samples
                # are appended to the waveform or passed on to the encoder.
                clip = F.pad(clip, (0, count // 2))
            out[i : i + 1, :, :count] = super().forward(clip)[..., :count]
        return out


class AlignmentModel(nn.Module):
    def __init__(self, base, pretrained, checkpointing=False):
        super().__init__()
        if pretrained:
            raise ValueError("Supply an SPX model directory")
        else:
            from transformers import Wav2Vec2Config

            config = Wav2Vec2Config.from_pretrained(str(base), local_files_only=True)
            config.mask_time_prob = config.layerdrop = 0
            config._attn_implementation = "sdpa"
            self.audio = Wav2Vec2Model(config)
        first = self.audio.feature_extractor.conv_layers[0]
        norm = first.layer_norm
        first.layer_norm = ClipGroupNorm(norm.num_groups, norm.num_channels, norm.eps)
        self.audio.freeze_feature_encoder()
        if checkpointing:
            self.audio.gradient_checkpointing_enable()
        width = self.audio.config.hidden_size
        self.embed = nn.Embedding(VOCAB, TEXT_WIDTH, padding_idx=0)
        self.position = nn.Embedding(512, TEXT_WIDTH)
        layer = nn.TransformerEncoderLayer(
            TEXT_WIDTH,
            4,
            4 * TEXT_WIDTH,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            dropout=0.07,
        )
        self.text = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.audio_proj = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * TEXT_WIDTH)
        )
        self.text_proj = nn.Sequential(
            nn.LayerNorm(TEXT_WIDTH), nn.Linear(TEXT_WIDTH, 2 * TEXT_WIDTH)
        )
        self.frame_audio = nn.Linear(width, TEXT_WIDTH)
        self.frame_text = nn.Linear(TEXT_WIDTH, TEXT_WIDTH)
        self.frame_blank = nn.Linear(width, 1)
        self.events = nn.Sequential(
            nn.Conv1d(width, 192, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(192, len(EVENTS), 1),
        )

    def forward(self, audio, sample_mask, ids):
        features = self.audio(audio, attention_mask=sample_mask).last_hidden_state
        mask = self.audio._get_feature_vector_attention_mask(
            features.shape[1], sample_mask
        )
        positions = torch.arange(ids.shape[1], device=ids.device)
        token = (ids != 0).any(-1)
        text = self.embed(ids).sum(dim=2) / (ids != 0).sum(-1).clamp_min(1).unsqueeze(
            -1
        )
        text = self.text(text + self.position(positions), src_key_padding_mask=~token)
        query = self.text_proj(text).unflatten(-1, (2, TEXT_WIDTH))
        key = self.audio_proj(features).unflatten(-1, (2, TEXT_WIDTH))
        edges = torch.einsum("bued,bted->buet", query, key) / TEXT_WIDTH**0.5
        acoustic_progress = (
            torch.arange(edges.shape[-1], device=ids.device)
            / mask.sum(-1).clamp_min(1)[:, None]
        )
        textual_progress = (
            positions[:, None] + torch.arange(2, device=ids.device, dtype=torch.float32)
        ) / token.sum(1).clamp_min(1)[:, None, None]
        edges = (
            edges
            - 7
            * (
                acoustic_progress[:, None, None, :] - textual_progress.unsqueeze(-1)
            ).square()
        )
        edges = edges.float().masked_fill(~mask[:, None, None, :], -10000.0)
        frame = (
            self.frame_audio(features)
            @ self.frame_text(text).transpose(1, 2)
            / TEXT_WIDTH**0.5
        )
        frame = frame.float().masked_fill(~token[:, None, :], -10000.0)
        frame = torch.cat((frame, self.frame_blank(features).float()), dim=-1)
        return (
            edges,
            self.events(features.transpose(1, 2)).transpose(1, 2).float(),
            mask,
            frame,
        )


def collate(batch):
    rows, waves, tokens = zip(*batch, strict=True)
    length = max(map(len, waves))
    size = max(map(len, tokens))
    audio = torch.zeros((len(rows), length))
    samples = torch.zeros_like(audio, dtype=torch.bool)
    ids = torch.zeros((len(rows), size, 9), dtype=torch.long)
    spans = torch.zeros((len(rows), size, 2))
    sigma = torch.full_like(spans, 0.035)
    confidence = torch.zeros((len(rows), size))
    event_times = torch.full((len(rows), len(EVENTS), 2), -1.0)
    event_known = torch.zeros((len(rows), len(EVENTS)), dtype=torch.bool)
    event_presence = torch.zeros_like(event_known)
    for i, (row, wave, encoded) in enumerate(zip(rows, waves, tokens, strict=True)):
        audio[i, : len(wave)] = torch.from_numpy(wave)
        samples[i, : len(wave)] = True
        ids[i, : len(encoded)] = torch.tensor(encoded)
        for j, label in enumerate(row.get("labels", ())):
            if label is not None:
                a, b, width = label
                spans[i, j] = torch.tensor([a, b])
                sigma[i, j] = max(0.014, width / 5)
                confidence[i, j] = min(1.0, 0.115 / max(0.04, width))
        for kind in row.get("event_known", ()):
            event_known[i, EVENTS.index(kind)] = True
        for kind, a, b in row.get("event_spans", ()):
            event_times[i, EVENTS.index(kind)] = torch.tensor([a, b])
            event_known[i, EVENTS.index(kind)] = True
        for kind in row.get("event_presence", ()):
            event_presence[i, EVENTS.index(kind)] = True
    return (
        rows,
        (
            audio,
            samples,
            ids,
            spans,
            sigma,
            confidence,
            event_times,
            event_known,
            event_presence,
        ),
    )


AUDIO_LAYERS = (0, 11, 23)

TEXT_LAYERS = (0, 13, 27)

WIDTH = 1024

TICK = 0.08

CLASSES = 376

AUDIO_START, AUDIO_END, STAMP = (151669, 151670, 151705)


def tokenizer(folder):
    t = Tokenizer(
        models.BPE.from_file(str(folder / "vocab.json"), str(folder / "merges.txt"))
    )
    t.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                __import__("tokenizers").Regex(
                    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                ),
                "isolated",
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    return t


class BPE:
    def __init__(self, folder, mapping):
        self.t = tokenizer(folder)
        self.vocab = {idx: i + 1 for i, idx in enumerate(mapping)}
        self.start, self.end, self.stamp = (
            self.vocab[k] for k in (AUDIO_START, AUDIO_END, STAMP)
        )

    @lru_cache(maxsize=65536)
    def unit(self, word):
        result = []
        for idx in self.t.encode(word, add_special_tokens=False).ids:
            if idx in self.vocab:
                result.append(self.vocab[idx])
            else:
                result.extend(
                    (
                        self.vocab[self.t.token_to_id(char)]
                        for char in self.t.id_to_token(idx)
                    )
                )
        return result

    def collate(self, batch):
        rows, waves, _ = zip(*batch, strict=True)
        prefixes = []
        indices = []
        for row in rows:
            prefix = [self.end]
            indexes = []
            for unit in units(row["text"]):
                prefix.extend(self.unit(unit.text))
                indexes.append((len(prefix), len(prefix) + 1))
                prefix.extend((self.stamp, self.stamp))
            prefixes.append(prefix)
            indices.append(indexes)
        tokens = torch.zeros((len(rows), max(map(len, prefixes))), dtype=torch.long)
        slots = torch.zeros((len(rows), max(map(len, indices)), 2), dtype=torch.long)
        for i, (ids, idx) in enumerate(zip(prefixes, indices, strict=True)):
            tokens[i, : len(ids)] = torch.tensor(ids)
            slots[i, : len(idx)] = torch.tensor(idx)

        _, data = collate(batch)
        return (rows, (data[0], data[1], tokens, slots, *data[3:6]))


class AudioBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(WIDTH)
        self.final_layer_norm = nn.LayerNorm(WIDTH)
        self.self_attn = nn.ModuleDict(
            {
                k: nn.Linear(WIDTH, WIDTH)
                for k in ("q_proj", "k_proj", "v_proj", "out_proj")
            }
        )
        self.fc1 = nn.Linear(WIDTH, 4096)
        self.fc2 = nn.Linear(4096, WIDTH)

    def forward(self, x, mask):
        state = self.self_attn_layer_norm(x)
        b, t, _ = state.shape
        q, k, v = [
            self.self_attn[key](state).view(b, t, 16, 64).transpose(1, 2)
            for key in ("q_proj", "k_proj", "v_proj")
        ]
        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])
        x = x + self.self_attn["out_proj"](
            attention.transpose(1, 2).reshape(b, t, WIDTH)
        )
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class TextBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(WIDTH, eps=1e-06)
        self.post_attention_layernorm = nn.RMSNorm(WIDTH, eps=1e-06)
        self.self_attn = nn.ModuleDict(
            {
                k: nn.Linear(a, b, bias=False)
                for k, a, b in (
                    ("q_proj", 1024, 2048),
                    ("k_proj", 1024, 1024),
                    ("v_proj", 1024, 1024),
                    ("o_proj", 2048, 1024),
                )
            }
        )
        self.self_attn["q_norm"] = nn.RMSNorm(128, eps=1e-06)
        self.self_attn["k_norm"] = nn.RMSNorm(128, eps=1e-06)
        self.mlp = nn.ModuleDict(
            {
                k: nn.Linear(a, b, bias=False)
                for k, a, b in (
                    ("up_proj", 1024, 3072),
                    ("gate_proj", 1024, 3072),
                    ("down_proj", 3072, 1024),
                )
            }
        )

    def forward(self, x, rotary):
        state = self.input_layernorm(x)
        b, t, _ = state.shape
        q, k, v = [
            self.self_attn[key](state).view(b, t, -1, 128).transpose(1, 2)
            for key in ("q_proj", "k_proj", "v_proj")
        ]
        cos, sin = rotary

        def rotate(value):
            first, second = value.chunk(2, dim=-1)
            return (value * cos + torch.cat((-second, first), dim=-1) * sin).to(
                value.dtype
            )

        q = rotate(self.self_attn["q_norm"](q))
        k = rotate(self.self_attn["k_norm"](k))
        attended = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True
        )
        x = x + self.self_attn["o_proj"](attended.transpose(1, 2).reshape(b, t, 2048))
        state = self.post_attention_layernorm(x)
        return x + self.mlp["down_proj"](
            F.silu(self.mlp["gate_proj"](state)) * self.mlp["up_proj"](state)
        )


def clip_spectrum(wave, lengths, window):
    """Center a 400-sample FFT on each signal's own reflected endpoints."""
    if len(wave) == 1 or within_recording.get():
        return torch.stft(wave, 400, 160, window=window, return_complex=True)
    # Reflection at the end of the padded batch changes the last real mel frames.
    # Supply the same context that torch.stft would use for each unpadded clip.
    tail = torch.arange(200, device=wave.device)[None]
    end = lengths[:, None]
    reflected = wave.gather(1, end - 2 - tail)
    padded = F.pad(wave, (200, 200), mode="reflect")
    padded.scatter_(1, end + 200 + tail, reflected)
    return torch.stft(
        padded, 400, 160, window=window, return_complex=True, center=False
    )


class PrunedAligner(nn.Module):
    def __init__(self, bpe, mapping):
        super().__init__()
        self.start = bpe.start
        self.mapping = mapping
        self.conv2d1 = nn.Conv2d(1, 480, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(480, 480, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(480, 480, 3, 2, padding=1)
        self.conv_out = nn.Linear(7680, WIDTH, bias=False)
        self.audio = nn.ModuleList((AudioBlock() for _ in AUDIO_LAYERS))
        self.ln_post = nn.LayerNorm(WIDTH)
        self.proj1 = nn.Linear(WIDTH, WIDTH)
        self.proj2 = nn.Linear(WIDTH, WIDTH)
        self.embed = nn.Embedding(len(mapping) + 1, WIDTH, padding_idx=0)
        self.decoder = nn.ModuleList((TextBlock() for _ in TEXT_LAYERS))
        self.norm = nn.RMSNorm(WIDTH, eps=1e-06)
        self.head = nn.Linear(WIDTH, CLASSES, bias=False)
        self.register_buffer("window", torch.hann_window(400), persistent=False)
        self.register_buffer(
            "mel",
            melscale_fbanks(
                201, 0, 8000, 128, 16000, norm="slaney", mel_scale="slaney"
            ),
            persistent=False,
        )
        theta = torch.arange(13)[:, None] * 10000 ** (
            -torch.arange(512).float()[None, :] / 511
        )
        self.register_buffer(
            "audio_pos", torch.cat((theta.sin(), theta.cos()), dim=-1), persistent=False
        )
        self.register_buffer(
            "inv_freq",
            1000000 ** (-torch.arange(0, 128, 2).float() / 128),
            persistent=False,
        )
        for conv in (self.conv2d1, self.conv2d2, self.conv2d3):
            conv.requires_grad_(False)

    def forward(self, waves, samples, tokens, slots):
        batch = len(waves)
        with torch.no_grad(), torch.autocast(runtime_device.get().type, enabled=False):
            counts = samples.sum(-1)
            spectrum = clip_spectrum(waves.float(), counts, self.window)
            f = spectrum.abs().square()[..., :-1]
            mel = (f.transpose(1, 2) @ self.mel).clamp_min(1e-10).log10()
            lengths = counts // 160
            keep = (
                torch.arange(mel.shape[1], device=waves.device)[None, :]
                < lengths[:, None]
            )
            peak = mel.masked_fill(~keep[:, :, None], -30).amax((1, 2), keepdim=True)
            mel = ((torch.maximum(mel, peak - 8) + 4) / 4).masked_fill(
                ~keep[:, :, None], 0
            )
            mel = F.pad(mel, (0, 0, 0, -mel.shape[1] % 100))
        chunks = mel.reshape(-1, 100, 128).transpose(1, 2).unsqueeze(1)
        with torch.no_grad():
            conv = torch.cat(
                [
                    F.gelu(self.conv2d3(F.gelu(self.conv2d2(F.gelu(self.conv2d1(c))))))
                    for c in chunks.split(16)
                ]
            )
        x = self.conv_out(conv.permute(0, 3, 1, 2).flatten(2))
        x = (x + self.audio_pos.to(x.dtype)).reshape(batch, -1, WIDTH)
        pos = torch.arange(x.shape[1], device=waves.device)
        audio_lengths = lengths // 100 * 13 + (lengths % 100 + 7) // 8
        valid = pos[None, :] < audio_lengths[:, None]
        audio_mask = (pos[:, None] // 104 == pos[None, :] // 104)[None, :, :] & valid[
            :, None, :
        ]
        for block in self.audio:
            x = block(x, audio_mask)
        x = self.proj2(F.gelu(self.proj1(self.ln_post(x))))
        start = self.embed(torch.full((batch, 1), self.start, device=waves.device))
        prefix = F.pad(
            torch.cat((start.to(x.dtype), x.masked_fill(~valid[:, :, None], 0)), dim=1),
            (0, 0, 0, tokens.shape[1]),
        )
        positions = (
            1
            + audio_lengths[:, None]
            + torch.arange(tokens.shape[1], device=waves.device)[None, :]
        )
        x = prefix.scatter(
            1,
            positions[:, :, None].expand(-1, -1, WIDTH),
            self.embed(tokens).to(prefix.dtype),
        )
        theta = torch.outer(
            torch.arange(x.shape[1], device=x.device).float(), self.inv_freq
        )
        theta = torch.cat((theta, theta), dim=-1)
        pos_embedding = (theta.cos(), theta.sin())
        for block in self.decoder:
            x = block(x, pos_embedding)
        at = (slots + 1 + audio_lengths[:, None, None]).flatten(1)
        selected = x.gather(1, at[:, :, None].expand(-1, -1, WIDTH))
        logits = self.head(self.norm(selected)).float().reshape(batch, -1, 2, CLASSES)
        last = (counts + 640) // 1280
        return logits.masked_fill(
            torch.arange(CLASSES, device=x.device)[None, None, None, :]
            > last[:, None, None, None],
            -10000.0,
        )


class JointAligner(nn.Module):
    def __init__(self, legacy_config, qwen_config):
        super().__init__()
        self.legacy = AlignmentModel(legacy_config, False)
        mapping = json.loads((qwen_config / "vocab-map.json").read_text())
        self.tokenizer = BPE(qwen_config / "teacher-source", mapping)
        self.qwen = PrunedAligner(self.tokenizer, mapping)
        self.gate = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def batch(self, items):
        rows, legacy = collate(items)
        _, qwen = self.tokenizer.collate(items)
        return (rows, (legacy, qwen[2], qwen[3]))

    def forward(self, audio, sample_mask, ids, tokens, slots):
        length = sample_mask.sum(-1).clamp_min(1)
        centered = (
            audio - (audio * sample_mask).sum(-1, keepdim=True) / length[:, None]
        ) * sample_mask
        variance = centered.square().sum(-1, keepdim=True) / length[:, None]
        normalized = centered * torch.rsqrt(variance + 1e-07)
        edges, events, valid, frames = self.legacy(normalized, sample_mask, ids)
        native = self.qwen(audio, sample_mask, tokens, slots)
        time = torch.arange(edges.shape[-1], device=edges.device) * STRIDE + CENTER
        max_tick = (
            (length / 16000 / TICK)
            .round()
            .long()
            .clamp(min=1, max=native.shape[-1] - 1)
        )
        position = torch.minimum(time[None, :] / TICK, max_tick[:, None])
        lower = position.long()
        upper = torch.minimum(lower + 1, max_tick[:, None])
        shape = (*native.shape[:-1], time.numel())
        qlo = native.gather(-1, lower[:, None, None, :].expand(shape))
        qhi = native.gather(-1, upper[:, None, None, :].expand(shape))
        qscore = torch.lerp(
            qlo.float(), qhi.float(), (position - lower)[:, None, None, :]
        )
        qscore = qscore.masked_fill(~valid[:, None, None, :], -10000.0)
        left = F.log_softmax(edges.float(), dim=-1)
        right = F.log_softmax(qscore, dim=-1)

        def confidence(logp):
            peak, at = logp.max(-1)
            entropy = -(logp.exp() * logp).sum(-1)
            return (peak, at, entropy)

        lpeak, la, lh = confidence(left)
        rpeak, ra, rh = confidence(right)
        lengths = valid.sum(-1).clamp_min(1)[:, None, None].expand_as(lpeak)
        features = torch.stack(
            (
                lpeak,
                rpeak,
                lh,
                rh,
                la / lengths,
                ra / lengths,
                (la - ra).abs() * STRIDE,
                torch.log1p(lengths * STRIDE),
            ),
            dim=-1,
        )
        gate = self.gate(features.float()).float().squeeze(-1).clamp(-4, 4)
        fused = torch.logaddexp(
            left + F.logsigmoid(gate)[..., None], right + F.logsigmoid(-gate)[..., None]
        )
        return ((fused, events, valid, frames), native)


def examples(items):
    return [(r, wave, unit_ids(r["text"])) for r, wave in items]


def level(audio, mask):
    x = audio.float() * mask
    n = mask.sum(-1, keepdim=True).clamp_min(1)
    rms = (
        ((x - x.sum(-1, keepdim=True) / n).square() * mask)
        .sum(-1, keepdim=True)
        .div(n)
        .sqrt()
    )
    peak = x.abs().amax(-1, keepdim=True)
    target = torch.full_like(rms, 0.063)
    gain = torch.minimum(
        target / rms.clamp_min(1e-07), 0.98 / peak.clamp_min(1e-07)
    ).clamp_max(100)
    return x * torch.where(rms < 1e-05, torch.ones_like(gain), gain)


def attach(net):
    def hook(module, args):
        x, m, *tail = args
        return (level(x, m), m, *tail)

    return net.qwen.register_forward_pre_hook(hook)


class Bound(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, 128), nn.GELU(), nn.Dropout(0.15)
        )
        self.c = nn.Sequential(
            nn.Conv1d(128, 128, 5, padding=2),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Conv1d(128, 8, 3, padding=1),
        )

    def forward(self, x):
        y = self.c(self.net(x.float()).transpose(1, 2))
        return y.transpose(1, 2).reshape(len(x), -1, 2)


def adjust(spans, logits):
    z = np.array(spans, copy=True)
    good = np.isfinite(z).all(1)
    if not good.any():
        return z
    q = z[good].copy()
    t = 0.005 * np.arange(len(logits)) + 0.005
    ii = np.round((q - 0.005) / 0.005).astype(int)[..., None] + np.arange(-12, 13)
    ii = ii.clip(0, len(t) - 1)
    gap = t[ii] - q[..., None]
    score = logits[ii, np.arange(2)[None, :, None]]
    weights = np.exp(np.clip(0.85 * score, -10, 10) - 0.5 * (gap / 0.028) ** 2)
    delta = (weights * gap).sum(-1) / weights.sum(-1)
    refined = q + delta.clip(-0.035, 0.035)
    limits = (q.flatten()[1:] + q.flatten()[:-1]) / 2
    lo = np.r_[0, limits].reshape(-1, 2)
    hi = np.r_[limits, np.inf].reshape(-1, 2)
    refined = np.clip(refined, lo, hi)
    valid = refined[:, 1] - refined[:, 0] >= 0.006
    z[good] = np.where(valid[:, None], refined, q)
    return z


def pack(net, g, waves):
    # The model lock covers pack and inference. Always reset for unpadded calls.
    length = [len(wave) for wave in waves]
    first = net.legacy.audio.feature_extractor.conv_layers[0]
    kernel, step = first.conv.kernel_size[0], first.conv.stride[0]
    independent = not within_recording.get()
    reference = independent and g[0]["language"] == "en"
    first.layer_norm.reference_tail = reference
    first.layer_norm.frame_counts = (
        None
        if not independent or (not reference and min(length) == max(length))
        else tuple((n - kernel) // step + 1 for n in length)
    )
    if hasattr(net, "_spx_geometry"):
        # Include every pass, including the long-form coarse pass. Collation pads to
        # the longest raw item. SDPA skips its bias when all feature lengths agree.
        # The caller holds the aligner lock throughout this forward pass.
        field, stride = net._spx_geometry
        net.legacy.audio.encoder._spx_all_valid = (min(length) - field) // stride == (
            max(length) - field
        ) // stride
    _, (a, t, s) = net.batch(examples(list(zip(g, waves))))
    return [v.to(runtime_device.get(), non_blocking=True) for v in (*a[:3], t, s)]


def capture(net, detach=True):
    c = {}
    handles = []

    def grab(name, pre=False):
        def f(m, args, y=None):
            x = args[0] if pre else y
            if name == "audio":
                x = x.last_hidden_state
            c[name] = x.detach() if detach else x

        return f

    for name, m, pre in [
        ("audio", net.legacy.audio, False),
        ("text", net.legacy.text, False),
        ("q", net.qwen.head, True),
        ("gate", net.gate, False),
        ("k", net.legacy.audio_proj, False),
        ("u", net.legacy.text_proj, False),
    ]:
        handles.append(
            m.register_forward_pre_hook(grab(name, True))
            if pre
            else m.register_forward_hook(grab(name))
        )
    c["handles"] = handles
    return c


def emit(net, c, inputs):
    x, mask, ids, bpe, slots = inputs
    with autocast():
        (joint, _, valid, frames), native = net(x, mask, ids, bpe, slots)
        B, J, _, T = joint.shape
        raw = torch.einsum(
            "bued,bted->buet",
            c["u"].reshape(B, J, 2, 192),
            c["k"].reshape(B, T, 2, 192),
        ) / math.sqrt(192.0)
    t = torch.arange(T, device=x.device)
    a = t[None, :] / valid.sum(-1).clamp_min(1)[:, None]
    n = (ids != 0).any(-1).sum(-1).clamp_min(1)
    p = (
        torch.arange(J, device=x.device)[:, None]
        + torch.arange(2, device=x.device, dtype=torch.float32)
    ) / n[:, None, None]
    left = (
        (raw.float() - 7 * (a[:, None, None] - p[..., None]).square())
        .masked_fill(~valid[:, None, None], -10000.0)
        .log_softmax(-1)
    )
    clock = torch.minimum(
        ((t * 0.02 + CENTER) / 0.08)[None],
        (mask.sum(-1) / 1280).round().clamp(1, native.shape[-1] - 1)[:, None],
    )
    lo = clock.long()
    hi = torch.minimum(
        lo + 1,
        (mask.sum(-1) / 1280).round().long().clamp(1, native.shape[-1] - 1)[:, None],
    )
    right = torch.lerp(
        native.gather(-1, lo[:, None, None].expand_as(left)),
        native.gather(-1, hi[:, None, None].expand_as(left)),
        (clock - lo)[:, None, None],
    )
    right = right.masked_fill(~valid[:, None, None], -10000.0).log_softmax(-1)
    return (joint, frames, valid, left, right, native)


def clean(q, sec):
    z = np.array(q, dtype=np.float32, copy=True)
    if not len(z):
        return []
    z[:, 0] = np.maximum(z[:, 0], 0)
    z[:, 1] = np.minimum(z[:, 1], sec)
    return [
        [round(float(a), 4), round(float(b), 4)]
        if np.isfinite(a + b) and b - a >= 0.005
        else None
        for a, b in z
    ]


class Shift(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 48), nn.GELU())
        self.out = nn.Sequential(
            nn.Linear(48 * 9 + 3, 192), nn.GELU(), nn.Dropout(0.15), nn.Linear(192, 33)
        )

    def forward(self, x, a):
        return self.out(torch.cat([self.proj(x.float()).flatten(1), a], 1))


class Edges(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 40), nn.GELU())
        self.reg = nn.Sequential(
            nn.Linear(40 * 9 + 5, 144), nn.GELU(), nn.Dropout(0.15), nn.Linear(144, 41)
        )

    def forward(self, x, a):
        return self.reg(torch.cat([self.enc(x.float()).flatten(1), a], 1))


class Refiners(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = Bound()
        self.shift = Shift()
        self.edge = Edges()

    def run(self, g, waves, raw, v, mode="adaptive"):
        if mode == "none" or g[0]["language"] != "en":
            return [clean(q, r["seconds"]) for r, q in zip(g, raw)]
        logits = self.head(v).cpu().numpy()
        ii = []
        aux = []
        where = []
        spans = []
        for i, (r, w, q) in enumerate(zip(g, waves, raw)):
            n = (len(w) - 400) // 320 + 1
            b = adjust(q, logits[i, : 4 * n])
            spans.append(b)
            for j, (a, e) in enumerate(b):
                if not 0 <= a < e or e - a < 0.006:
                    continue
                t = (a - 0.0125) / 0.02
                k = round(t)
                ii.append(
                    [min(n - 1, max(0, k + h)) + i * v.size(1) for h in range(-4, 5)]
                )
                aux.append([t - k, min(e - a, 0.5) * 5, (a - q[j, 0]) * 40])
                where.append((i, j))
        if ii:
            x = v.flatten(0, 1)[torch.tensor(ii, device=runtime_device.get())].half()
            a = torch.tensor(aux, dtype=torch.float32, device=runtime_device.get())
            delta = (
                self.shift(x, a).softmax(-1)
                * torch.arange(-80, 81, 5, device=runtime_device.get())
            ).sum(-1).clamp(-45, 45).cpu().numpy() / 1000
            for (i, j), d in zip(where, delta):
                q = spans[i]
                lo = max(0, q[j - 1, 0]) if j else 0
                hi = q[j, 1] - 0.006
                if j + 1 < len(q) and np.isfinite(q[j + 1, 0]):
                    hi = min(hi, q[j + 1, 0])
                if lo <= hi:
                    q[j, 0] = np.clip(q[j, 0] + d, lo, hi)
        pred = [clean(q, r["seconds"]) for r, q in zip(g, spans)]
        if mode == "p12":
            return pred
        base0 = copy.deepcopy(pred)
        loc = []
        meta = []
        idx = []
        for i, q in enumerate(pred):
            n = (len(waves[i]) - 400) // 320 + 1
            for j, b in enumerate(q):
                if b is None or b[1] - b[0] < 0.006:
                    continue
                for h in (0, 1):
                    t = (b[h] - 0.0125) / 0.02
                    k = round(t)
                    idx.append(
                        [
                            i * v.shape[1] + min(n - 1, max(0, k + d))
                            for d in range(-4, 5)
                        ]
                    )
                    gap = b[0] - q[j - 1][1] if j and q[j - 1] else 0.5
                    post = q[j + 1][0] - b[1] if j + 1 < len(q) and q[j + 1] else 0.5
                    meta.append(
                        [
                            t - k,
                            h,
                            min(0.5, b[1] - b[0]) * 4,
                            np.clip(gap, -0.3, 0.3) * 4,
                            np.clip(post, -0.3, 0.3) * 4,
                        ]
                    )
                    loc.append((i, j, h))
        if idx:
            x = v.flatten(0, 1)[torch.tensor(idx, device=runtime_device.get())].half()
            a = torch.tensor(meta, dtype=torch.float32, device=runtime_device.get())
            delta = (
                self.edge(x, a).softmax(1)
                * torch.arange(-100, 101, 5, device=runtime_device.get())
            ).sum(1).clamp(-35, 35).cpu().numpy() * 0.00075
            for (i, j, h), d in zip(loc, delta):
                s, e = pred[i][j]
                pred[i][j] = (
                    [max(0, min(e - 0.006, s + float(d))), e]
                    if h == 0
                    else [s, min(g[i]["seconds"], max(s + 0.006, e + float(d)))]
                )
        return [gating.apply(w, "en", p, b) for w, p, b in zip(waves, pred, base0)]


def cpuarr(outputs, g):
    joint, frames, valid, left, right, native = outputs
    pos = valid.sum(-1).tolist()
    z = torch.stack([joint, left, right], 1).float().cpu().numpy()
    fr = frames.float().cpu().numpy()
    return [
        (
            q[:, : len(r["words"]), :, :n].copy(),
            np.column_stack([f[:n, : len(r["words"])], f[:n, -1]]),
        )
        for q, f, r, n in zip(z, fr, g, pos)
    ]


@lru_cache(1)
def filters(device):
    return (
        torch.hann_window(400, device=runtime_device.get()),
        melscale_fbanks(201, 0, 8000, 80, 16000, norm="slaney", mel_scale="slaney").to(
            runtime_device.get()
        ),
    )


def spectral(x, mask, k):
    win, fb = filters(x.device)
    with torch.autocast(runtime_device.get().type, enabled=False):
        x = (x - x.sum(-1, keepdim=True) / mask.sum(-1, keepdim=True)) * mask
        x = x * torch.rsqrt(
            x.square().sum(-1, keepdim=True) / mask.sum(-1, keepdim=True) + 1e-09
        )
        power = (
            clip_spectrum(x.float(), mask.sum(-1), win)
            .abs()
            .square()
            .transpose(1, 2)
        )
        p = power[:, 1 : 1 + 2 * k]
        mel = (p @ fb).clamp_min(1e-09).log().clamp(-13, 10) / 5
        pw = p.sum(-1).clamp_min(1e-08)
        lower = p[..., :15].sum(-1) / pw
        hi = p[..., 70:].sum(-1) / pw
        brightness = (p * torch.linspace(0, 1, p.shape[-1], device=x.device)).sum(
            -1
        ) / pw
        dm = mel[:, 1:] - mel[:, :-1]
        dm = F.pad(dm, (0, 0, 1, 0))
        active = (
            torch.arange(p.size(1), device=x.device)[None, :] + 1
        ) * 160 < mask.sum(-1, keepdim=True)
        extra = torch.stack(
            [
                pw.log() / 10,
                lower,
                hi,
                brightness,
                dm.abs().mean(-1),
                dm.relu().mean(-1),
                (-dm).relu().mean(-1),
                active.float(),
            ],
            dim=-1,
        )
        return torch.cat([mel, extra], dim=-1).masked_fill(~active[..., None], 0)


def hooks(net):
    c = capture(net)

    def inside(m, args, y):
        c["mid"] = (y[0] if isinstance(y, tuple) else y).detach()

    c["handles"].append(
        net.legacy.audio.encoder.layers[5].register_forward_hook(inside)
    )
    return c


def quant(x):
    x = x.float()
    s = x.abs().amax(-1, keepdim=True).clamp_min(0.0001) / 127
    return ((x / s).round().clamp(-127, 127).to(torch.int8), s.half())


def extract(c, inputs, out):
    x, mask, ids, tok, slots = inputs
    joint, frames, valid, left, right, native = out
    B, U, _, T = joint.shape
    zh = quant(torch.cat([c["audio"], c["mid"]], dim=1))
    q = quant(c["q"].view(B, U, 2, -1))
    length = mask.sum(-1) / 16000.0
    logits = torch.stack([joint, left, right], 1)
    rel = logits - logits.amax(-1, keepdim=True)
    code = (rel.clamp_min(-31.875) * -8).round().to(torch.uint8)
    fr = frames - frames.amax(-1, keepdim=True)
    return dict(
        wav=zh[0],
        ws=zh[1],
        q=q[0],
        qs=q[1],
        u=c["text"].half(),
        mel=spectral(x, mask, T).half(),
        dur=length,
        count=(ids != 0).any(-1).sum(1),
        nframes=valid.sum(-1),
        edges=code,
        frames=(fr.clamp_min(-31.875) * -8).round().to(torch.uint8),
    )


def pad(g, q, U):
    z = np.zeros((len(g), U, 2), "f")
    for i, (r, a) in enumerate(zip(g, q)):
        n = len(r["words"])
        if not np.isfinite(a).all():
            raise ValueError("invalid path")
        z[i, :n] = a
    return torch.as_tensor(z, device=runtime_device.get())


class Block(nn.Module):
    def __init__(self, width, k=5, d=1, drop=0.1):
        super().__init__()
        self.pre = nn.LayerNorm(width)
        self.f = nn.Conv1d(
            width, 2 * width, k, padding=k // 2 * d, dilation=d, groups=4
        )
        self.out = nn.Sequential(nn.Linear(width, width), nn.Dropout(drop))

    def forward(self, x):
        y = F.glu(self.f(self.pre(x).transpose(1, 2)).transpose(1, 2), -1)
        return x + self.out(y)


def stem(d, k, p=0.1):
    return nn.Sequential(nn.LayerNorm(d), nn.Dropout(p), nn.Linear(d, k), nn.GELU())


def denormal(x, m):
    return x.float() * m.float()


class Dense(nn.Module):
    def __init__(self, abl="all"):
        super().__init__()
        self.abl = abl
        self.high = stem(768, 112, 0.13)
        self.low = stem(768, 80, 0.15)
        self.stem = nn.Sequential(Block(192, 5), nn.LayerNorm(192), nn.Linear(192, 224))
        self.mel = nn.Sequential(stem(88, 64, 0.1), Block(64, 5))
        self.wave = nn.Sequential(
            nn.Linear(176, 144), Block(144, 7), Block(144, 5, 2), nn.LayerNorm(144)
        )
        self.txt = stem(192, 40, 0.18)
        self.lm = stem(1024, 40, 0.16)
        self.side = nn.Embedding(2, 16)
        self.context = nn.Sequential(
            nn.Linear(40 + 40 + 16 + 8, 128),
            nn.SiLU(),
            nn.Dropout(0.14),
            nn.Linear(128, 192),
        )
        self.seq = nn.Sequential(
            nn.Linear(144 + 22, 96), nn.SiLU(), Block(96, 5), Block(96, 5, 2)
        )
        self.body = nn.Sequential(
            Block(96, 5), Block(96, 5, 2), Block(96, 5, 4), nn.LayerNorm(96)
        )
        self.clf = nn.Sequential(nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 4))
        self.prior = nn.Parameter(torch.tensor([0.6, 0.6]))
        self.register_buffer("off", torch.arange(-24, 25), persistent=False)

    def forward(self, v, a, idx=None):
        B, U, _, T = v["edges"][:, 0].shape
        dur = v["dur"]
        n = v["count"]
        len_f = v["nframes"]
        device = a.device
        if idx is None:
            idx = (
                (torch.arange(U, device=device)[None, :] < n[:, None])
                .unsqueeze(-1)
                .expand(-1, -1, 2)
                .nonzero()
            )
        b, u, h = idx.unbind(1)
        w = denormal(v["wav"], v["ws"])
        hi, lo = w.chunk(2, dim=1)
        keep = (torch.arange(T, device=device)[None, :] < len_f[:, None]).unsqueeze(-1)
        h1 = self.high(hi)
        h2 = self.low(lo)
        if self.abl == "last":
            h2 = h2 * 0.0
        audio = self.stem(torch.cat((h1, h2), -1) * keep).view(B, 2 * T, 112)
        sm = self.mel(v["mel"].float())
        if self.abl == "last":
            sm = sm * 0.0
        audio = self.wave(torch.cat((audio, sm), -1) * keep.repeat_interleave(2, dim=1))
        if hasattr(self, "audio_features"):
            audio = self.audio_features(v, audio, keep.repeat_interleave(2, dim=1))
        text = self.txt(v["u"].float())[b, u]
        lm = self.lm(denormal(v["q"][b, u, h], v["qs"][b, u, h]))
        anchor = a[b, u, h]
        start, end = a[b, u].unbind(-1)
        left = torch.where(u > 0, a[b, (u - 1).clamp_min(0), 1], 0.0)
        right = torch.where(u + 1 < n[b], a[b, (u + 1).clamp_max(U - 1), 0], dur[b])
        meta = torch.stack(
            [
                (end - start).clamp(0, 1) * 3,
                (start - left).clamp(-0.2, 0.5) * 4,
                (right - end).clamp(-0.2, 0.5) * 4,
                start.clamp(0, 1),
                (dur[b] - end).clamp(0, 1),
                u / n[b],
                n[b] / dur[b].clamp_min(0.2) * 0.15,
                torch.log1p(dur[b]) * 0.33,
            ],
            -1,
        )
        if self.abl == "no_identity":
            text = text * 0
            lm = lm * 0
        bias, gain = self.context(torch.cat([text, lm, self.side(h), meta], -1)).chunk(
            2, -1
        )
        if getattr(self, "lexical", False):
            d, e = self.lexical_features(v, b, u, h).chunk(2, -1)
            bias = bias + d
            gain = gain + e
        ti = (anchor * 100).round().long()[:, None] + self.off[None, :]
        center = ti * 0.01
        delta = center - anchor[:, None]
        use = (ti > 0) & (ti <= 2 * len_f[b, None])
        frame_idx = torch.minimum((ti - 1).clamp_min(0), 2 * len_f[b, None] - 1)
        context = audio[b[:, None], frame_idx] * use[:, :, None]
        j20 = (center - 0.0125) * 50
        it = torch.minimum(j20.floor().long().clamp_min(0), len_f[b, None] - 1)
        jt = torch.minimum(it + 1, len_f[b, None] - 1)
        frac = (j20 - it).clamp(0, 1)
        e = v["edges"].permute(0, 2, 4, 1, 3)
        l = e[b[:, None], u[:, None], it].float()
        r = e[b[:, None], u[:, None], jt].float()
        scores = -torch.lerp(l, r, frac[..., None, None]) / 8
        f = v["frames"]
        words = torch.stack(
            [
                (u - 1).clamp_min(0),
                u,
                torch.minimum(u + 1, n[b] - 1),
                torch.zeros_like(u) + U,
            ],
            -1,
        )
        fl = f[b[:, None, None], it[..., None], words[:, None, :]].float()
        fr = f[b[:, None, None], jt[..., None], words[:, None, :]].float()
        frame = -torch.lerp(fl, fr, frac[..., None]) / 8
        grid = torch.stack(
            [
                delta * 8,
                (delta * 8).abs(),
                (center - start[:, None]).clamp(-0.3, 0.3) * 5,
                (center - end[:, None]).clamp(-0.3, 0.3) * 5,
                frac,
                use.float(),
            ],
            -1,
        )
        scores = scores.flatten(-2)
        aux = torch.cat([scores / 8, torch.exp(scores), frame / 8, grid], -1)
        if self.abl == "no_scores":
            aux = torch.cat([aux[..., :16] * 0, grid], -1)
        feat = self.seq(torch.cat([context, aux], -1))
        out = self.body(feat * (1 + gain[:, None, :]) + bias[:, None, :])
        logits = (
            self.clf(out)
            .float()
            .view(len(b), 49, 2, 2)[torch.arange(len(b), device=device), :, h, :]
            .flatten(1)
        )
        ticks = torch.stack([center - 0.005, center], dim=-1).flatten(1)
        if hasattr(self, "rescore"):
            logits, ticks = self.rescore(v, a, idx, out, logits, ticks)
        ok = (ticks >= 0) & (ticks <= dur[b, None] + 0.0002)
        decay = (
            F.softplus(self.prior[h, None])
            * 0.5
            * ((ticks - anchor[:, None]) / 0.08) ** 2
        )
        logits = (logits - decay).masked_fill(~ok, -10000.0)
        return (logits, ticks, idx)


inventory = "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH SIL CLOS FLAP".split()

code = {c: i + 1 for i, c in enumerate(inventory)}

alias = dict(
    IX="IH",
    AX="AH",
    AXR="ER",
    UX="UW",
    DX="FLAP",
    NX="FLAP",
    Q="CLOS",
    HV="HH",
    EL="L",
    EN="N",
    EM="M",
    ENG="NG",
    PAU="SIL",
    EPI="SIL",
    H="HH",
    SILENCE="SIL",
    SIL="SIL",
)

alias["H#"] = "SIL"

alias["AX-H"] = "AH"


def norm(t):
    t = t.upper()
    if t.endswith("CL"):
        t = "CLOS"
    if (
        t not in alias
        and t not in code
        and (len(t) >= 3)
        and (t[-1] == "N")
        and (t[:-1] in code)
    ):
        t = t[:-1]
    t = alias.get(t, t)
    return code.get(t, 0)


@lru_cache(1)
def dictdata():
    table = {}
    with open(Path(__file__).with_name("cmudict-en-us.dict")) as f:
        for line in f:
            z = line.split()
            if not z or len(z) < 2 or z[0].endswith(")"):
                continue
            table[z[0]] = tuple((norm(t) for t in z[1:]))
    return table


@lru_cache(40000)
def pronunciation(s):
    d = dictdata()
    s = s.lower().replace("’", "'")
    return d.get(s) or d.get(s.strip("'")) or ()


def lexical(words):
    out = []
    for w in words:
        q = list(pronunciation(w))
        out.append((q[:4] + [0] * 4)[:4] + (q[::-1][:4] + [0] * 4)[:4])
    return np.array(out, np.int64)


C = len(inventory) + 1


def early_hook(net, c):
    def pr(mod, args, y):
        c["stem_input"] = args[0].detach()

    c["handles"].append(net.legacy.audio.feature_projection.register_forward_hook(pr))


def extra(v, c, g):
    B, U = v["u"].shape[:2]
    z = np.zeros((B, U, 8), np.int64)
    for j, r in enumerate(g):
        a = lexical(r["words"])
        z[j, : len(a)] = a
    v["pron"] = torch.as_tensor(z, device=runtime_device.get())
    v["early"], v["es"] = quant(c["stem_input"])
    return v


class PhoneDense(Dense):
    def __init__(self, feat=True, lex=True, ph=True):
        super().__init__()
        self.extra = feat
        self.lexical = lex
        self.ph = ph
        self.preconv = nn.Sequential(stem(512, 144, 0.12), nn.Linear(144, 2 * 96))
        self.post = nn.Sequential(
            nn.Linear(96, 144),
            Block(144, 5, 1, 0.08),
            nn.LayerNorm(144),
            nn.Linear(144, 144),
        )
        self.tokens = nn.Embedding(C, 16, padding_idx=0)
        self.g2p = nn.Sequential(
            nn.Linear(16 * 12, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Linear(160, 192),
        )
        self.phones = nn.Sequential(
            nn.LayerNorm(144), nn.Linear(144, 128), nn.SiLU(), nn.Linear(128, 2 * C)
        )
        self.confuse = nn.Sequential(
            nn.Linear(2 * C, 112, bias=False), nn.SiLU(), nn.Linear(112, 144)
        )
        for m in (self.post, self.g2p, self.confuse):
            nn.init.normal_(m[-1].weight, std=0.0005)
            nn.init.zeros_(m[-1].bias)

    def audio_features(self, v, audio, mask):
        if self.extra:
            b, t = v["early"].shape[:2]
            x = self.preconv(denormal(v["early"], v["es"])).reshape(b, 2 * t, 96)
            audio = audio + 0.48 * self.post(x * mask)
        self.plog = None
        if self.ph:
            a = self.phones(audio).float().reshape(len(audio), -1, 2, C)
            acoustic = a.softmax(-1).flatten(-2)
            audio = audio + 0.4 * self.confuse(acoustic)
        return audio

    def lexical_features(self, v, b, u, h):
        ids = v["pron"]
        cur = ids[b, u]
        prev = ids[b, (u - 1).clamp_min(0), 4:6] * (u > 0)[:, None]
        post = (
            ids[b, (u + 1).clamp_max(ids.size(1) - 1), :2]
            * (u + 1 < v["count"][b])[:, None]
        )
        fl = torch.cat([prev, cur[:, :4], cur[:, 4:], post], -1)
        fr = torch.cat([post, cur[:, 4:], cur[:, :4], prev], -1)
        values = self.tokens(torch.where((h == 0)[:, None], fl, fr)).flatten(-2)
        return self.g2p(values) * 0.56


class PairEdge(PhoneDense):
    def __init__(self, feat=True, lex=True, ph=True, paired=True, high=True):
        super().__init__(feat, lex, ph)
        self.paired = paired
        self.highres = high
        self.partner = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 48), nn.SiLU())
        self.exchange = nn.Sequential(
            nn.Linear(48 * 2 + 7, 80),
            nn.SiLU(),
            Block(80, 5, 1, 0.09),
            Block(80, 5, 2, 0.09),
            nn.LayerNorm(80),
        )
        self.same = nn.Sequential(nn.Linear(80, 64), nn.SiLU(), nn.Linear(64, 2))
        self.shift = nn.Sequential(
            nn.Linear(96 + 80, 80), nn.SiLU(), nn.Dropout(0.1), nn.Linear(80, 8)
        )
        nn.init.normal_(self.shift[-1].weight, std=0.001)
        nn.init.zeros_(self.shift[-1].bias)
        self.register_buffer("partner_clock", torch.arange(49)[None], persistent=False)
        self.pp = None

    def rescore(self, v, a, idx, out, logits, ticks):
        b, u, h = idx.unbind(-1)
        device = idx.device
        B, U = a.shape[:2]
        rows = torch.arange(len(idx), device=device)
        table = torch.full((B, U, 2), -1, device=device, dtype=torch.long)
        table[b, u, h] = rows
        pos = u + 2 * h - 1
        partner = table[b, pos.clamp(0, U - 1), 1 - h]
        ok = (pos >= 0) & (pos < v["count"][b]) & (partner >= 0)
        k = partner.clamp_min(0)
        r = self.partner(out)
        offset = ((ticks[:, 1] - ticks[k, 1]) * 100).round().long()[:, None]
        ti = self.partner_clock + offset
        valid = (ti >= 0) & (ti < 49) & ok[:, None]
        ref = ti.clamp(0, 48)
        other = r[k[:, None], ref] * valid[..., None]
        mem = (a[b, u, h] - a[b, pos.clamp(0, U - 1), 1 - h]) * (1 - 2 * h)
        flank = (ticks[:, 1::2] - a[b, u, h, None]) * (2 * h.float() - 1.0)[:, None]
        sim = (r.float() * other.float()).mean(-1)
        agg = torch.stack(
            [
                valid.float(),
                sim,
                flank * 8,
                mem[:, None].expand(-1, 49).clip(-0.3, 0.3) * 6,
                h[:, None].expand(-1, 49).float(),
                flank.abs() * 8.0,
                ok[:, None].expand(-1, 49).float(),
            ],
            -1,
        )
        if not self.paired:
            other = other * 0
            agg = agg * 0.0
        z = self.exchange(torch.cat([r, other, agg], -1))
        p = self.same(z).float()
        weight = logits.detach().reshape(len(b), 49, 2).logsumexp(-1).softmax(-1)
        conf = (weight * p[:, :, 0]).sum(-1)
        edge = (weight * p[:, :, 1]).sum(-1)
        self.pp = (conf, edge, ok, k)
        d = (
            self.shift(torch.cat([out, z], -1))
            .float()
            .view(len(b), 49, 2, 2, 2)[rows, :, h]
            .reshape(len(b), 98, 2)
        )
        if not self.highres:
            return (logits + d.mean(-1), ticks)
        return (
            (logits[:, :, None] + d).flatten(1),
            torch.stack([ticks - 0.0025, ticks], -1).flatten(1),
        )


class SpeechEdge(PairEdge):
    def __init__(
        self, feat=True, lex=True, ph=True, paired=True, high=False, detail=True
    ):
        super().__init__(feat, lex, ph, paired, high)
        assert not high
        self.detail = detail
        self.edge_repr = nn.Sequential(
            nn.LayerNorm(144),
            nn.Linear(144, 64),
            nn.SiLU(),
            Block(64, 7),
            Block(64, 5, 3),
            Block(64, 5, 5),
            nn.LayerNorm(64),
        )
        self.edge_kind = nn.Linear(64, 4)
        self.edge_fit = nn.Sequential(
            nn.Linear(96 + 64 + 4 + 6, 96),
            nn.SiLU(),
            Block(96, 5),
            Block(96, 5, 2),
            Block(96, 5, 4),
            nn.LayerNorm(96),
            nn.Linear(96, 4),
        )
        nn.init.zeros_(self.edge_fit[-1].bias)
        nn.init.normal_(self.edge_fit[-1].weight, std=0.0005)
        self.edge_logits = None

    def audio_features(self, v, audio, mask):
        audio = super().audio_features(v, audio, mask)
        a = self.edge_repr(audio * mask) * mask
        self.edge_emissions = a
        self.edge_logits = self.edge_kind(a).float()
        return audio

    def rescore(self, v, a, idx, out, logits, ticks):
        pred, ts = super().rescore(v, a, idx, out, logits, ticks)
        b, u, h = idx.unbind(-1)
        bt = b[:, None]
        t = ticks[:, 1::2]
        ti = (t * 100).round().long() - 1
        yes = (ti >= 0) & (ti < 2 * v["nframes"][bt])
        ti = ti.clamp(0, self.edge_emissions.size(1) - 1)
        acoustic = self.edge_emissions[bt, ti] * yes.unsqueeze(-1)
        state = self.edge_logits[bt, ti].sigmoid() * yes.unsqueeze(-1)
        origin = a[b, u, h, None]
        nextindex = u + 2 * h - 1
        valid = (nextindex >= 0) & (nextindex < v["count"][b])
        other = a[b, nextindex.clamp(0, a.size(1) - 1), 1 - h, None]
        other = torch.where(
            valid[:, None],
            other,
            torch.where(h[:, None] == 1, v["dur"][b, None], torch.zeros_like(other)),
        )
        df = (t - origin) * (2 * h[:, None] - 1.0)
        mag = (other - origin) * (2 * h[:, None] - 1.0)
        pos = torch.stack(
            (
                df * 7,
                (t - other).clamp(-0.32, 0.32) * 4,
                mag.clamp(-0.15, 0.7).expand_as(t) * 3.0,
                yes.float(),
                h[:, None].expand_as(t).float(),
                valid[:, None].expand_as(t).float(),
            ),
            dim=-1,
        )
        z = torch.cat((out, acoustic, state if self.detail else state * 0.0, pos), -1)
        delta = (
            self.edge_fit(z)
            .reshape(len(b), 49, 2, 2)
            .float()[torch.arange(len(b), device=b.device), :, h]
            .flatten(1)
        )
        return (pred + delta, ts)


@lru_cache(8)
def frequency_bands(dev, w):
    return (
        torch.hann_window(w, device=dev),
        melscale_fbanks(
            w // 2 + 1, 50, 7800, 36, 16000, norm="slaney", mel_scale="slaney"
        ).to(dev),
    )


def fine_features(v, x, mask):
    n = v["mel"].size(1) * 2
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        count = mask.sum(1, keepdim=True).clamp_min(1)
        x = (x - (x * mask).sum(1, keepdim=True) / count) * mask
        x = x * torch.rsqrt(x.square().sum(1, keepdim=True) / count + 1e-09)
        valid = torch.arange(1, n + 1, device=x.device)[None, :] * 80 <= count
        if x.shape[1] < n * 80:
            x = F.pad(x, (0, n * 80 - x.shape[1]))
        pieces = []
        for k in (240, 512):
            win, bank = frequency_bands(x.device, k)
            e = (
                torch.stft(
                    x,
                    n_fft=k,
                    hop_length=80,
                    window=win,
                    pad_mode="constant",
                    return_complex=True,
                )
                .abs()
                .square()
                .transpose(1, 2)[:, 1 : 1 + n]
            )
            mel = torch.log((e @ bank).clamp_min(1e-08)).clamp(-15, 10)
            normal = F.avg_pool1d(
                mel.transpose(1, 2), 41, 1, 20, count_include_pad=False
            ).transpose(1, 2)
            fine = mel - normal
            parts = torch.cat((mel.view(*mel.shape[:2], 12, 3).mean(-1), fine), dim=-1)
            pieces.append(parts)
        v["fine_features"] = (torch.cat(pieces, -1) * valid[..., None] * 0.25).half()


class FineSpeechEdge(SpeechEdge):
    def __init__(self, detail=True):
        super().__init__(paired=True, high=False, detail=detail)
        self.needs_micro = True
        self.micro_front = nn.Sequential(
            nn.LayerNorm(96),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Dropout(0.1),
            Block(64, 7, 1),
            Block(64, 5, 2),
            Block(64, 5, 4),
            Block(64, 5, 8),
            nn.LayerNorm(64),
        )
        self.micro_state = nn.Linear(64, 3)
        self.micro_cond = nn.Sequential(
            nn.LayerNorm(96), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 64)
        )
        self.micro_fit = nn.Sequential(
            nn.Linear(64 + 3 + 4, 64),
            nn.SiLU(),
            Block(64, 5),
            Block(64, 5, 2),
            nn.LayerNorm(64),
            nn.Linear(64, 2),
        )
        nn.init.zeros_(self.micro_fit[-1].bias)
        nn.init.normal_(self.micro_fit[-1].weight, std=0.0004)

    def audio_features(self, v, audio, mask):
        z = super().audio_features(v, audio, mask)
        self.edge_features = self.micro_front(v["fine_features"].float()) * mask.repeat_interleave(
            2, dim=1
        )
        self.edge_events = self.micro_state(self.edge_features).float()
        return z

    def rescore(self, v, a, idx, out, logits, ticks):
        p, t = super().rescore(v, a, idx, out, logits, ticks)
        b, u, h = idx.unbind(-1)
        ti = (t * 200).round().long() - 1
        ok = (ti >= 0) & (ti < v["nframes"][b, None] * 4)
        ti = ti.clamp(0, self.edge_features.size(1) - 1)
        evidence = self.edge_features[b[:, None], ti] * ok[:, :, None]
        activity = self.edge_events[b[:, None], ti].sigmoid() * ok[:, :, None]
        modulation = self.micro_cond(out).repeat_interleave(2, dim=1)
        local = evidence * (1.0 + 0.7 * modulation.tanh())
        aux = torch.stack(
            (
                h[:, None].expand_as(t).float(),
                (t - a[b, u, h, None]) * 6.0,
                (t - a[b, u, 1 - h, None]).clamp(-0.3, 0.3) * 4.0,
                (p - p.mean(-1, keepdim=True)).clamp(-10, 10) * 0.12,
            ),
            -1,
        )
        both = self.micro_fit(torch.cat([local, activity, aux], dim=-1))
        return (p + both[torch.arange(len(b), device=b.device), :, h].float(), t)


class LexicalEdge(SpeechEdge):
    def __init__(self, mode="contrast"):
        super().__init__(paired=True, high=False)
        self.lexical_mode = mode
        self.lex107_text = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, 128),
            nn.SiLU(),
            nn.Dropout(0.14),
            nn.Linear(128, 96),
        )
        self.lex107_unit = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 96))
        self.lex107_pron = nn.Linear(128, 96, bias=False)
        self.lex107_side = nn.Embedding(3, 96)
        self.lex107_key = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 96))
        self.lex107_query = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 96))
        self.lex107_summary = nn.Sequential(
            nn.Linear(96, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 96)
        )
        self.lex107_reduce = nn.Sequential(
            nn.Linear(96 * 4 + 22, 112),
            nn.SiLU(),
            Block(112, 5),
            Block(112, 5, 3),
            nn.LayerNorm(112),
        )
        self.lex107_out = nn.Linear(112, 8)
        nn.init.normal_(self.lex107_out.weight, std=0.0004)
        nn.init.zeros_(self.lex107_out.bias)
        self.lex107_aux = nn.Linear(112, 8)

    def rescore(self, v, a, idx, out, logits, ticks):
        p, t = super().rescore(v, a, idx, out, logits, ticks)
        b, u, h = idx.unbind(-1)
        n = len(b)
        bt = b[:, None]
        at = t[:, 1::2]
        time = (at * 100.0).round().long() - 1
        live = (time >= 0) & (time < 2 * v["nframes"][bt])
        ti = time.clamp(0, self.edge_emissions.size(1) - 1)
        frames = self.lex107_key(self.edge_emissions)[bt, ti] * live[..., None]
        phrase = self.lex107_unit(v["u"].float()) + self.lex107_pron(
            self.tokens(v["pron"]).flatten(-2)
        )
        key = self.lex107_text(denormal(v["q"], v["qs"])) + phrase[:, :, None, :]
        peer = u + 2 * h - 1
        valid = (peer >= 0) & (peer < v["count"][b])
        r = peer.clamp(0, key.shape[1] - 1)
        wanted = key[b, u, h] + self.lex107_side(h)
        other = torch.where(
            valid[:, None],
            key[b, r, 1 - h] + self.lex107_side(1 - h),
            self.lex107_side.weight[2][None],
        )
        if self.lexical_mode == "pool":
            other = torch.zeros_like(other)
        both = self.lex107_query(torch.stack([wanted, other], 1)).view(n, 2, 4, 24)
        keys = frames.reshape(n, 49, 4, 24).transpose(1, 2)
        score = (
            torch.matmul(both.transpose(1, 2), keys.transpose(2, 3)).float() / 24**0.5
        )
        d = (at - a[b, u, h, None]) * (2 * h[:, None] - 1.0)
        bias = torch.stack(
            (-((d + 0.045) / 0.112).square(), -((d - 0.051) / 0.118).square()), 1
        )[:, None]
        prob = (score + bias).masked_fill(~live[:, None, None, :], -10000.0).softmax(-1)
        center = torch.matmul(prob.to(keys), keys).transpose(1, 2).flatten(-2)
        q = self.lex107_summary(center[:, 0] - center[:, 1])
        sim = score.permute(0, 3, 1, 2).flatten(-2)
        rel = (score[:, :, 0] - score[:, :, 1]).transpose(1, 2)
        local = prob.sum(1)[:, 0]
        cdf = local.cumsum(1)
        left = torch.where(h[:, None] == 0, 1.0 - cdf, cdf)
        interval = (a[b, u, 1] - a[b, u, 0])[:, None].expand_as(at)
        extras = torch.stack(
            (
                d * 7,
                d.abs() * 6,
                h[:, None].expand_as(at),
                left,
                local * 3.0,
                interval.clamp(0, 0.75) * 2,
                live.float(),
                valid[:, None].expand_as(at),
                p[:, ::2].clamp(-15.0, 15.0) * 0.2,
                p[:, 1::2].clamp(-15.0, 15.0) * 0.2,
            ),
            -1,
        )
        ctx = torch.cat(
            (
                out,
                frames,
                frames * q[:, None],
                frames * (wanted - other)[:, None],
                sim.tanh(),
                rel.tanh(),
                extras,
            ),
            -1,
        )
        z = self.lex107_reduce(ctx)
        pred = (
            self.lex107_out(z)
            .float()
            .view(n, 49, 2, 2, 2)[torch.arange(n, device=t.device), :, h]
            .flatten(1, 2)
        )
        return (p + pred[..., 0] + 0.35 * pred[..., 1].tanh(), t)


def trace_path(v, c, g):
    B, U = v["u"].shape[:2]
    z = np.zeros((B, U, 4), np.int64)
    for j, r in enumerate(g):
        for i, t in enumerate(r["words"]):
            w = character(t)
            z[j, i] = [
                w[0],
                w[-1],
                w[1] if len(w) > 1 else 0,
                w[-2] if len(w) > 1 else 0,
            ]
    v["syll"] = torch.as_tensor(z, device=v["u"].device)
    v["early"], v["es"] = quant(c["stem_input"])
    return v


class HanEdge(Dense):
    def __init__(self):
        super().__init__()
        self.lexical = True
        self.syllables = nn.Embedding(num, 24, padding_idx=0)
        self.phones = nn.Sequential(
            nn.Linear(24 * 8, 144),
            nn.LayerNorm(144),
            nn.SiLU(),
            nn.Dropout(0.13),
            nn.Linear(144, 192),
        )
        self.early = nn.Sequential(stem(512, 144, 0.14), nn.Linear(144, 2 * 96))
        self.out = nn.Sequential(
            nn.Linear(96, 144),
            Block(144, 5, 1, 0.12),
            nn.LayerNorm(144),
            nn.Linear(144, 144),
        )
        for m in [self.out, self.phones]:
            nn.init.normal_(m[-1].weight, std=0.00035)
            nn.init.zeros_(m[-1].bias)

    def audio_features(self, v, audio, mask):
        z = self.early(denormal(v["early"], v["es"])).reshape(len(audio), -1, 96)
        return audio + 0.5 * self.out(z * mask)

    def lexical_features(self, v, b, u, h):
        x = v["syll"]
        n = v["count"]
        lft = x[b, (u - 1).clamp_min(0)][:, [1, 3]] * (u > 0)[:, None]
        rgt = (
            x[b, (u + 1).clamp_max(x.size(1) - 1)][:, [0, 2]] * (u + 1 < n[b])[:, None]
        )
        ids = x[b, u]
        a = torch.cat([lft, ids, rgt], 1)
        z = a[:, [6, 7, 3, 2, 5, 4, 0, 1]]
        return 0.61 * self.phones(
            self.syllables(torch.where((h == 0)[:, None], a, z)).flatten(1)
        )


vocab = {c: i + 4 for i, c in enumerate("|ETAONIHSRDLUMWCFGYPBVK'XJQZ")}


def encode(token):
    s = unicodedata.normalize("NFKD", token.replace("’", "'")).upper()
    return [vocab[t] for t in s if t in vocab and t != "|"] or [3]


def text_sequence(words):
    z = [encode(t) for t in words]
    flat = [i for j, x in enumerate(z) for i in ([4] if j else []) + x]
    key = [q[:6] + [0] * (6 - len(q)) + q[::-1][:4] + [0] * (4 - len(q)) for q in z]
    return (flat, key)


def hookletters(net):
    vals = {}
    hooks = []

    def gr(k):
        def f(mod, x, y):
            vals[k] = y[0] if isinstance(y, tuple) else y

        return f

    for li in (7, 9):
        hooks.append(net.legacy.audio.encoder.layers[li].register_forward_hook(gr(li)))
    return (vals, hooks)


def shared(vals):
    x = vals[7].float()
    z = vals[9].float()
    h = 0.4 * F.layer_norm(x, (768,)) + 0.6 * F.layer_norm(z, (768,))
    return h


class Conv(nn.Module):
    def __init__(self, w, k, d, drop=0.1):
        super().__init__()
        self.first = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2 * w), nn.GLU())
        self.conv = nn.Conv1d(
            w, w, k, groups=w, padding=d * (k // 2), dilation=d, bias=False
        )
        self.ret = nn.Sequential(
            nn.LayerNorm(w), nn.SiLU(), nn.Linear(w, w), nn.Dropout(drop)
        )

    def forward(self, x, valid):
        y = self.first(x) * valid
        y = self.conv(y.transpose(1, 2)).transpose(1, 2)
        return x + self.ret(y) * 0.58


class Letters(nn.Module):
    def __init__(self, w=256):
        super().__init__()
        self.audio = nn.Sequential(
            nn.LayerNorm(768), nn.Dropout(0.1), nn.Linear(768, w)
        )
        self.blocks = nn.ModuleList(
            (Conv(w, k, d) for k, d in [(7, 1), (5, 1), (5, 2), (5, 4), (5, 8), (3, 1)])
        )
        self.ctc = nn.Sequential(nn.LayerNorm(w), nn.Dropout(0.1), nn.Linear(w, 32))
        self.embedding = nn.Embedding(32, 44, padding_idx=0)
        self.key = nn.Sequential(
            nn.Linear(440, 288),
            nn.LayerNorm(288),
            nn.SiLU(),
            nn.Dropout(0.13),
            nn.Linear(288, 3 * 96),
        )
        self.energy = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 3 * 96))
        self.conf = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 3))
        self.blank = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 1))

    def forward(self, h, nframes, keys):
        b, t, w = h.shape
        u = keys.size(1)
        valid = torch.arange(t, device=h.device)[None, :] < nframes[:, None]
        x = self.audio(h)
        for mod in self.blocks:
            x = mod(x, valid[..., None])
        score = self.ctc(x).float()
        k = self.key(self.embedding(keys).flatten(-2)).view(b, u, 3, 96)
        a = self.energy(x).view(b, t, 3, 96)
        m = torch.einsum("buhd,bthd->buht", k, a) * (1 / math.sqrt(96))
        m = m.float() + self.conf(x).transpose(1, 2)[:, None]
        m = m.masked_fill(~valid[:, None, None, :], -10000.0)
        return (score, m, self.blank(x).squeeze(-1).float())


table = json.loads(Path(__file__).with_name("syllables.json").read_text())

syllables = table["index"]

num = 32 + len(table["base"])


@lru_cache(50000)
def character(w):
    if w in syllables:
        return [syllables[w]]
    if any((c in syllables for c in w)):
        return [syllables[c] if c in syllables else vocab.get(c.upper(), 3) for c in w]
    return encode(w)


def han_text(words):
    p = [character(w) for w in words]
    seq = sum(p, [])
    keys = [v[:6] + [0] * (6 - len(v)) + v[::-1][:4] + [0] * (4 - len(v)) for v in p]
    return (seq, keys)


class Han(Letters):
    def __init__(self, w=256):
        super().__init__(w)
        self.ctc[-1] = nn.Linear(w, num)
        self.embedding = nn.Embedding(num, 44, padding_idx=0)
        self.alt = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Dropout(0.12),
            nn.Linear(1024, 320),
            nn.SiLU(),
            nn.Linear(320, 768),
        )

    def forward(self, h, nframes, keys):
        x = h[..., :768] + self.alt(h[..., 768:])
        return super().forward(x, nframes, keys)


def evidence_hooks(net):
    h, hand = hookletters(net)

    def grab(mod, x, y):
        h["qac"] = y.detach()

    hand.append(net.qwen.ln_post.register_forward_hook(grab))
    return (h, hand)


def hid(h, language):
    features = shared(h)
    if language == "en":
        return features
    q = h["qac"].float()
    tick = torch.arange(features.shape[1], device=features.device)
    pos = tick // 50 * 13 + tick % 50 // 4
    return torch.cat(
        [features, F.layer_norm(q[:, pos.clamp_max(q.shape[1] - 1)], (1024,))], -1
    )


def map_evidence(models, h, g, v):
    lang = "en" if g[0]["language"] == "en" else "zh"
    pack = text_sequence if lang == "en" else han_text
    B, U = v["u"].shape[:2]
    keys = np.zeros((B, U, 10), np.int64)
    for j, r in enumerate(g):
        k = pack(r["words"])[1]
        keys[j, : len(k)] = k
    with autocast():
        logits, k, blank = models[lang](
            hid(h, lang),
            v["nframes"],
            torch.as_tensor(keys, device=runtime_device.get()),
        )
    ln = v["nframes"].tolist()
    c = (
        torch.cat([k[:, :, :2], k[:, :, 2:3] - blank[:, None, None, :]], 2)
        .cpu()
        .numpy()
    )
    prob = logits.cpu().numpy()
    return [(x[:n], y[: len(r["words"]), :, :n]) for x, y, n, r in zip(prob, c, ln, g)]


@njit(cache=True)
def path(scores):
    edges, frames = scores.shape
    parents = np.zeros((edges, frames), dtype=np.int32)
    previous = scores[0].copy()
    for i in range(1, edges):
        current = np.empty(frames, dtype=np.float64)
        running = -np.inf
        best = 0
        stride = i % 2
        for frame in range(frames):
            at = frame - stride
            if at >= 0 and previous[at] >= running:
                running = previous[at]
                best = at
            current[frame] = scores[i, frame] + running
            parents[i, frame] = best
        previous = current
    result = np.empty(edges, dtype=np.int32)
    result[-1] = previous.argmax()
    for i in range(edges - 1, 0, -1):
        result[i - 1] = parents[i, result[i]]
    return result


def project(values, seconds, minlen=0.01):
    n = len(values)
    if not n:
        return values
    if n * minlen >= seconds:
        return np.full((n, 2), np.nan)
    v = np.array(values).reshape(-1)
    a = np.arange(1, len(v) + 1) // 2 * minlen
    if not np.isfinite(v).all():
        return np.array(values)
    z = np.clip(isotonic_regression(v - a).x, 0, seconds - a[-1]) + a
    return z.reshape(n, 2)


def project_track(t, seconds):
    if len(t) == 0:
        return []
    a = project(t, seconds, 0.01)
    if not np.isfinite(a).all():
        return [None] * len(a)
    return a.round(5).tolist()


@njit(cache=True)
def duration_path(cost, limit, penalty, minpen):
    count, n = cost.shape
    prev = cost[0].copy()
    origin = np.zeros((count, n), dtype=np.int32)
    for i in range(1, count):
        val = np.empty(n, dtype=np.float64)
        top = -np.inf
        pos = 0
        if i % 2 == 0:
            for j in range(n):
                if prev[j] >= top:
                    top = prev[j]
                    pos = j
                val[j] = top + cost[i, j]
                origin[i, j] = pos
        else:
            lo = limit[i // 2]
            m = max(1, lo // 2)
            costs = np.zeros(lo + 1, dtype=np.float64)
            for dd in range(1, lo + 1):
                if dd > m:
                    costs[dd] += penalty * ((dd - m) / (lo - m + 1)) ** 2
                if dd < 3:
                    costs[dd] += minpen * ((3 - dd) * 0.5) ** 2
            for j in range(n):
                k = j - 1
                if k >= 0 and prev[k] >= top:
                    top = prev[k]
                    pos = k
                if 3 <= j - pos <= m:
                    # Most recent maximum already incurs zero penalty.
                    best = top
                    arg = pos
                else:
                    best = top - penalty
                    arg = pos
                    for k in range(max(0, j - lo), j):
                        h = prev[k] - costs[j - k]
                        if h >= best:
                            best = h
                            arg = k
                val[j] = best + cost[i, j]
                origin[i, j] = arg
        prev = val
    out = np.empty(count, dtype=np.int64)
    out[-1] = np.argmax(prev)
    for i in range(count - 1, 0, -1):
        out[i - 1] = origin[i, out[i]]
    return out


@njit(cache=True)
def _score_clock(a, f, fw, prior):
    U, _, T = a.shape
    z = np.empty((2 * U, T), np.float64)
    for i in range(U):
        t0 = (2 * i) / (2 * U - 1)
        t1 = (2 * i + 1) / (2 * U - 1)
        accum = np.float32(0)
        for j in range(T):
            x = j / max(1, T - 1)
            z[2 * i, j] = a[i, 0, j] - prior * (t0 - x) ** 2 - accum
            z[2 * i + 1, j] = a[i, 1, j] - prior * (t1 - x) ** 2 + accum
            ev = min(np.float32(2), max(np.float32(-2), f[j, i] - f[j, -1]))
            accum = np.float32(accum + fw * ev)
    return z


def pathscores(
    e,
    f,
    words,
    duration,
    ad=None,
    mode="reliable",
    fw=0.15,
    prior=1.5,
    power=6.0,
    ratio=0.85,
    ext=0.0,
    ff=0.0,
    penalty=5.0,
    minpen=1.0,
    state=False,
    **kwargs,
):
    J, L, R = e
    U, _, T = J.shape

    def center(x):
        return x - x.max(-1, keepdims=True)

    def clip(x):
        return np.maximum(center(x), -power)

    if mode == "vote":
        a = J + ratio * (clip(L) + clip(R))
    elif mode == "prod":
        a = (1 - ratio) * L + ratio * R
    elif mode == "blend":
        a = J + ratio * (clip(L) + clip(R)) + 0.2 * center(R)
    elif mode == "old":
        a = J
    elif mode == "reliable":
        c = clip(L) + clip(R)
        strength = kwargs.get("long", 0.22)
        a = J + ratio * c + strength * (center(R) * 0.67 + center(L) * 0.33)
    elif mode == "base":
        a = 0.67 * J + 0.22 * L + 0.11 * R
    elif mode == "split":
        a = J + 0.75 * clip(L) + 0.45 * clip(R) + 0.45 * center(R)
    else:
        raise ValueError(mode)
    if ad is not None:
        score, active = ad
        a = a + ext * center(score)
    if ad is None and mode == "old" and f.dtype == np.float32 and T > U:
        z = _score_clock(a, f, np.float32(fw), prior)
        if kwargs.get("only_clock"):
            return z
        bound = np.array([min(96, 27 + 6 * min(12, len(t))) for t in words], np.int32)
        best = duration_path(z, bound, penalty, minpen) if penalty else path(z)
        return (best, z) if state else posterior(best, z, duration)
    axis = np.arange(T)
    z = (
        a.reshape(-1, T)
        - prior
        * (np.arange(2 * U)[:, None] / (2 * U - 1) - axis[None, :] / max(1, T - 1)) ** 2
    )
    evidence = fw * np.clip(f[:, :U] - f[:, -1, None], -2, 2).T
    if ad is not None:
        evidence += ff * np.clip(active, -2, 2)
    if fw or ff:
        cumulative = np.column_stack([np.zeros(U), np.cumsum(evidence, axis=1)])
        z[::2] -= cumulative[:, :-1]
        z[1::2] += cumulative[:, :-1]
    if kwargs.get("only_clock"):
        return z
    if T <= U:
        return np.full((U, 2), np.nan)
    bound = np.array([min(96, 27 + 6 * min(12, len(t))) for t in words], np.int32)
    best = duration_path(z, bound, penalty, minpen) if penalty else path(z)
    if state:
        return (best, z)
    return posterior(best, z, duration)


def posterior(best, z, duration):
    T = z.shape[1]
    local = best[:, None] + np.arange(-2, 3)[None, :]
    valid = (local >= np.r_[0, best[:-1]][:, None]) & (
        local <= np.r_[best[1:], T - 1][:, None]
    )
    a = np.where(
        valid, z[np.arange(len(best))[:, None], np.clip(local, 0, T - 1)], -np.inf
    )
    prob = np.exp(a - a.max(1, keepdims=True))
    m = (local * prob).sum(axis=1) / prob.sum(axis=1) * 0.02 + 0.0125
    return project(m.reshape(-1, 2), duration, 0.01)


def relative(x, axis=-1):
    return x - x.max(axis=axis, keepdims=True)


def renorm(x, axis=-1):
    l = relative(x, axis)
    return l - np.log(np.sum(np.exp(l), axis=axis, keepdims=True))


@njit(cache=True)
def transit(s, skip, cost, rate):
    n, t = s.shape
    p = np.zeros_like(s)
    for k in range(1, n):
        prev = p[k - 1]
        z = p[k]
        x = s[k - 1]
        high = -100000.0
        for j in range(t):
            y = prev[j] - skip
            r = j - rate[k - 1]
            if r >= 0:
                high = max(high - cost[k - 1], prev[r] + x[r])
                y = max(y, high)
            z[j] = y
        z -= z.max()
    return p


@njit(cache=True)
def coarse_envelope(z, drop, dead):
    u, t = z.shape
    r = z.copy()
    for i in range(u):
        val = -100000.0
        for j in range(t):
            if j + dead < t:
                val = max(val - drop, z[i, j + dead])
            else:
                val -= drop
            r[i, j] = max(r[i, j], val, z[i, j])
        val = -100000.0
        for j in range(t - 1, -1, -1):
            if j >= dead:
                val = max(val - drop, z[i, j - dead])
            else:
                val -= drop
            r[i, j] = max(r[i, j], val)
        for d in range(1, dead):
            for j in range(t - d):
                r[i, j] = max(r[i, j], z[i, j + d])
                r[i, j + d] = max(r[i, j + d], z[i, j])
    return r


def lattice(scores, maps, words, base=None, mix=0.0, skip=4.0, hold=5, log_scores=None):
    y = []
    u = []
    e = []
    cls = []
    n = len(words)
    T = len(scores)
    token = encode
    if scores.shape[1] > 32:
        token = character
    for i, w in enumerate(words):
        q = token(w)
        u.append(len(y))
        y += q
        cls.extend([i] * len(q))
        e.append(len(y) - 1)
    lp = renorm(scores) if log_scores is None else log_scores
    ss = lp[:, y].T.copy()
    ss = np.maximum(ss, -12.0)
    ss -= np.clip(lp[:, 0], -4, 0)[None, :] * 0.25
    if scores.shape[1] == 32:
        ss -= np.clip(lp[:, 4], -2, 0)[None, :] * 0.06
    if mix:
        positions = np.ravel(np.column_stack([u, e]))
        wordbase = np.clip(relative(base).reshape(2 * n, T), -7.0, 0.0)
        k = coarse_envelope(wordbase, 0.35, 5)
        np.add.at(ss, positions, k * mix)
    l = np.array(cls)
    rep = np.diff(l) == 0
    cost = np.where(rep, 0.17, 0.0).astype(np.float32)
    rate = (1 + ((np.diff(np.array(y)) == 0) & rep)).astype(np.int32)
    left = transit(ss, skip, cost, rate)
    right = transit(ss[::-1, ::-1].copy(), skip, cost[::-1].copy(), rate[::-1].copy())[
        ::-1, ::-1
    ]
    pos = np.ravel(np.column_stack([u, e]))
    f = relative(ss[pos] + left[pos] + right[pos])
    env = coarse_envelope(f, 0.32, hold)
    return env.reshape(n, 2, T)


def activity(x):
    step = 320
    a = x[: len(x) // step * step].astype("float64").reshape(-1, step)
    a -= a.mean(axis=1, keepdims=True)
    power = (a * a).mean(1)
    return 10 * np.log10(power + 1e-14)


def cuts(x, mode="safe", unitcount=1):
    if mode == "off" or len(x) < 2 * 16000:
        return ()
    db = activity(x)
    floor, top = np.percentile(db, [13, 98.8])
    if mode.startswith("voice"):
        raise ValueError("External VAD is not a supported runtime mode")

    if top - floor < 10:
        return ()
    level, minlen, keep = {
        "safe": (7.0, 60, 11),
        "tight": (6.0, 90, 9),
        "wide": (10.0, 46, 9),
        "fine": (5.0, 42, 8),
        "brief": (9.0, 35, 6),
        "tiny": (8.0, 55, 5),
        "split": (7.0, 50, 16),
    }[mode]
    gate = min(top - 10.0, floor + level)
    energy = uniform_filter1d(db, 3, mode="nearest")
    active = (energy > gate) | (db > gate + 6)
    active = maximum_filter1d(active.astype(np.uint8), 3) > 0
    delta = np.diff(np.r_[False, ~active, False].astype("i1"))
    intervals = []
    for l, r in zip(np.where(delta == 1)[0], np.where(delta == -1)[0]):
        if r - l < minlen:
            continue
        a = (l + keep) * 320
        b = (r - keep) * 320
        if b > a:
            intervals.append((a, b))
    rest = len(x) - sum((b - a for a, b in intervals))
    if rest < max(8800, unitcount * 800):
        return ()
    return tuple(intervals)


def shorten(x, intervals):
    if not intervals:
        return x
    parts = []
    start = 0
    for a, b in intervals:
        assert start <= a < b < len(x)
        parts.append(x[start:a])
        start = b
    parts.append(x[start:])
    return np.concatenate(parts)


def fast_inverse(t, intervals):
    if not intervals:
        return t
    t = np.asarray(t, dtype=np.float64).copy()
    for a, b in intervals:
        t += np.where(t >= a / 16000.0 - 1e-09, (b - a) / 16000.0, 0.0)
    return t


def invert(p, intervals, x, fix=True):
    if not intervals:
        return p
    z = fast_inverse(p, intervals)
    if fix:
        for a, b in intervals:
            for i in np.flatnonzero((z[:, 0] < a / 16000.0) & (z[:, 1] >= b / 16000.0)):
                t0, t1 = z[i]
                lo = max(0, round(t0 * 16000))
                hi = min(len(x), round(t1 * 16000))
                u = x[lo:a]
                v = x[b:hi]
                if len(v) < 160 or (len(u) >= 160 and np.dot(u, u) > np.dot(v, v)):
                    z[i, 1] = a / 16000.0
                else:
                    z[i, 0] = b / 16000.0
    return z


def apply(g, waves, mode):
    cg = []
    cw = []
    mapping = []
    for r, x in zip(g, waves):
        sep = cuts(x, mode, len(r["words"]))
        y = shorten(x, sep)
        mapping.append(sep)
        cw.append(y)
        cg.append(dict(r, seconds=len(y) / 16000.0))
    return (cg, cw, mapping)


NF = 24


def compute_grid(edges, fr, emit, raw, words):
    s, m = emit
    j, l, r = edges
    u, _, t = j.shape
    z = 0.42 * l + 0.58 * r
    logp = renorm(s)
    ct = lattice(s, m, words, log_scores=logp)
    activity0 = 1.0 - np.exp(logp[:, 0])
    kw = relative(m[:, :2])
    act = m[:, 2]
    db = activity(raw)[:t]
    floor, peak = np.percentile(db, [10, 97])
    x0 = fr[:, :-1].T - fr[:, -1]
    T = np.arange(t, dtype="f") / max(1, t - 1)
    U = (np.arange(u, dtype="f") + 0.5) / u
    ans = [relative(q) for q in (j, l, r)]
    grids = [np.asarray(x, dtype="f") for y in ans for x in y.transpose(1, 0, 2)]
    grids.extend([kw[:, 0], kw[:, 1], ct[:, 0], ct[:, 1], x0, act])
    scale = [5.0] * 10 + [4.0, 5.0]

    def add(x, sd):
        grids.append(np.broadcast_to(x, (u, t)))
        scale.append(sd)

    add(np.clip((db - floor) / max(12.0, peak - floor), 0.0, 1.2) - 0.5, 0.4)
    add(db - peak, 22.0)
    add(activity0 - 0.5, 0.48)
    add(np.max(logp[:, 5:], axis=1), 7.0)
    add(U[:, None] - T[None, :], 0.3)
    add(np.minimum(T, 1.0 - T), 0.32)
    add(np.array([min(10, len(i)) for i in words], "f")[:, None], 5.0)
    add(np.full(1, t / (u * 50.0)), 0.7)
    add(relative(act, axis=0), 3.0)
    add(relative(x0, axis=0), 3.0)
    add(np.max(z, axis=(1, 2))[:, None], 3.0)
    add(np.minimum(1.0, fr[:, -1] - np.max(fr, axis=1)), 3.0)
    assert len(scale) == NF
    x = np.stack(grids, -1, dtype=np.float32, casting="unsafe")
    x = (
        (x * (np.asarray(32.0, "f") / np.array(scale, "f")))
        .clip(-127, 127)
        .round()
        .astype("i1")
    )
    return x, ct


def pack_grid(cg, cx, z, letters, target=False):
    b = len(cg)
    umax = max((len(r["words"]) for r in cg))
    tmax = max((len(w[1]) for w in z))
    tmax = (tmax + 3) // 4 * 4
    arr = np.zeros((b, umax, tmax, NF), np.int8)
    lens = []
    ulens = []
    graphs = []
    for i, (r, x, (e, f), v) in enumerate(zip(cg, cx, z, letters)):
        a, graph = compute_grid(e, f, v, x, r["words"])
        graphs.append(graph)
        u, t = a.shape[:2]
        lens.append(t)
        ulens.append(u)
        arr[i, :u, :t] = a
    to = lambda a: torch.as_tensor(a, device=runtime_device.get())
    return (to(arr), to(lens), to(ulens), None, graphs)


class GridBlock(nn.Module):
    def __init__(self, d, k, wd, td):
        super().__init__()
        self.pre = nn.LayerNorm(d)
        self.filter = nn.Conv2d(
            d, 2 * d, (k, 5), padding=(k // 2 * wd, 2 * td), dilation=(wd, td), groups=4
        )
        self.shrink = nn.Sequential(nn.Linear(d, d), nn.Dropout(0.105))

    def forward(self, x, m):
        a = self.filter((self.pre(x) * m).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return x + self.shrink(F.glu(a, dim=-1)) * 0.75


class Grid(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.feat = nn.Sequential(
            nn.Linear(NF * 2, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.layers = nn.ModuleList(
            (
                GridBlock(width, k, w, t)
                for k, w, t in [
                    (1, 1, 1),
                    (3, 1, 1),
                    (3, 1, 2),
                    (3, 2, 4),
                    (3, 1, 8),
                    (3, 1, 1),
                ]
            )
        )
        self.main = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 6)
        )
        self.temp = nn.Parameter(torch.tensor([1.0, 1.0]))

    def forward(self, feat, nframes, nwords):
        b, u, t, w = feat.shape
        tvalid = torch.arange(t, device=feat.device)[None, :] < nframes[:, None]
        wvalid = torch.arange(u, device=feat.device)[None, :] < nwords[:, None]
        mask = tvalid[:, None, :] & wvalid[:, :, None]
        x = feat.float().view(b, u, t // 2, 2 * w) / 32.0
        m = mask[..., ::2, None]
        x = self.feat(x)
        for block in self.layers:
            x = block(x, m)
        allv = self.main(x).float().view(b, u, t, 3)
        edges = (
            allv[..., :2].permute(0, 1, 3, 2)
            * F.softplus(self.temp)[None, None, :, None]
        )
        return (
            edges.masked_fill(~mask[:, :, None], -10000.0),
            allv[..., 2].masked_fill(~mask, -10000.0),
        )


def grid_call(model, cache, g, z):
    with autocast():
        a, v = model(*cache[:3])
    a = a.cpu().numpy()
    v = v.cpu().numpy()
    return [
        (a[i, : len(r["words"]), :, : len(q[1])], v[i, : len(r["words"]), : len(q[1])])
        for i, (r, q) in enumerate(zip(g, z))
    ]


def gridblend(r, record, ev, pred, params):
    e, f = record
    j, l, right = e
    speech, inside = pred
    chars, keys = ev
    if params == (1.0, 0.0, 0.0, 0.0, 0.125, 8.0):
        ac = np.column_stack((inside.T, np.zeros(len(f), "f")))
        return pathscores(
            [relative(speech), l, right],
            ac,
            r["words"],
            r["seconds"],
            mode="old",
            fw=0.125,
            prior=0.16,
            penalty=8.0,
        )
    raw = relative(0.42 * l + 0.58 * right)
    if params == "original":
        raise ValueError("unsupported grid rule")
    a, b, c, d, fw, pen = params
    v = (
        a * relative(speech)
        + b * np.maximum(raw, -12.0)
        + c * np.maximum(relative(keys[:, :2]), -9.0)
    )
    if d:
        v += d * lattice(chars, keys, r["words"]).clip(-14.0, 0)
    ac = np.column_stack((inside.T, np.zeros(len(f), "f")))
    return pathscores(
        [v, l, right],
        ac,
        r["words"],
        r["seconds"],
        mode="old",
        fw=fw,
        prior=0.16,
        penalty=pen,
    )


book_grid = dict(
    plain=(1.0, 0.0, 0.0, 0.0, 0.11, 7.0),
    sparse=(0.78, 0.37, 0.18, 0.0, 0.09, 6.5),
    trust=(0.8, 0.22, 0.34, 0.16, 0.12, 8.0),
    letter=(0.72, 0.34, 0.64, 0.53, 0.12, 6.0),
    blend=(0.76, 0.62, 0.65, 0.33, 0.12, 6.0),
    focus=(0.82, 0.11, 0.26, 0.18, 0.06, 10.0),
    wide=(0.6, 0.5, 1.2, 0.83, 0.14, 11.0),
    old="original",
)


class AcousticFeatures(nn.Module):
    def __init__(self, mode="full", width=128, heads=8):
        super().__init__()
        assert mode in ("full", "audio", "noscore")
        self.mode = mode
        self.width = width
        self.heads = heads
        self.high = stem(768, 68, 0.12)
        self.low = stem(768, 60, 0.13)
        self.early = stem(512, 40, 0.14)
        self.spec = nn.Sequential(stem(88, 32, 0.13), Block(32, 5))
        self.body = nn.Sequential(
            nn.Linear(232, width),
            Block(width, 5),
            Block(width, 5, 2),
            Block(width, 5, 4),
            nn.LayerNorm(width),
        )
        self.keys = nn.Linear(width, heads * 32)
        self.act = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 6))
        self.txt = stem(192, 48, 0.14)
        self.lm = stem(1024, 48, 0.14)
        self.ph = nn.Embedding(C, 12, padding_idx=0)
        self.phone = nn.Sequential(
            nn.Linear(96, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.14)
        )
        self.words = nn.Sequential(
            nn.Linear(208, 128),
            Block(128, 3),
            Block(128, 3, 2),
            nn.LayerNorm(128),
            nn.Linear(128, heads * 32),
        )
        self.bias = nn.Parameter(torch.ones(1, heads, 1, 1) * 0.76)
        self.scale = nn.Parameter(torch.ones(1, heads, 1, 1) * 1.7)
        self.phones = nn.Linear(width, 4 * C)
        self.detail = None
        self.phlog = None

    def forward(self, v, u, t):
        b, t0 = v["early"].shape[:2]
        dev = v["early"].device
        keep = (torch.arange(t0, device=dev)[None] < v["nframes"][:, None])[:, :, None]
        hi, lo = denormal(v["wav"], v["ws"]).chunk(2, 1)
        sm = self.spec(v["mel"].float()).reshape(b, t0, 64)
        a = torch.cat(
            (
                self.high(hi),
                self.low(lo),
                self.early(denormal(v["early"], v["es"])),
                sm,
            ),
            -1,
        )
        h = self.body(a * keep) * keep
        key = self.keys(h).view(b, t0, self.heads, 32).transpose(1, 2)
        active = self.act(h)
        p = self.phone(self.ph(v["pron"][:, :u]).flatten(-2))
        lm = self.lm(denormal(v["q"][:, :u], v["qs"][:, :u])).flatten(-2)
        text = self.txt(v["u"][:, :u].float())
        if self.mode == "audio":
            p = p * 0.0
            lm = lm * 0.0
            text = text * 0.0
        w = torch.cat((lm, text, p), -1)
        m = (torch.arange(u, device=dev)[None] < v["count"][:, None])[:, :, None]
        query = self.words(w * m).view(b, u, self.heads, 32).transpose(1, 2)
        dot = torch.matmul(query, key.transpose(-1, -2)).float() / math.sqrt(32.0)
        score = self.bias + self.scale * dot
        state = torch.cat(
            (score.permute(0, 2, 3, 1), active[:, None].expand(-1, u, -1, -1)), -1
        )
        if t > t0:
            state = F.pad(state, (0, 0, 0, t - t0))
        if self.mode == "noscore":
            state = state * 0.0
        return state[:, :, :t, :]


class AcousticPath(Grid):
    def __init__(self, mode="full", width=64, heads=8):
        super().__init__(width)
        self.acoustic = AcousticFeatures(mode, 128, heads)
        self.augment = nn.Sequential(
            nn.Linear(2 * (heads + 6), width), nn.SiLU(), nn.Linear(width, width)
        )
        nn.init.normal_(self.augment[-1].weight, std=0.0035)
        nn.init.zeros_(self.augment[-1].bias)
        self.detail90 = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 6)
        )
        nn.init.normal_(self.detail90[-1].weight, std=0.0005)
        nn.init.zeros_(self.detail90[-1].bias)

    def forward(self, feat, nframes, nwords, representation=None):
        if isinstance(feat, tuple):
            feat, representation = feat
        b, u, t, w = feat.shape
        assert representation is not None
        tvalid = torch.arange(t, device=feat.device)[None, :] < nframes[:, None]
        wvalid = torch.arange(u, device=feat.device)[None, :] < nwords[:, None]
        mask = tvalid[:, None, :] & wvalid[:, :, None]
        m = mask[..., ::2, None]
        extra = self.acoustic(representation, u, t)
        z = self.augment((extra * mask[..., None]).reshape(b, u, t // 2, -1))
        x = self.feat(feat.float().view(b, u, t // 2, 2 * w) / 32.0) + z
        for layer in self.layers:
            x = layer(x, m)
        scores = (self.main(x).float() + self.detail90(x).float()).view(b, u, t, 3)
        edge = (
            scores[..., :2].permute(0, 1, 3, 2)
            * F.softplus(self.temp)[None, None, :, None]
        )
        return (
            edge.masked_fill(~mask[:, :, None], -10000.0),
            scores[..., 2].masked_fill(~mask, -10000.0),
        )


compounds = json.loads(Path(__file__).with_name("compounds.json").read_text())


def edgepriors(words):
    result = np.zeros(len(words), dtype="f")
    for i in range(1, len(words)):
        n = compounds.get((words[i - 1] + " " + words[i]).lower())
        if n:
            result[i] = min(24.0, -4.0 * np.log((n[1] - n[0] + 0.12) / (n[1] + 0.24)))
    return result


@njit(cache=True)
def gap_path(cost, limit, penalty, minpen, prior):
    count, n = cost.shape
    prev = cost[0].copy()
    origin = np.zeros((count, n), dtype=np.int32)
    for i in range(1, count):
        val = np.empty(n, dtype=np.float64)
        top = -np.inf
        pos = 0
        if i % 2 == 0:
            p = prior[i // 2]
            for j in range(n):
                if prev[j] >= top:
                    top = prev[j]
                    pos = j
                best = top - p
                arg = pos
                if p > 0:
                    for k in range(max(0, j - 15), j + 1):
                        h = prev[k] - p * max(0, (j - k - 3) / 12.0) ** 1.5
                        if h >= best:
                            best = h
                            arg = k
                val[j] = best + cost[i, j]
                origin[i, j] = arg
        else:
            lo = limit[i // 2]
            m = max(1, lo // 2)
            costs = np.zeros(lo + 1, dtype=np.float64)
            for dd in range(1, lo + 1):
                if dd > m:
                    costs[dd] += penalty * ((dd - m) / (lo - m + 1)) ** 2
                if dd < 3:
                    costs[dd] += minpen * ((3 - dd) * 0.5) ** 2
            for j in range(n):
                k = j - 1
                if k >= 0 and prev[k] >= top:
                    top = prev[k]
                    pos = k
                if 3 <= j - pos <= m:
                    # Most recent maximum already incurs zero penalty.
                    best = top
                    arg = pos
                else:
                    best = top - penalty
                    arg = pos
                    for k in range(max(0, j - lo), j):
                        h = prev[k] - costs[j - k]
                        if h >= best:
                            best = h
                            arg = k
                val[j] = best + cost[i, j]
                origin[i, j] = arg
        prev = val
    out = np.empty(count, dtype=np.int64)
    out[-1] = np.argmax(prev)
    for i in range(count - 1, 0, -1):
        out[i - 1] = origin[i, out[i]]
    return out


def solve(words, sec, score, act, fw, penalty, gap=1.0, slack=1.0):
    prior = edgepriors(words) * gap
    raw = [score] * 3
    ac = np.column_stack((act.T, np.zeros(act.shape[1], "f")))
    if prior.max() or slack != 1.0:
        z = pathscores(
            raw,
            ac,
            words,
            sec,
            mode="old",
            fw=fw,
            prior=0.16,
            penalty=penalty,
            only_clock=True,
        )
        limits = np.array(
            [int(min(96, 27 + 6 * min(12, len(t))) * slack) for t in words], np.int32
        )
        best = gap_path(z, limits, penalty, 1.0, prior)
    else:
        best, z = pathscores(
            raw,
            ac,
            words,
            sec,
            mode="old",
            fw=fw,
            prior=0.16,
            penalty=penalty,
            state=True,
        )
    return posterior(best, z, sec)


def solve_path(r, record, ev, pred, params, gap=1.0, slack=1.0, graph=None):
    e, f = record
    j, l, right = e
    speech, inside = pred
    chars, keys = ev
    raw = relative(0.42 * l + 0.58 * right)
    a, b, c, d, fw, pen = params
    v = (
        a * relative(speech)
        + b * np.maximum(raw, -12.0)
        + c * np.maximum(relative(keys[:, :2]), -9.0)
    )
    if d:
        v += d * (lattice(chars, keys, r["words"]) if graph is None else graph).clip(
            -14.0, 0
        )
    return solve(r["words"], r["seconds"], v, inside, fw, pen, gap, slack)


def oldrun(old, g, x, q, audio):
    if old and g[0]["language"] == "en":
        b = old.run(g, x, q, audio)
        return [np.array([t or p[j] for j, t in enumerate(a)]) for p, a in zip(q, b)]
    return q


def combine(mode, adj, pr, raw, base):
    if mode == "pure":
        return adj
    if mode == "prior":
        return 0.82 * adj + 0.18 * raw
    if mode == "shrink":
        return base + 0.87 * (adj - base).clip(-0.055, 0.055)
    if mode == "safe":
        raise ValueError("unsupported local rule")
    if mode == "focus":
        return raw + (adj - raw).clip(-0.075, 0.075) * np.clip(0.43 + pr, 0.55, 1.0)
    if mode == "half":
        return (adj + base) * 0.5
    if mode == "short":
        return raw + (adj - raw).clip(-0.049, 0.049)
    if mode == "guard":
        return base + (adj - base).clip(-0.062, 0.062) * np.clip(0.18 + pr, 0.3, 0.9)
    raise ValueError(mode)


def smoothpaths(a, conf=None, limit=0.045):
    if len(a) < 2:
        return a
    z = a.copy()
    gap = a[1:, 0] - a[:-1, 1]
    weight = np.clip(
        1.0 - np.maximum(gap - 0.012, 0.0) / max(0.001, limit - 0.012), 0.0, 1.0
    )
    u, v = (0.5, 0.5) if conf is None else (conf[:-1, 1] + 0.1, conf[1:, 0] + 0.1)
    y = (a[:-1, 1] * u + a[1:, 0] * v) / (u + v)
    z[1:, 0] += (y - z[1:, 0]) * weight
    z[:-1, 1] += (y - z[:-1, 1]) * weight
    return z


def propose(h, v, q, g):
    a = pad(g, q, v["u"].shape[1])
    with autocast():
        logits, t, idx = h(v, a)
    b, u, k = idx.unbind(-1)
    anchor = a[b, u, k]
    p = logits.softmax(-1)
    mean = (t * p).sum(-1)
    sharp = ((logits / 0.78).softmax(-1) * t).sum(-1)
    smooth = F.avg_pool1d(p[:, None], 9, 1, 4, count_include_pad=True).squeeze(1)
    mode = t.gather(1, smooth.argmax(-1, keepdim=True)).flatten()
    conf = smooth.amax(-1) * 9
    var = ((t - mean[:, None]).square() * p).sum(1).sqrt()
    h1 = (t * (logits / 0.52).softmax(-1)).sum(-1)
    values = torch.stack((mean, sharp, mode, h1), 0)
    tp = anchor[None, :] + (values - anchor[None, :]).clamp(-0.105, 0.105)
    out = a[None].repeat(6, 1, 1, 1)
    out[:, b, u, k] = torch.cat((tp, conf[None], var[None]), 0)
    return out.cpu().numpy()


def post_rules(raw, o, results):
    mean, sharp, mode, h1, pr, dev = results
    refit = combine("guard", mean, pr, raw, o)

    def guard(a):
        return o + (a - o).clip(-0.11, 0.11) * np.clip(0.36 + pr, 0.4, 0.98)

    base = guard(sharp * 0.66 + 0.34 * mode)
    values = {
        "guard": refit,
        "soft": guard(mean),
        "sharp": guard(sharp),
        "mass": base,
        "join": smoothpaths(base, pr),
        "avgjoin": smoothpaths(refit, pr),
        "cut": smoothpaths(base, pr, 0.074),
        "pure": mean,
        "short": smoothpaths(guard(h1), pr),
        "map": smoothpaths(guard(mode), pr),
    }
    return values


def rolls(x, r):
    return F.avg_pool1d(x[:, None], 2 * r + 1, 1, r, count_include_pad=True).squeeze(
        1
    ) * (2 * r + 1)


def boundary_posterior(m, f, q, g):
    a = pad(g, q, f["u"].size(1))
    with autocast():
        z, t, i = m(f, a)
    b, u, k = i.unbind(-1)
    p = z.softmax(-1)
    mean = (t * p).sum(-1)
    sharp = (t * (z / 0.7).softmax(-1)).sum(-1)
    radius = 2 if p.size(1) > 150 else 1
    mass20 = rolls(p, 4 * radius)
    mass80 = rolls(p, 16 * radius)
    peak20 = mass20.max(-1).values
    peak80 = mass80.max(-1).values
    cand = []
    for factor in [0.0, 1.0, 3.0, 8.0]:
        uty = mass20 + factor * mass80 * peak80.view(-1, 2).flip(-1).flatten()[:, None]
        v = rolls(uty, 1) / 3
        cand.append((t * (v / 0.017).softmax(-1)).sum(-1))
    prob = torch.stack([mean, sharp] + cand)
    anchor = a[b, u, k][None]
    prob = anchor + (prob - anchor).clamp(-0.155, 0.155)
    out = a[None].repeat(8, 1, 1, 1)
    out[:, b, u, k] = torch.cat([prob, peak20[None], peak80[None]])
    return out.cpu().numpy()


def choose_boundary(o, v):
    m, s, r, j, k, l, c, d = v

    def wrap(w, blend, limit=0.108, base=0.37):
        q = o + (w - o).clip(-limit, limit) * np.clip(base + c, 0.42, 0.985) * blend
        return smoothpaths(q, c)

    return dict(
        mean=wrap(m, 1.0),
        join=wrap(0.66 * s + 0.34 * r, 1.0),
        map=wrap(r, 1.0),
        joint=wrap(j, 1.0, 0.133),
        w3=wrap(k, 1.0, 0.145),
        w8=wrap(l, 1.0, 0.15),
        coarse=wrap(l, 0.76, 0.13),
        blend=wrap(0.61 * r + 0.39 * k, 1.0, 0.128),
        adaptive=wrap(s + (k - s) * (1.0 - c), 1.0, 0.125, 0.49),
        pure=wrap(k, 1.0, 0.155, 0.88),
    )


def pairout(m, f, q, g):
    v = boundary_posterior(m, f, q, g)
    if not hasattr(m, "pp") or m.pp is None:
        return (v, None)
    link, confidence, ok, k = m.pp
    vals = torch.stack([link.sigmoid() * ok, confidence.sigmoid()]).cpu().numpy()
    c = np.zeros((2, *v.shape[1:]), dtype="f")
    start = 0
    for i, r in enumerate(g):
        n = len(r["words"])
        c[:, i, :n] = vals[:, start : start + n * 2].reshape(2, n, 2)
        start += n * 2
    assert start == vals.shape[1]
    return (v, c)


def boundary_choices(prev, v, pair):
    methods = choose_boundary(prev, v)
    if pair is None:
        return methods
    m, s, r, j, k, l, c, d = v
    link, conf = pair
    for tag, move, alpha in [
        ("coupled", 0.89, 0.63),
        ("decide", 1.0, 0.1),
        ("stable", 0.76, 0.77),
        ("ang", 0.91, 0.86),
    ]:
        loc = (1 - alpha) * r + alpha * l
        if tag == "ang":
            loc = 0.65 * k + 0.35 * s
        gain = (c + conf) * 0.45 + 0.4
        z = prev + (loc - prev).clip(-0.14, 0.14) * move * np.minimum(1.0, gain)
        if len(z) > 1:
            gap = z[1:, 0] - z[:-1, 1]
            alpha0 = link[1:, 0] ** 0.5 * link[:-1, 1] ** 0.5
            tie = np.minimum(1.0, np.maximum(0.0, 1.65 * alpha0)) * np.clip(
                (0.148 - gap) / 0.062, 0, 1
            )
            tie = np.maximum(np.clip((0.023 - gap) / 0.02, 0.0, 1.0), tie)
            u, v0 = (conf[:-1, 1] + 0.1, conf[1:, 0] + 0.1)
            y = (z[:-1, 1] * u + z[1:, 0] * v0) / (u + v0)
            z[1:, 0] += (y - z[1:, 0]) * tie
            z[:-1, 1] += (y - z[:-1, 1]) * tie
        methods[tag] = z
    return methods


def select_candidate(o, v, pair, key):
    if key != "coarse":
        return boundary_choices(o, v, pair)[key]
    peak = v[6]
    value = o + (v[5] - o).clip(-0.13, 0.13) * np.clip(0.37 + peak, 0.42, 0.985) * 0.76
    return smoothpaths(value, peak)


def select_nonlatin(t, o, v, key):
    if key != "avgjoin":
        return post_rules(t, o, v)[key]
    return smoothpaths(combine("guard", v[0], v[4], t, o), v[4])
