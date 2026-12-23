"""Optional long-form scoring. All observations are computed from waveform and text."""

import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from .core import relative, renorm, lattice, pathscores, GridBlock, Grid
from .longform import Long, timeline

CHANNELS = 24


def voice_hooks(net):
    cache = {}
    hooks = []

    def capture(k):
        def pull(module, args, y):
            cache[k] = y[0] if isinstance(y, tuple) else y

        return pull

    for k in (2, 5, 8):
        hooks.append(
            net.legacy.audio.encoder.layers[k].register_forward_hook(capture(k))
        )
    return (cache, hooks)


def frame_clock(x):
    vals = []
    for i in (2, 5, 8):
        t = x[i].float()
        t = F.layer_norm(t, (768,))
        h = F.avg_pool1d(t.transpose(1, 2), 5, 5, ceil_mode=True)
        vals.append(h.transpose(1, 2))
    return torch.cat(vals, dim=-1)


class TalkLayer(nn.Module):
    def __init__(self, d, k, dil):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, 2 * d, k, padding=k // 2 * dil, dilation=dil, groups=8)
        self.mix = nn.Sequential(nn.Linear(d, d), nn.Dropout(0.13))

    def forward(self, x):
        v = self.conv(self.norm(x).transpose(1, 2)).transpose(1, 2)
        return x + 0.62 * self.mix(F.glu(v, dim=-1))


class Talker(nn.Module):
    def __init__(self, d=144):
        super().__init__()
        self.first = nn.Sequential(
            nn.LayerNorm(3 * 768),
            nn.Dropout(0.18),
            nn.Linear(3 * 768, d),
            nn.LayerNorm(d),
        )
        self.blocks = nn.Sequential(*[TalkLayer(d, 5, k) for k in (1, 1, 2, 3, 1)])
        self.last = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 144), nn.SiLU(), nn.Linear(144, 98)
        )
        self.logit = nn.Parameter(torch.tensor([10.0, -3.0]))

    def forward(self, x):
        y = self.last(self.blocks(self.first(x))).float()
        return (F.normalize(y[..., :96], dim=-1), y[..., 96:])


def acquire_signal(s, starts, features, n, win):
    h = np.zeros((n, 96), np.float32)
    valid = np.zeros((n, 2), np.float32)
    scale = np.zeros(n, np.float32)
    assert len(starts) == len(features)
    for j, (a, (u, vg)) in enumerate(zip(starts, features)):
        t = min(n - a, win)
        k = np.minimum(np.arange(t) // 5, len(u) - 1)
        st = np.arange(t, dtype="f")
        weight = np.minimum(1.0, np.minimum(st + 1.0, t - st) / 120.0) ** 2 + 0.015
        h[a : a + t] += weight[:, None] * u[k]
        valid[a : a + t] += weight[:, None] * vg[k]
        scale[a : a + t] += weight
    h /= np.maximum(1e-06, np.linalg.norm(h, axis=1, keepdims=True))
    valid /= scale[:, None]
    return (h, valid)


def voice_prior(words, scores, kw, raw, h, activity):
    """Estimate a target voice from confident, long lexical spans and downweight other speakers only.
    Speaker similarity never supplies any word locations by itself."""
    t = len(h)
    a = np.round(raw[:, 0] * 50.0).astype(int).clip(0, t - 1)
    b = np.maximum(a + 1, np.round(raw[:, 1] * 50.0).astype(int).clip(1, t))
    vad = activity[:, 0]
    ov = activity[:, 1]
    lexical = np.array([min(len(w), 6) / 6.0 for w in words], np.float32)
    quality = np.zeros(t, np.float32)
    peak = relative(kw[:, :2])
    for lo, hi, item, r in zip(a, b, lexical, peak):
        span = hi - lo
        if span < 4 or span > 52:
            continue
        conf = np.exp(
            max(
                -4.0,
                0.14
                * (
                    r[0, max(0, lo - 4) : lo + 5].max()
                    + r[1, max(0, hi - 5) : hi + 5].max()
                ),
            )
        )
        wt = (0.13 + item**1.32) * min(1.0, span / 13.0) * conf
        quality[lo:hi] = np.maximum(quality[lo:hi], wt)
    speech = vad**0.9 * (1.0 - 0.85 * ov)
    quality *= speech
    center = quality @ h
    center = center / max(0.001, float(np.linalg.norm(center)))
    sim = h @ center
    for i in range(2):
        refined = quality * np.clip(0.62 + (sim - 0.42) * 1.6, 0.08, 1.0)
        center = refined @ h
        center /= max(0.001, float(np.linalg.norm(center)))
        sim = h @ center
    strength = np.sum(sim * quality) / max(1.0, np.sum(quality))
    eff = np.clip((strength - 0.33) / 0.32, 0.0, 1.0) * min(1.0, quality.sum() / 40.0)
    fit = np.clip((sim - 0.15) / 0.55, 0.0, 1.0)
    fg = np.column_stack([vad, sim, ov, quality])
    best = gaussian_filter1d((fit - 0.5) * 2.0 * (1.0 - 0.6 * ov), 1.25)
    vadscore = (vad - 0.58) * 1.28
    flag = best * eff + 0.27 * vadscore
    alt = maximum_filter1d(flag, 9)
    deficit = np.clip(1.0 - a.size * 9.0 / t, 0, 1.0)
    sparse = float(np.clip((deficit - 0.14) / 0.4, 0.0, 1.0))
    return (
        (flag * 0.55 + alt * 0.45).astype("f"),
        dict(
            purity=float(strength),
            scale=float(eff),
            sparse=sparse,
            other=float(np.mean((sim < 0.27) & (vad > 0.52))),
        ),
        fg,
    )


class EnglishTrack(Long):
    def __init__(self, system, head, mode="sparse", amount=3.0, **kw):
        super().__init__(system, **kw)
        self.head = head
        self.tracking_method = mode
        self.amount = amount
        self.extra = None
        self.profile = {}

    @torch.inference_mode()
    def signals(self, words, wav, lang, only_letters=False):
        self.extra = None
        self.profile = {}
        if lang != "en" or only_letters or self.tracking_method == "none":
            return super().signals(words, wav, lang, only_letters)
        cap, hooks = voice_hooks(self.system.net)
        acc = []

        def capture(mod, args, result):
            q, s = self.head(frame_clock(cap))
            acc.extend(zip(q.cpu().numpy(), s.sigmoid().cpu().numpy()))

        handle = self.system.net.legacy.audio.register_forward_hook(capture)
        try:
            triple = super().signals(words, wav, lang, False)
        finally:
            handle.remove()
            for k in hooks:
                k.remove()
        steps = len(triple[0])
        starts = timeline(steps, self.width, self.astep)
        self.extra = acquire_signal(self, starts, acc, steps, self.width)
        return triple


def coarse_features(words, score, kw, duration, emb, mode="all"):
    n = len(words)
    t = len(score)
    h = (t + 3) // 4
    base = Long.anchors(words, score, kw, duration)
    c = lattice(score, kw, words, skip=5.0, hold=4)
    a = relative(kw[:, :2])
    prior, stats, sig = voice_prior(words, score, kw, base, *emb)
    cc = renorm(score)
    s = -cc[:, 0]
    wlen = np.array([len(q) for q in words], np.float32)
    cur = np.arange(h, dtype=np.float32) * 0.08 + 0.0425

    def mx(y):
        arr = np.asarray(y, "f")
        if t % 4:
            arr = np.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(0, 4 - t % 4)], mode="edge")
        return arr.reshape(*arr.shape[:-1], h, 4).max(-1)

    g = []

    def add(y, scale=1.0):
        g.append(
            np.broadcast_to(np.asarray(y, "f") * (32.0 / scale), (n, h))
            .clip(-127, 127)
            .round()
            .astype("i1")
        )

    for x in (a[:, 0], a[:, 1], kw[:, 2], c[:, 0], c[:, 1]):
        add(mx(x), 6.0)
    for x in (
        relative(kw[:, 2], axis=0),
        relative(kw[:, 0], axis=0),
        relative(kw[:, 1], axis=0),
    ):
        add(mx(x), 4.0)
    add(mx(s), 3.0)
    add(mx(cc[:, 4]), 6.0)
    add(mx(cc[:, 5:].max(-1)), 5.0)
    for k in [0, 1]:
        add(cur - base[:, k, None], 0.32)
    add(wlen[:, None], 6.0)
    add((np.arange(n, dtype="f")[:, None] + 0.5) / n - cur / duration, 0.3)
    add(np.minimum(cur, duration - cur), 6.0)
    add(n / duration, 3.0)
    add(mx(kw[:, 2].max(0)), 6.0)
    add((base[:, 1] - base[:, 0])[:, None], 0.5)
    add(mx(sig[:, 0]) - 0.5, 0.5)
    add(mx(sig[:, 2]), 0.6)
    add(mx(prior))
    add(mx(sig[:, 1]))
    add(mx(sig[:, 3]))
    grid = np.stack(g, -1)
    assert grid.shape == (n, h, CHANNELS)
    return (grid, base, stats)


class SpeechAnchor(nn.Module):
    def __init__(self, d=48, voice=True):
        super().__init__()
        self.voice = voice
        self.enter = nn.Sequential(nn.Linear(CHANNELS, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(
            (
                GridBlock(d, k, a, b)
                for k, a, b in (
                    (1, 1, 1),
                    (3, 1, 1),
                    (3, 1, 2),
                    (3, 2, 4),
                    (3, 1, 6),
                    (3, 1, 1),
                )
            )
        )
        self.output = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 3)
        )

    def forward(self, x, wl, tl):
        b, u, t, n = x.shape
        use = (torch.arange(u, device=x.device)[None, :, None] < wl[:, None, None]) & (
            torch.arange(t, device=x.device)[None, None, :] < tl[:, None, None]
        )
        z = x.float() / 32.0
        if not self.voice:
            z[..., 19:] = 0.0
        y = self.enter(z)
        for layer in self.blocks:
            y = layer(y, use[..., None])
        logits = self.output(y).float().masked_fill(~use[..., None], -10000.0)
        return (logits[..., :2].permute(0, 1, 3, 2), logits[..., 2])


def rerank(words, score, kw, duration, emb, net, scale, override=None):
    grid, base, meta = coarse_features(words, score, kw, duration, emb)
    d = next(net.parameters()).device
    x = torch.as_tensor(grid, device=d)[None]
    ln = torch.tensor([len(words)], device=d)
    tn = torch.tensor([grid.shape[1]], device=d)
    p, active = net(x, ln, tn)
    p = p[0].detach().cpu().numpy()
    active = active[0].detach().cpu().numpy()
    return (anchored(words, score, kw, duration, base, p, active, scale), meta)


def anchored(words, score, kw, duration, base, z, active, scale):
    c = lattice(score, kw, words, skip=5.0, hold=4)
    identity = relative(kw[:, :2]).clip(-15.0, 0) + 1.45 * c.clip(-28.0, 0)
    tick = np.arange(len(score), dtype="f")
    pos = (tick - 1.5) * 0.25
    lo = np.floor(pos).astype(int)
    hi = lo + 1
    ratio = pos - lo

    def interp(v):
        return (
            v[..., lo.clip(0, v.shape[-1] - 1)] * (1.0 - ratio)
            + v[..., hi.clip(0, v.shape[-1] - 1)] * ratio
        )

    v = identity + scale * interp(relative(z).clip(-20.0, 0))
    inside = kw[:, 2] + 0.5 * scale * interp(active)
    fr = np.column_stack((inside.T, np.zeros(len(score), dtype="f")))
    return pathscores(
        [v, v, v], fr, words, duration, mode="old", fw=0.077, prior=0.3, penalty=9.0
    )


def guide_anchors(records, edits, pred):
    revised = []
    for r, cut, pair in zip(records, edits, pred):
        amount = r.get("prior_strength", 0.0)
        if amount <= 0.0:
            revised.append(pair)
            continue
        speech, inside = pair
        absolute = np.asarray(r["prior_clock"], "f")
        assert absolute.shape == speech.shape[:2]
        pos = absolute.copy()
        for a, b in cut:
            pos -= np.clip(absolute - a / 16000.0, 0.0, (b - a) / 16000.0)
        timeline = np.arange(speech.shape[-1], dtype="f") * 0.02 + 0.0125
        drift = np.maximum(0.0, np.abs(timeline - pos[:, :, None]) - 0.03) / 0.145
        prob = drift * drift / (1.0 + drift * drift)
        wt = np.minimum(pos, r["seconds"] - pos)
        wt = np.clip(0.35 + wt * 1.75, 0.0, 1.0)
        adjusted = speech - float(amount) * wt[:, :, None] * prob
        revised.append((adjusted, inside))
    return revised


def speech_occupancy(words, seconds, post, extra):
    e, h = post
    n = len(words)
    T = h.shape[1]
    t = np.arange(T, dtype="f") * 0.02 + 0.0125
    ac = np.column_stack((h.T, np.zeros(T, dtype="f")))
    z = pathscores(
        (e, e, e), ac, words, seconds, mode="old", fw=0.11, prior=0.16, penalty=8.0
    )
    coverage = np.zeros(T, dtype=bool)
    for a, b in z:
        coverage[max(0, round(a * 50) - 5) : round(b * 50) + 6] = True
    f = extra[0].astype("f") / 32.0
    speech = np.clip(0.5 + 0.5 * f[:, 0], 0.0, 1.0)
    vo = np.maximum(0.0, 0.5 * f[:, 1])
    sim = f[:, 3] * 0.5
    speech = 1.0 - (1.0 - speech) ** 2
    absent = float(speech[~coverage].sum() / max(1.0, speech.sum()))
    overlap = float(vo.mean())
    gap_rate = np.ptp(sim)
    count = float(
        (speech * np.clip((0.4 - sim) * 2.0, 0.0, 1.0)).sum() / max(1.0, speech.sum())
    )
    duration = float(speech.sum() / (50.0 * n))
    density = float(n / seconds)
    shift = float(np.maximum(0.0, 1.0 - coverage.mean()))
    return dict(
        absent=absent,
        overlap=overlap,
        uncertain=count,
        per=duration,
        density=density,
        gap=shift,
        range=float(gap_rate),
    )


def combine_predictions(general, dialog, info, mode):
    if mode != "micro":
        raise ValueError("Unsupported meeting gate")
    w = float(np.clip((info["absent"] + 0.5 * info["overlap"] - 0.14) / 0.175, 0.0, 0.95))
    if w == 0.0:
        return general
    return tuple((1.0 - w) * a + w * b for a, b in zip(general, dialog))


class ChannelGrid(Grid):
    def __init__(self, voice="full"):
        super().__init__(64)
        self.voice = voice
        self.extra = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 48))
        nn.init.zeros_(self.extra[-1].weight)
        nn.init.zeros_(self.extra[-1].bias)

    def forward(self, feat, nframes, nwords):
        b, u, t, n = feat.shape
        base = feat[..., :24].float()
        extra = feat[..., 24:].float()
        if self.voice == "off":
            extra = extra * 0.0
        elif self.voice == "activity":
            extra[..., 2:] = 0.0
        residual = self.extra(extra.reshape(b, u, t // 2, 16) / 32.0).reshape(
            b, u, t, 24
        )
        return super().forward(base + residual * 32.0, nframes, nwords)


def channel_signals(g, z, ev, hidden, head):
    h, act = head(frame_clock(hidden))
    h = h.float().cpu().numpy()
    act = act.sigmoid().float().cpu().numpy()
    values = []
    for j, (r, (edges, f), (chars, kw)) in enumerate(zip(g, z, ev)):
        t = len(f)
        n = len(r["words"])
        pos = np.minimum(np.arange(t) // 5, h.shape[1] - 1)
        v = h[j, pos]
        a = act[j, pos]
        raw = 0.44 * edges[1] + 0.56 * edges[2]
        val = relative(raw) + 0.5 * np.maximum(-15.0, relative(kw[:, :2]))
        pred = pathscores(
            [val] * 3,
            f,
            r["words"],
            r["seconds"],
            mode="old",
            fw=0.11,
            prior=0.38,
            penalty=7.0,
        )
        p, stats, features = voice_prior(r["words"], chars, kw, pred, v, a)
        centers = np.minimum(
            np.maximum(0.0, (pred.sum(-1) * 25.0).round()).astype(int), t - 1
        )
        weights = (0.05 + a[:, 0] * (1.0 - 0.75 * a[:, 1]))[:, None]
        roll = uniform_filter1d(v * weights, 13, axis=0, mode="nearest")[centers]
        wide = uniform_filter1d(roll, 7, axis=0, mode="nearest")

        def sim(avg):
            avg /= np.maximum(np.linalg.norm(avg, axis=-1, keepdims=True), 1e-05)
            return (avg @ v[::5].T).repeat(5, axis=-1)[:, :t]

        clip = np.minimum(
            np.abs(np.arange(t, dtype="f")[None, :] - centers[:, None]) / 42.0, 2.5
        )
        inputs = np.broadcast_arrays(
            2 * a[:, 0] - 1.0,
            a[:, 1] * 2,
            p,
            features[:, 1] * 2,
            features[:, 3] * 2.0,
            sim(roll),
            sim(wide),
            clip,
        )
        x = np.stack(inputs, axis=-1)
        values.append(np.round((x * 32.0).clip(-127, 127)).astype("i1"))
    return values


def add_channels(pack, extra):
    feat = pack[0]
    b, u, t, n = feat.shape
    x = np.zeros((b, u, t, 8), np.int8)
    for i, v in enumerate(extra):
        x[i, : len(v), : v.shape[1]] = v
    return (torch.cat((feat, torch.as_tensor(x, device=feat.device)), -1), *pack[1:])


class CompetitionGrid(ChannelGrid):
    def __init__(self, role="full", width=48):
        super().__init__("full")
        self.role = role
        self.embed93 = nn.Sequential(
            nn.Linear(64, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, 36)
        )
        self.alternatives93 = nn.Sequential(
            nn.Linear(54, 64), nn.SiLU(), nn.Linear(64, 48)
        )
        self.skip93 = nn.Sequential(
            nn.LayerNorm(36), nn.Linear(36, 48), nn.GELU(), nn.Linear(48, 1)
        )
        nn.init.normal_(self.alternatives93[-1].weight, std=0.0018)
        nn.init.zeros_(self.alternatives93[-1].bias)
        self.skip = None

    def forward(self, feat, nframes, nwords):
        b, u, t, n = feat.shape
        c = feat.float() / 32.0
        h = self.embed93(c.reshape(b, u, t // 2, 64))
        v = h[..., :6].float()
        mf = (torch.arange(t // 2, device=v.device)[None, :] * 2 < nframes[:, None])[
            :, None, :, None
        ]
        mw = (torch.arange(u, device=v.device)[None, :] < nwords[:, None])[
            :, :, None, None
        ]
        mask = mf & mw
        z = v.masked_fill(~mask, -10000.0)
        time = z.log_softmax(2)
        lex = z.log_softmax(1)
        attention = time.mean(-1).softmax(-1).unsqueeze(-1) * mask
        miss = self.skip93((h * attention).sum(2)).float()
        p = miss.sigmoid()[:, :, None, :]
        context = torch.cat(
            (
                h,
                time.clamp(-16.0, 0.0) / 6.0,
                lex.clamp(-12.0, 0.0) / 5.0,
                (z.logsumexp(2, keepdim=True) / 6.0).expand_as(v).clamp(-4.0, 4.0),
            ),
            -1,
        )
        bump = self.alternatives93(context).reshape(b, u, t, 24)
        if self.role == "full":
            bump = bump * (1.0 + p)
        x = torch.cat(
            (feat[..., :24].float() + bump * 32.0, feat[..., 24:].float()), -1
        )
        e, a = super().forward(x, nframes, nwords)
        if self.role == "full":
            w = 1.0 - 0.44 * p
            e = (e * w).masked_fill(e < -9000.0, -10000.0)
            a = a * w.squeeze(-1)
        return (e, a)


class AnchoredTrack(EnglishTrack):
    def __init__(self, system, **kw):
        _, epoch, scale = system.cfg.long71.split("_")
        super().__init__(
            system, system.nn["speaker"], mode="all", amount=float(scale), **kw
        )
        self.m = system.nn["context"]
        self.guide0 = float(system.cfg.guide)
        self.gate = system.cfg.long_gate
        self.guide = 0.0

    def anchors(self, words, score, kw, duration):
        self.guide = 0.0
        if self.extra is None or self.amount <= 0.0:
            return Long.anchors(words, score, kw, duration)
        a, self.profile = rerank(
            words, score, kw, duration, self.extra, self.m, self.amount
        )
        self.guide = self.guide0
        if self.gate != "off":
            n = len(score)
            activity = self.extra[1][:, 0]
            covered = np.zeros(n, dtype=bool)
            for x, y in a:
                covered[max(0, int(50 * x) - 7) : int(50 * y) + 8] = True
            absent = float(activity[~covered].sum() / max(0.2, activity.sum()))
            self.profile["unexplained"] = absent
            if absent < 0.15 or len(words) / duration > 2.64:
                self.guide = 0.0
                return Long.anchors(words, score, kw, duration)
            if self.gate == "ramp":
                self.guide *= float(np.clip((absent - 0.12) / 0.27, 0.0, 1.0))
        return a


class RobustAnchor(SpeechAnchor):
    def __init__(self, arm="hierarchy", d=48, w=32, k=8):
        super().__init__(d, True)
        self.k = k
        self.arm = arm
        self.prep = nn.LayerNorm(d)
        self.ms = nn.Sequential(nn.Linear(2 * d + 12, w), nn.SiLU(), nn.Linear(w, w))
        self.ctx = nn.ModuleList(
            GridBlock(w, 3, a, b) for a, b in ((1, 1), (2, 2), (3, 4), (6, 8), (1, 1))
        )
        self.bias = nn.Sequential(
            nn.LayerNorm(w), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 3)
        )
        nn.init.zeros_(self.bias[-1].weight)
        nn.init.zeros_(self.bias[-1].bias)

    def forward(self, x, wl, tl):
        b, u, t, n = x.shape
        device = x.device
        k = self.k
        pad = (-t) % k
        use = (torch.arange(u, device=device)[None, :, None] < wl[:, None, None]) & (
            torch.arange(t, device=device)[None, None, :] < tl[:, None, None]
        )
        z = x.float() / 32.0
        y = self.enter(z)
        for layer in self.blocks:
            y = layer(y, use[..., None])
        logits = self.output(y).float().masked_fill(~use[..., None], -1e4)

        def group(v, val=0):
            return F.pad(v, (0, 0, 0, pad), value=val).reshape(b, u, -1, k, v.shape[-1])

        count = group(use[..., None]).sum(-2)
        ok = count > 0
        features = group(self.prep(y) * use[..., None])
        zavg = features.sum(-2) / count.clamp_min(1)
        zpeak = (
            features.masked_fill(~group(use[..., None]), -1e4)
            .amax(-2)
            .masked_fill(~ok, 0.0)
        )
        a = group(logits.detach(), -1e4)
        l = a.logsumexp(-2).masked_fill(~ok, -1e4)
        rankt = l - l.logsumexp(2, keepdim=True)
        rankw = l - l.logsumexp(1, keepdim=True)
        stats = (
            torch.cat(
                (l * 0.25, rankt * 0.25, rankw * 0.25, (a.amax(-2) - l)), -1
            ).clamp(-7, 7)
            * ok
        )
        h = self.ms(torch.cat((zavg, zpeak, stats), -1))
        for block in self.ctx:
            h = block(h, ok)
        ctx = self.bias(h).float().masked_fill(~ok, 0.0)
        # Interpolate across *valid* grid points only. Last-bin context must not depend on batch padding.
        ix = ((torch.arange(t, device=device) + 0.5) / k - 0.5).clamp_min(0.0)
        low = torch.minimum(ix.long()[None, :], (tl[:, None] - 1) // k)
        high = torch.minimum(low + 1, (tl[:, None] - 1) // k)

        def value(q):
            return ctx.gather(2, q[:, None, :, None].expand(-1, u, -1, 3))

        out = logits + torch.lerp(
            value(low), value(high), ix.frac()[None, None, :, None]
        )
        out = out.masked_fill(~use[..., None], -1e4)
        return out[..., :2].permute(0, 1, 3, 2), out[..., 2]


def merge_tracks(a, b, d, r, y, rule, fn):
    # Under the trained sparse rule the gate saturates at either extreme.
    words = r["words"]
    sec = r["seconds"]
    if rule == "sparse":
        sparse = np.clip((3.85 - len(words) / sec) / 1.74, 0.0, 1.0)
        if sparse == 0.0 or sparse == 1.0:
            keep = b if sparse == 0.0 else a
            return combine_predictions(keep, d, speech_occupancy(words, sec, keep, y), "micro")
    return fn(
        a, b, d, speech_occupancy(words, sec, a, y), speech_occupancy(words, sec, b, y), rule
    )
