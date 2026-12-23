"""Offline long-context alignment with overlapped acoustic anchor estimation and local consensus.

The first pass is position-free and uses the transcript only as CTC labels and key vectors.
The second pass is the full local model. No timings are needed from a transcript or a VAD.
"""

import math, numpy as np, torch
from .core import pack, emit
from .core import map_evidence
from .core import relative, lattice
from .core import pathscores
from .core import project
from .band import coarse_letters

HZ = 16000


def language(words):
    zh = sum(any("\u3400" <= c <= "\u9fff" for c in w) for w in words)
    en = sum(any("a" <= c <= "z" for c in w.lower()) for w in words)
    return "mixed" if zh and en else "zh" if zh else "en"


def timeline(n, width, step):
    if n <= width:
        return [0]
    k = int(math.ceil((n - width) / step))
    return [round(i * (n - width) / k) for i in range(k + 1)]


def record(words, duration, lang):
    return dict(text=" ".join(words), words=words, seconds=duration, language=lang)


def combine(tokens, bins, samples, seconds, rule="vote"):
    # Match candidates in absolute time. Unimodal weighted estimates only, never the mean of distant modes.
    result = []
    seen = 0
    argue = 0
    for j, items in enumerate(bins):
        if not items:
            raise AssertionError("No local prediction for a transcript unit")
        times = np.stack([q[0] for q in items])
        quality = np.array([q[1] for q in items], dtype="f")
        edge = np.array([q[2] for q in items], dtype="f")
        if len(items) > 1:
            seen += 1
        if np.ptp(times, axis=0).max() > 0.18:
            argue += 1
        agreement = np.exp(
            -0.5 * ((times[:, None, :] - times[None, :, :]) / 0.11) ** 2
        ).mean(-1)
        nearby = (agreement @ quality) / max(0.01, quality.sum())
        prior = np.exp(-0.5 * ((times.mean(1) - samples[j].mean()) / 0.60) ** 2)
        score = np.log(0.06 + quality) + 1.50 * nearby + 0.45 * prior
        if rule == "raw":
            q = times[0]
        elif rule == "center":
            q = times[edge.argmax()]
        else:
            best = times[score.argmax()]
            influence = (
                quality[:, None]
                * np.exp((score - score.max())[:, None])
                * np.exp(-0.5 * ((times - best) / 0.055) ** 2)
            )
            q = (influence * times).sum(0) / np.maximum(1.0e-6, influence.sum(0))
        result.append(q)
    result = np.array(result)
    p = project(result, seconds, 0.01)
    return p, dict(
        covered=len(tokens),
        duplicates=seen,
        disagreement=argue,
        crossings=int((result[:-1, 1] > result[1:, 0] + 0.04).sum()),
    )


class Long:
    def __init__(
        self,
        system,
        bs=4,
        window=24.0,
        stride=12.0,
        acoustic_stride=15.0,
        rule="vote",
        anchors="auto",
        dual=True,
        alpha=1.0,
    ):
        self.system = system
        self.bs = int(bs)
        self.width = int(window * 50)
        self.stride = int(stride * 50)
        self.astep = int(acoustic_stride * 50)
        self.rule = rule
        self.method = anchors
        self.dual = dual
        self.alpha = alpha
        if not (
            3.0 < window <= 29
            and 2.0 <= stride < window - 1.0
            and 2.0 <= acoustic_stride <= window - 1.5
            and 0 < self.bs <= 24
        ):
            raise ValueError("Require positive, overlapping 3-29 s windows")

    @torch.inference_mode()
    def signals(self, words, wav, lang, only_letters=False):
        if only_letters:
            words = ["a" if lang == "en" else "的"]
        # Attach the CTC projection to encoder states. The dummy decoder word is never used by a score.
        n = (len(wav) - 400) // 320 + 1
        tokens = len(words)
        win = self.width
        net = self.system
        starts = timeline(n, win, self.astep)
        scale = np.zeros(n, dtype="f")
        scores = None
        keys = np.zeros((tokens, 3, n), dtype="f")
        ec = np.zeros((n, 32), dtype="f") if lang == "mixed" and self.dual else None
        for j in range(0, len(starts), self.bs):
            positions = starts[j : j + self.bs]
            x = [wav[a * 320 : min(len(wav), (a + win) * 320 + 80)] for a in positions]
            sample = ["a" if lang == "en" else "中"]
            g = [record(sample, len(y) / HZ, lang) for y in x]
            inputs = pack(net.net, g, x)
            output = emit(net.net, net.c, inputs)
            v = dict(u=torch.empty((len(x), tokens, 0)), nframes=output[2].sum(-1))
            pred = map_evidence(
                net.mods, net.h, [dict(words=words, language=lang)] * len(x), v
            )
            if ec is not None:
                both = map_evidence(
                    net.mods,
                    net.h,
                    [dict(words=["a"], language="en")] * len(x),
                    dict(u=torch.empty((len(x), 1, 0)), nframes=output[2].sum(-1)),
                )
            for idx, (offset, (letters, kw)) in enumerate(zip(positions, pred)):
                t = len(letters)
                end = offset + t
                if scores is None:
                    scores = np.zeros((n, letters.shape[1]), dtype="f")
                confidence = (
                    np.minimum(
                        np.arange(t, dtype="f") + 1, np.arange(t, 0, -1, dtype="f")
                    )
                    / 125.0
                )
                confidence = np.minimum(confidence, 1.0) ** 2 + 0.008
                scores[offset:end] += letters * confidence[:, None]
                keys[:, :, offset:end] += kw * confidence
                if ec is not None:
                    ec[offset:end] += both[idx][0] * confidence[:, None]
                scale[offset:end] += confidence
        assert np.all(scale > 0)
        if ec is not None:
            ec /= scale[:, None]
        scores /= scale[:, None]
        keys /= scale
        return scores, keys, ec

    @staticmethod
    def anchors(words, score, kw, seconds):
        c = lattice(score, kw, words, skip=5.0, hold=4)
        v = relative(kw[:, :2]).clip(-15.0, 0) + 1.45 * c.clip(-28.0, 0)
        fr = np.column_stack((kw[:, 2].T, np.zeros(len(score), dtype="f")))
        return pathscores(
            [v, v, v], fr, words, seconds, mode="old", fw=0.077, prior=0.3, penalty=9.0
        )

    @torch.inference_mode()
    def segment(self, words, wav, lang):
        self.window_risk = None
        self.is_english = lang == "en"
        score_overlaps = getattr(
            self.system.cfg, "risk_windows", False
        )
        if score_overlaps:
            from .windows import gather_windows, merge_windows
        duration = len(wav) / HZ
        n = (len(wav) - 400) // 320 + 1
        if n <= len(words) or len(words) == 0:
            raise ValueError("Transcript density outside supported conditions")
        heavy = n * max(1, sum(len(w) for w in words)) > 5.0e6
        quick = self.method == "ctc" or heavy
        score, kw, ec = self.signals(words, wav, lang, quick)
        if quick:
            estimate = coarse_letters(words, score, english=ec, alpha=self.alpha)
        else:
            estimate = self.anchors(words, score, kw, duration)
        del score, kw, ec
        centers = estimate.mean(1)
        parts = []
        for offset in timeline(n, self.width, self.stride):
            left = offset / 50.0
            right = (offset + self.width) / 50.0
            first = offset == 0
            last = offset + self.width >= n
            a = 0 if first else int(np.searchsorted(centers, left + 0.32))
            b = (
                len(words)
                if last
                else int(np.searchsorted(centers, right - 0.32, side="right"))
            )
            if b <= a:
                continue
            if b - a > 450:
                raise ValueError("Transcript too dense for a 24 s window")
            t0 = 0 if first else max(offset * 320, round((estimate[a, 0] - 0.46) * HZ))
            t1 = (
                len(wav)
                if last
                else min(
                    (offset + self.width) * 320 + 80,
                    round((estimate[b - 1, 1] + 0.46) * HZ),
                )
            )
            # Avoid making a very long partial word the only guide.
            if t1 - t0 < max(4800, (b - a + 5) * 320):
                t0 = max(0, offset * 320)
                t1 = min(len(wav), (offset + self.width) * 320 + 80)
            x = wav[t0:t1]
            locale = language(words[a:b]) if lang == "mixed" and self.dual else lang
            part = record(words[a:b], len(x) / HZ, locale)
            if not quick and getattr(self, "guide", 0.0) > 0.0 and lang == "en":
                part["prior_clock"] = estimate[a:b] - t0 / HZ
                part["prior_strength"] = self.guide
            parts.append((part, x, t0 / HZ, a, b, first, last))
        bins = [[] for _ in words]
        batches = []
        for loc in ("en", "zh", "mixed"):
            subgroup = [q for q in parts if q[0]["language"] == loc]
            for j in range(0, len(subgroup), self.bs):
                batches.append(subgroup[j : j + self.bs])
        for batch in batches:
            pred = self.system.aligned([q[0] for q in batch], [q[1] for q in batch])
            if score_overlaps:
                window_scores = gather_windows(self.system)
            for window_index, ((_, x, t0, a, b, first, last), (p, quality)) in enumerate(
                zip(batch, pred)
            ):
                t1 = t0 + len(x) / HZ
                for i, (y, confidence) in enumerate(zip(p, quality)):
                    e = np.asarray(y) + t0
                    pad = min(5.0 if first else e[0] - t0, 5.0 if last else t1 - e[1])
                    wt = (0.075 + 0.925 * np.clip(pad / 3.0, 0.0, 1.0) ** 1.6) * (
                        0.25 + np.asarray(confidence).mean()
                    )
                    item = (e, float(wt), pad)
                    if score_overlaps:
                        item = item + (
                            np.asarray(confidence),
                            window_scores[window_index][i],
                            self.system.alignment_signals[window_index][i],
                        )
                    bins[a + i].append(item)
        for i, candidates in enumerate(bins):
            if not candidates:
                blank = (estimate[i], 0.005, 0)
                if score_overlaps:
                    blank = blank + (
                        np.zeros(2),
                        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]),
                        np.zeros(153),
                    )
                candidates.append(blank)
        merged, info = combine(words, bins, estimate, duration, self.rule)
        if score_overlaps:
            merged, window_stats = merge_windows(self, words, bins, estimate, merged, duration)
            info.update(window_stats)
        info.update(
            windows=len(parts),
            coarse_windows=len(timeline(n, self.width, self.astep)),
            seconds=duration,
            anchors="band" if quick else "lattice",
        )
        return merged, estimate, info

    def align(self, words, wav, lang=None):
        lang = lang or language(words)
        if len(wav) <= 29.9 * HZ and len(words) < 480:
            t = self.system.predict([record(words, len(wav) / HZ, lang)], [wav])[0]
            return np.asarray(t), None, dict(windows=1, seconds=len(wav) / HZ)
        return self.segment(words, wav, lang)
