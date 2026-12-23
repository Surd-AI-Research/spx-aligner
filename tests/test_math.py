"""Exact DP tie policy, timing arithmetic and waveform interface."""

import unittest
import torch
import numpy as np
from spxalign import core
from spxalign.model import _review_region, _confirmed_region, audio16k
from spxalign.longform import language


def reference_path(cost, limit, penalty, minpen):
    # Straightforward recurrence used before the duration search was optimized.
    count, n = cost.shape
    state = cost[0].copy()
    back = np.zeros((count, n), dtype=int)
    for i in range(1, count):
        val = np.empty(n)
        for j in range(n):
            upto = j if i % 2 else j + 1
            if upto:
                pos = upto - 1 - np.argmax(state[:upto][::-1])
                best = state[pos]
            else:
                pos = 0
                best = -np.inf
            if i % 2:
                bound = int(limit[i // 2])
                half = max(1, bound // 2)
                best -= penalty
                for k in range(max(0, j - bound), j):
                    width = j - k
                    q = state[k]
                    if width > half:
                        q -= penalty * ((width - half) / (bound - half + 1)) ** 2
                    if width < 3:
                        q -= minpen * ((3 - width) * 0.5) ** 2
                    if q >= best:
                        pos, best = k, q
            val[j] = best + cost[i, j]
            back[i, j] = pos
        state = val
    out = [int(np.argmax(state))]
    for k in range(count - 1, 0, -1):
        out.append(back[k, out[-1]])
    return out[::-1]


class PaddedAudio(unittest.TestCase):
    def test_channel_statistics_ignore_padding(self):
        norm = core.ClipGroupNorm(3, 3)
        wave = torch.linspace(-1, 1, steps=2 * 3 * 17).reshape(2, 3, 17)
        wave[0, :, 10:] = 100
        reference = norm(wave[:1, :, :10])
        norm.frame_counts = (10, 17)
        batch = norm(wave)
        torch.testing.assert_close(batch[:1, :, :10], reference)
        self.assertEqual(batch[0, :, 10:].count_nonzero().item(), 0)
        norm.frame_counts = None
        torch.testing.assert_close(norm(wave[1:]), batch[1:])

    def test_reflect_at_individual_endpoints(self):
        lengths = torch.tensor([1280, 1617, 1760, 1763])
        audio = torch.sin(torch.arange(1763).float() * 0.05).repeat(4, 1)
        audio[torch.arange(1763)[None] >= lengths[:, None]] = 0
        window = torch.hann_window(400)
        batch = core.clip_spectrum(audio, lengths, window)
        for row, length in enumerate(lengths.tolist()):
            reference = torch.stft(
                audio[row, :length], 400, 160, window=window, return_complex=True
            )
            torch.testing.assert_close(batch[row, :, : reference.size(1)], reference)

    def test_reference_is_independent_of_neighbors(self):
        norm = core.ClipGroupNorm(2, 2)
        norm.reference_tail = True
        x = torch.randn(2, 2, 29)
        norm.frame_counts = (11, 29)
        out = norm(x)
        target = torch.nn.functional.group_norm(
            torch.nn.functional.pad(x[:1, :, :11], (0, 5)), 2
        )
        torch.testing.assert_close(out[:1, :, :11], target[..., :11])
        self.assertEqual(out[0, :, 11:].count_nonzero(), 0)
        norm.frame_counts = (11,)
        torch.testing.assert_close(norm(x[:1, :, :11]), out[:1, :, :11])

    def test_repeat_requires_a_pause_between_copies(self):
        words = "we can we can".split()
        split = [[0.1, 0.3], [0.3, 0.5], [0.5, 0.7], [3.2, 3.4]]
        fixed = [[0.1, 0.3], [0.3, 0.5], [3.0, 3.2], [3.2, 3.4]]
        self.assertEqual(_review_region(words, split), (2, 3))
        self.assertIsNone(_review_region(words, fixed))
        self.assertIsNone(_review_region("we can you can".split(), split))
        self.assertEqual(_confirmed_region(split, fixed, 2, 3), slice(2, 3))
        self.assertIsNone(_confirmed_region(split, split, 2, 3))
        fixed[-1][0] = 3.0
        self.assertIsNone(_confirmed_region(split, fixed, 2, 3))

    def test_stretched_word_requires_a_stable_endpoint(self):
        orig = [[0.1, 0.3], [2.0, 5.1], [5.1, 5.6]]
        self.assertEqual(_review_region(["a", "long", "word"], orig), (1, 1))
        for span in ([3.2, 3.5], [2.0, 2.01], [4.9, 5.11], [2.0, 4.4]):
            self.assertIsNone(_confirmed_region(orig, [orig[0], span, orig[2]], 1, 1))
        fixed = [orig[0], [2.01, 2.29], orig[2]]
        self.assertEqual(_confirmed_region(orig, fixed, 1, 1), slice(1, 2))
        fixed[0] = [0.1, 0.7]
        self.assertIsNone(_confirmed_region(orig, fixed, 1, 1))


class Algorithms(unittest.TestCase):
    def test_ties_and_random_paths(self):
        rng = np.random.default_rng(9123)
        for i in range(70):
            n = int(rng.integers(1, 8))
            t = int(rng.integers(n + 2, 72))
            b = rng.integers(33, 97, size=n, dtype=np.int32)
            g = rng.normal(size=(2 * n, t))
            if i % 3 == 0:
                g = np.round(g)
            if i % 7 == 0:
                g.fill(0.0)
            actual = core.duration_path(g, b, 5.0, 1.0)
            np.testing.assert_array_equal(actual, reference_path(g, b, 5.0, 1.0))

    def test_local_clock(self):
        rng = np.random.default_rng(712)
        for n, t in [(1, 12), (8, 56), (31, 712), (50, 1500)]:
            f = rng.normal(size=(t, n + 1)).astype("f")
            e = rng.normal(size=(n, 2, t)).astype("f")
            expected = (
                e.reshape(-1, t)
                - 1.5
                * (np.arange(2 * n)[:, None] / (2 * n - 1) - np.arange(t) / (t - 1))
                ** 2
            )
            score = 0.15 * np.clip(f[:, :n] - f[:, -1, None], -2, 2).T
            prior = np.column_stack([np.zeros(n), np.cumsum(score, axis=1)])[:, :-1]
            expected[::2] -= prior
            expected[1::2] += prior
            np.testing.assert_allclose(
                core._score_clock(e, f, np.float32(0.15), 1.5),
                expected,
                rtol=0.0,
                atol=1e-12,
            )

    def test_text(self):
        u = [w.text for w in core.units("我们说：We’ll see you at 2 PM.")]
        self.assertEqual(u, ["我", "们", "说", "We'll", "see", "you", "at", "2", "PM"])
        self.assertEqual(language(u), "mixed")
        self.assertEqual(language(u[:3]), "zh")
        self.assertEqual(language(u[3:]), "en")

    def test_audio(self):
        y = (np.sin(np.arange(48000) * 0.031) * 10000).astype("int16")
        a = audio16k((np.column_stack([y, y]), 48000))
        self.assertEqual(a.shape, (16000,))
        self.assertEqual(a.dtype, np.float32)
        self.assertTrue(a.flags.c_contiguous)
        with self.assertRaises(ValueError):
            audio16k((y, 16000.25))
        for bad in [
            np.zeros(2048),
            np.ones(50),
            np.full(2000, np.nan),
            np.ones((2000, 50)),
            np.zeros(1600, dtype=complex),
        ]:
            with self.assertRaises(ValueError):
                audio16k((bad, 16000))


if __name__ == "__main__":
    unittest.main()
