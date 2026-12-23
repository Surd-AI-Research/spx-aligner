"""Timestamp restoration without weights or a GPU."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock
import numpy as np

# The helper lives in the portable tools, outside the standalone wheel.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import align_pauses as gap
finally:
    sys.path.pop(0)

HZ = 16000


def waveform(*durations):
    return np.concatenate(
        [
            np.full(int(duration * HZ), 0.125 if i % 2 == 0 else 0, dtype="float32")
            for i, duration in enumerate(durations)
        ]
    )


def result(seconds, spans):
    return dict(
        seconds=seconds,
        details=dict(seconds=seconds, windows=4),
        words=[dict(word="t", start=a, end=b, review_score=0.4) for a, b in spans],
    )


class PauseTests(unittest.TestCase):
    def test_ordinary_and_short_silences_unchanged(self):
        for seconds in (1, 15, 119.90):
            x = waveform(1, seconds, 1)
            self.assertEqual(gap.gaps(x), [])
            self.assertIs(gap.compress(x, []), x)
        self.assertFalse(gap.gaps(np.zeros(130 * HZ, dtype="float32")))

    def test_very_quiet_is_opt_in(self):
        x = waveform(1, 130, 1)
        x[HZ:-HZ] = 1e-5
        self.assertFalse(gap.gaps(x))
        self.assertEqual(len(gap.gaps(x, quiet=True)), 1)
        x[60 * HZ] = 0.05
        self.assertFalse(gap.gaps(x, quiet=True))

    def test_single_sample_preserved(self):
        x = waveform(1, 150, 1)
        x[60 * HZ] = np.nextafter(np.float32(0), np.float32(1))
        self.assertFalse(gap.gaps(x))

    def test_two_pauses_and_clock(self):
        x = waveform(1, 130, 2, 140, 1)
        gaps = gap.gaps(x)
        self.assertEqual(len(gaps), 2)
        keep = gap.compress(x, gaps)
        self.assertEqual(len(keep), round(7.2 * HZ))
        self.assertTrue(np.array_equal(x[x != 0], keep[keep != 0]))
        pred = result(7.2, [(0.1, 0.7), (2.7, 3.1), (6.4, 7.0)])
        orig = gap.restore(pred, gaps, len(x))
        self.assertEqual(orig["seconds"], 274)
        self.assertEqual([w["start"] for w in orig["words"]], [0.1, 131.1, 273.2])
        self.assertEqual(pred["words"][1]["start"], 2.7)
        self.assertEqual(len(orig["details"]["removed_pauses"]), 2)
        self.assertEqual(orig["words"][0]["review_score"], 0.4)

    def test_straddling_prediction_does_not_become_a_minute_long_word(self):
        x = waveform(1, 120, 1)
        with self.assertRaisesRegex(ValueError, "crosses"):
            gap.restore(result(3.6, [(1.45, 2.2)]), gap.gaps(x), len(x))
        p = gap.restore(result(3.6, [(1.4, 1.8), (1.8, 2.3)]), gap.gaps(x), len(x))
        self.assertEqual(p["words"][0]["end"], 1.8)
        self.assertEqual(p["words"][1]["start"], 120.2)

    def test_bad_map(self):
        x = waveform(1, 120, 1)
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            gap.restore(result(4.1, [(0.1, 0.9)]), gap.gaps(x), len(x))
        with self.assertRaisesRegex(ValueError, "Invalid"):
            gap.compress(x, [gap.Pause(100, 10)])
        with self.assertRaisesRegex(ValueError, "Invalid"):
            gap.restore(result(3.6, [(0.1, 0.3)]), [gap.Pause(200, 100)], len(x))
        with self.assertRaises(ValueError):
            gap.restore(result(3.6, [(0, 3.65)]), gap.gaps(x), len(x))

    def test_end_to_end(self):
        x = waveform(1, 130, 1)
        m = Mock()
        m.align.return_value = result(3.6, [(0.15, 0.88), (2.71, 3.5)])
        pred = gap.align_recording(m, x, "one two")
        self.assertEqual(pred["details"]["pause_policy"], "digital")
        self.assertEqual(pred["words"][1]["start"], 131.11)
        self.assertEqual(pred["seconds"], 132)
        self.assertNotIn("pause_policy", m.align.return_value["details"])
        self.assertEqual(len(m.align.call_args.args[0][0]), round(3.6 * HZ))

    def test_bad_short_input_format(self):
        with self.assertRaises(ValueError):
            gap.gaps(np.zeros((100, 2), "f"))
        with self.assertRaises(ValueError):
            gap.gaps(np.zeros(100, "d"))
