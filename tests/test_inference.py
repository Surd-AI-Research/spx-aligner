"""Set SPX_MODEL for local integration tests. Generated tones test structure only."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from spxalign import ForcedAligner, check_model
from spxalign.__main__ import parser, execute
from spxalign.export import subtitles
from spxalign.integrity import FILES
from io import StringIO


def tone(seconds=3.0, hz=16000):
    t = np.arange(int(seconds * hz)) / float(hz)
    phase = t * (180 + 20 * np.cos(0.55 * t))
    return (0.16 * np.sin(2 * np.pi * phase) * (0.55 + 0.45 * np.sin(18 * t))).astype(
        "f"
    ), hz


@unittest.skipUnless(
    os.environ.get("SPX_MODEL"), "Set SPX_MODEL to an extracted checkpoint"
)
class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(int(os.getenv("SPX_TEST_THREADS", "2")))
        cls.path = Path(os.environ["SPX_MODEL"])
        cls.engine = ForcedAligner(cls.path, device=os.getenv("SPX_TEST_DEVICE", "cpu"))
        cls.wave = tone()

    def verify(self, aligned, count):
        rows = aligned["words"]
        self.assertEqual(len(rows), count)
        points = np.asarray([(q["start"], q["end"]) for q in rows], dtype="d")
        self.assertTrue(np.isfinite(points).all())
        self.assertTrue(np.all(np.diff(points.ravel()) >= -1e-5))
        self.assertTrue(np.all(points[:, 1] > points[:, 0]))
        self.assertGreaterEqual(points[0, 0], 0.0)
        self.assertLessEqual(points[-1, 1], aligned["seconds"] + 1e-5)
        json.dumps(aligned, allow_nan=False)
        self.assertIn(" --> ", subtitles(aligned))

    def test_manifest(self):
        rec = check_model(self.path)
        self.assertEqual(rec["version"], "0.1.0rc2")
        self.assertEqual(rec["parameters"], 221161387)
        args = parser().parse_args(["--check", "--model", str(self.path)])
        output = StringIO()
        execute(args, output)
        self.assertEqual(json.loads(output.getvalue()), rec)
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            for f in FILES:
                target = d / f
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes((self.path / f).read_bytes())
            (d / "weights.safetensors").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "checksum"):
                check_model(d)

    def test_mixed_batch(self):
        batch = self.engine.align_batch(
            [self.wave, tone(3.002), tone(2.0), tone(3.0, 24000)],
            ["现在开始", "今天 OK", "yes please", "定时测试"],
        )
        self.assertEqual([r["language"] for r in batch], ["zh", "mixed", "en", "zh"])
        for item, count in zip(batch, [4, 3, 2, 4]):
            self.verify(item, count)
        self.assertEqual(batch[1]["words"][-1]["word"], "OK")
        self.assertNotIn("review_score", batch[0]["words"][0])

    def test_grouping(self):
        result = self.engine.align_tokens(self.wave, ["我们", "开个", "meeting"])
        self.verify(result, 3)
        self.assertEqual(
            [r["word"] for r in result["words"]], ["我们", "开个", "meeting"]
        )

    def test_review(self):
        standard = self.engine.align(self.wave, "a quick check")
        self.engine.review = True
        try:
            review = self.engine.align(self.wave, "a quick check")
            self.verify(review, 3)
            self.assertIn("review_score", review["words"][0])
            for a, b in zip(standard["words"], review["words"]):
                self.assertEqual(a, {k: b[k] for k in a})
        finally:
            self.engine.review = False

    def test_pro(self):
        self.engine.quality = "pro"
        try:
            result = self.engine.align(self.wave, "a small experiment", "en")
            self.verify(result, 3)
        finally:
            self.engine.quality = "fast"

    def test_long_short_long(self):
        # Both routes share the encoder. A shorter intervening batch must not
        # affect a later coarse-alignment pass on the same long item.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "two windows.wav"
            sf.write(path, *tone(32.2), subtype="PCM_16")
            text = " ".join(["we have time"] * 15)
            pred = self.engine.align(path, text)
            self.verify(pred, 45)
            self.assertGreater(pred["details"]["windows"], 1)
            self.engine.align_batch(
                [self.wave, tone(1.8)], ["one two", "one"], ["en", "en"]
            )
            again = self.engine.align_batch([path], [text], batch_size=1)[0]
            self.assertEqual(pred["words"], again["words"])

    def test_review_keeps_undisputed_words_and_scores(self):
        def result(spans, score):
            spans = np.array(spans, dtype=float)
            return ((spans, np.full_like(spans, score)), np.full((len(spans), 8), score))

        before = result([[0.1, 0.3], [2.0, 4.1], [4.1, 4.5]], 0.4)
        after = result([[0.11, 0.3], [2.01, 2.3], [4.1, 4.51]], 0.8)
        other = result([[0.1, 0.5]], 0.3)
        with patch.object(self.engine, "_short_predictions", side_effect=[
            [other, before], [after]
        ]) as calls:
            one, two = self.engine.align_batch(
                [tone(5.0), tone(1.6)], ["a short test", "yes"], ["en", "en"]
            )
        self.assertEqual(calls.call_count, 2)
        self.assertTrue(one["details"]["batch_retry"])
        self.assertNotIn("batch_retry", two["details"])
        self.assertEqual([w["start"] for w in one["words"]], [0.1, 2.01, 4.1])
        self.assertEqual([w["review_score"] for w in one["words"]], [0.6, 0.2, 0.6])
        self.assertEqual(two["words"][0]["word"], "yes")

    def test_window_batch_size(self):
        for value in (True, 0, 5, 1.3):
            with self.assertRaisesRegex(ValueError, "window_batch_size"):
                ForcedAligner(self.path, window_batch_size=value)

    def test_transcript_roundtrip(self):
        text = "下午 3:00，费率为 3.5%。"
        result = self.engine.align(self.wave, text)
        self.assertEqual(result["text"], text)
        rendered = subtitles(json.loads(json.dumps(result)))
        cues = [block.splitlines()[2] for block in rendered.strip().split("\n\n")]
        self.assertEqual("".join(cues).replace(" ", ""), text.replace(" ", ""))
        self.assertIn("3:00", rendered)
        self.assertIn("3.5%", rendered)
        for event in ("[clear_throat]", "[inhale]", "【sigh】"):
            with self.assertRaisesRegex(ValueError, "Bracketed"):
                self.engine.align(self.wave, event + text)
        self.assertEqual(
            self.engine.align(self.wave, "a sigh")["words"][-1]["word"], "sigh"
        )

    def test_invalid(self):
        for value in ["", "???", "你好 [laugh]", "[cough]", "word " * 200]:
            with self.subTest(value=value[:16]), self.assertRaises(ValueError):
                self.engine.align(self.wave, value)
        with self.assertRaises(ValueError):
            self.engine.align(self.wave, "ok", "fr")
        with self.assertRaises(ValueError):
            self.engine.align_batch([self.wave], [])
        with self.assertRaises(TypeError):
            self.engine.align_batch([self.wave], "a")
        with self.assertRaises(ValueError):
            self.engine.align_batch([self.wave], ["ok"], batch_size=True)
        with self.assertRaises(ValueError):
            self.engine.align_tokens(self.wave, ["..."])
        with self.assertRaises(ValueError):
            self.engine.align((np.zeros(32000), 16000), "ok")


if __name__ == "__main__":
    unittest.main()
