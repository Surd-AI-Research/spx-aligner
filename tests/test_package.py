"""No network, private transcripts or recordings. Run after installing the wheel."""

import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import spxalign
from spxalign.__main__ import _batches, _output, parser
from spxalign.transcript import ACTION_RE, units
from spxalign.export import subtitles, word_csv
from spxalign.integrity import check_model


def words(*values):
    return {"words": [dict(word=w, start=a, end=b) for w, a, b in values]}


class Packaging(unittest.TestCase):
    def test_version_is_lazy(self):
        code = "import spxalign,sys;print(spxalign.__version__);assert 'torch' not in sys.modules"
        v = subprocess.run(
            [sys.executable, "-c", code], text=True, capture_output=True, check=True
        )
        self.assertEqual(v.stdout.strip(), spxalign.__version__)

    def test_presets(self):
        for arg in ("balanced", "three"):
            self.assertEqual(
                parser().parse_args(["--check", "--quality", arg]).quality, "balanced"
            )
        with self.assertRaises(ValueError):
            spxalign.normalize_quality("unsupported")

    def test_event_variants(self):
        for event in (
            "[clear_throat]",
            "[ Clear-Throat ]",
            "[throat clearing]",
            "［laughter］",
            "[inhale]",
            "【sigh】",
            "【咳嗽】",
        ):
            with self.subTest(event=event):
                self.assertIsNotNone(ACTION_RE.search("hello " + event + " there"))
        for text in ("I heard a sigh.", "laugh", "[notes]", "【说明】", "clear throat"):
            self.assertIsNone(ACTION_RE.search(text))

    def test_checksum_rejects_wrong_config(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "model.json").write_text('{"sha256":"test"}')
            (d / "config/legacy").mkdir(parents=True)
            (d / "config/legacy/config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "asset"):
                check_model(d)

    def test_atomic_utf8_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "输出.json"
            with self.assertRaises(RuntimeError):
                with _output(p) as h:
                    h.write("partial")
                    raise RuntimeError
            self.assertFalse(p.exists())
            with _output(p) as h:
                h.write("好")
            self.assertEqual(p.read_text(), "好")
            with self.assertRaises(FileExistsError):
                with _output(p) as h:
                    h.write("replace")
            self.assertEqual(p.read_text(), "好")

    def test_race_cannot_replace_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "result.csv"
            with self.assertRaises(FileExistsError):
                with _output(p) as h:
                    h.write("first")
                    p.write_text("second")
            self.assertEqual(p.read_text(), "second")
            self.assertEqual(list(Path(tmp).iterdir()), [p])

    def test_input_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "items.jsonl"
            items = [
                dict(audio="a.wav", text="你", id="first"),
                dict(audio="b.wav", text="test", language="en"),
                dict(audio="c.wav", text="再见"),
            ]
            p.write_text("\ufeff" + "\n".join(json.dumps(v) for v in items))
            b = list(_batches(p, 2, "auto"))
            self.assertEqual([len(q) for q in b], [2, 1])
            self.assertEqual(b[0][0][1], "first")
            self.assertEqual(b[0][1], (2, 2, Path(tmp) / "b.wav", "test", "en"))
            p.write_text('\n{"audio":"a.wav","text":42}')
            with self.assertRaisesRegex(ValueError, "line 2"):
                list(_batches(p, 4, "auto"))


class Export(unittest.TestCase):
    def test_subtitles(self):
        a = words(
            ("ready", 0, 0.5), ("now", 0.55, 1.2347), ("好", 1.9, 2.3), ("的", 2.5, 2.8)
        )
        self.assertEqual(
            subtitles(a),
            "1\n00:00:00,000 --> 00:00:01,235\nready now\n\n2\n00:00:01,900 --> 00:00:02,800\n好的\n\n",
        )
        self.assertTrue(
            subtitles(a, "vtt").startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.235")
        )
        self.assertIn("01:00:00,000", subtitles(words(("ok", 3599.99997, 3601.0))))
        self.assertIn("&lt;ok&gt;", subtitles(words(("<ok>", 0, 1))))

    def test_original_text_in_both_formats(self):
        for text in (
            "明天的 design review，改到下午三点。",
            "预算是 $2,000，费率为 3.5%。",
            "Meet me at 9:30 a.m.",
            "I’m free on 2026-12-22.",
            "这是 SPX-F08。",
        ):
            with self.subTest(text=text):
                result = words(
                    *[(u.text, k / 10, (k + 1) / 10) for k, u in enumerate(units(text))]
                )
                result["text"] = text
                for fmt in ("srt", "vtt"):
                    self.assertIn("\n" + text + "\n", subtitles(result, fmt))

    def test_closing_quotes_at_cue_breaks(self):
        for text, expected in [
            ('He said "yes" today.', ["He", "said", '"yes"', "today."]),
            ("Say 'don't' now.", ["Say", "'don't'", "now."]),
            ('"Yes!" "Go!"', ['"Yes!"', '"Go!"']),
            ('他说"好"再见。', ["他", "说", '"好"', "再", "见。"]),
            ("The kids' bikes.", ["The", "kids'", "bikes."]),
            ('"It\'s" $3.50 today.', ['"It\'s"', "$3.50", "today."]),
        ]:
            result = words(*[(u.text, k, k + 0.2) for k, u in enumerate(units(text))])
            result["text"] = text
            for fmt in ("srt", "vtt"):
                with self.subTest(text=text, fmt=fmt):
                    cues = subtitles(result, fmt).strip().split("\n\n")
                    lines = [cue.splitlines()[-1] for cue in cues if "-->" in cue]
                    self.assertEqual(lines, expected)

    def test_cue_breaks_and_markup(self):
        result = words(("Hi", 0, 0.1), ("3", 1, 1.1), ("5", 2, 2.1), ("ok", 3, 3.1))
        result["text"] = "Hi!\n\n $3.5%\n “ok”"
        cues = subtitles(result).strip().split("\n\n")
        self.assertEqual(
            [cue.splitlines()[-1] for cue in cues], ["Hi!", "$3.5%", "“ok”"]
        )
        self.assertIn("00:00:01,000 --> 00:00:02,100", cues[1])
        result = words(("a", 0, 0.3), ("b", 0.3, 0.6))
        result["text"] = "a < b &"
        self.assertIn("a &lt; b &amp;", subtitles(result, "vtt"))
        for text in ("a", "a c"):
            result["text"] = text
            with self.assertRaisesRegex(ValueError, "disagree"):
                subtitles(result)

    def test_csv(self):
        a = words(("=1+2", 0.1, 0.2), ("test", 0.3, 0.4))
        a["words"][1]["review_score"] = 0.3
        rows = list(csv.reader(io.StringIO(word_csv(a))))
        self.assertEqual(rows[1][0], "'=1+2")
        self.assertEqual(rows[2][3], "0.3")
        self.assertTrue(all(len(r) == 7 for r in rows))

    def test_bad_boundaries(self):
        for t in [
            words(("a", 0, -1)),
            words(("a", float("nan"), 2)),
            words(("a", 0, 1), ("b", 0.9, 2)),
            words(("a", 0, float("inf"))),
        ]:
            with self.assertRaises(ValueError):
                subtitles(t)


if __name__ == "__main__":
    unittest.main()
