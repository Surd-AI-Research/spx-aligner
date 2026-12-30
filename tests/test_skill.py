"""Offline tests of the standalone skill, including an optional real CPU run."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "skills/spx-aligner/scripts/spx.py"
MODEL = os.getenv("SPX_MODEL")


class Skill(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = dict(os.environ, SPX_SKILL_HOME=tmp.name, HF_HUB_OFFLINE="1")
        self.env["SPX_MODEL"] = tmp.name
        (self.root / "model.json").write_text("{}")
        (self.root / "voice.wav").touch()

    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, "-X", "utf8", SCRIPT, *args],
            env=self.env, cwd=self.root, capture_output=True, encoding="utf-8",
            timeout=180,
        )

    def test_requires_spoken_text(self):
        for args in ((), ("--text", " "), ("--text", "【笑声】"), ("--sample",)):
            with self.subTest(args=args):
                result = self.invoke("voice.wav", *args)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse((self.root / "voice.srt").exists())

    def test_preflight_entire_set(self):
        original = self.root / "原 稿.json"
        original.write_bytes(b"keep")
        result = self.invoke("voice.wav", "--text", "Hello", "--out", "原 稿",
                             "--formats", "srt", "json")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already exists", result.stderr)
        self.assertEqual(original.read_bytes(), b"keep")
        self.assertFalse((self.root / "原 稿.srt").exists())

    @unittest.skipUnless(MODEL and (Path(MODEL) / "examples/SPX-M06.wav").is_file(),
                         "Set SPX_MODEL to the model folder including SPX-M06")
    def test_sample_exports(self):
        result = self.invoke("--sample", "--model", str(Path(MODEL).resolve()),
                             "--formats", "json", "srt", "vtt", "csv", "--out", "样 例/demo")
        self.assertEqual(result.returncode, 0, result.stderr)
        info = json.loads(result.stdout)
        self.assertEqual(info["intervals"], 11)
        files = {k: Path(v).read_text(encoding="utf-8") for k, v in info["files"].items()}
        data = json.loads(files["json"])
        words = data["words"]
        self.assertEqual([w["word"] for w in words],
                         "明 天 的 design review 改 到 下 午 三 点".split())
        previous = 0
        for row in words:
            self.assertTrue(previous <= row["start"] < row["end"] <= data["seconds"])
            previous = row["end"]
        self.assertTrue(files["vtt"].startswith("WEBVTT"))
        for fmt in ("srt", "vtt"):
            self.assertIn(data["text"], files[fmt])
            self.assertEqual(files[fmt].count(" --> "), 1)
        rows = list(csv.DictReader(files["csv"].splitlines()))
        self.assertEqual([(r["word"], float(r["start_s"]), float(r["end_s"])) for r in rows],
                         [(w["word"], w["start"], w["end"]) for w in words])


if __name__ == "__main__":
    unittest.main()
