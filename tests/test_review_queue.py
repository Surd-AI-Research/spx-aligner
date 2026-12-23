"""Local ranking and CLI safety checks, independent of accelerator hardware."""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "tools/review_queue.py"
spec = importlib.util.spec_from_file_location("review_queue_target", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class QueueTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.src = Path(d.name) / "aligned.jsonl"
        self.out = Path(d.name) / "queue.jsonl"
        self.key = "asr_review_score"
        self.row = dict(
            id="text",
            seconds=2,
            words=[
                dict(
                    word=token,
                    start=i * 0.2,
                    end=i * 0.2 + 0.1,
                    asr_review_score=score,
                    review_score=1 - score,
                )
                for i, (token, score) in enumerate(
                    [("好", 0.1), ("A", 0.7), ("啦", 0.7)]
                )
            ],
        )
        self.src.write_text(
            json.dumps(self.row) + "\n\n" + json.dumps(dict(self.row, id=9))
        )

    def invoke(self, *params):
        return subprocess.run(
            [
                sys.executable,
                "-I",
                str(SCRIPT),
                str(self.src),
                "--out",
                str(self.out),
                *params,
            ],
            text=True,
            capture_output=True,
            timeout=20,
        )

    def test_budget_stable_ties_and_id(self):
        n, rows = module.rank(self.src, self.key, percent=34)
        self.assertEqual(n, 6)
        self.assertEqual(
            [(v["id"], v["index"], v["line"]) for v in rows],
            [("text", 1, 1), ("text", 2, 1), (9, 1, 3)],
        )
        self.assertEqual(len(module.rank(self.src, self.key)[1]), 1)
        self.assertEqual(len(module.rank(self.src, self.key, count=100)[1]), 6)

    def test_cli_unicode_and_preserve_existing(self):
        proc = self.invoke("--metric", "review_score", "--count", "1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(self.out.read_text())["word"], "好")
        before = self.out.read_bytes()
        self.assertNotEqual(self.invoke().returncode, 0)
        self.assertEqual(before, self.out.read_bytes())

    def test_missing_and_private(self):
        row = dict(self.row, id="hidden-private")
        del row["words"][0][self.key]
        self.src.write_text("\n" + json.dumps(row))
        proc = self.invoke()
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(self.out.exists())
        self.assertIn("line 2", proc.stderr)
        self.assertNotIn("hidden-private", proc.stderr)

    def test_bad_input_or_limits(self):
        for bad in ("", "[]", "[", "{}", "NaN", "1"):
            self.src.write_text(bad)
            with self.assertRaises(ValueError):
                module.rank(self.src, self.key)
        for p in (-1, 0, 101):
            with self.assertRaises(ValueError):
                module.rank(self.src, self.key, p)

    def test_invalid_timestamp_or_nonfinite(self):
        row = dict(self.row)
        word = row["words"][0]
        for item in [
            {"end": 4.0},
            {"start": 0.15},
            {self.key: float("nan")},
            {self.key: True},
        ]:
            self.src.write_text(json.dumps(dict(row, words=[{**word, **item}])))
            with self.assertRaises(ValueError):
                module.rank(self.src, self.key)

    def test_changed_results(self):
        a, b = hashlib.sha256(), hashlib.sha256()
        b.update(b"changed")
        with patch.object(module.hashlib, "sha256", side_effect=(a, b)):
            with self.assertRaisesRegex(ValueError, "changed"):
                module.rank(self.src, self.key)
