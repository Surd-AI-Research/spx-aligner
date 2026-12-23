"""Exercise the streaming JSONL planner with generated file headers only."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
import numpy as np
import soundfile as sf

from spxalign.__main__ import _align_rows, _bucket, execute, parser


class Queue(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.rows = []
        for line, (seconds, text, lang) in enumerate(
            [
                (1.4, "test", "auto"),
                (0.8, "开会", "zh"),
                (1.1, "next", "en"),
                (2.7, "here", "auto"),
                (30.1, "one", "auto"),
                (1.1, "hello", "en"),
                (1.3, "今天 OK", "auto"),
            ],
            2,
        ):
            path = Path(tmp.name) / f"{line} 音频.wav"
            sf.write(path, np.zeros(int(16000 * seconds), dtype=np.float32), 16000)
            self.rows.append((line, "duplicate", path, text, lang))

    def test_groups_are_stable_and_bounded(self):
        groups = list(_bucket(self.rows, 3))
        self.assertEqual(
            [[r[0] for r in batch] for batch in groups], [[4, 7, 2], [5], [6], [8], [3]]
        )
        self.assertLessEqual(max(map(len, groups)), 3)

    def test_order_and_duplicate_ids(self):
        engine = Mock()

        def align(files, texts, langs, batch):
            return [
                {"file": str(file), "text": text}
                for file, text in zip(files, texts, strict=True)
            ]

        engine.align_batch.side_effect = align
        queued = list(_align_rows(engine, self.rows, 3, True))
        self.assertEqual([key for key, _ in queued], ["duplicate"] * len(self.rows))
        self.assertEqual([rec["text"] for _, rec in queued], [v[3] for v in self.rows])
        self.assertEqual(engine.align_batch.call_count, 5)

    def test_noncontiguous_errors(self):
        engine = Mock()
        engine.align_batch.side_effect = RuntimeError("no match")
        with self.assertRaisesRegex(ValueError, "lines 4, 7, 2"):
            list(_align_rows(engine, self.rows, 3, True))
        self.rows[1][2].unlink()
        with self.assertRaisesRegex(ValueError, "line 3"):
            list(_align_rows(engine, self.rows, 3, True))

    def test_limit_and_independent(self):
        for flags in [
            ["--check", "--bucket-size", "96"],
            ["--jsonl", "x", "--batch-size", "1", "--bucket-size", "96"],
            ["--jsonl", "x", "--batch-size", "9", "--bucket-size", "8"],
            ["--jsonl", "x", "--bucket-size", "1025"],
        ]:
            args = parser().parse_args(["--model", ".", *flags])
            with self.assertRaisesRegex(ValueError, "--bucket-size"):
                execute(args, io.StringIO())
        engine = Mock()
        engine.align.return_value = {"word": "example"}
        self.assertEqual(
            list(_align_rows(engine, self.rows[:1], 1)),
            [("duplicate", engine.align.return_value)],
        )
        engine.align.assert_called_once_with(*self.rows[0][2:])
        engine.align_batch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
