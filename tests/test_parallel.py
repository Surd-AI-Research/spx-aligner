"""Tests for the optional offline parallel program, without loading several models."""

import importlib.util
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "tools/parallel_align.py"
spec = importlib.util.spec_from_file_location("queue_test_target", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def respond(channel, gate):
    try:
        while True:
            row = channel.recv()
            if row is None:
                break
            number, key, mode = row
            if mode == "break":
                break
            if mode == "error":
                channel.send(("ERR", "simulated failure"))
                break
            if number == 1:
                gate.wait(2)
            if number == 2:
                gate.set()
            channel.send(("OK", (number, key)))
    except (BrokenPipeError, OSError, EOFError):
        pass
    finally:
        channel.close()


class WorkerPool(unittest.TestCase):
    def setUp(self):
        self.pool = runner.StreamPool(Path("unused"))
        gate = threading.Event()
        self.threads = []
        for _ in range(3):
            parent, child = multiprocessing.Pipe()
            self.pool.channels.append(parent)
            t = threading.Thread(target=respond, args=(child, gate), daemon=True)
            t.start()
            self.threads.append(t)

    def tearDown(self):
        self.pool.close()
        self.pool.close()
        for thread in self.threads:
            thread.join(timeout=4)
            self.assertFalse(thread.is_alive())

    def test_finish_out_of_order(self):
        requests = [(1, "foo", "ok"), (2, "foo", "ok"), (7, "bar", "ok")]
        self.assertEqual(
            list(self.pool.ordered(requests)), [(1, "foo"), (2, "foo"), (7, "bar")]
        )

    def test_bounded_input_and_reuse(self):
        consumed = []

        def source():
            for i in range(1, 201):
                consumed.append(i)
                yield (i, i, "ok")

        gen = self.pool.ordered(source())
        self.assertEqual(next(gen), (1, 1))
        self.assertLessEqual(len(consumed), 18)
        self.assertEqual(len(list(gen)), 199)
        self.assertEqual(list(self.pool.ordered([])), [])
        self.assertEqual(list(self.pool.ordered([(99, 0, "ok")], 1)), [(99, 0)])
        with self.assertRaises(ValueError):
            list(self.pool.ordered([], 4))

    def test_worker_failure_refers_to_line(self):
        with self.assertRaisesRegex(RuntimeError, "line 98: simulated failure"):
            list(self.pool.ordered([(98, 1, "error")]))

    def test_unexpected_disconnect(self):
        with self.assertRaisesRegex(RuntimeError, "line 22: worker exited"):
            list(self.pool.ordered([(22, "x", "break")]))


class Command(unittest.TestCase):
    def bad(self, data, reason, exists=False):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            manifest = p / "tasks.jsonl"
            manifest.write_text(data, encoding="utf8")
            target = p / "items.jsonl"
            if exists:
                target.write_text("previous", encoding="utf8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(SCRIPT),
                    "--jsonl",
                    manifest.name,
                    "--model",
                    "unused",
                    "--out",
                    target.name,
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=25,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn(reason, proc.stderr)
            self.assertEqual(list(p.glob(".spx-*")), [])
            if exists:
                self.assertEqual(target.read_text(encoding="utf8"), "previous")
            else:
                self.assertFalse(target.exists())

    def test_fixed_groups_and_last_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "tasks.jsonl"
            items = [
                json.dumps({"audio": f"{i}.wav", "text": "one", "id": "same"})
                for i in range(5)
            ]
            manifest.write_text("\n" + "\n\n".join(items), encoding="utf8")
            groups = list(runner.tasks(manifest, "auto", 2))
            self.assertEqual([r[0] for r in groups], [2, 6, 10])
            self.assertEqual([r[1] for r in groups], [2, 2, 2])
            self.assertEqual([len(r[2]) for r in groups], [2, 2, 1])
            self.assertEqual(
                [k[0] for group in groups for k in group[2]], [2, 4, 6, 8, 10]
            )
            self.assertTrue(all(k[1] == "same" for group in groups for k in group[2]))

    def test_empty(self):
        self.bad("\n", "Empty JSONL")

    def test_language_and_id(self):
        self.bad(
            "\n" + json.dumps({"id": True, "text": "a", "audio": "b"}), "line 2: id"
        )
        self.bad(
            json.dumps({"language": "zz", "text": "a", "audio": "b"}),
            "invalid language",
        )

    def test_protect_old_output(self):
        self.bad("no matter", "Refusing to replace", exists=True)


if __name__ == "__main__":
    unittest.main()
