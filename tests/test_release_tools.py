import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ReleaseTools(unittest.TestCase):
    def test_three_modes(self):
        for tool in ("benchmark", "parallel_align", "align_pauses"):
            with self.subTest(tool=tool):
                result = subprocess.run(
                    [sys.executable, str(ROOT / "tools" / (tool + ".py")), "--help"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertIn("{fast,balanced,pro}", result.stdout)

    def test_bundled_example(self):
        import tempfile
        from spxalign.demo.app import bundled_example

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertIsNone(bundled_example(root))
            path = root / "examples" / "SPX-M06.wav"
            path.parent.mkdir()
            path.write_bytes(b"")
            wav, item = bundled_example(root)
            self.assertEqual(wav, path)
            self.assertEqual(item["language"], "mixed")
            self.assertIn("design review", item["text"])
            path.unlink()
            path.symlink_to(__file__)
            self.assertIsNone(bundled_example(root))

    def test_public_counts(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "docs/evaluation/reproduce.py")],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("SPX Balanced 85.16", result.stdout)
        self.assertIn("balanced 8 174.19", result.stdout)
        self.assertIn("4090-A fast 4582 shuffled 8 3 631.48", result.stdout)
