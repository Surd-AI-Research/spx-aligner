"""Exercise the installed commands from outside the source tree."""

import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
import unittest

import spxalign


class CommandLine(unittest.TestCase):
    def run_command(self, *args):
        with tempfile.TemporaryDirectory() as folder:
            return subprocess.run(
                args, cwd=folder, text=True, capture_output=True, timeout=90
            )

    def test_module_version(self):
        result = self.run_command(sys.executable, "-I", "-m", "spxalign", "--version")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), spxalign.__version__)

    def test_console_scripts(self):
        for name, option in (
            ("spxalign", "{fast,balanced,pro}"),
            ("spxalign-demo", "--port"),
        ):
            with self.subTest(name=name):
                command = Path(sysconfig.get_path("scripts")) / name
                result = self.run_command(command, "--help")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--model", result.stdout)
                self.assertIn(option, result.stdout)

    def test_unknown_option(self):
        result = self.run_command(sys.executable, "-I", "-m", "spxalign", "--invalid")
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("Traceback", result.stderr)

    @unittest.skipUnless(os.getenv("SPX_MODEL"), "Set SPX_MODEL to a model directory")
    def test_check(self):
        command = Path(sysconfig.get_path("scripts")) / "spxalign"
        result = self.run_command(command, "--check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["parameters"], 221161387)


if __name__ == "__main__":
    unittest.main()
