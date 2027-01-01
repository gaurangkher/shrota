"""Quick check that the paper's scripts start. It does not repeat the experiments."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest

PAPER = Path(__file__).resolve().parents[1] / "research" / "raga_paper"
SCRIPTS = ["ablation", "baselines", "cache_features", "cache_theory", "compare", "fixed_sets",
           "pitch_trackers", "theory_experiment"]


class RagaPaperTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("scipy"), "Optional scipy")
    def test_scripts_start(self):
        for name in SCRIPTS:
            with self.subTest(name):
                done = subprocess.run([sys.executable, str(PAPER / f"{name}.py"), "--help"],
                                      cwd=PAPER.parents[1], env={**os.environ, "PYTHONPATH": "."},
                                      capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
