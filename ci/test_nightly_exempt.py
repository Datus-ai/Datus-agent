"""An exemption must not spill over to another change in the same candidate."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class NightlyExemptTest(unittest.TestCase):
    def test_mixed_commits(self):
        script = Path(__file__).with_name("nightly_exempt.py").resolve()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*args):
                return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

            def paths():
                return json.loads(subprocess.check_output([sys.executable, script, base, "HEAD"], cwd=root))

            git("init", "-q")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.invalid")
            git("commit", "--allow-empty", "-qm", "base")
            base = git("rev-parse", "HEAD")
            for name in ["exempt", "shared"]:
                (root / name).write_text("refactor")
            git("add", ".")
            git("commit", "-qm", "refactor\n\nNightly-Exempt: No behavior change")
            self.assertEqual(paths(), ["exempt", "shared"])
            for name in ["required", "shared"]:
                (root / name).write_text("feature")
            git("add", ".")
            git("commit", "-qm", "feature\n\nNightly-Exempt:")
            self.assertEqual(paths(), ["exempt"])


if __name__ == "__main__":
    unittest.main()
