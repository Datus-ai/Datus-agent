"""An exemption must not spill over to another change in the same candidate."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from nightly_exempt import edit_decision


class NightlyExemptTest(unittest.TestCase):
    def test_only_declaration_or_target_edits_require_admission(self):
        script = Path(__file__).with_name("nightly_exempt.py").resolve()
        reason = "Nightly-Exempt: 只调整日志格式"
        claim = "Additional test notes"
        examples = f"<!--\n{reason}\n-->\n```text\n{claim}\n```\n> {reason}\n    {reason}"
        examples += f'\n<PRE class="example"><code>\n{reason}\n</code></PRE>\n<code>\n{claim}\n</code>'
        examples += f"\n<!--\n{reason}\n--!>"
        with tempfile.TemporaryDirectory() as tmp:
            event = Path(tmp) / "event"
            for changes, body, check in [
                ({"title": {"from": "before"}}, reason, False),
                ({"body": {"from": None}}, examples, False),
                ({"body": {"from": examples}}, examples + "\n" + reason, True),
                ({"body": {"from": reason}}, "<pre>\n" + reason + "\n</pre>", True),
                ({"body": {"from": reason}}, None, True),
                ({"body": {"from": reason}}, reason + " only", True),
                ({"body": {"from": reason}}, reason + "\r\n" + claim, False),
                ({"body": {"from": claim}}, "Text\r\n" + claim, False),
                ({"base": {}}, None, True),
            ]:
                event.write_text(json.dumps({"changes": changes, "pull_request": {"body": body}}))
                result = subprocess.check_output(
                    [sys.executable, "-I", "-S", script, "--edited"],
                    env={**os.environ, "GITHUB_EVENT_PATH": str(event)},
                    text=True,
                )
                self.assertEqual(result.strip(), "check=" + str(check).lower())

    def test_hint_only_edits_refresh_the_summary_without_replacing_the_gate(self):
        def decision(before, after):
            return edit_decision({"changes": {"body": {"from": before}}, "pull_request": {"body": after}})

        typo = "Nightly-Excempt: preserve the response"
        colon = "Nightly-Exempt： preserve the response"
        valid = "Nightly-Exempt: preserve the response"
        check, hint = decision("", typo)
        self.assertFalse(check)
        self.assertIn("spelling", hint)
        self.assertEqual(decision(colon, valid), (True, ""))
        self.assertEqual(decision(valid, typo), (True, ""))
        self.assertEqual(decision(typo, typo + "\nMore details"), (False, ""))
        self.assertEqual(decision(valid, valid + "\n" + typo), (False, ""))
        self.assertEqual(decision("", "-" * 60000), (False, ""))

        script = Path(__file__).with_name("nightly_exempt.py").resolve()
        with tempfile.TemporaryDirectory() as tmp:
            event = Path(tmp) / "event"
            summary = Path(tmp) / "summary"
            event.write_text(json.dumps({"changes": {"body": {"from": typo}}, "pull_request": {"body": colon}}))
            output = subprocess.check_output(
                [sys.executable, "-I", "-S", script, "--edited"],
                env={**os.environ, "GITHUB_EVENT_PATH": str(event), "GITHUB_STEP_SUMMARY": str(summary)},
                text=True,
            )
            self.assertEqual(output, "check=false\n")
            guidance = summary.read_text()
            self.assertIn("ASCII colon", guidance)
            self.assertIn("Nightly-Exempt: ", guidance)
            self.assertNotIn("preserve the response", guidance)

            # A directory cannot be opened as a summary file, even when tests run as root.
            result = subprocess.run(
                [sys.executable, "-I", "-S", script, "--edited"],
                env={**os.environ, "GITHUB_EVENT_PATH": str(event), "GITHUB_STEP_SUMMARY": tmp},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.stdout, "check=false\n")
            self.assertEqual(result.returncode, 0)
            self.assertIn("ASCII colon", result.stderr)
            self.assertNotIn("preserve the response", result.stderr)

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
