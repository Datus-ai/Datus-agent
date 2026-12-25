"""The queue may only inherit a reason from the exact PR on the same base."""

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import yaml
from queue_evidence import pinned_head, queue_lookup, queued_body


class QueueEvidence(unittest.TestCase):
    def test_real_squash_tree_and_current_body(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):

            def git(*args):
                return subprocess.check_output(["git", *args], text=True).strip()

            git("init", "-q")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.invalid")
            git("config", "commit.gpgsign", "false")
            git("commit", "-qm", "base", "--allow-empty")
            base = git("rev-parse", "HEAD")
            Path("source.py").write_text("value = 1\n")
            git("add", ".")
            git("commit", "-qm", "change")
            pr = git("rev-parse", "HEAD")
            queued = git("commit-tree", "HEAD^{tree}", "-p", base, "-m", "squashed")
            body = "Nightly-Exempt: Extract the formatter without altering its output."
            self.assertNotEqual(queued, pr)
            repository = {
                "ref": {"target": {"oid": queued}},
                "pullRequest": {
                    "headRefOid": pr,
                    "body": body,
                    "mergeQueueEntry": {"baseCommit": {"oid": base}, "headCommit": {"oid": queued}},
                },
            }
            output = Path(tmp) / "outputs"
            output.touch()
            with (
                patch.dict(
                    os.environ,
                    QUEUE_REF=f"refs/heads/gh-readonly-queue/main/pr-42-{base}",
                    QUEUE_BRANCH="refs/heads/main",
                    QUEUE_BASE=base,
                    GITHUB_SHA=queued,
                    GITHUB_REPOSITORY="org/repo",
                    GITHUB_OUTPUT=str(output),
                ),
                patch(
                    "queue_evidence.subprocess.check_output",
                    return_value=json.dumps({"data": {"repository": repository}}),
                ),
            ):
                queue_lookup()
            outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
            self.assertEqual(outputs.get("head"), pr)
            with patch.dict(os.environ, QUEUED_PR_HEAD=outputs["head"], QUEUED_PR_BODY=outputs["body"]):
                self.assertEqual(queued_body(base, queued), body)
                with patch("sys.stdout", new_callable=io.StringIO) as log:
                    self.assertEqual(queued_body(base, base), "")
                    self.assertIn("tree differs", log.getvalue())
                # A push after enqueue must not transfer the exemption to a different tree.
                Path("source.py").write_text("value = 2\n")
                git("commit", "-qam", "rewrite")
                with patch.dict(os.environ, QUEUED_PR_HEAD=git("rev-parse", "HEAD")):
                    self.assertEqual(queued_body(base, queued), "")
                with patch.dict(os.environ, QUEUED_PR_HEAD=""):
                    self.assertEqual(queued_body(base, queued), "")

    @patch("sys.stdout", new_callable=io.StringIO)
    def test_queue_entry_must_match_the_event_and_live_ref(self, log):
        entry = {"baseCommit": {"oid": "base"}, "headCommit": {"oid": "queue"}}
        pr = {"headRefOid": "original", "mergeQueueEntry": entry}
        repo = {"pullRequest": pr, "ref": {"target": {"oid": "queue"}}}
        self.assertEqual(pinned_head(repo, "base", "queue"), "original")
        self.assertIsNone(pinned_head(repo, "base", "old-queue"))
        self.assertIsNone(pinned_head(repo, "other-base", "queue"))
        for obj, change in (
            (entry, {"headCommit": {"oid": "original"}}),
            (entry, {"headCommit": None}),
            (entry, {"baseCommit": None}),
            (pr, {"mergeQueueEntry": None}),
            (pr, {"headRefOid": None}),
            (repo, {"ref": None}),
        ):
            with self.subTest(change=change), patch.dict(obj, change):
                log.seek(0)
                log.truncate()
                self.assertIsNone(pinned_head(repo, "base", "queue"))
                self.assertTrue(log.getvalue().strip())

    def test_pr_and_queue_use_only_static_checks_and_trusted_readers(self):
        workflow = Path(__file__).resolve().parents[1] / ".github/workflows/e2e-admission.yml"
        config = yaml.safe_load(workflow.read_text())
        self.assertEqual(set(config["jobs"]), {"admission"})
        job = config["jobs"]["admission"]
        self.assertFalse(job["steps"][0]["with"]["persist-credentials"])
        queue, reader = [s for s in job["steps"] if "GH_TOKEN" in s.get("env", {})]
        self.assertIn('git show "$QUEUE_BASE:ci/queue_evidence.py"', queue["run"])
        self.assertIn('git show "$INDEX_BASE:ci/function_index.py"', reader["run"])
        self.assertIn("python3 -I -S read-index.py fetch", reader["run"])
        self.assertNotRegex(workflow.read_text(), r"pytest|--execute|setup-uv|upload-artifact|e2e-plan")
