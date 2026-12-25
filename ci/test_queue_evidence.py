"""The queue may only inherit a reason from the exact PR on the same base."""

import base64
import os
import subprocess
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import yaml
from queue_evidence import pinned_head, queued_body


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
            with patch.dict(os.environ, QUEUED_PR_HEAD=pr, QUEUED_PR_BODY=base64.b64encode(body.encode()).decode()):
                self.assertEqual(queued_body(base, queued), body)
                self.assertEqual(queued_body(base, base), "")
                with patch.dict(os.environ, QUEUED_PR_HEAD=""):
                    self.assertEqual(queued_body(base, queued), "")

    def test_queue_entry_must_still_match_event_and_original_pr(self):
        entry = {"baseCommit": {"oid": "base"}, "headCommit": {"oid": "original"}}
        pr = {"headRefOid": "original", "mergeQueueEntry": entry}
        repo = {"pullRequest": pr, "ref": {"target": {"oid": "queue"}}}
        self.assertEqual(pinned_head(repo, "base", "queue"), "original")
        self.assertIsNone(pinned_head(repo, "base", "old-queue"))
        self.assertIsNone(pinned_head(repo, "other-base", "queue"))
        with patch.dict(pr, headRefOid="rewritten"):
            self.assertIsNone(pinned_head(repo, "base", "queue"))
        with patch.dict(pr, mergeQueueEntry=None):
            self.assertIsNone(pinned_head(repo, "base", "queue"))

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
