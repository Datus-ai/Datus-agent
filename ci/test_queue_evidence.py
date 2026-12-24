"""The queue may only reuse a successful PR job for identical inputs."""

import os
import subprocess
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from queue_evidence import declaration_range, proof_name, verified_run


class QueueEvidence(unittest.TestCase):
    def test_real_squash_tree_and_original_trailers(self):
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
            git("commit", "-qm", "change\n\nE2E-Covers: test.py::test_one")
            pr = git("rev-parse", "HEAD")
            git("update-ref", "refs/pull/42/head", pr)
            git("remote", "add", "origin", tmp)
            queued = git("commit-tree", "HEAD^{tree}", "-p", base, "-m", "squashed")
            output = Path(tmp) / "output"
            with patch.dict(
                os.environ,
                GITHUB_EVENT_NAME="merge_group",
                QUEUE_REF="refs/heads/gh-readonly-queue/main/pr-42-" + base,
                GITHUB_OUTPUT=str(output),
            ):
                self.assertEqual(declaration_range(base, queued), (base, pr))
                self.assertIn("pr_head=" + pr, output.read_text())
                self.assertIn("E2E-Covers", git("log", "--format=%B", base + ".." + pr))
                output.write_text("")
                self.assertEqual(declaration_range(base, base), (base, base))
                self.assertEqual(output.read_text(), "")

    def test_identity_and_positive_execution_required(self):
        proof = proof_name("base", "tree", b"plan")
        run = {
            "id": 123,
            "run_attempt": 2,
            "display_title": "Validate PR #42 head base:main@base",
            "head_sha": "head",
            "event": "pull_request",
            "conclusion": "success",
        }
        step = {"name": "Execute the selected cases", "conclusion": "success"}
        job = {"name": "e2e / E2E admission", "conclusion": "success", "steps": [step]}
        artifact = {"name": proof + "-2", "expired": False}

        def api(path):
            if "/jobs?" in path:
                return {"jobs": [job]}
            if "/artifacts?" in path:
                return {"artifacts": [artifact]}
            return {"workflow_runs": [run]}

        def reuse(key=proof):
            return verified_run(api, "42", "head", "main", key)

        self.assertEqual(reuse(), 123)
        for key in (
            proof_name("old", "tree", b"plan"),
            proof_name("base", "other", b"plan"),
            proof_name("base", "tree", b"other"),
        ):
            self.assertIsNone(reuse(key))
        for obj, change in [
            (run, {"event": "push"}),
            (run, {"conclusion": "failure"}),
            (run, {"head_sha": "moved"}),
            (run, {"run_attempt": 3}),
            (job, {"conclusion": "cancelled"}),
            (step, {"conclusion": "skipped"}),
            (artifact, {"expired": True}),
        ]:
            with patch.dict(obj, change):
                self.assertIsNone(reuse())
        self.assertIsNone(verified_run(api, "43", "head", "main", proof))
        self.assertIsNone(verified_run(api, "42", "head", "release", proof))
