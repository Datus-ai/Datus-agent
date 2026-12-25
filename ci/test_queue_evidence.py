"""The queue may only reuse a successful PR job for identical inputs."""

import os
import subprocess
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import yaml
from queue_evidence import declaration_range, main, pinned_head, proof_name, verified_run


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
            # A later message-only change must not replace the pinned trailers.
            rewritten = git("commit-tree", "HEAD^{tree}", "-p", base, "-m", "unrelated")
            git("update-ref", "refs/pull/42/head", rewritten)
            git("remote", "add", "origin", tmp)
            queued = git("commit-tree", "HEAD^{tree}", "-p", base, "-m", "squashed")
            output = Path(tmp) / "output"
            with patch.dict(
                os.environ,
                GITHUB_EVENT_NAME="merge_group",
                QUEUED_PR_HEAD=pr,
                GITHUB_OUTPUT=str(output),
            ):
                self.assertEqual(declaration_range(base, queued), (base, pr))
                self.assertIn("pr_head=" + pr, output.read_text())
                self.assertIn("E2E-Covers", git("log", "--format=%B", base + ".." + pr))
                output.write_text("")
                self.assertEqual(declaration_range(base, base), (base, base))
                self.assertEqual(output.read_text(), "")

    def test_identity_and_positive_execution_required(self):
        proof = proof_name("a" * 40, "b" * 40, b"plan")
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

        def reuse():
            return verified_run(api, "42", "head", "main")

        self.assertEqual(reuse(), proof)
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
        self.assertIsNone(verified_run(api, "43", "head", "main"))
        self.assertIsNone(verified_run(api, "42", "head", "release"))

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

    def test_queue_only_reuses_identical_verified_plan(self):
        with tempfile.TemporaryDirectory() as tmp, patch("queue_evidence.git", return_value="tree"):
            plan, output = Path(tmp) / "plan", Path(tmp) / "out"
            plan.write_bytes(b"plan")
            for base, tree, data, recovered, expected in [
                ("base", "tree", b"plan", "head", "true"),
                ("old", "tree", b"plan", "head", "false"),
                ("base", "other", b"plan", "head", "false"),
                ("base", "tree", b"other", "head", "false"),
                ("base", "tree", b"plan", "", "false"),
            ]:
                with patch.dict(
                    os.environ,
                    GITHUB_EVENT_NAME="merge_group",
                    QUEUE_BASE="base",
                    PR_HEAD=recovered,
                    VERIFIED_PROOF=proof_name(base, tree, data),
                    GITHUB_OUTPUT=str(output),
                    GITHUB_STEP_SUMMARY=str(Path(tmp) / "summary"),
                ):
                    output.write_text("")
                    main(plan)
                    self.assertIn("reuse=" + expected, output.read_text())

    def test_actions_read_is_isolated_to_base_verifier(self):
        config = yaml.safe_load(
            (Path(__file__).resolve().parents[1] / ".github/workflows/e2e-admission.yml").read_text()
        )
        self.assertEqual(config["permissions"], {"contents": "read"})
        job = config["jobs"]["queue-proof"]
        self.assertEqual(job["permissions"]["actions"], "read")
        self.assertEqual(
            job["steps"][0]["with"]["ref"],
            "${{ github.event.merge_group.base_sha || github.event.pull_request.base.sha }}",
        )
        admission = config["jobs"]["admission"]
        self.assertEqual(admission["permissions"], {"contents": "read", "actions": "read"})
        self.assertFalse(admission["steps"][0]["with"]["persist-credentials"])
        (reader,) = [step for step in admission["steps"] if "GH_TOKEN" in step.get("env", {})]
        self.assertEqual(reader["env"]["INDEX_BASE"], job["steps"][0]["with"]["ref"])
        self.assertIn('git show "$INDEX_BASE:ci/function_index.py"', reader["run"])
        self.assertIn("python3 -I -S read-index.py fetch", reader["run"])
        self.assertIn("setsid timeout", reader["run"])
        steps = [step.get("run", "") for step in admission["steps"]]
        cleanup = next(i for i, cmd in enumerate(steps) if 'kill -KILL -- "-$pid"' in cmd)
        self.assertLess(cleanup, next(i for i, cmd in enumerate(steps) if "unittest discover" in cmd))
