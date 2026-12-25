"""Exercise the artifact boundary without contacting Actions or running a product suite."""

import io
import json
import os
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import function_index as index


class FunctionIndex(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.file = self.directory / "function-index.json"
        self.revision = "a" * 40
        self.enterContext(
            patch.dict(
                os.environ,
                GITHUB_SHA=self.revision,
                GITHUB_RUN_ID="90",
                GITHUB_RUN_ATTEMPT="2",
                GITHUB_REPOSITORY="owner/repo",
                NIGHTLY_FUNCTION_INDEX=str(self.file),
            )
        )
        self.source = "datus/query.py"
        self.key = self.source + "::Query.execute"
        self.case = "tests/integration/test_query.py::test_select[read]"
        self.functions = {self.key: [self.case]}
        self.payload = {
            "schema": 1,
            "revision": self.revision,
            "created": int(time.time()),
            "run": 90,
            "attempt": 2,
            "functions": self.functions,
        }

    def test_full_run_only_and_exact_variants(self):
        for name in ("daily", "core"):
            (self.directory / f"{name}.json").write_text(json.dumps({self.case: [self.key]}))
        with patch.object(index.subprocess, "check_output", return_value=self.revision):
            self.assertEqual(index.build(self.directory)["functions"], self.functions)
        with patch.object(index.subprocess, "check_output", return_value="b" * 40), self.assertRaises(ValueError):
            index.build(self.directory)

    def test_trust_only_the_matching_successful_main_run_attempt(self):
        run = {
            "id": 90,
            "run_attempt": 2,
            "head_sha": self.revision,
            "head_branch": "main",
            "head_repository": {"full_name": "owner/repo"},
            "event": "workflow_dispatch",
            "conclusion": "success",
        }
        item = {"id": 2, "expired": False, "name": index.NAME, "workflow_run": {"id": 90}, "size_in_bytes": 500}
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("function-index.json", json.dumps(self.payload))

        def api(path):
            if path.startswith("workflows/run-nightly.yml/runs?"):
                return json.dumps({"workflow_runs": [run]}).encode()
            if path.startswith("artifacts?name="):
                return json.dumps({"artifacts": [item]}).encode()
            self.assertEqual(path, "artifacts/2/zip")
            return archive.getvalue()

        with patch.object(index, "api", api):
            self.assertEqual(json.loads(index.fetch()), self.payload)
            for obj, change in [
                (run, {"run_attempt": 3}),
                (run, {"head_sha": "b" * 40}),
                (run, {"head_branch": "pr"}),
                (run, {"conclusion": "failure"}),
                (run, {"event": "pull_request"}),
                (item, {"expired": True}),
                (item, {"workflow_run": {"id": 91}}),
            ]:
                with self.subTest(change=change), patch.dict(obj, change), self.assertRaises(ValueError):
                    index.fetch()

    def test_only_unchanged_paths_on_base_history_survive(self):
        self.file.write_text(json.dumps(self.payload))
        changed = {self.source: {"Query.execute", "Query.save"}}
        self.assertEqual(index.lookup(self.revision, changed, []), self.functions_as_sets())
        with patch.object(index.subprocess, "run"), patch.object(index.subprocess, "check_output") as diff:
            for path in (self.source, self.case.partition("::")[0]):
                diff.return_value = path + "\0"
                self.assertFalse(index.lookup("b" * 40, changed, []))
            diff.return_value = "datus/other.py\0"
            self.assertEqual(index.lookup("b" * 40, changed, []), self.functions_as_sets())
        with patch.object(index.subprocess, "run", side_effect=index.subprocess.CalledProcessError(1, "merge-base")):
            self.assertFalse(index.lookup("b" * 40, changed, []))

    def functions_as_sets(self):
        return {self.key: {self.case}}
