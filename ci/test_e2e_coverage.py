"""Exercise the admission CLI against committed product edits without starting services."""

import ast
import os
import subprocess
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import e2e_admission as gate
import yaml

from ci.e2e_coverage import case_marks, changed_symbols, operation_map, protected, review_sources
from ci.harness.coverage_map import MAP_PATH


class CoverageReview(unittest.TestCase):
    def git(self, *args):
        return subprocess.check_output(["git", *args], text=True).strip()

    def commit(self, message):
        self.git("add", ".")
        self.git("commit", "--allow-empty", "-qm", message)
        return self.git("rev-parse", "HEAD")

    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(root))
        self.enterContext(
            patch.dict(
                os.environ, GITHUB_EVENT_NAME="pull_request", GITHUB_STEP_SUMMARY=str(Path(root) / ".git" / "summary")
            )
        )
        self.git("init", "-q")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "commit.gpgsign", "false")
        self.source = Path(gate.SOURCE_DIR + "api/entry.py")
        self.source.parent.mkdir(parents=True)
        self.source.write_text("@router.post('/rename')\ndef rename(): return 'old'\n")
        self.test_file = Path("tests/integration/test_api.py")
        self.test_file.parent.mkdir(parents=True)
        self.test_file.write_text(
            "import pytest\npytestmark = pytest.mark.acceptance\n\ndef test_name(): assert 2 + 2 == 4\ndef test_other(): assert True\n"
        )
        self.case = str(self.test_file) + "::test_name"
        self.other = str(self.test_file) + "::test_other"
        operations = {"rename": {"sources": [str(self.source) + "::rename"], "cases": [self.case]}}
        registry = Path(MAP_PATH)
        data = {
            "flow_groups": {
                "account": {
                    "flows": [
                        {
                            "id": "account",
                            "pr_operations": operations,
                            "coverage": {"pr_acceptance": {"nodeids": [str(self.test_file)]}},
                        }
                    ]
                }
            },
            "execution": {
                "integration_rules": [{"paths": [str(self.source)], "targets": [str(self.test_file)]}],
                "impact_rules": [],
                "core_nodeids": [],
            },
        }
        registry.parent.mkdir(parents=True)
        registry.write_text(yaml.safe_dump(data))
        self.base = self.commit("existing endpoint")
        self.source.write_text(self.source.read_text().replace("'old'", "'changed'"))

    def plan(self, message):
        return gate.plan(self.base, self.commit(message))

    def test_existing_handler_needs_matching_case(self):
        with self.assertRaisesRegex(ValueError, "rename needs"):
            self.plan("edit")
        with self.assertRaisesRegex(ValueError, "rename needs"):
            self.plan("wrong\n\nE2E-Covers: " + self.other)
        self.assertEqual(self.plan("match\n\nE2E-Covers: " + self.case)["run"], sorted([self.case, self.other]))
        summary = Path(os.environ["GITHUB_STEP_SUMMARY"]).read_text()
        self.assertIn("Blocked", summary)
        self.assertIn("Operation", summary)
        self.assertIn("PR execution", summary)

    def test_specific_exemption_is_visible(self):
        self.assertEqual(
            self.plan("refactor\n\nNightly-Exempt: Normalize existing title spacing | only"), {"run": [], "nightly": []}
        )
        self.assertIn("Normalize existing title spacing ¦ only", Path(os.environ["GITHUB_STEP_SUMMARY"]).read_text())

    def test_placeholder_and_sensitive_exemptions(self):
        with self.assertRaisesRegex(ValueError, "specific reason"):
            self.plan("edit\n\nNightly-Exempt: skip")

    def test_sensitive_exemption(self):
        self.source.write_text("def rename(): return is_admin(user)\n")
        with self.assertRaisesRegex(ValueError, "rename needs"):
            self.plan("sensitive\n\nNightly-Exempt: No change to visible labels")

    def test_extra_route_cannot_be_waived(self):
        self.source.write_text(self.source.read_text() + "\n@router.delete('/new')\ndef remove(): pass\n")
        with self.assertRaisesRegex(ValueError, "new (endpoint|product surface)"):
            self.plan("route\n\nNightly-Exempt: Preserve existing behavior")

    def test_retired_unmapped_case_needs_replacement(self):
        self.source.write_text(self.git("show", "HEAD:" + str(self.source)) + "\n")
        self.test_file.write_text(self.test_file.read_text().replace("def test_other(): assert True", ""))
        with self.assertRaisesRegex(ValueError, "removed case"):
            self.plan("drop sibling")

    def test_empty_mapped_test_is_not_evidence(self):
        self.test_file.write_text(self.test_file.read_text().replace("assert 2 + 2 == 4", "pass"))
        with self.assertRaisesRegex(ValueError, "needs an assertion"):
            self.plan("weaken test\n\nE2E-Covers: " + self.case)

    def test_invalid_id(self):
        with self.assertRaisesRegex(ValueError, "missing exact pytest ID"):
            self.plan("invented\n\nE2E-Covers: " + self.other + "_fake")

    def test_variants_and_guard_removal(self):
        path = str(self.test_file)
        tree = ast.parse("@pytest.mark.parametrize('x',[1],ids=['single'])\ndef test_name(x): assert x")
        definitions = gate.test_definitions(tree, path)
        self.assertIn("parametrize", case_marks(self.case + "[single]", definitions, gate.variant_ids))
        with self.assertRaisesRegex(ValueError, "unknown parameter"):
            case_marks(self.case + "[missing]", definitions, gate.variant_ids)
        self.assertTrue(protected("app.py", "-if user.permission:"))
        self.assertTrue(protected("routes/auth.py", ""))
        self.assertEqual(changed_symbols(tree, ast.parse("")), {"test_name"})
        self.assertEqual(gate.removed_cases(path, tree, ast.parse("")), {self.case})
        with self.assertRaises(ValueError):
            operation_map({"x": {"pr_operations": {"delete": {}}}}, gate.SOURCE_DIR)
        with self.assertRaisesRegex(ValueError, "lost operation"):
            review_sources(
                {}, {("old.py::rename", "rename"): {self.case}}, {}, set(), None, set(), [], {}, {"old.py": "new.py"}
            )

    def test_permanently_skipped_case_is_not_evidence(self):
        tree = ast.parse("@pytest.mark.skipif(True, reason='disabled')\ndef test_name(): assert x")
        with self.assertRaisesRegex(ValueError, "skipped"):
            case_marks(self.case, gate.test_definitions(tree, str(self.test_file)), gate.variant_ids)

    def test_scheduled_out_case_is_not_evidence(self):
        mapping = gate.load_git_map(self.base)
        gate.flows(mapping)["account"]["coverage"]["nightly"] = {"nodeids": [self.case]}
        with patch.object(gate, "daily_exclusions", return_value={self.case}):
            with self.assertRaisesRegex(ValueError, "scheduled out"):
                gate.validate_case(mapping, self.case, {"nightly"})
