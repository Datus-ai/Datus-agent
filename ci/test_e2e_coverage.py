"""Exercise the admission CLI against committed product edits without starting services."""

import ast
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import e2e_admission as gate
import yaml

from ci.e2e_coverage import automatic_reason, case_marks, changed_symbols, protected
from ci.harness.coverage_map import MAP_PATH


class StaticOnlyEdits(unittest.TestCase):
    def test_whole_file_must_match(self):
        source = "from tools import a, b\nlogger.info('before %s', value)\nreturn_value = 1\n"
        edited = source.replace("before", "after")
        self.assertEqual(automatic_reason(ast.parse(source), ast.parse(edited)), "log wording")
        for other in [
            edited.replace("%s", "%r"),
            edited.replace("value)", "other)"),
            edited.replace("info", "error"),
            edited.replace("= 1", "= 2"),
            edited.replace("a, b", "b as c, a"),
            edited.replace("after", "password"),
            edited.replace("after %s", "after %s %s"),
            edited + "send()",
        ]:
            with self.subTest(other=other):
                self.assertFalse(automatic_reason(ast.parse(source), ast.parse(other)))
        for left, right in [
            ("import a\nimport b", "import b\nimport a"),
            ("from x import a as v, b as v", "from x import b as v, a as v"),
            ("return logger.info('old')", "return logger.info('new')"),
            ("logger.info(f'{a}')", "logger.info(f'{b}')"),
        ]:
            self.assertFalse(automatic_reason(ast.parse(left), ast.parse(right)))

    def test_named_import_order_requires_evidence_even_with_a_reason(self):
        baseline = ast.parse("from package import a, b\nlogger.info('before')")
        for updated in (
            "from package import b, a\nlogger.info('before')",
            "from package import b, a\nlogger.info('after')",
        ):
            for manual in (False, True):
                with self.subTest(updated=updated, manual=manual):
                    self.assertFalse(automatic_reason(baseline, ast.parse(updated), allow_docstrings=manual))

    def test_renamed_operation_preserves_inherited_marker_arguments(self):
        path = "tests/integration/test_api.py"
        prefix = path + "::TestOuter::TestInner::"
        original = """pytestmark = [pytest.mark.usefixtures("real_backend")]
@pytest.mark.usefixtures("account")
class TestOuter:
    class TestInner:
        pytestmark = pytest.mark.filterwarnings("error")
        def test_lookup(self): assert lookup()
"""
        renamed = original.replace("test_lookup", "test_fetch")

        def signature(source: str, name: str) -> tuple:
            tree = ast.parse(source)
            case = prefix + name
            return gate.case_signature(case, tree, gate.test_definitions(tree, path)[case])

        baseline = signature(original, "test_lookup")
        self.assertEqual(baseline, signature(renamed, "test_fetch"))
        for marker in ("real_backend", "account", "error"):
            with self.subTest(marker=marker):
                self.assertNotEqual(baseline, signature(renamed.replace(marker, "stub"), "test_fetch"))

    def test_only_reachable_assertions_supply_evidence(self):
        for body in (
            'pytest.skip("no service")\nassert ok',
            'pytest.xfail("broken")\nassert ok',
            "return\nassert ok",
            "if True: return\nassert ok",
            "if False: assert ok",
            "def helper(): assert ok",
            "raise RuntimeError\nassert ok",
        ):
            with self.subTest(body=body), self.assertRaises(ValueError):
                gate.require_assertion(
                    "test_sample.py::test_name", ast.parse("def test_name():\n    " + body.replace("\n", "\n    "))
                )
        gate.require_assertion(
            "test_sample.py::test_name", ast.parse("def test_name():\n    if offline: pytest.skip()\n    assert ok")
        )


class CoverageReview(unittest.TestCase):
    def git(self, *args):
        return subprocess.check_output(["git", *args], text=True).strip()

    def commit(self, message):
        self.git("add", ".")
        self.git("-c", "commit.gpgsign=false", "commit", "--allow-empty", "-qm", message)
        return self.git("rev-parse", "HEAD")

    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(root))
        self.enterContext(
            patch.dict(
                os.environ,
                GITHUB_EVENT_NAME="pull_request",
                GITHUB_STEP_SUMMARY=str(Path(root) / ".git" / "summary"),
                GIT_AUTHOR_NAME="Test",
                GIT_COMMITTER_NAME="Test",
                GIT_AUTHOR_EMAIL="test@example.invalid",
                GIT_COMMITTER_EMAIL="test@example.invalid",
            )
        )
        self.git("init", "-q")
        self.source = Path(gate.SOURCE_DIR + "api/entry.py")
        self.source.parent.mkdir(parents=True)
        self.source.write_text("@router.post('/rename')\ndef rename(): return 'old'\n")
        self.test_file = Path("tests/integration/test_api.py")
        self.test_file.parent.mkdir(parents=True)
        self.test_file.write_text(
            "import pytest\npytestmark = pytest.mark.acceptance\n\ndef test_name(): assert client.post('/rename') and 2 + 2 == 4\ndef test_other(): assert 3 + 3 == 6\n"
        )
        self.case = str(self.test_file) + "::test_name"
        self.other = str(self.test_file) + "::test_other"
        registry = Path(MAP_PATH)
        data = {
            "flow_groups": {
                "account": {
                    "flows": [
                        {
                            "id": "account",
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
        self.registry = registry
        registry.parent.mkdir(parents=True)
        registry.write_text(yaml.safe_dump(data))
        self.base = self.commit("existing endpoint")
        self.index(self.case)
        self.source.write_text(self.source.read_text().replace("'old'", "'changed'"))

    def index(self, *cases, created=None):
        index = Path(".git/nightly-functions.json")
        index.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "revision": self.base,
                    "created": int(time.time()) if created is None else created,
                    "functions": {str(self.source) + "::rename": cases},
                }
            )
        )
        os.environ["NIGHTLY_FUNCTION_INDEX"] = str(index)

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
        self.assertIn("Observed", summary)
        self.assertIn("PR execution", summary)

    def test_each_changed_function_needs_evidence_even_in_a_partly_indexed_file(self):
        self.source.write_text(self.source.read_text() + "def update_owner(): return 2\n")
        with self.assertRaisesRegex(ValueError, "update_owner: missing owner-matched"):
            self.plan("mixed functions\n\nE2E-Covers: " + self.case)

    def description(self, body):
        event = Path(".git/event.json")
        event.write_text(json.dumps({"pull_request": {"body": body}}))
        os.environ["NIGHTLY_PR_EVENT"] = str(event)

    def test_pr_reason_covers_followups_and_removal_restores_per_commit_rules(self):
        self.edit_module_docstring()
        self.commit("first")
        self.source.write_text(self.source.read_text().replace("changed", "updated"))
        head = self.commit("second\n\nNightly-Exempt: Normalize existing title spacing")
        self.description("Nightly-Exempt: 只调整标题空格")
        self.assertEqual(gate.plan(self.base, head), {"run": [], "nightly": []})
        self.assertIn("PR body 只调整标题空格", Path(os.environ["GITHUB_STEP_SUMMARY"]).read_text())
        for body in [None, "<!--\nNightly-Exempt: 只调整标题空格\n-->", "```\nNightly-Exempt: 只调整标题空格\n```"]:
            self.description(body)
            with self.assertRaises(ValueError):
                gate.plan(self.base, head)

    def test_pr_claims_combine_with_trailers_and_cannot_waive_mapped_changes(self):
        head = self.commit("edit\n\nE2E-Covers: " + self.other)
        reason = "Nightly-Exempt: 只调整标题空格"
        self.description(reason)
        with self.assertRaisesRegex(ValueError, "rename needs"):
            gate.plan(self.base, head)
        self.description(reason + "\r\nE2E-Covers: " + self.case)
        self.assertEqual(gate.plan(self.base, head)["run"], sorted([self.case, self.other]))
        self.description("E2E-Covers: " + self.case + "_fake")
        with self.assertRaisesRegex(ValueError, "missing exact pytest ID"):
            gate.plan(self.base, head)

    def test_only_verified_queue_tree_can_use_live_pr_declarations(self):
        head = self.commit("squashed")
        body = base64.b64encode(("E2E-Covers: " + self.case).encode()).decode()
        with patch.dict(os.environ, GITHUB_EVENT_NAME="merge_group", QUEUED_PR_BODY=body, QUEUED_PR_HEAD=""):
            with self.assertRaisesRegex(ValueError, "rename needs"):
                gate.plan(self.base, head)
            with patch.object(gate, "declaration_range", return_value=(self.base, self.base)):
                self.assertEqual(gate.plan(self.base, head)["run"], [self.case])

    def test_invalid_pr_declarations_are_blocked(self):
        head = self.commit("edit")
        for body in ["Nightly-Exempt: skip", "Nightly-Exempt:", "Nightly-Exempt: a\nNightly-Exempt: b", "E2E-Covers:"]:
            self.description(body)
            with self.assertRaisesRegex(ValueError, "Nightly-Exempt|E2E-Covers"):
                gate.plan(self.base, head)

    def test_exemption_cannot_follow_an_executable_change(self):
        self.description("Nightly-Exempt: Clarify the helper documentation")
        self.source.write_text(self.git("show", "HEAD:" + str(self.source)) + "\nDEFAULT_LIMIT = 20\n")
        with self.assertRaisesRegex(ValueError, "owner-matched"):
            self.plan("change pagination")
        for new_code in ("DEFAULT_LIMIT = 20", "def label(): return 'changed'", "list_agents(project_id=other)"):
            self.assertFalse(automatic_reason(ast.parse(""), ast.parse(new_code), allow_docstrings=True))
        for change in ("+project_id=ctx.project_id", "-user_id", '+@tool_contract(access="restricted")'):
            self.assertTrue(protected("api.py", change))

    def test_disabled_old_case_is_retired_even_without_a_claim(self):
        self.source.write_text(self.git("show", "HEAD:" + str(self.source)))
        self.test_file.write_text(self.test_file.read_text().replace("assert 3", "return; assert 3"))
        with self.assertRaisesRegex(ValueError, "removed case"):
            self.plan("disable an existing sibling")
        self.description("E2E-Covers: " + self.other)
        with self.assertRaisesRegex(ValueError, "disabled|unreachable"):
            gate.plan(self.base, "HEAD")

    def test_pr_reason_does_not_exempt_tenant_edits(self):
        self.edit_module_docstring()
        self.source.write_text(self.source.read_text().replace("'changed'", "user.tenant_id"))
        self.description("Nightly-Exempt: 只调整标题空格")
        with self.assertRaises(ValueError):
            self.plan("change tenant")

    def test_mapped_operation_cannot_be_exempted(self):
        with self.assertRaisesRegex(ValueError, "rename needs"):
            self.plan("edit\n\nNightly-Exempt: Normalize existing title spacing")

    def test_rewriting_an_observed_test_invalidates_its_historical_calls(self):
        self.test_file.write_text(self.test_file.read_text().replace("2 + 2 == 4", "3 + 3 == 6"))
        with self.assertRaisesRegex(ValueError, "rename needs"):
            self.plan("rewrite assertion\n\nE2E-Covers: " + self.case)

    def test_no_index_never_grants_automatic_coverage(self):
        self.index(self.case, created=1)
        with self.assertRaisesRegex(ValueError, "owner-matched"):
            self.plan("expired")
        Path(os.environ["NIGHTLY_FUNCTION_INDEX"]).write_text("broken")
        with self.assertRaisesRegex(ValueError, "owner-matched"):
            gate.plan(self.base, "HEAD")
        self.description("E2E-Covers: " + self.other)
        with self.assertRaisesRegex(ValueError, "owner-matched"):
            gate.plan(self.base, "HEAD")
        self.description("E2E-Covers: " + self.case)
        self.assertIn(self.case, gate.plan(self.base, "HEAD")["run"])
        self.assertIn("Static fallback", Path(os.environ["GITHUB_STEP_SUMMARY"]).read_text())

    def test_equivalent_test_rename_preserves_coverage(self):
        renamed = self.case.replace("test_name", "test_renamed")
        self.test_file.write_text(self.test_file.read_text().replace("test_name", "test_renamed"))
        self.assertEqual(self.plan("rename test")["run"], [renamed])
        self.test_file.write_text(self.test_file.read_text().replace("2 + 2 == 4", "1 + 1 == 2"))
        with self.assertRaisesRegex(ValueError, "rename needs"):
            self.plan("replace assertion during rename")

    def edit_module_docstring(self):
        self.source.write_text("'changed'\n" + self.git("show", "HEAD:" + str(self.source)))

    def test_automatic_log_edit_does_not_waive_a_second_file_or_bound_operation(self):
        helper = self.source.with_name("formatting.py")
        log = "    logger.info('old label %s', name)\n"
        helper.write_text("def label(name):\n" + log)
        self.source.write_text("@router.post('/rename')\ndef rename(name):\n" + log + "    return name\n")
        self.base = self.commit("log messages")
        self.index(self.case)
        helper.write_text(helper.read_text().replace("old", "new"))
        self.assertEqual(self.plan("wording only"), {"run": [], "nightly": []})
        self.assertIn("log wording", Path(os.environ["GITHUB_STEP_SUMMARY"]).read_text())
        self.source.write_text(self.source.read_text().replace("old", "new"))
        with self.assertRaisesRegex(ValueError, "rename needs"):
            self.plan("also edit the mapped handler")

    def test_specific_exemption_is_visible(self):
        self.edit_module_docstring()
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
        self.test_file.write_text(self.test_file.read_text().replace("def test_other(): assert 3 + 3 == 6", ""))
        with self.assertRaisesRegex(ValueError, "removed case"):
            self.plan("drop sibling")

    def test_placeholder_cannot_satisfy_a_new_route(self):
        self.source.write_text(
            self.git("show", "HEAD:" + str(self.source)) + "\n@router.get('/new')\ndef preview(): return 1\n"
        )
        self.test_file.write_text(self.test_file.read_text() + "\ndef test_preview(): pass\n")
        with self.assertRaisesRegex(ValueError, "empty test"):
            self.plan("empty new test")

    def test_empty_mapped_test_is_not_evidence(self):
        self.test_file.write_text(
            self.test_file.read_text().replace("assert client.post('/rename') and 2 + 2 == 4", "pass")
        )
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
        self.assertTrue(protected("app.py", "+    return False"))
        self.assertTrue(protected("app.py", "-redact(customer_record)"))
        self.assertTrue(protected("routes/auth.py", ""))
        self.assertEqual(changed_symbols(tree, ast.parse("")), {"test_name"})
        self.assertEqual(gate.removed_cases(path, tree, ast.parse("")), {self.case})

    def test_skipif_conditions_and_retirement(self):
        path = str(self.test_file)
        test = "def test_name(): assert x"
        for args, skipped in [
            ("True", True),
            ("1", True),
            ("-1", True),
            ('"True"', True),
            ('"1"', True),
            ("condition=True", True),
            ("0", False),
            ('"False"', False),
            ('"0"', False),
            ('"is_windows()"', False),
            ("depends_on_env()", False),
            ("False, True", True),
            ("False", False),
            ("True, condition=False", False),
        ]:
            with self.subTest(args=args):
                tree = ast.parse(f"@pytest.mark.skipif({args}, reason='disabled')\n{test}")
                self.assertEqual(self.case in gate.removed_cases(path, ast.parse(test), tree), skipped)
                definitions = gate.test_definitions(tree, path)
                if skipped:
                    with self.assertRaisesRegex(ValueError, "skipped"):
                        case_marks(self.case, definitions, gate.variant_ids)
                else:
                    case_marks(self.case, definitions, gate.variant_ids)

    def test_source_and_case_move_together(self):
        registry = Path(MAP_PATH)
        mapping = registry.read_text()
        moved_test = self.test_file.with_name("test_moved.py")
        for old, new in [(self.source, self.source.with_name("moved.py")), (self.test_file, moved_test)]:
            old.rename(new)
            mapping = mapping.replace(str(old), str(new))
        registry.write_text(mapping)
        self.assertIn(str(moved_test) + "::test_name", self.plan("move source and test")["run"])

    def test_observed_variant_must_match_exactly(self):
        original = self.test_file.read_text().replace(
            "def test_name():", "@pytest.mark.parametrize('x', [1, 2])\ndef test_name(x):"
        )
        self.test_file.write_text(original)
        self.source.write_text(self.git("show", "HEAD:" + str(self.source)))
        self.base = self.commit("parameterized baseline")
        self.source.write_text(self.source.read_text().replace("'old'", "'changed'"))
        self.index(self.case + "[1]")
        self.description("E2E-Covers: " + self.case + "[2]")
        with self.assertRaisesRegex(ValueError, "rename needs"):
            self.plan("unobserved variant")
        self.description("E2E-Covers: " + self.case + "[1]")
        self.assertEqual(gate.plan(self.base, "HEAD")["run"], [self.case + "[1]"])

    def test_pr_admission_uses_actual_merge_parent(self):
        pr = self.commit("change handler\n\nE2E-Covers: " + self.case)
        self.git("checkout", "-q", "--detach", self.base)
        self.source.with_name("unrelated.py").write_text("def unrelated(): return 42\n")
        main = self.commit("advance main after PR event")
        self.git("merge", "-q", "--no-edit", pr)
        merged = self.git("rev-parse", "HEAD")
        with self.assertRaisesRegex(ValueError, "unrelated.py"):
            gate.plan(self.base, merged)
        output = Path("plan.json")
        command = [sys.executable, gate.__file__, "--head", merged, "--out", str(output), "--pr-head"]
        env = {**os.environ, "GITHUB_OUTPUT": str(Path(".git") / "outputs")}
        subprocess.run([*command, pr], check=True, capture_output=True, env=env)
        self.assertIn(self.case, output.read_text())
        wrong_head = subprocess.run([*command, main], capture_output=True, text=True)
        self.assertNotEqual(wrong_head.returncode, 0)
        self.assertIn("PR head", wrong_head.stderr)

    def test_scheduled_out_case_is_not_evidence(self):
        mapping = gate.load_git_map(self.base)
        gate.flows(mapping)["account"]["coverage"]["nightly"] = {"nodeids": [self.case]}
        with patch.object(gate, "daily_exclusions", return_value={self.case}):
            with self.assertRaisesRegex(ValueError, "scheduled out"):
                gate.validate_case(mapping, self.case, {"nightly"})

    def test_dedicated_suite_requires_a_selected_case(self):
        mapping = gate.load_git_map(self.base)
        # Find a real file excluded from broad collection with only individual
        # cases scheduled. Product suites and their filenames change independently.
        dedicated, commands = gate.dedicated_selection()
        targets = {case for selected, omitted in commands for case in selected if not gate.registered(case, omitted)}
        examples = sorted(
            case
            for case in targets
            if "::" in case
            and case.partition("::")[0] in dedicated - targets
            and not gate.registered(case, gate.daily_exclusions())
        )
        self.assertTrue(examples, "Expected an exact pytest target from a dedicated Nightly suite")
        selected = examples[0]
        path = selected.partition("::")[0]
        gate.flows(mapping)["account"]["coverage"]["nightly"] = {"nodeids": [path]}
        gate.validate_case(mapping, selected, {"nightly"})
        with self.assertRaisesRegex(ValueError, "dedicated daily"):
            gate.validate_case(mapping, path + "::test_unselected", {"nightly"})

    def test_queue_fallback_keeps_only_valid_commit_exemptions(self):
        self.edit_module_docstring()
        with patch.dict(
            os.environ, GITHUB_EVENT_NAME="merge_group", QUEUE_REF="gh-readonly-queue/main/pr-42-abc", QUEUED_PR_HEAD=""
        ):
            self.assertEqual(self.plan("refactor\n\nNightly-Exempt: Normalize existing title spacing")["run"], [])
            self.source.write_text(self.source.read_text().replace("'changed'", "'new'"))
            with self.assertRaisesRegex(ValueError, "owner-matched"):
                self.plan("unexempt change")

    def test_losing_nightly_mark_requires_scheduled_replacement(self):
        self.source.write_text(self.git("show", "HEAD:" + str(self.source)) + "\n")
        mapping = yaml.safe_load(self.registry.read_text())
        gate.flows(mapping)["account"]["coverage"]["nightly"] = {"nodeids": [str(self.test_file)]}
        self.registry.write_text(yaml.safe_dump(mapping))
        original = self.test_file.read_text()
        self.test_file.write_text(original.replace("def test_other", "@pytest.mark.nightly\ndef test_other"))
        self.base = self.commit("daily coverage")
        self.test_file.write_text(original)
        with self.assertRaisesRegex(ValueError, "removed case"):
            self.plan("drop marker")
        with self.assertRaisesRegex(ValueError, "removed case"):
            self.plan("local citation\n\nE2E-Covers: " + self.other)
        self.test_file.write_text(original + "\n@pytest.mark.nightly\ndef test_new(): assert 1 + 1 == 2\n")
        self.assertEqual(self.plan("new scheduled case")["nightly"], [str(self.test_file) + "::test_new"])
