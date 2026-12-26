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
from e2e_coverage import automatic_reason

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
            self.assertFalse(automatic_reason(baseline, ast.parse(updated)))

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
                NIGHTLY_PR_EVENT="",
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

    def description(self, body):
        event = Path(".git/event.json")
        event.write_text(json.dumps({"pull_request": {"body": body}}))
        os.environ["NIGHTLY_PR_EVENT"] = str(event)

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
                self.assertEqual(
                    self.case
                    in gate.removed_cases(
                        gate.test_definitions(ast.parse(test), path), gate.test_definitions(tree, path)
                    ),
                    skipped,
                )

    def test_pr_admission_uses_actual_merge_parent(self):
        self.update_case()
        pr = self.commit("change handler")
        self.git("checkout", "-q", "--detach", self.base)
        self.source.with_name("unrelated.py").write_text("def unrelated(): return 42\n")
        main = self.commit("advance main after PR event")
        self.git("merge", "-q", "--no-edit", pr)
        merged = self.git("rev-parse", "HEAD")
        command = [sys.executable, gate.__file__, "--head", merged, "--pr-head"]
        subprocess.run([*command, pr], check=True, capture_output=True)
        self.assertIn("Updated", self.summary())
        wrong_head = subprocess.run([*command, main], capture_output=True, text=True)
        self.assertNotEqual(wrong_head.returncode, 0)
        self.assertIn("PR head", wrong_head.stderr)

    def summary(self):
        return Path(os.environ["GITHUB_STEP_SUMMARY"]).read_text()

    def review(self):
        return gate.check(self.base, self.commit("candidate"))

    def update_case(self):
        self.test_file.write_text(self.test_file.read_text().replace("2 + 2 == 4", "response.status_code == 200"))

    def test_unchanged_or_unrelated_test_is_not_enough(self):
        with self.assertRaisesRegex(ValueError, "rename: update"):
            self.review()
        self.test_file.write_text(self.test_file.read_text().replace("3 + 3 == 6", "call() == 42"))
        with self.assertRaisesRegex(ValueError, "test_name"):
            self.review()
        self.update_case()
        self.review()
        self.assertIn("Updated", self.summary())

    def test_uncovered_and_added_functions_need_no_new_test(self):
        self.index()
        self.source.write_text(self.source.read_text() + "\n@router.get('/new')\ndef preview(): return 1\n")
        self.review()
        self.assertIn("0 changed functions with history", self.summary())
        self.assertNotIn("Not checked", self.summary())

    def test_index_outage_is_visible_and_distinct_from_no_history(self):
        self.index(self.case, created=1)
        self.review()
        self.assertIn("Not checked", self.summary())
        Path(os.environ["NIGHTLY_FUNCTION_INDEX"]).unlink()
        self.review()
        self.assertNotIn("0 changed functions with history", self.summary())

    def test_each_covered_function_needs_its_own_update(self):
        self.source.write_text("def rename(): return 1\ndef delete(): return 2\n")
        self.base = self.commit("two functions")
        self.index(self.case)
        path = Path(os.environ["NIGHTLY_FUNCTION_INDEX"])
        data = json.loads(path.read_text())
        data["functions"][str(self.source) + "::delete"] = [self.other]
        path.write_text(json.dumps(data))
        self.source.write_text("def rename(): return 3\ndef delete(): return 4\n")
        self.update_case()
        with self.assertRaisesRegex(ValueError, "delete: update"):
            self.review()
        self.assertIn("Updated", self.summary())

    def test_refactor_needs_a_specific_live_reason(self):
        self.description("Nightly-Exempt: refactor only")
        with self.assertRaisesRegex(ValueError, "specific"):
            self.review()
        self.description("Nightly-Exempt: Extract name formatting without changing the response.")
        self.review()
        self.assertIn("Extract name formatting", self.summary())
        self.assertIn("Exempt", self.summary())
        self.description("")
        with self.assertRaisesRegex(ValueError, "rename: update"):
            self.review()

    def test_malformed_declarations_explain_the_failure_once_in_log_and_summary(self):
        head = self.commit("change covered function")
        private = "private PR details"
        example = "Nightly-Exempt: Extract title formatting"
        for body, detail in (
            ("Nightly-Exempt： " + private, "ASCII colon"),
            ("Nightly-Excempt: " + private, "spelling"),
            ("Nightly-Exempt " + private, "missing colon"),
            ("Nightly-Exempt : " + private, "space before"),
            ("Nightly-Exempt: 太短", "at least 5"),
            ("Nightly-Exempt:", "empty"),
            ("Nightly-Exempt: why", "too short"),
            ("Nightly-Exempt: refactor only", "placeholder"),
            ("Nightly-Exempt: aaaaaaaaaa", "distinct"),
            ("Nightly-Exempt: first\nNightly-Exempt: second", "different reasons"),
            ("- Nightly-Exempt: " + private, "standalone"),
            ("```text\nNightly-Exempt: " + private + "\n```", "code block"),
            ("<!--\nNightly-Exempt: " + private + "\n-->", "HTML comment"),
            ("Nightly-Exempt: Remove `<code>` from " + private, "even inside backticks"),
            ("Nightly-Exempt: Remove `<pre>` from " + private, "even inside backticks"),
            ("Changed the <code> formatter.\n\nNightly-Exempt: " + private, "unclosed"),
            ("<pre>\n\nNightly-Exempt: " + private + "\n</pre>", "HTML code block"),
        ):
            with self.subTest(detail=detail):
                Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text("")
                self.description(body)
                with self.assertRaises(ValueError) as exc:
                    gate.check(self.base, head)
                for text in (str(exc.exception), self.summary()):
                    self.assertIn(detail, text)
                    self.assertEqual(text.count(example), 1)
                    self.assertNotIn(private, text)
                    self.assertLess(text.index(example), text.index(self.case))
        self.description("Nightly-Exempt: Extract title formatting while preserving empty titles.")
        gate.check(self.base, head)

    def test_inline_html_hint_is_distinct_from_the_template_comment(self):
        head = self.commit("change covered function")
        template = "<!--\nNightly-Exempt: Replace this example.\n-->\n"
        for tag in ("code", "pre"):
            self.description(template + f"Nightly-Exempt: Extract <{tag}>format_name</{tag}> without changing output.")
            with self.subTest(tag=tag), self.assertRaisesRegex(ValueError, "HTML tags"):
                gate.check(self.base, head)
        self.assertNotIn("template comment", self.summary())
        self.description(template + "Nightly-Exempt: Extract `format_name` without changing output.")
        self.assertIn("Exempt", gate.check(self.base, head)[-1][-1])

    def test_mixed_failure_identifies_the_function_that_requires_an_update(self):
        sensitive = self.source.with_name("permissions.py")
        sensitive.write_text("def lookup(): return 1\n")
        self.base = self.commit("add protected function")
        self.index(self.case)
        index = Path(os.environ["NIGHTLY_FUNCTION_INDEX"])
        data = json.loads(index.read_text())
        data["functions"][f"{sensitive}::lookup"] = [self.other]
        index.write_text(json.dumps(data))
        sensitive.write_text("def lookup(): return 2\n")
        self.source.write_text("def rename(): return 'new'\n")
        self.description("Nightly-Exempt： Extract formatting without changing results.")
        with self.assertRaisesRegex(ValueError, "ASCII colon"):
            self.review()
        summary = self.summary()
        self.assertIn("Sensitive changes still require a matching test update.", summary)
        self.assertIn("Nightly-Exempt: Extract title formatting", summary)
        blocked_row = next(line for line in summary.splitlines() if str(sensitive) in line)
        self.assertIn("cannot be exempted", blocked_row)
        self.assertNotIn("cannot be exempted", next(line for line in summary.splitlines() if str(self.source) in line))

    def test_hint_never_creates_or_invalidates_an_exemption(self):
        self.description("Nightly-Exempt： wrong colon")
        self.update_case()
        self.review()
        self.assertNotIn("ASCII colon", self.summary())
        self.description("Nightly-Exempt： wrong colon\nNightly-Exempt: Extract formatting without changing results.")
        self.test_file.write_text(self.git("show", f"{self.base}:{self.test_file}"))
        self.review()
        self.assertIn("Exempt", self.summary())

    def test_retirements_get_one_copyable_example_and_keep_case_details(self):
        self.source.write_text(self.git("show", f"{self.base}:{self.source}"))
        self.test_file.unlink()
        self.description("- Nightly-Exempt: legacy tests retired")
        with self.assertRaises(ValueError) as exc:
            self.review()
        for text in (str(exc.exception), self.summary()):
            self.assertEqual(text.count("Nightly-Exempt: Remove v1 session tests"), 1)
            self.assertIn(self.case, text)
            self.assertIn(self.other, text)

    def test_sensitive_changes_cannot_inherit_an_exemption(self):
        self.description("Nightly-Exempt: Move the formatter without changing results.")
        self.source.write_text("def rename(): return session.user_id\n")
        with self.assertRaisesRegex(ValueError, "sensitive"):
            self.review()
        self.assertNotIn("Nightly-Exempt:", self.summary())
        self.update_case()
        self.review()

    def test_log_change_eligible_even_with_history(self):
        self.source.write_text("def rename():\n    logger.info('Before %s', name)\n    return name\n")
        self.base = self.commit("baseline")
        self.index(self.case)
        self.source.write_text(self.source.read_text().replace("Before", "After"))
        self.review()
        self.assertIn("Automatic", self.summary())
        self.source.write_text(self.source.read_text().replace("return name", "return name.strip()"))
        with self.assertRaisesRegex(ValueError, "rename: update"):
            self.review()

    def test_test_only_retirements_show_the_reason_per_case_and_recheck_edits(self):
        self.source.write_text(self.git("show", f"{self.base}:{self.source}") + "\n")
        del os.environ["NIGHTLY_FUNCTION_INDEX"]
        self.test_file.write_text("import pytest\n@pytest.mark.skip\ndef test_other(): assert 3 + 3 == 6\n")
        head = self.commit("delete the first case and disable the second")
        reason = "Retire legacy API cases after the v1 endpoint was removed."
        self.description("Nightly-Exempt: " + reason)
        rows = gate.check(self.base, head)
        self.assertEqual(
            [(ref, kind, why) for ref, kind, why, _ in rows],
            [
                (self.case, "Deleted", reason),
                (self.other, "Disabled", reason),
            ],
        )
        lines = [line for line in self.summary().splitlines() if "Exempt" in line]
        self.assertEqual(len(lines), 2)
        for ref, line in zip((self.case, self.other), lines, strict=True):
            self.assertIn(ref, line)
            self.assertIn(reason, line)
        for body in ("", "Nightly-Exempt: skip nightly", f"<!--\nNightly-Exempt: {reason}\n-->"):
            self.description(body)
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, "replacement"):
                gate.check(self.base, head)

    def test_case_waiver_still_requires_verified_queue_tree(self):
        self.source.write_text(self.git("show", f"{self.base}:{self.source}") + "\n")
        self.test_file.unlink()
        head = self.commit("remove obsolete suite")
        reason = "Retire the removed legacy account API tests."
        body = base64.b64encode(("Nightly-Exempt: " + reason).encode()).decode()
        with patch.dict(os.environ, GITHUB_EVENT_NAME="merge_group", QUEUED_PR_HEAD=head, QUEUED_PR_BODY=body):
            rows = gate.check(self.base, head)
            self.assertEqual([r[2] for r in rows], [reason, reason])
            os.environ["QUEUED_PR_HEAD"] = self.base
            with self.assertRaisesRegex(ValueError, "could not verify") as exc:
                gate.check(self.base, head)
            self.assertIn("replacement", str(exc.exception))

    def test_replacement_takes_precedence_over_waiver(self):
        self.description("Nightly-Exempt: Extract name formatting without changing the response.")
        self.test_file.write_text(self.test_file.read_text().replace("test_name", "test_moved"))
        rows = self.review()
        self.assertIn((self.case, "Deleted", str(self.test_file) + "::test_moved", "Replaced"), rows)

    def test_retiring_test_cannot_waive_sensitive_product_change(self):
        self.description("Nightly-Exempt: Remove duplicate API checks covered by the client suite.")
        self.test_file.write_text(
            self.test_file.read_text().replace("def test_name", "@pytest.mark.xfail\ndef test_name")
        )
        self.source.write_text("def rename(): return session.user_id\n")
        with self.assertRaisesRegex(ValueError, "sensitive"):
            self.review()
        self.assertIn("Disabled", self.summary())
        self.assertIn("Remove duplicate API checks", self.summary())

    def test_marker_and_parameter_removals_are_reported_individually(self):
        original = self.test_file.read_text().replace("def test_name", "@pytest.mark.nightly\ndef test_name")
        original = original.replace("def test_other():", "@pytest.mark.parametrize('n', [1, 2, 3])\ndef test_other(n):")
        self.test_file.write_text(original)
        self.base = self.commit("schedule and parameterize existing cases")
        self.test_file.write_text(original.replace("@pytest.mark.nightly\n", "").replace("[1, 2, 3]", "[1]"))
        reason = "Consolidate duplicate scenarios in the account suite."
        self.description("Nightly-Exempt: " + reason)
        self.assertEqual(
            [(ref, kind, why) for ref, kind, why, _ in self.review()],
            [
                (self.case, "Nightly marker removed", reason),
                (self.other + "[2]", "Variant removed", reason),
                (self.other + "[3]", "Variant removed", reason),
            ],
        )

    def test_whole_test_disable_lists_exact_registered_variants(self):
        original = self.test_file.read_text().replace(
            "def test_other():", "@pytest.mark.parametrize('n', [1, 2, 3])\ndef test_other(n):"
        )
        self.test_file.write_text(original)
        variants = [self.other + "[1]", self.other + "[3]"]
        mapping = yaml.safe_load(self.registry.read_text())
        mapping["flow_groups"]["account"]["flows"][0]["coverage"]["pr_acceptance"]["nodeids"] = variants
        mapping["execution"]["integration_rules"] = []
        self.registry.write_text(yaml.safe_dump(mapping))
        self.base = self.commit("register two variants individually")
        self.test_file.write_text(original.replace("def test_other(n):", "@pytest.mark.skip\ndef test_other(n):"))
        reason = "Disable duplicate scenarios while replacing the legacy endpoint."
        self.description("Nightly-Exempt: " + reason)
        self.assertEqual([(ref, why) for ref, _, why, _ in self.review()], [(ref, reason) for ref in variants])

    def test_test_rename_alone_does_not_update_an_observed_function(self):
        self.test_file.write_text(self.test_file.read_text().replace("test_name", "test_moved"))
        with self.assertRaisesRegex(ValueError, "rename: update"):
            self.review()
