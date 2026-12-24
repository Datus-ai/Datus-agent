"""Regression checks for incremental selection, bindings, and the empty execution path."""

import ast
import json
import subprocess
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import e2e_admission as gate

from ci.harness.coverage_map import MAP_PATH


class AdmissionTests(unittest.TestCase):
    def test_only_added_method_and_added_parameter_are_selected(self):
        before = """import pytest
CASES = ["old"]
class TestFeature:
    @pytest.mark.parametrize("v", CASES)
    def test_values(self, v): assert v
    def test_existing(self): pass
"""
        after = before.replace('["old"]', '["old", "new"]').replace(
            "def test_existing(self): pass", "def test_existing(self): assert True\n    def test_added(self): pass"
        )
        path = "tests/e2e/test_feature.py"
        self.assertEqual(
            set(gate.new_cases(path, ast.parse(before), ast.parse(after))),
            {path + "::TestFeature::test_added", path + "::TestFeature::test_values[new]"},
        )

    def test_removing_last_parametrization_selects_bare_nodeid(self):
        path = "tests/integration/test_feature.py"
        after = ast.parse("@pytest.mark.acceptance\ndef test_x(): pass")
        for values in ("[1, 2]", "load_old()"):
            with self.subTest(values=values):
                before = ast.parse(f'@pytest.mark.parametrize("x", {values})\ndef test_x(x): pass')
                self.assertEqual(gate.new_cases(path, before, after), {path + "::test_x": {"acceptance"}})

    def test_unresolvable_new_parameter_fails_closed(self):
        before = 'import pytest\n@pytest.mark.parametrize("x", load_old())\ndef test_x(x): pass'
        after = before.replace("load_old", "load_new")
        with self.assertRaisesRegex(ValueError, "explicit literal"):
            gate.new_cases("tests/e2e/test_feature.py", ast.parse(before), ast.parse(after))

    def test_constructor_row_requires_explicit_id(self):
        before = '@pytest.mark.parametrize("x", [0])\ndef test_x(x): pass'
        after = before.replace("[0]", "[0, Case(1)]")
        with self.assertRaisesRegex(ValueError, "call rows"):
            gate.new_cases("test_f.py", ast.parse(before), ast.parse(after))
        after = after.replace("Case(1)", 'pytest.param(Case(1), id="custom")')
        self.assertEqual(
            set(gate.new_cases("test_f.py", ast.parse(before), ast.parse(after))), {"test_f.py::test_x[custom]"}
        )

    def test_dynamic_base_selects_each_resolvable_head_variant(self):
        before = '@pytest.mark.parametrize("x", load_old())\ndef test_x(x): pass'
        after = before.replace("load_old()", '[Case(1), Case(2)], ids=["one", "two"]')
        self.assertEqual(
            set(gate.new_cases("test_f.py", ast.parse(before), ast.parse(after))),
            {
                "test_f.py::test_x[one]",
                "test_f.py::test_x[two]",
            },
        )

    def test_stacked_decorators_and_module_marks_follow_pytest_order(self):
        before = """import pytest
pytestmark = [pytest.mark.parametrize("m", ["m1"]), pytest.mark.parametrize("n", ["n1"])]
@pytest.mark.parametrize("c", ["c1"])
@pytest.mark.parametrize("d", ["d1"])
class TestOuter:
    @pytest.mark.parametrize("i", ["i1"])
    class TestInner:
        @pytest.mark.parametrize("f", ["f1"])
        def test_x(self, f, i, c, d, m, n): pass
"""
        after = before.replace('["c1"]', '["c1", "c2"]')
        self.assertEqual(
            set(gate.new_cases("test_f.py", ast.parse(before), ast.parse(after))),
            {
                "test_f.py::TestOuter::TestInner::test_x[f1-i1-d1-c2-m1-n1]",
            },
        )

    def test_merge_group_never_waives_new_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):

            def git(*args):
                return subprocess.check_output(["git", *args], text=True).strip()

            def commit(message):
                git("add", ".")
                git("commit", "-qm", message)
                return git("rev-parse", "HEAD")

            git("init", "-q")
            git("config", "user.name", "Admission")
            git("config", "user.email", "admission@example.invalid")
            path = Path("datus/api/chat.py")
            path.parent.mkdir(parents=True)
            path.write_text("DEFAULT = 1\n\n\ndef helper(): return 0\n")
            registry = Path(MAP_PATH)
            registry.parent.mkdir(parents=True)
            registry.write_text(
                "flow_groups: {}\nexecution: {integration_rules: [], impact_rules: [], core_nodeids: []}\n"
            )
            base = commit("base")
            route = "\n@router.get('/chat')\ndef chat(): return 1\n"
            path.write_text(path.read_text() + route)
            original = commit("move route\n\nNightly-Exempt: preserve API")
            git("checkout", "-qb", "other", base)
            path.write_text(path.read_text().replace("DEFAULT = 1", "DEFAULT = 2"))
            commit("unrelated constant")
            git("merge", "-q", "--no-edit", original)
            with patch.dict("os.environ", GITHUB_EVENT_NAME="pull_request"):
                with self.assertRaisesRegex(ValueError, "new product surface"):
                    gate.plan(base, "HEAD")
            with patch.dict("os.environ", GITHUB_EVENT_NAME="merge_group"):
                with self.assertRaisesRegex(ValueError, "new product surface"):
                    gate.plan(base, "HEAD")
                merged = git("rev-parse", "HEAD")
                clean = path.read_text()
                path.write_text(clean.replace("chat(): return 1", "chat(): return 2"))
                with self.assertRaisesRegex(ValueError, "new product surface"):
                    gate.plan(base, commit("change handler"))
                git("checkout", "-q", "--detach", merged)
                path.write_text(clean + "\n@router.get('/admin')\ndef admin(): pass\n")
                with self.assertRaisesRegex(ValueError, "admin"):
                    gate.plan(base, commit("add a non-exempt route"))

    def test_empty_execution_does_not_import_or_run_pytest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_text(json.dumps({"run": []}))
            with patch.dict("sys.modules", {"pytest": None}):
                gate.execute(path)

    def test_runnable_external_and_unmapped_cases(self):
        pr = "tests/integration/test_local.py"
        live = "tests/integration/test_live.py"
        conf = {
            "flow_groups": {
                "chat": {
                    "flows": [
                        {
                            "id": "chat.new",
                            "coverage": {"pr_acceptance": {"nodeids": [pr]}, "nightly": {"nodeids": [live]}},
                        }
                    ]
                }
            },
            "execution": {
                "core_nodeids": [],
                "integration_rules": [{"paths": ["datus/api/"], "targets": [pr]}],
                "impact_rules": [],
            },
        }
        cases = {pr + "::test_ok": {"acceptance"}, live + "::test_remote": {"nightly"}}
        result = gate.bind(conf, conf, cases, {"datus/api/new.py": ["router.post:'/chat'"]})
        self.assertEqual(result, {"run": [pr + "::test_ok"], "nightly": [live + "::test_remote"]})
        with self.assertRaisesRegex(ValueError, "register"):
            gate.bind(conf, conf, {"tests/integration/test_other.py::test_new": {"nightly"}}, {})
        with self.assertRaisesRegex(ValueError, "needs an added case"):
            gate.bind(conf, conf, {}, {"datus/api/new.py": ["router.post:'/chat'"]})
