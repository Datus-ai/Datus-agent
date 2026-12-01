"""Regression checks for incremental selection, bindings, and the empty execution path."""

import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import e2e_admission as gate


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

    def test_unresolvable_new_parameter_fails_closed(self):
        before = 'import pytest\n@pytest.mark.parametrize("x", load_old())\ndef test_x(x): pass'
        after = before.replace("load_old", "load_new")
        with self.assertRaisesRegex(ValueError, "explicit literal"):
            gate.new_cases("tests/e2e/test_feature.py", ast.parse(before), ast.parse(after))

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
