"""An existing observation binds the test body and the exact parameter variant."""

import ast
import unittest

import e2e_admission as gate


class AdmissionTests(unittest.TestCase):
    def test_inherited_case_uses_collected_class_and_effective_method(self):
        path = "tests/integration/test_a.py"
        case = path + "::TestTransport::test_list[duckdb]"
        source = """class TransportBase:
    @pytest.mark.parametrize("db", ["duckdb"])
    async def test_list(self, db): assert await read(db)

@pytest.mark.nightly
class TestTransport(TransportBase):
    pass
"""

        def changed(before, after):
            trees = (ast.parse(before), ast.parse(after))
            return gate.updated(case, *(gate.test_definitions(t, path) for t in trees), trees)

        edited = source.replace("await read(db)", "await read(db) == 2")
        self.assertTrue(changed(source, edited))
        self.assertFalse(changed(source, source))
        self.assertFalse(changed(source, edited.replace("@pytest.mark.nightly", "")))
        self.assertFalse(changed(source, edited.replace("    async", "    @pytest.mark.skip\n    async")))
        self.assertFalse(changed(source, edited.replace("pass", "test_list = None")))
        override = "async def test_list(self, db): assert await other(db)"
        self.assertFalse(changed(source.replace("pass", override), edited.replace("pass", override)))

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
        cases = gate.test_definitions(ast.parse(before), "test_f.py")
        _, params = next(iter(cases.values()))
        self.assertEqual(gate.variant_ids(params), {"f1-i1-d1-c1-m1-n1"})

    def changed(self, before, after, variant=""):
        path = "tests/integration/test_a.py"
        trees = (ast.parse(before), ast.parse(after))
        return gate.updated(path + "::test_name" + variant, *(gate.test_definitions(t, path) for t in trees), trees)

    def test_only_the_observed_variant_counts(self):
        test = '@pytest.mark.parametrize("value",[1,2], ids=["a","b"])\ndef test_name(value): assert read(value)'
        edit = test.replace("[1,2]", "[1,3]")
        self.assertFalse(self.changed(test, edit, "[a]"))
        self.assertTrue(self.changed(test, edit, "[b]"))
        self.assertTrue(self.changed(test, test.replace("read(value)", "read(value) == 2"), "[a]"))

    def test_cosmetic_edits_and_disabled_tests_do_not_count(self):
        source = "def test_name(): assert read() == 2"
        for edit in (
            source + "  # update",
            source + ", 'note'",
            "@pytest.mark.skip\n" + source.replace("2", "3"),
            source.replace("assert", "logger.info('change'); assert"),
            source.replace("assert", "'updated docs'; assert"),
            source.replace("assert", "unused = 42; assert"),
            "def test_name(): pass",
            "def test_name(): return; assert read() == 3",
            source.replace("test_name", "test_renamed"),
        ):
            with self.subTest(edit=edit):
                self.assertFalse(self.changed(source, edit))
        inputs = "def test_name(): value = 1; assert read(value)"
        self.assertTrue(self.changed(inputs, inputs.replace("1", "2")))
