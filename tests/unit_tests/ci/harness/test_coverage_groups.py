"""Exercise discovery through the same selectors used by PRs and Nightly."""

import json
import subprocess
import sys

import pytest
import yaml

from ci.harness.check_nightly_coverage import load_coverage_map
from ci.harness.coverage_map import GROUPS_PATH, MAP_PATH, load_git_map, load_map
from ci.harness.gate_profile import repository_profile
from ci.harness.test_plan import ROOT, impact_plan, unit_test_plan
from ci.harness.validate_coverage_map import read_yaml

pytestmark = pytest.mark.component


@pytest.fixture
def registry(tmp_path):
    groups = tmp_path / GROUPS_PATH
    groups.mkdir(parents=True)
    (tmp_path / MAP_PATH).write_text("grouped: true\n")
    (groups / "default.yml").write_text(
        """flow_groups:
  demo:
    flows:
      - id: demo.old
        docs: [docs/old.md]
execution:
  core_nodeids: [tests/sample.py::test_one]
  integration_rules: [{id: cli, paths: [datus/cli/], targets: [tests/integration/test_cli.py]}]
  unit_rules:
    - id: clients
      paths: [datus/]
      targets: [tests/unit_tests/ci/test_gate_profiles.py]
  impact_rules: [{id: cli, paths: [datus/cli/]}]
"""
    )
    return groups


def test_new_group_and_unit_contributions_are_discovered_without_index_edits(tmp_path, registry):
    path = tmp_path / MAP_PATH
    original = path.read_bytes()
    (registry / "a.yaml").write_text(
        """unit_targets:
  tests/unit_tests/ci/test_harness_alignment.py: [clients, models]
flow_groups:
  feature:
    flows: [{id: feature.new}]
"""
    )
    (registry / "z.yml").write_text(
        """execution:
  unit_rules:
    - id: models
      paths: [datus/models/]
      targets: [tests/unit_tests/ci/test_gate_profiles.py]
"""
    )
    data = load_map(path)
    assert data == load_coverage_map(path) == read_yaml(path)
    assert list(data["flow_groups"]) == ["feature", "demo"]
    for source, owner in [("datus/models/x.py", "models"), ("datus/x.py", "clients")]:
        plan = unit_test_plan([source], data)
        assert plan["selections"][0]["rule"] == owner
        assert plan["targets"] == [
            "tests/unit_tests/ci/test_gate_profiles.py",
            "tests/unit_tests/ci/test_harness_alignment.py",
        ]
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("flow_groups: {demo: {flows: [{id: new}]}}", "Duplicate group demo"),
        ("flow_groups: {other: {flows: [{id: demo.old}]}}", "Duplicate flow demo.old"),
        ("execution: {core_nodeids: [tests/sample.py::test_one]}", "Duplicate core_nodeids"),
        ("execution: {unit_rules: [{id: clients}]}", "Duplicate unit_rules clients"),
        ("execution: {impact_rules: [{id: cli}]}", "Duplicate impact_rules cli"),
        ("execution: {integration_rules: [{id: cli}]}", "Duplicate integration_rules cli"),
    ],
)
def test_conflicts_report_both_group_files(tmp_path, registry, content, message):
    (registry / "extra.yml").write_text(content)
    with pytest.raises(ValueError, match=message + r".*default\.yml.*extra\.yml"):
        load_map(tmp_path / MAP_PATH)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{}", "non-empty mapping"),
        ("flow_group: {}", "unknown coverage sections"),
        ("execution: {unit_rule: []}", "unknown execution section"),
        ("execution: {unit_rules: [{}]}", "non-empty mapping"),
        ("unit_targets: {tests/example.py: [typo]}", "unknown unit rule"),
    ],
)
def test_invalid_groups_fail_closed(tmp_path, registry, content, message):
    (registry / "invalid.yml").write_text(content)
    with pytest.raises(ValueError, match=message):
        load_map(tmp_path / MAP_PATH)


def test_unreadable_or_ambiguous_group_cannot_be_silently_skipped(tmp_path, registry):
    path = tmp_path / MAP_PATH
    part = registry / "default.yml"
    part.write_text("execution: {}\nexecution: {}")
    with pytest.raises(yaml.constructor.ConstructorError, match="duplicate key"):
        load_map(path)
    part.unlink()
    with pytest.raises(ValueError, match="non-empty"):
        load_map(path)
    part.symlink_to(path)
    with pytest.raises(ValueError, match="regular"):
        load_map(path)


def test_real_registry_keeps_sql_policy_selection_on_group_changes():
    group = impact_plan([GROUPS_PATH + "/new.yml"])
    original = impact_plan([MAP_PATH])
    assert "sql-policy-host" in group["reasons"]
    for key in ("unit_targets", "required_targets", "nightly_groups"):
        assert group[key] == original[key]


def test_git_discovery_uses_each_revision_and_enforces_new_flow_admission(tmp_path, registry, monkeypatch):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    def commit(message):
        git("add", ".")
        git("commit", "-qm", message)
        return git("rev-parse", "HEAD")

    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    git("init", "-q")
    git("config", "user.name", "CI test")
    git("config", "user.email", "test@example.invalid")
    git("config", "commit.gpgsign", "false")
    path = tmp_path / MAP_PATH
    assembled = load_map(path)
    part = registry / "default.yml"
    original = part.read_text()
    part.unlink()
    path.write_text(yaml.safe_dump(assembled))
    legacy = commit("legacy")
    path.write_text("grouped: true\n")
    part.write_text(original)
    base = commit("migrate")
    assert load_git_map(legacy, root=tmp_path) == load_git_map(base, root=tmp_path) == assembled
    part.write_text(original.replace("docs/old.md", "docs/new.md"))
    assert repository_profile([GROUPS_PATH + "/default.yml"], base, root=tmp_path)["profile"] == "docs"
    part.write_text(original)
    (registry / "new.yml").write_text(
        """flow_groups:
  billing:
    flows:
      - id: billing.create
        coverage:
          nightly:
            nodeids: [tests/integration/test_invoice.py::test_create]
"""
    )
    missing = commit("only a new group file")
    assert repository_profile([GROUPS_PATH + "/new.yml"], base, root=tmp_path)["run_core"]
    test_file = tmp_path / "tests/integration/test_invoice.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text("import pytest\n@pytest.mark.nightly\ndef test_create(): pass\n")
    empty = commit("register an empty test")
    test_file.write_text(
        "import pytest\n@pytest.mark.nightly\ndef test_create(invoice_client):\n"
        "    invoice = invoice_client.create(amount=100)\n    assert invoice.amount == 100\n"
    )
    valid = commit("register the test")
    # Working tree contents must not alter either revision.
    (registry / "new.yml").write_text("invalid")
    output = tmp_path / "plan.json"

    def plan(head):
        return subprocess.run(
            [sys.executable, str(ROOT / "ci/e2e_admission.py"), "--base", base, "--head", head, "--out", str(output)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )

    failure = plan(missing)
    assert failure.returncode != 0
    assert "New flow billing.create needs a newly added" in failure.stderr
    placeholder = plan(empty)
    assert placeholder.returncode != 0
    assert "empty test" in placeholder.stderr
    success = plan(valid)
    assert success.returncode == 0, success.stderr
    assert json.loads(output.read_text()) == {"run": [], "nightly": ["tests/integration/test_invoice.py::test_create"]}
