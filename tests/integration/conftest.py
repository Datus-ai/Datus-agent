# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Shared fixtures for integration tests.

Provides reusable AgentConfig, SkillManager, and PermissionManager fixtures
that load from tests/conf/agent.yml — mirroring the real agent startup flow.
"""

import copy
import os
import shutil
import subprocess
import sys
import time
from argparse import Namespace
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest
import yaml

from datus.configuration.agent_config import AgentConfig
from datus.configuration.agent_config_loader import load_agent_config
from datus.tools.permission.permission_config import PermissionConfig, PermissionLevel, PermissionRule
from datus.tools.permission.permission_manager import PermissionManager
from datus.tools.skill_tools import SkillConfig, SkillFuncTool, SkillManager

TESTS_ROOT = Path(__file__).parent.parent  # tests/
CONF_DIR = TESTS_ROOT / "conf"
SKILLS_DIR = TESTS_ROOT / "data" / "skills"

# Versioned fixtures for real-model Skill execution, copied per test module.
SKILL_SQLITE_DB = TESTS_ROOT.parent / "datus" / "sample_data" / "california_schools" / "california_schools.sqlite"


@dataclass(frozen=True)
class RequiredPostgresqlStorage:
    """Provisioned PostgreSQL RDB + pgvector test environments."""

    rdb_config: Any
    vector_config: Any


@dataclass(frozen=True)
class P0ExternalSources:
    """Source checkouts required by the deterministic P0 integration suites."""

    storage_adapters: Path
    sql_policies: Path
    datus_plugins: Path

    @property
    def superset_plugin(self) -> Path:
        return self.datus_plugins / "datus-superset-plugin"


@dataclass(frozen=True)
class ManagedPluginRuntime:
    """Isolated managed plugin store exercised through fresh CLI processes."""

    home: Path
    datus_executable: Path

    def run(
        self,
        *args: str,
        check: bool = True,
        cwd: Path | None = None,
        timeout: float | None = None,
        stdin: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        host_home = Path.home()
        env = os.environ.copy()
        # Keep build caches and rustup's toolchain selection when isolating the
        # plugin store. Native source plugins build through maturin/Cargo.
        env.setdefault("UV_CACHE_DIR", str(host_home / ".cache" / "uv"))
        env.setdefault("RUSTUP_HOME", str(host_home / ".rustup"))
        env.setdefault("CARGO_HOME", str(host_home / ".cargo"))
        env["HOME"] = str(self.home)
        command = [str(self.datus_executable), *args]
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                input=stdin,
                env=env,
                cwd=cwd or self.home,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            # pytest runs with --showlocals. Do not retain provider credentials
            # in a traceback frame when a managed command times out.
            env.clear()
            raise subprocess.TimeoutExpired(
                exc.cmd,
                exc.timeout,
                output=exc.output,
                stderr=exc.stderr,
            ) from None

        if check and completed.returncode != 0:
            # ``subprocess.run(check=True)`` retains the full environment in
            # its failing frame, which --showlocals would publish to CI logs.
            env.clear()
            error = subprocess.CalledProcessError(
                completed.returncode,
                completed.args,
                output=completed.stdout,
                stderr=completed.stderr,
            )
            for stream, output in (("stdout", completed.stdout), ("stderr", completed.stderr)):
                if output:
                    error.add_note(f"{stream} (last 20 lines):\n" + "\n".join(output.splitlines()[-20:]))
            raise error
        return completed

    def install(self, source: Path) -> subprocess.CompletedProcess[str]:
        if source.suffix == ".whl":
            return self.run("plugin", "install", f"whl:{source.resolve(strict=True)}")
        wheel = os.environ.get("DATUS_SQL_POLICY_WHEEL")
        if source.name == "datus-sql-policies" and wheel:
            return self.run("plugin", "install", f"whl:{Path(wheel).resolve(strict=True)}")
        return self.run("plugin", "install", f"src:{source}")


def _entry_points_for(group: str, name: str) -> list[Any]:
    entry_points = metadata.entry_points()
    if hasattr(entry_points, "select"):
        return list(entry_points.select(group=group, name=name))
    return [entry_point for entry_point in entry_points.get(group, []) if entry_point.name == name]


def _required_test_environment(group: str, name: str):
    matches = _entry_points_for(group, name)
    if len(matches) != 1:
        pytest.fail(
            f"P0 requires exactly one {group}:{name} entry point, found {len(matches)}",
            pytrace=False,
        )
    try:
        return matches[0].load()()
    except Exception as exc:  # noqa: BLE001 - fail with the external provider's concrete error.
        pytest.fail(f"P0 could not load {group}:{name}: {exc}", pytrace=False)


@pytest.fixture(scope="session")
def required_postgresql_storage() -> RequiredPostgresqlStorage:
    """Start real PostgreSQL and pgvector providers, failing instead of skipping."""
    rdb_environment = _required_test_environment("datus.storage.rdb.testing", "postgresql")
    vector_environment = _required_test_environment("datus.storage.vector.testing", "postgresql")
    started = []
    try:
        for environment in (rdb_environment, vector_environment):
            started.append(environment)
            environment.setup()
        rdb_config = rdb_environment.get_config()
        vector_config = vector_environment.get_config()
        if rdb_config.backend_type != "postgresql" or vector_config.backend_type != "postgresql":
            pytest.fail(
                "Required PostgreSQL providers must both report backend_type=postgresql",
                pytrace=False,
            )
        yield RequiredPostgresqlStorage(rdb_config=rdb_config, vector_config=vector_config)
    except Exception as exc:
        pytest.fail(f"Required PostgreSQL/pgvector setup failed: {exc}", pytrace=False)
    finally:
        teardown_errors = []
        for environment in reversed(started):
            try:
                environment.teardown()
            except Exception as exc:  # noqa: BLE001 - report every provider cleanup error.
                teardown_errors.append(str(exc))
        if teardown_errors:
            pytest.fail(f"Required PostgreSQL/pgvector teardown failed: {'; '.join(teardown_errors)}", pytrace=False)


def _resolve_external_root() -> Path:
    configured = os.environ.get("EXTERNAL_REPOS_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()

    repo_root = Path(__file__).resolve().parents[2]
    for candidate in repo_root.parents:
        if (candidate / "datus-storage-adapters").is_dir() and (candidate / "Datus-Plugins").is_dir():
            return candidate
    pytest.fail("P0 external repository root was not found; set EXTERNAL_REPOS_ROOT", pytrace=False)


@pytest.fixture(scope="session")
def sql_policy_source() -> Path:
    if wheel := os.environ.get("DATUS_SQL_POLICY_WHEEL"):
        return Path(wheel).resolve(strict=True)
    source = _resolve_external_root() / "datus-sql-policies"
    if not source.is_dir():
        pytest.fail(f"SQL policy source checkout missing: {source}", pytrace=False)
    return source


@pytest.fixture(scope="session")
def superset_plugin_source() -> Path:
    source = _resolve_external_root() / "Datus-Plugins" / "datus-superset-plugin"
    if not source.is_dir():
        pytest.fail(f"P0 Superset plugin source checkout missing: {source}", pytrace=False)
    return source


@pytest.fixture(scope="session")
def p0_external_sources() -> P0ExternalSources:
    """Require the three P0 source checkouts used by Nightly."""
    root = _resolve_external_root()
    sources = P0ExternalSources(
        storage_adapters=root / "datus-storage-adapters",
        sql_policies=root / "datus-sql-policies",
        datus_plugins=root / "Datus-Plugins",
    )
    required = {
        "datus-storage-adapters": sources.storage_adapters,
        "datus-sql-policies": sources.sql_policies,
        "Datus-Plugins": sources.datus_plugins,
        "datus-superset-plugin": sources.superset_plugin,
    }
    missing = [f"{name} ({path})" for name, path in required.items() if not path.is_dir()]
    if missing:
        pytest.fail(f"P0 external source checkout(s) missing: {', '.join(missing)}", pytrace=False)
    return sources


@pytest.fixture
def managed_plugin_runtime(tmp_path) -> ManagedPluginRuntime:
    """Return a clean managed store; every command runs in a new process."""
    executable = Path(sys.executable).with_name("datus")
    if not executable.is_file():
        pytest.fail(f"Datus CLI executable not found beside test Python: {executable}", pytrace=False)
    home = tmp_path / "home"
    home.mkdir()
    return ManagedPluginRuntime(home=home, datus_executable=executable)


# ── AgentConfig fixtures ──


@pytest.fixture(scope="module")
def agent_config(tmp_path_factory) -> AgentConfig:
    """Load AgentConfig from a temp copy of tests/conf/agent.yml.

    Uses tmp copy so tests never mutate the source config.
    The config includes skills, permissions, and agentic_nodes sections.
    """
    src = CONF_DIR / "agent.yml"
    tmp_dir = tmp_path_factory.mktemp("skill_conf")
    tmp_cfg = tmp_dir / "agent.yml"
    shutil.copy2(src, tmp_cfg)
    config = load_agent_config(
        config=str(tmp_cfg),
        datasource="bird_school",
        reload=True,
        force=True,
        yes=True,
    )
    return config


# ── SkillConfig fixtures ──


@pytest.fixture
def skill_config() -> SkillConfig:
    """SkillConfig pointing to tests/data/skills."""
    return SkillConfig(directories=[str(SKILLS_DIR)])


@pytest.fixture
def skill_config_with_extra(tmp_path) -> tuple[SkillConfig, Path]:
    """SkillConfig with two directories: real skills + a tmp dir for dynamic tests."""
    extra_dir = tmp_path / "extra_skills"
    extra_dir.mkdir()
    return SkillConfig(directories=[str(SKILLS_DIR), str(extra_dir)]), extra_dir


# ── PermissionManager fixtures ──


@pytest.fixture
def perm_deny_admin() -> PermissionConfig:
    """Permission config that denies admin-* skills."""
    return PermissionConfig(
        default_permission=PermissionLevel.ALLOW,
        rules=[
            PermissionRule(tool="skills", pattern="admin-*", permission=PermissionLevel.DENY),
        ],
    )


@pytest.fixture
def perm_ask_sql() -> PermissionConfig:
    """Permission config that requires ASK for sql-* skills."""
    return PermissionConfig(
        default_permission=PermissionLevel.ALLOW,
        rules=[
            PermissionRule(tool="skills", pattern="sql-*", permission=PermissionLevel.ASK),
        ],
    )


@pytest.fixture
def perm_deny_admin_with_node_override() -> tuple:
    """Global DENY admin + node override that ALLOWs admin for school_all."""
    global_config = PermissionConfig(
        default_permission=PermissionLevel.ALLOW,
        rules=[
            PermissionRule(tool="skills", pattern="admin-*", permission=PermissionLevel.DENY),
        ],
    )
    node_overrides = {
        "school_all": PermissionConfig(
            rules=[
                PermissionRule(tool="skills", pattern="admin-*", permission=PermissionLevel.ALLOW),
            ],
        ),
    }
    return global_config, node_overrides


# ── SkillManager fixtures ──


@pytest.fixture
def skill_manager(skill_config) -> SkillManager:
    """SkillManager without permissions (discovers all skills)."""
    return SkillManager(config=skill_config)


def pytest_collection_modifyitems(items):
    """Automatically mark all tests under integration/ with the 'integration' marker."""
    for item in items:
        if "integration" in str(item.fspath) and "unit_tests" not in str(item.fspath):
            item.add_marker(pytest.mark.integration)


@pytest.fixture
def skill_manager_with_perms(skill_config, perm_deny_admin) -> SkillManager:
    """SkillManager with permission enforcement (admin-* denied)."""
    perm_manager = PermissionManager(global_config=perm_deny_admin)
    return SkillManager(config=skill_config, permission_manager=perm_manager)


# ── SkillFuncTool fixtures ──


@pytest.fixture
def skill_func_tool(skill_manager) -> SkillFuncTool:
    """SkillFuncTool for the chatbot node (no permissions)."""
    return SkillFuncTool(manager=skill_manager, node_name="chatbot")


# ── Real LLM integration test fixtures ──


@pytest.fixture(scope="module")
def llm_agent_config(tmp_path_factory) -> AgentConfig:
    """Run real-model Skill tests using isolated, versioned assets.

    The model transport stays real. Database and skill prerequisites are copied
    from the repository instead of relying on a developer's global Datus home.
    """
    if not os.environ.get("DEEPSEEK_API_KEY"):
        if os.environ.get("DATUS_STRICT_NIGHTLY_REQUIREMENTS") == "1":
            pytest.fail("Required nightly Skill tests need DEEPSEEK_API_KEY")
        pytest.skip("DEEPSEEK_API_KEY not set")
    skill_source = SKILLS_DIR / "report-generator"
    for required in (SKILL_SQLITE_DB, skill_source / "SKILL.md", skill_source / "scripts" / "generate_report.py"):
        if not required.is_file():
            pytest.fail(f"Required versioned Skill fixture is missing: {required}")

    tmp_dir = tmp_path_factory.mktemp("llm_skill_conf")
    home = tmp_dir / "home"
    database = home / "benchmark" / "california_schools" / "california_schools.sqlite"
    database.parent.mkdir(parents=True)
    shutil.copy2(SKILL_SQLITE_DB, database)
    skills = home / "skills"
    shutil.copytree(skill_source, skills / "report-generator")
    workspace = home / "workspace"
    workspace.mkdir()

    data = yaml.safe_load((CONF_DIR / "agent_llm_skill.yml").read_text(encoding="utf-8"))
    agent = data["agent"]
    agent.update(home=str(home), project_root=str(workspace), project_name="nightly_skill_execution")
    agent["services"]["datasources"]["california_schools"]["uri"] = str(database)
    agent["skills"]["directories"] = [str(skills)]
    agent["storage"]["base_path"] = str(home / "data")
    tmp_cfg = tmp_dir / "agent_llm_skill.yml"
    tmp_cfg.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    return load_agent_config(
        config=str(tmp_cfg),
        datasource="california_schools",
        home=str(home),
        project_root=str(workspace),
        project_name="nightly_skill_execution",
        reload=True,
        force=True,
        yes=True,
    )


# ── CLI shared fixtures ──


@pytest.fixture
def mock_args():
    """Provides default mock arguments for initializing DatusCLI."""
    return Namespace(
        history_file="~/.datus/reference_sql",
        debug=False,
        datasource="bird_school",
        database="california_schools",
        config=str(CONF_DIR / "agent.yml"),
        storage_path="tests/data",
    )


def wait_for_agent(cli, timeout=120):
    """Wait for agent to be ready with timeout."""
    start_time = time.time()
    while not cli.agent_ready:
        if time.time() - start_time > timeout:
            pytest.fail("Agent initialization timed out.")
        time.sleep(0.5)


# ── Sub-agent cleanup fixtures ──

NIGHTLY_SUB_AGENT_NAMES = ["nightly_test", "nightly_n7_test"]


@pytest.fixture
def nightly_agent_config(tmp_path) -> AgentConfig:
    """Load acceptance config for nightly sub-agent tests.

    Function-scoped with deepcopy of agentic_nodes to prevent test mutations
    from leaking into the configuration_manager cache. The SQLite benchmark
    datasource is also function-scoped so adapters that create support tables
    cannot mutate the shared ``~/benchmark`` fixture.
    """
    from tests.conftest import isolate_bird_sqlite_databases, load_acceptance_config

    config = load_acceptance_config(datasource="bird_school")
    isolate_bird_sqlite_databases(config, tmp_path, ("california_schools",))
    config.rag_base_path = "tests/data"
    config.agentic_nodes = copy.deepcopy(config.agentic_nodes)
    return config


@pytest.fixture
def cleanup_sub_agent_data(nightly_agent_config):
    """Clean up sub-agent artifacts before and after each test, even on failure.

    Bootstrap tests write LanceDB indexes and other artifacts under
    ``{rag_base_path}/sub_agents/{name}/``. This fixture ensures stale data
    from interrupted runs is removed before the test starts, and cleaned up
    after each test run.
    """

    # Confine deletions to the test data tree so a misconfigured/empty
    # rag_base_path can never resolve rmtree onto real user data.
    safe_base = (TESTS_ROOT / "data").resolve()

    def _cleanup():
        for name in NIGHTLY_SUB_AGENT_NAMES:
            sub_agent_dir = (Path(nightly_agent_config.rag_base_path) / "sub_agents" / name).resolve()
            if safe_base not in sub_agent_dir.parents:
                pytest.fail(f"Refusing to rmtree outside test data tree: {sub_agent_dir}")
            if sub_agent_dir.exists():
                # safe: dir is asserted under TESTS_ROOT/data above
                shutil.rmtree(sub_agent_dir, ignore_errors=True)  # audit-noqa: rmtree_outside_tmp

    _cleanup()
    yield
    _cleanup()
