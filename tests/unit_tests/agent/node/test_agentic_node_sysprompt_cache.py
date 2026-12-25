# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Unit tests for the per-session system-prompt snapshot cache.

Covers:
- ``_get_session_system_prompt``: build-once / replay-verbatim across turns and
  node instances, rebuild on a meta change (model switch), no caching without a
  session id.
- ``_system_prompt_snapshot_meta``: identity keys include the resolved datasource/database/schema, prompt template,
  response language and bound database skill, while excluding the date/profile.
- ``_build_datasource_reminder``: live per-turn datasource + dialect line for
  the user-message ``<system_reminder>`` envelope; never mentions the
  permission profile.
- ``_inject_runtime_context``: renders date-only shared runtime context
  WITHOUT requiring a DB tool.
- ``_inject_datasource_runtime_context``: renders the datasource catalog
  only for DB-tool-capable nodes and WITHOUT the current
  datasource selection.
- Template hygiene: the active node templates no longer inline the per-turn
  volatile variables.

A lightweight fake node bypasses the heavy ``AgenticNode.__init__`` and wires a
real :class:`SessionManager` over ``tmp_path`` — no LLM, no network.
"""

from __future__ import annotations

import copy
import hashlib
import os
import re
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest

from datus.agent.node.agentic_node import AgenticNode
from datus.models.session_manager import SessionManager
from datus.tools.db_tools import ConnectorRegistry
from datus.tools.db_tools.config import DuckDBConfig, SQLiteConfig
from datus.tools.func_tool.database import DBFuncTool
from datus.tools.func_tool.filesystem_tools import FilesystemFuncTool
from datus.tools.func_tool.fs_path_policy import PathAllowlist
from datus.tools.skill_tools.skill_config import SkillConfig
from datus.tools.skill_tools.skill_manager import SkillManager
from datus.utils.constants import DBType
from datus.utils.exceptions import DatusException, ErrorCode

TEMPLATE_DIR = Path(__file__).resolve().parents[4] / "datus" / "prompts" / "prompt_templates"
ACTIVE_TEMPLATES = [
    "chat_system_1.2.j2",
    "chat_system_1.3.j2",
    "gen_sql_system_1.2.j2",
    "explore_system_1.0.j2",
    "ask_metrics_system_1.0.j2",
]
# Deliverable templates never inlined the datasource selection; they are held
# to the same no-volatile-variables bar but don't point to <system_reminder>.
DELIVERABLE_TEMPLATES = [
    "gen_visual_report_system_1.0.j2",
    "gen_table_system_1.0.j2",
    "gen_job_system_1.0.j2",
]


def _agent_config(*, current_datasource=None, services=None, model="gpt-4.1", language=None):
    return SimpleNamespace(
        prompt_version="1.2",
        language=language,
        current_datasource=current_datasource,
        services=services,
        active_model=lambda: SimpleNamespace(type="openai", model=model),
    )


class _SnapshotNode(AgenticNode):
    """Minimal node exposing the real snapshot/reminder/runtime-context methods."""

    def __init__(self, session_manager: SessionManager, agent_config, *, db_func_tool=None, node_config=None):
        self.session_id = "chat_session_x"
        self._session_manager = session_manager
        self.agent_config = agent_config
        # Real nodes get this from ``AgenticNode.__init__``, which this fake
        # skips; the snapshot identity reads it to resolve the template name.
        self.node_config = node_config if node_config is not None else {}
        self.db_func_tool = db_func_tool
        self.build_count = 0
        self.lazy_mount_count = 0
        self.tools = []
        self.skill_func_tool = None
        self.bash_tool = None
        self.memory_func_tool = None
        self._is_subagent = True
        self._node_model_name = None

    def _ensure_lazy_tools_mounted(self) -> None:
        self.lazy_mount_count += 1
        super()._ensure_lazy_tools_mounted()

    def get_node_name(self) -> str:
        return "chat"

    def _resolve_workspace_root(self) -> str:
        return "/tmp/ws"

    def _get_system_prompt(
        self,
        prompt_version: Optional[str] = None,
        template_context: Optional[dict] = None,
    ) -> str:
        # Each rebuild is observable and uniquely tagged so replay vs rebuild
        # is unambiguous in assertions.
        self.build_count += 1
        return f"SYS#{self.build_count}"


@pytest.fixture
def session_manager(tmp_path):
    manager = SessionManager(session_dir=str(tmp_path))
    yield manager
    manager.close_all_sessions()


class _CatalogSnapshotNode(_SnapshotNode):
    def _get_system_prompt(self, prompt_version=None, template_context=None):
        return self._inject_datasource_runtime_context(super()._get_system_prompt(prompt_version, template_context))


class _FinalizedSnapshotNode(_SnapshotNode):
    def _get_system_prompt(self, prompt_version=None, template_context=None):
        base = super()._get_system_prompt(prompt_version, template_context)
        return self._finalize_system_prompt(base)


@pytest.mark.asyncio
async def test_host_instructions_follow_the_session_at_the_model_boundary(real_agent_config, mock_llm_create):
    from datus.agent.node.node_factory import create_interactive_node, create_node_input

    async def send(session_id, message, host="", instructions=""):
        node = create_interactive_node(None, real_agent_config, session_id=session_id)
        try:
            if host:
                node.set_host_instructions(host, instructions)
            node.input = create_node_input(message, node)
            async for _ in node.execute_stream():
                pass
            call = mock_llm_create.call_history[-1]
            assert message in call["prompt"]
            assert "host-only" not in call["prompt"]
            return call["instruction"]
        finally:
            await node.aclose()

    first = await send("host_session_1", "Explain the workflow", "app", "host-only v1")
    base = await send("host_session_1", "Resume without a host")
    assert first == base + "\n\nhost-only v1"
    assert await send("host_session_1", "Short question", "app", "host-only v2") == first
    assert await send("host_session_1", "Other host", "second", "host-only v2") == base
    second = await send("host_session_2", "New conversation", "app", "host-only v2")
    second_base = await send("host_session_2", "Resume without a host")
    assert second == second_base + "\n\nhost-only v2"


class TestGetSessionSystemPrompt:
    @pytest.mark.asyncio
    async def test_failed_first_snapshot_keeps_both_turns_plain(self, session_manager, tmp_path):
        node = _SnapshotNode(session_manager, _agent_config())
        node.set_host_instructions("app", "uncommitted")
        blocked = tmp_path / f"{node.session_id}.sysprompt.json.tmp"
        blocked.mkdir()
        first = node._get_session_system_prompt()
        blocked.rmdir()

        session = session_manager.create_session(node.session_id)
        await session.add_items([{"role": "user", "content": "first turn"}])
        resumed = _SnapshotNode(session_manager, _agent_config())
        resumed.set_host_instructions("app", "replacement")
        assert first == resumed._get_session_system_prompt() == "SYS#1"
        assert "host_instructions" not in session_manager.load_system_prompt_snapshot(node.session_id)

    @pytest.mark.parametrize("failure", ["temporary", "replace"])
    def test_compaction_write_failure_discards_stale_prompt_and_preserves_binding(
        self, session_manager, tmp_path, monkeypatch, failure
    ):
        node = _SnapshotNode(session_manager, _agent_config())
        node.set_host_instructions("app", "original")
        assert node._get_session_system_prompt() == "SYS#1\n\noriginal"
        node.set_host_instructions("app", "replacement")
        blocked = tmp_path / f"{node.session_id}.sysprompt.json.tmp"

        def deny_replace(src, dst):
            raise PermissionError(dst)

        with monkeypatch.context() as patch:
            if failure == "temporary":
                blocked.mkdir()
            else:
                patch.setattr(os, "replace", deny_replace)
            session_manager.invalidate_system_prompt_snapshot(node.session_id)

        if failure == "temporary":
            blocked.rmdir()
        assert node._get_session_system_prompt() == "SYS#2\n\noriginal"
        cli = _SnapshotNode(session_manager, _agent_config())
        assert cli._get_session_system_prompt() == "SYS#2"

    def test_failed_prompt_refresh_keeps_existing_binding(self, session_manager, tmp_path):
        node = _SnapshotNode(session_manager, _agent_config())
        node.set_host_instructions("app", "original")
        node._get_session_system_prompt()
        node.set_host_instructions("app", "replacement")
        (tmp_path / f"{node.session_id}.sysprompt.json.tmp").mkdir()
        assert node._get_session_system_prompt(prompt_version="2.0") == "SYS#2\n\noriginal"
        assert session_manager.load_system_prompt_snapshot(node.session_id)["host_instructions"]["text"] == "original"

    def test_transient_read_failure_does_not_replace_a_binding(self, session_manager, monkeypatch):
        node = _SnapshotNode(session_manager, _agent_config())
        node.set_host_instructions("app", "original")
        original = node._get_session_system_prompt()
        node.set_host_instructions("app", "replacement")

        def deny_read(path, mode, **kwargs):
            if mode == "r":
                raise PermissionError(path)
            return open(path, mode, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr("datus.models.session_manager.open", deny_read, raising=False)
            assert node._get_session_system_prompt() == "SYS#2"
        assert node._get_session_system_prompt() == original

    def test_existing_snapshot_does_not_adopt_new_instructions(self, session_manager):
        node = _SnapshotNode(session_manager, _agent_config())
        original = node._get_session_system_prompt()
        node.set_host_instructions("app", "new")
        assert node._get_session_system_prompt() == original
        assert node._get_session_system_prompt(prompt_version="2.0") == "SYS#2"

    @pytest.mark.asyncio
    async def test_history_without_a_snapshot_keeps_plain_prompt(self, session_manager):
        node = _SnapshotNode(session_manager, _agent_config())
        session = session_manager.create_session(node.session_id)
        await session.add_items([{"role": "user", "content": "existing message"}])
        node.set_host_instructions("app", "new")
        assert node._get_session_system_prompt() == "SYS#1"

    def test_host_binding_survives_rebuild_and_major_compaction_but_not_clear(self, session_manager):
        node = _SnapshotNode(session_manager, _agent_config())
        node.set_host_instructions("app", "pinned")
        assert node._get_session_system_prompt() == "SYS#1\n\npinned"
        node.set_host_instructions("app", "replacement")
        assert node._get_session_system_prompt(prompt_version="2.0") == "SYS#2\n\npinned"
        session_manager.invalidate_system_prompt_snapshot(node.session_id)
        assert node._get_session_system_prompt() == "SYS#3\n\npinned"
        session_manager.delete_system_prompt_snapshot(node.session_id)
        assert node._get_session_system_prompt() == "SYS#4\n\nreplacement"

    def test_filesystem_context_rebuilds_after_root_grant_and_client_changes(
        self, session_manager, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        project = tmp_path / "published" / "project"
        root = tmp_path / "work"
        second_root = tmp_path / "work-next"
        archive = tmp_path / "sessions" / "current" / "data"
        config = _agent_config()
        config.project_root = str(project)
        config._client_source = "web"
        node = _FinalizedSnapshotNode(session_manager, config)
        grants = PathAllowlist.from_dict({"allow_read": [str(project.parent)]})
        config.filesystem_allowlist = grants

        def mount(work_root, allowlist):
            files = FilesystemFuncTool(
                root_path=str(work_root), session_data_dir=str(archive), path_allowlist=allowlist, strict=True
            )
            node.filesystem_func_tool = files
            node.tools = [tool for tool in files.available_tools() if tool.name == "grep"]

        mount(root, grants)
        before = node._get_session_system_prompt()
        assert f"Project resources (read-only): `{project}`" in before
        assert f"Current session archive (read-only): `{archive}`" in before
        assert "Use `grep` to read" in before
        assert "writable" not in before
        assert node._get_session_system_prompt() == before

        mount(second_root, grants)
        switched = node._get_session_system_prompt()
        assert f"`{second_root}`" in switched
        assert f"`{root}`" not in switched

        mount(second_root, PathAllowlist())
        revoked = node._get_session_system_prompt()
        assert str(project.parent) not in revoked
        assert str(archive) in revoked

        config._client_source = "vscode"
        vscode = node._get_session_system_prompt()
        assert "Working directory (`.`)" in vscode
        assert str(tmp_path) not in vscode
        assert node._get_session_system_prompt() == vscode
        assert node.build_count == 4

    def test_first_turn_builds_and_persists(self, session_manager):
        node = _SnapshotNode(session_manager, _agent_config())
        prompt = node._get_session_system_prompt(prompt_version="1.2")
        assert prompt == "SYS#1"
        assert node.build_count == 1
        # Snapshot file now persists the exact prompt for replay.
        snapshot = session_manager.load_system_prompt_snapshot(node.session_id)
        assert snapshot["prompt"] == "SYS#1"
        assert snapshot["model_name"] == "openai:gpt-4.1"

    def test_second_turn_replays_verbatim(self, session_manager):
        node = _SnapshotNode(session_manager, _agent_config())
        first = node._get_session_system_prompt(prompt_version="1.2")
        second = node._get_session_system_prompt(prompt_version="1.2")
        assert first == second == "SYS#1"
        # The expensive builder ran exactly once across both turns.
        assert node.build_count == 1

    @pytest.mark.parametrize("missing_key", ["memory_byte_limits", "memory_template_sha256", "tool_context_sha256"])
    def test_snapshot_without_current_identity_rebuilds_once(self, session_manager, missing_key):
        node = _SnapshotNode(session_manager, _agent_config())
        node._get_session_system_prompt("1.2")
        legacy_meta = session_manager.load_system_prompt_snapshot(node.session_id)
        legacy_meta.pop("prompt")
        legacy_meta.pop(missing_key)
        node = _SnapshotNode(session_manager, _agent_config())
        session_manager.save_system_prompt_snapshot(node.session_id, "Legacy prompt", legacy_meta)

        assert node._get_session_system_prompt("1.2") == "SYS#1"
        assert node._get_session_system_prompt("1.2") == "SYS#1"
        assert node.build_count == 1

    def test_memory_template_change_refreshes_resumed_session(self, session_manager, monkeypatch, tmp_path):
        """The memory section is rendered outside the system template's include graph."""
        from datus.prompts import prompt_manager as prompt_manager_module

        user_templates = tmp_path / "user_templates"
        user_templates.mkdir()
        monkeypatch.setattr(
            prompt_manager_module.PromptManager, "user_templates_dir", property(lambda self: user_templates)
        )
        monkeypatch.setattr(
            prompt_manager_module, "get_prompt_manager", lambda **_kwargs: prompt_manager_module.PromptManager()
        )
        node = _SnapshotNode(session_manager, _agent_config())
        assert node._get_session_system_prompt("1.2") == "SYS#1"
        assert node._get_session_system_prompt("1.2") == "SYS#1"

        builtin = TEMPLATE_DIR / "memory_context_1.0.j2"
        (user_templates / "memory_context_1.0.j2").write_text(
            builtin.read_text(encoding="utf-8") + "\nUpdated memory guidance.\n", encoding="utf-8"
        )

        assert node._get_session_system_prompt("1.2") == "SYS#2"
        assert node._get_session_system_prompt("1.2") == "SYS#2"

    def test_broken_memory_template_override_does_not_fail_the_turn(self, session_manager, monkeypatch, tmp_path):
        from datus.prompts import prompt_manager as prompt_manager_module

        user_templates = tmp_path / "user_templates"
        user_templates.mkdir()
        monkeypatch.setattr(
            prompt_manager_module.PromptManager, "user_templates_dir", property(lambda self: user_templates)
        )
        monkeypatch.setattr(
            prompt_manager_module, "get_prompt_manager", lambda **_kwargs: prompt_manager_module.PromptManager()
        )
        node = _SnapshotNode(session_manager, _agent_config())
        healthy = node._system_prompt_snapshot_meta("1.2")
        (user_templates / "memory_context_1.0.j2").write_text("{% if has_memory %}unclosed", encoding="utf-8")

        meta = node._system_prompt_snapshot_meta("1.2")

        assert meta["memory_template_sha256"] == ""
        assert meta["prompt_template_sha256"] == healthy["prompt_template_sha256"] != ""
        assert node._get_session_system_prompt("1.2") == "SYS#1"

    def test_collaboration_guidance_change_refreshes_resumed_session(self, session_manager, monkeypatch):
        from datus.prompts import collaboration_contract

        node = _SnapshotNode(session_manager, _agent_config())
        assert node._get_session_system_prompt(prompt_version="1.2") == "SYS#1"
        monkeypatch.setattr(
            collaboration_contract,
            "COLLABORATION_CONTRACT",
            collaboration_contract.COLLABORATION_CONTRACT + "\nUpdated continuation guidance.",
        )

        assert node._get_session_system_prompt(prompt_version="1.2") == "SYS#2"
        resumed = _SnapshotNode(session_manager, _agent_config())
        assert resumed._get_session_system_prompt(prompt_version="1.2") == "SYS#2"
        assert resumed.build_count == 0

    def test_new_node_instance_replays_snapshot(self, session_manager):
        """API per-request nodes and /resume reuse the snapshot of the session."""
        node1 = _SnapshotNode(session_manager, _agent_config())
        first = node1._get_session_system_prompt(prompt_version="1.2")

        node2 = _SnapshotNode(session_manager, _agent_config())
        node2.session_id = node1.session_id
        second = node2._get_session_system_prompt(prompt_version="1.2")

        assert second == first == "SYS#1"
        assert node2.build_count == 0

    def test_model_switch_rebuilds(self, session_manager):
        node = _SnapshotNode(session_manager, _agent_config(model="gpt-4.1"))
        first = node._get_session_system_prompt(prompt_version="1.2")
        assert first == "SYS#1"
        # Switch model → meta mismatch → rebuild and overwrite.
        node.agent_config = _agent_config(model="gpt-5")
        second = node._get_session_system_prompt(prompt_version="1.2")
        assert second == "SYS#2"
        assert node.build_count == 2
        # The overwritten snapshot now replays for the new model.
        assert node._get_session_system_prompt(prompt_version="1.2") == "SYS#2"
        assert node.build_count == 2

    def test_prompt_version_change_rebuilds(self, session_manager):
        node = _SnapshotNode(session_manager, _agent_config())
        assert node._get_session_system_prompt(prompt_version="1.2") == "SYS#1"
        assert node._get_session_system_prompt(prompt_version="1.3") == "SYS#2"

    def test_no_session_id_skips_cache(self, session_manager, tmp_path):
        node = _SnapshotNode(session_manager, _agent_config())
        node.session_id = ""
        node._get_session_system_prompt(prompt_version="1.2")
        node._get_session_system_prompt(prompt_version="1.2")
        # Without a session id there is no snapshot to replay → always rebuilds,
        # and nothing is written to disk.
        assert node.build_count == 2
        assert list(tmp_path.glob("*.sysprompt.json")) == []

    def test_datasource_switch_rebuilds(self, session_manager):
        """Target-specific prompts must not survive a datasource change."""
        node = _SnapshotNode(session_manager, _agent_config(current_datasource="main"))
        node._get_session_system_prompt(prompt_version="1.2")
        node.agent_config = _agent_config(current_datasource="dev")
        node._get_session_system_prompt(prompt_version="1.2")
        assert node.build_count == 2

    @pytest.mark.parametrize("change", ["add", "remove", "rename", "dialect"])
    def test_catalog_change_rebuilds_prompt_in_the_existing_session(self, session_manager, change):
        before = SimpleNamespace(
            datasources={"main": SimpleNamespace(type="mysql"), "secondary": SimpleNamespace(type="duckdb")}
        )
        first = _CatalogSnapshotNode(
            session_manager, _agent_config(current_datasource="main", services=before), db_func_tool=object()
        )
        original_prompt = first._get_session_system_prompt(prompt_version="1.2")
        assert "secondary (duckdb)" in original_prompt

        after = copy.deepcopy(before)
        if change == "add":
            after.datasources["warehouse"] = SimpleNamespace(type="starrocks")
        elif change == "remove":
            after.datasources.pop("secondary")
        elif change == "rename":
            after.datasources["renamed"] = after.datasources.pop("secondary")
        else:
            after.datasources["secondary"].type = "starrocks"
        next_turn = _CatalogSnapshotNode(
            session_manager, _agent_config(current_datasource="main", services=after), db_func_tool=object()
        )
        updated_prompt = next_turn._get_session_system_prompt(prompt_version="1.2")

        assert next_turn.build_count == 1
        assert updated_prompt != original_prompt
        for name, config in after.datasources.items():
            assert f"{name} ({config.type})" in updated_prompt
        assert next_turn._get_session_system_prompt(prompt_version="1.2") == updated_prompt
        assert next_turn.build_count == 1
        assert first.agent_config.services.datasources["secondary"].type == "duckdb"

    def test_catalog_reordering_preserves_the_prompt_snapshot(self, session_manager):
        services = SimpleNamespace(
            datasources={"main": SimpleNamespace(type="mysql"), "secondary": SimpleNamespace(type="duckdb")}
        )
        first = _CatalogSnapshotNode(
            session_manager, _agent_config(current_datasource="main", services=services), db_func_tool=object()
        )
        original_prompt = first._get_session_system_prompt(prompt_version="1.2")
        reordered = SimpleNamespace(datasources=dict(reversed(list(services.datasources.items()))))
        next_turn = _CatalogSnapshotNode(
            session_manager, _agent_config(current_datasource="main", services=reordered), db_func_tool=object()
        )

        assert next_turn._get_session_system_prompt(prompt_version="1.2") == original_prompt
        assert next_turn.build_count == 0

    def test_snapshot_hit_keeps_the_prepared_tool_list(self, session_manager):
        node = _SnapshotNode(session_manager, _agent_config())
        node._prepare_turn_tools()
        original = node._get_session_system_prompt(prompt_version="1.2")

        resumed = _SnapshotNode(session_manager, _agent_config())
        resumed._prepare_turn_tools()
        tools = resumed.tools
        assert resumed._get_session_system_prompt(prompt_version="1.2") == original
        assert resumed.build_count == 0
        assert resumed.lazy_mount_count == 1
        assert resumed.tools is tools

    def test_language_switch_rebuilds(self, session_manager):
        """``language`` is a per-request Chat API field: a user switching the UI
        language mid-session must not keep replaying the old directive."""
        node = _SnapshotNode(session_manager, _agent_config(language="en"))
        assert node._get_session_system_prompt(prompt_version="1.2") == "SYS#1"
        node.agent_config = _agent_config(language="zh-CN")
        assert node._get_session_system_prompt(prompt_version="1.2") == "SYS#2"
        # The rebuilt snapshot replays for the new language.
        assert node._get_session_system_prompt(prompt_version="1.2") == "SYS#2"
        assert node.build_count == 2

    def test_same_language_replays(self, session_manager):
        """The common case — every request carries the same code — stays a hit."""
        node = _SnapshotNode(session_manager, _agent_config(language="zh-CN"))
        node._get_session_system_prompt(prompt_version="1.2")
        node.agent_config = _agent_config(language="zh-CN")
        node._get_session_system_prompt(prompt_version="1.2")
        assert node.build_count == 1

    def test_node_model_override_switch_rebuilds(self, session_manager):
        """A node-level model override change must invalidate the snapshot."""
        node = _SnapshotNode(session_manager, _agent_config())
        node._node_model_name = "gpt-5-mini"
        assert node._get_session_system_prompt(prompt_version="1.2") == "SYS#1"
        node._node_model_name = "gpt-5"
        assert node._get_session_system_prompt(prompt_version="1.2") == "SYS#2"
        assert node.build_count == 2


class _DialectSnapshotNode(_SnapshotNode):
    """Exercise real skill injection through the existing snapshot test node."""

    REQUIRED_SKILLS = "snapshot-guide"

    def __init__(self, session_manager, agent_config, skill_manager, *, db_func_tool=None):
        super().__init__(session_manager, agent_config, db_func_tool=db_func_tool)
        self.skill_manager = skill_manager

    def _get_system_prompt(self, prompt_version=None, template_context=None):
        prompt = super()._get_system_prompt(prompt_version, template_context)
        return self._inject_required_skills(prompt)


@pytest.fixture
def snapshot_skills(tmp_path):
    skills_dir = tmp_path / "snapshot_skills"
    for name in ("snapshot-guide", "db-sqlite-sql", "db-duckdb-sql", "db-mssql-sql", "db-postgresql-sql"):
        skill_dir = skills_dir / name
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {name} rules\n---\n\nInstructions for {name}.\n"
        )
    return SkillManager(config=SkillConfig(directories=[str(skills_dir)]))


@pytest.fixture
def snapshot_db_tools(tmp_path):
    connectors = {
        "sqlite_a": ConnectorRegistry.create_connector(DBType.SQLITE, SQLiteConfig(db_path=str(tmp_path / "a.sqlite"))),
        "sqlite_b": ConnectorRegistry.create_connector(DBType.SQLITE, SQLiteConfig(db_path=str(tmp_path / "b.sqlite"))),
        "duckdb": ConnectorRegistry.create_connector(
            DBType.DUCKDB, DuckDBConfig(db_path=str(tmp_path / "c.duckdb"), enable_external_access=False)
        ),
    }
    tools = {name: DBFuncTool(connector) for name, connector in connectors.items()}
    yield tools
    for connector in connectors.values():
        connector.close()


class TestBoundDatabaseSkillSnapshot:
    def test_skill_announcement_rebuilds_when_loader_is_denied(self, session_manager, snapshot_skills):
        from datus.tools.permission.permission_config import PermissionConfig, PermissionRule
        from datus.tools.permission.permission_manager import PermissionManager
        from datus.tools.registry.tool_registry import ToolRegistry
        from datus.tools.skill_tools.skill_func_tool import SkillFuncTool

        config = _agent_config()
        config.restrict_tool_visibility = True

        def make_node(permission):
            manager = PermissionManager(
                PermissionConfig(rules=[PermissionRule(tool="skills", pattern="snapshot-guide", permission=permission)])
            )
            node = _FinalizedSnapshotNode(session_manager, config, node_config={"skills": "snapshot-guide"})
            node.permission_manager = manager
            node.tool_registry = ToolRegistry()
            node.skill_manager = SkillManager(config=snapshot_skills.config, permission_manager=manager)
            node.skill_func_tool = SkillFuncTool(manager=node.skill_manager, node_name="chat")
            node.tools = []
            return node

        allowed = make_node("allow")
        mounted = allowed.tools
        original = tuple(mounted)
        allowed._system_prompt_snapshot_meta(None)
        assert allowed.tools is mounted
        assert tuple(allowed.tools) == original
        assert allowed.tool_registry.to_dict() == {}
        no_manager = make_node("allow")
        no_manager.permission_manager = None
        assert no_manager._visible_tool_names() == set()
        no_manager._system_prompt_snapshot_meta(None)
        allowed._prepare_turn_tools()
        assert '<skill name="snapshot-guide">' in allowed._get_session_system_prompt()
        denied = make_node("deny")
        denied._prepare_turn_tools()
        assert "<available_skills>" not in denied._get_session_system_prompt()
        assert all(tool.name != "load_skill" for tool in denied.tools)

    def test_first_prompt_keeps_loaded_dialect_bundle_out_of_filesystem_context(
        self, session_manager, snapshot_skills, snapshot_db_tools, tmp_path
    ):
        from datus.tools.skill_tools.skill_func_tool import SkillFuncTool

        config = _agent_config()
        config.filesystem_strict = True
        unwanted = tmp_path / "external"
        config.filesystem_allowlist = PathAllowlist(write=(unwanted,))
        node = _FinalizedSnapshotNode(session_manager, config, db_func_tool=snapshot_db_tools["sqlite_a"])
        node.skill_manager = snapshot_skills
        node.skill_func_tool = SkillFuncTool(manager=node.skill_manager, node_name="chat")
        node.filesystem_func_tool = node._make_filesystem_tool(
            root_path=str(tmp_path / "workspace"), path_allowlist=PathAllowlist()
        )
        node.tools = [tool for tool in node.filesystem_func_tool.available_tools() if tool.name == "read_file"]
        bundle = snapshot_skills.get_skill("db-sqlite-sql").location.resolve()
        reference = bundle / "reference.md"
        reference.write_text("Dialect reference")

        prompt = node._get_session_system_prompt()
        assert '<required_skill name="db-sqlite-sql">' in prompt
        filesystem_context = prompt.split("Filesystem context:", 1)[1].split("\n\n", 1)[0]
        assert str(bundle) not in filesystem_context
        assert str(unwanted) not in filesystem_context
        result = node.filesystem_func_tool.read_file(str(reference))
        assert result.success == 1, result.error
        assert "Dialect reference" in str(result.result)
        assert node.filesystem_func_tool.write_file(str(unwanted / "blocked.txt"), "blocked").success == 0

    def test_legacy_tool_uses_bound_connector_alias(self, session_manager, snapshot_skills):
        from unittest.mock import MagicMock

        tool = MagicMock()
        tool.connector.get_type.return_value = "sqlserver"
        node = _DialectSnapshotNode(session_manager, _agent_config(), snapshot_skills, db_func_tool=tool)
        assert node._get_database_skill_candidates() == ["db-mssql-sql"]
        assert "Instructions for db-mssql-sql" in node._get_session_system_prompt("1.2")

    def test_scoped_dialects_and_reference_access_on_snapshot_replay(
        self, session_manager, snapshot_skills, snapshot_db_tools, tmp_path, monkeypatch
    ):
        from unittest.mock import Mock, patch

        from datus.configuration.agent_config import DbConfig
        from datus.schemas.agent_models import SubAgentConfig
        from datus.tools.db_tools.db_manager import DBManager
        from datus.tools.func_tool.filesystem_tools import FilesystemFuncTool

        configs = {
            name: DbConfig(type=dialect)
            for name, dialect in (
                ("other", "mssql"),
                ("sales", "postgres"),
                ("local_files", "duckdb"),
                ("main", "sqlite"),
                ("archive", "postgresql"),
            )
        }
        cfg = _agent_config(current_datasource="other", services=SimpleNamespace(datasources=configs))
        cfg.current_db_configs = lambda: {**configs, "sales": {"type": "postgres"}}
        cfg.sub_agent_config = lambda _: SubAgentConfig(
            scoped_context={
                "datasource": "main",
                "tables_by_datasource": {k: "orders" for k in configs if k != "other"},
            }
        )
        connector = snapshot_db_tools["sqlite_a"].connector
        manager = Mock(spec=DBManager)
        manager.get_conn.return_value = connector
        with patch("datus.tools.func_tool.database.SchemaWithValueRAG"):
            tool = DBFuncTool(manager, agent_config=cfg, sub_agent_name="chat")
        manager.reset_mock()
        monkeypatch.setattr(connector, "connect", Mock(side_effect=AssertionError("unexpected connect")))
        node = _DialectSnapshotNode(session_manager, cfg, snapshot_skills, db_func_tool=tool)
        names = ["db-sqlite-sql", "db-duckdb-sql", "db-postgresql-sql"]
        assert node._get_database_skill_candidates() == names
        prompt = node._get_session_system_prompt("1.2")
        assert re.findall(r'<required_skill name="([^"]+)">', prompt) == ["snapshot-guide", *names]
        snapshot = session_manager.load_system_prompt_snapshot(node.session_id)
        assert snapshot["database_skill"] == ",".join(names)
        assert snapshot["injected_skills_sha256"] == hashlib.sha256(prompt.split("\n\n", 1)[1].encode()).hexdigest()

        fresh_manager = SkillManager(config=snapshot_skills.config)
        resumed = _DialectSnapshotNode(session_manager, cfg, fresh_manager, db_func_tool=tool)
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        filesystem = FilesystemFuncTool(
            root_path=str(workspace), strict=True, path_allowlist_provider=resumed._with_loaded_skill_roots
        )
        outside = tmp_path / "outside.md"
        outside.write_text("private")
        assert resumed._get_session_system_prompt("1.2") == prompt
        assert resumed.build_count == 0
        for name in names:
            references = fresh_manager.get_skill(name).location / "references"
            references.mkdir()
            reference = references / "syntax.md"
            reference.write_text(name)
            escape = references / "escape.md"
            escape.symlink_to(outside)
            assert filesystem.read_file(str(reference)).result == name
            assert not filesystem.write_file(str(reference), "changed").success
            assert not filesystem.read_file(str(escape)).success
        assert manager.mock_calls == []
        connector.connect.assert_not_called()

    def test_same_named_skill_update_rebuilds_with_current_body(
        self, session_manager, snapshot_skills, snapshot_db_tools
    ):
        node = _DialectSnapshotNode(
            session_manager, _agent_config(), snapshot_skills, db_func_tool=snapshot_db_tools["sqlite_a"]
        )
        first = node._get_session_system_prompt("1.2")
        skill = snapshot_skills.get_skill("db-sqlite-sql")
        path = skill.location / "SKILL.md"
        path.write_text(path.read_text().replace("Instructions", "Updated rules"))
        second = node._get_session_system_prompt("1.2")
        assert second != first and "Updated rules for db-sqlite-sql" in second
        assert node.build_count == 2
        assert node._get_session_system_prompt("1.2") == second
        assert node.build_count == 2

    @pytest.mark.parametrize(
        ("before", "after"),
        [("sqlite_a", "duckdb"), ("duckdb", "sqlite_a"), ("sqlite_a", None), (None, "sqlite_a")],
    )
    def test_bound_skill_change_rebuilds_snapshot(
        self, session_manager, snapshot_skills, snapshot_db_tools, before, after
    ):
        cfg = _agent_config(current_datasource="sqlite_a")
        first_node = _DialectSnapshotNode(
            session_manager, cfg, snapshot_skills, db_func_tool=snapshot_db_tools.get(before)
        )
        first = first_node._get_session_system_prompt("1.2")
        # The API creates a fresh node for each request. Keep the config selection
        # fixed to verify that the actual bound connector determines the identity.
        next_node = _DialectSnapshotNode(
            session_manager, cfg, snapshot_skills, db_func_tool=snapshot_db_tools.get(after)
        )
        second = next_node._get_session_system_prompt("1.2")

        assert next_node.build_count == 1
        assert second != first
        assert '<required_skill name="snapshot-guide">' in second
        if after is None:
            assert '<required_skill name="db-' not in second
        else:
            dialect = snapshot_db_tools[after].connector.get_type().value
            assert f'<required_skill name="db-{dialect}-sql">' in second
            other_dialect = "duckdb" if dialect == "sqlite" else "sqlite"
            assert f'<required_skill name="db-{other_dialect}-sql">' not in second
        snapshot = session_manager.load_system_prompt_snapshot(next_node.session_id)
        assert snapshot["prompt"] == second
        assert next_node._get_session_system_prompt("1.2") == second
        assert next_node.build_count == 1

    def test_same_dialect_across_datasources_rebuilds_snapshot(
        self, session_manager, snapshot_skills, snapshot_db_tools
    ):
        first_node = _DialectSnapshotNode(
            session_manager,
            _agent_config(current_datasource="sqlite_a"),
            snapshot_skills,
            db_func_tool=snapshot_db_tools["sqlite_a"],
        )
        first = first_node._get_session_system_prompt("1.2")
        next_node = _DialectSnapshotNode(
            session_manager,
            _agent_config(current_datasource="sqlite_b"),
            snapshot_skills,
            db_func_tool=snapshot_db_tools["sqlite_b"],
        )

        assert next_node._get_session_system_prompt("1.2") == first
        assert next_node.build_count == 1
        assert '<required_skill name="db-sqlite-sql">' in first
        assert '<required_skill name="db-duckdb-sql">' not in first

    def test_without_db_tools_datasource_changes_rebuild_without_dialect_skills(self, session_manager, snapshot_skills):
        services = SimpleNamespace(
            datasources={"sqlite_a": SimpleNamespace(type=DBType.SQLITE), "duckdb": SimpleNamespace(type=DBType.DUCKDB)}
        )
        first_node = _DialectSnapshotNode(
            session_manager, _agent_config(current_datasource="sqlite_a", services=services), snapshot_skills
        )
        first = first_node._get_session_system_prompt("1.2")
        next_node = _DialectSnapshotNode(
            session_manager, _agent_config(current_datasource="duckdb", services=services), snapshot_skills
        )

        assert next_node._get_session_system_prompt("1.2") == first
        assert next_node.build_count == 1
        assert '<required_skill name="db-' not in first
        assert '<required_skill name="snapshot-guide">' in first

    def test_legacy_snapshot_without_bound_skill_identity_rebuilds_once(
        self, session_manager, snapshot_skills, snapshot_db_tools
    ):
        node = _DialectSnapshotNode(
            session_manager, _agent_config(), snapshot_skills, db_func_tool=snapshot_db_tools["sqlite_a"]
        )
        node._get_session_system_prompt("1.2")
        legacy_meta = session_manager.load_system_prompt_snapshot(node.session_id)
        legacy_meta.pop("prompt")
        legacy_meta.pop("database_skill")
        node = _DialectSnapshotNode(
            session_manager, _agent_config(), snapshot_skills, db_func_tool=snapshot_db_tools["sqlite_a"]
        )
        session_manager.save_system_prompt_snapshot(node.session_id, "Legacy prompt", legacy_meta)

        prompt = node._get_session_system_prompt("1.2")

        assert prompt != "Legacy prompt"
        assert '<required_skill name="db-sqlite-sql">' in prompt
        assert node._get_session_system_prompt("1.2") == prompt
        assert node.build_count == 1

    def test_explicit_required_secondary_skill_preserves_fail_fast_and_bypasses_patterns(
        self, session_manager, snapshot_skills
    ):
        from datus.utils.exceptions import DatusException

        class _RequiredSecondaryNode(_DialectSnapshotNode):
            REQUIRED_SKILLS = "db-postgresql-sql"

        class _MissingRequiredSecondaryNode(_DialectSnapshotNode):
            REQUIRED_SKILLS = "db-oracle-sql"

        installed_tool = SimpleNamespace(bound_db_type="sqlite", accessible_db_types=("sqlite", "postgresql"))
        node = _RequiredSecondaryNode(session_manager, _agent_config(), snapshot_skills, db_func_tool=installed_tool)
        node.node_config["skills"] = "db-sqlite-*"
        prompt = node._required_skill_context()
        assert '<required_skill name="db-postgresql-sql">' in prompt
        assert '<required_skill name="db-sqlite-sql">' in prompt

        missing_tool = SimpleNamespace(bound_db_type="sqlite", accessible_db_types=("sqlite", "oracle"))
        missing_node = _MissingRequiredSecondaryNode(
            session_manager, _agent_config(), snapshot_skills, db_func_tool=missing_tool
        )
        missing_node.node_config["skills"] = "db-sqlite-*"
        with pytest.raises(DatusException, match="db-oracle-sql"):
            missing_node._required_skill_context()


class TestSnapshotMeta:
    @pytest.mark.parametrize("explicit,node_version,expected", [(None, "0.9", "0.9"), ("1.1", "0.9", "1.1")])
    def test_meta_uses_node_version_before_agent_version(self, session_manager, explicit, node_version, expected):
        node = _SnapshotNode(session_manager, _agent_config(), node_config={"prompt_version": node_version})
        meta = node._system_prompt_snapshot_meta(explicit)
        assert meta["prompt_version"] == expected

    def test_node_version_change_invalidates_snapshot(self, session_manager):
        node = _SnapshotNode(session_manager, _agent_config(), node_config={"prompt_version": "0.9"})
        assert node._get_session_system_prompt() == "SYS#1"
        node.node_config["prompt_version"] = "1.1"
        assert node._get_session_system_prompt() == "SYS#2"
        assert session_manager.load_system_prompt_snapshot(node.session_id)["prompt_version"] == "1.1"

    def test_meta_is_exactly_the_identity_keys(self, session_manager):
        node = _SnapshotNode(session_manager, _agent_config(current_datasource="main"))
        meta = node._system_prompt_snapshot_meta("1.2")
        assert meta["node_name"] == "chat"
        assert meta["model_name"] == "openai:gpt-4.1"
        assert meta["execution_context"] == '{"datasource":"main"}'

    def test_the_template_is_part_of_the_identity(self, session_manager):
        """``node_name`` does not imply it any more.

        The node name used to decide the template outright, so listing it was
        enough; ``system_prompt`` decides now and can change while the node name
        does not — a sub-agent retyped from chat to ask_metrics is the case.
        """
        retyped = _SnapshotNode(
            session_manager,
            _agent_config(current_datasource="main"),
            node_config={"system_prompt": "ask_metrics"},
        )
        meta = retyped._system_prompt_snapshot_meta("1.2")

        assert meta["node_name"] == "chat"
        assert meta["system_prompt_template"] == "ask_metrics_system"

    def test_a_template_name_that_resolves_to_nothing_falls_back_to_the_node(self, session_manager, monkeypatch):
        """A host may still send an UNSANITIZED sub-agent name as ``system_prompt``.

        The template on disk is named after the SANITIZED one, so any character
        outside [A-Za-z0-9_-] makes the configured name resolve to nothing while
        the node name resolves fine. ``/`` stands in for the whole class here;
        a sub-agent named in Chinese is the case that prompted this.

        The base used to raise here; its two subclasses have always fallen back.
        """
        asked = []

        class _PromptManager:
            def render_template(self, template_name, version=None, **kwargs):
                asked.append(template_name)
                if template_name != "chat_system":
                    raise FileNotFoundError(template_name)
                return "SYS"

        monkeypatch.setattr("datus.agent.node.agentic_node.get_prompt_manager", lambda **_kwargs: _PromptManager())
        node = _SnapshotNode(session_manager, _agent_config(), node_config={"system_prompt": "sales/report"})
        node._finalize_system_prompt = lambda prompt, memory_node_name_override=None: prompt

        assert AgenticNode._get_system_prompt(node) == "SYS"
        assert asked == ["sales/report_system", "chat_system"]

    def test_a_failing_fallback_render_is_still_wrapped(self, session_manager, monkeypatch):
        """The fallback path must produce the same exception type as the main one.

        It runs inside an ``except`` block, and the sibling ``except Exception``
        of the same ``try`` cannot see what is raised there — so a Jinja error on
        the fallback template would otherwise reach the caller raw.
        """

        class _PromptManager:
            def render_template(self, template_name, version=None, **kwargs):
                if template_name != "chat_system":
                    raise FileNotFoundError(template_name)
                raise ValueError("undefined variable in template")

        monkeypatch.setattr("datus.agent.node.agentic_node.get_prompt_manager", lambda **_kwargs: _PromptManager())
        node = _SnapshotNode(session_manager, _agent_config(), node_config={"system_prompt": "missing"})

        with pytest.raises(DatusException) as excinfo:
            AgenticNode._get_system_prompt(node)
        assert excinfo.value.code is ErrorCode.COMMON_CONFIG_ERROR

    def test_the_node_name_is_the_fallback(self, session_manager):
        """Unchanged for the CLI, which names its nodes after the template."""
        node = _SnapshotNode(session_manager, _agent_config())
        assert node._system_prompt_template_name() == "chat_system"

    def test_a_retyped_sub_agent_rebuilds_rather_than_replaying(self, session_manager):
        """The whole point of carrying it: the snapshot must not survive."""
        cfg = _agent_config()
        before = _SnapshotNode(session_manager, cfg)
        assert before._get_session_system_prompt("1.2") == "SYS#1"
        # Same session id, same node name, different template.
        after = _SnapshotNode(session_manager, cfg, node_config={"system_prompt": "ask_metrics"})

        assert after._get_session_system_prompt("1.2") == "SYS#1"
        assert after.build_count == 1, "the stale snapshot was replayed instead of rebuilt"

    def test_chat_refreshes_snapshot_when_indexed_doc_platforms_change(self, real_agent_config, mock_llm_create):
        from datus.agent.node.node_factory import create_interactive_node

        docstore_prefix = (
            Path(real_agent_config.path_manager.data_dir) / f"{real_agent_config.project_name}__docstore__"
        )
        starrocks = Path(f"{docstore_prefix}starrocks")
        snowflake = Path(f"{docstore_prefix}snowflake")
        postgresql = Path(f"{docstore_prefix}postgresql")
        starrocks.mkdir(parents=True)
        snowflake.mkdir()
        node = create_interactive_node(None, real_agent_config, execution_mode="workflow")
        tool_names = node._visible_tool_names()

        before = node._get_session_system_prompt(prompt_version="1.3")
        assert "Indexed documentation platforms: snowflake, starrocks." in before
        assert "target SQL dialect is listed here and its syntax is uncertain" in before

        snowflake.rename(postgresql)
        after = node._get_session_system_prompt(prompt_version="1.3")
        assert node._visible_tool_names() == tool_names
        assert "Indexed documentation platforms: postgresql, starrocks." in after
        assert node.session_manager.load_system_prompt_snapshot(node.session_id)["prompt"] == after

        starrocks.rmdir()
        postgresql.rmdir()
        assert "Indexed documentation platforms:" not in node._get_session_system_prompt(prompt_version="1.3")
        assert node._visible_tool_names() == tool_names

    def test_meta_falls_back_to_agent_config_version(self, session_manager):
        node = _SnapshotNode(session_manager, _agent_config())
        meta = node._system_prompt_snapshot_meta(None)
        assert meta["prompt_version"] == "1.2"

    def test_meta_survives_broken_model_resolution(self, session_manager):
        def boom():
            raise RuntimeError("no model configured")

        cfg = _agent_config()
        cfg.active_model = boom
        node = _SnapshotNode(session_manager, cfg)
        meta = node._system_prompt_snapshot_meta("1.2")
        assert meta["model_name"] == ""

    def test_meta_normalizes_language(self, session_manager):
        """Unset and whitespace-only both collapse to the same identity, so a
        blank per-request override never spuriously invalidates the snapshot."""
        assert _SnapshotNode(session_manager, _agent_config())._system_prompt_snapshot_meta("1.2")["language"] == ""
        node = _SnapshotNode(session_manager, _agent_config(language="  "))
        assert node._system_prompt_snapshot_meta("1.2")["language"] == ""
        node = _SnapshotNode(session_manager, _agent_config(language=" zh-CN "))
        assert node._system_prompt_snapshot_meta("1.2")["language"] == "zh-CN"

    def test_meta_prefers_node_model_override(self, session_manager):
        """``node_config.model`` pins the effective model — it is the identity,
        not the agent-level target."""
        node = _SnapshotNode(session_manager, _agent_config(model="gpt-4.1"))
        node._node_model_name = "gpt-5-mini"
        meta = node._system_prompt_snapshot_meta("1.2")
        assert meta["model_name"] == "node:gpt-5-mini"


class TestDatasourceReminder:
    def test_same_adapter_products_follow_current_datasource(self, session_manager):
        """The default connector must not supply a different target's SQL rules."""

        class Connector:
            def __init__(self, product, database):
                self.product = product
                self.database_name = database

            def get_sql_generation_context(self, database_name=""):
                return {"server_type": self.product}

        connectors = {"warehouse": Connector("hive", "warehouse_db"), "bank": Connector("inceptor", "bidata")}
        routed = []

        def get_conn(datasource, database):
            routed.append((datasource, database))
            return connectors[datasource]

        tool = DBFuncTool.__new__(DBFuncTool)
        tool._db_manager = SimpleNamespace(get_conn=get_conn)
        tool._default_datasource = "warehouse"
        tool._default_database = ""
        tool._primary_connector = connectors["warehouse"]
        tool._connector_cache = OrderedDict()
        tool._connector_cache_size = 4
        services = SimpleNamespace(datasources={name: SimpleNamespace(type="hive") for name in connectors})
        cfg = _agent_config(current_datasource="bank", services=services)
        node = _SnapshotNode(session_manager, cfg, db_func_tool=tool)

        bank = node._build_datasource_reminder()
        assert "Current datasource: bank (dialect: hive, database: bidata, server type: inceptor)" in bank
        cfg.current_datasource = "warehouse"
        warehouse = node._build_datasource_reminder()
        assert "Current datasource: warehouse (dialect: hive, database: warehouse_db, server type: hive)" in warehouse
        assert routed == [("bank", ""), ("warehouse", "")]
        explicit = tool.get_sql_generation_context(datasource="bank", database="other_db")
        assert explicit == {"server_type": "inceptor", "database": "other_db"}
        assert routed[-1] == ("bank", "other_db")

    @pytest.mark.parametrize("hints", [None, "unsupported", {"server_type": ""}])
    def test_optional_context_preserves_datasource_and_database(self, session_manager, hints):
        services = SimpleNamespace(datasources={"main": SimpleNamespace(type="hive")})
        connector = SimpleNamespace(database_name="default", get_sql_generation_context=lambda **_: hints)
        node = _SnapshotNode(
            session_manager,
            _agent_config(current_datasource="main", services=services),
            db_func_tool=SimpleNamespace(connector=connector),
        )
        line = node._build_datasource_reminder()
        assert "Current datasource: main (dialect: hive, database: default)" in line

    def test_context_retains_selected_database_for_bound_datasource(self, session_manager):
        requests = []

        def get_conn(datasource, database):
            requests.append((datasource, database))
            return SimpleNamespace(
                database_name=database, get_sql_generation_context=lambda **_: {"server_type": "inceptor"}
            )

        tool = DBFuncTool.__new__(DBFuncTool)
        tool._db_manager = SimpleNamespace(get_conn=get_conn)
        tool._default_datasource = "bank"
        tool._default_database = "selected_db"
        tool._connector_cache = OrderedDict()
        tool._connector_cache_size = 4
        assert tool.get_sql_generation_context("bank") == {"server_type": "inceptor", "database": "selected_db"}
        assert requests == [("bank", "selected_db")]

        config = SimpleNamespace(type="hive", database="configured_db")
        cfg = _agent_config(current_datasource="bank", services=SimpleNamespace(datasources={"bank": config}))
        cfg.current_db_config = lambda _: config
        tool._primary_connector = tool._get_connector()
        node = _SnapshotNode(session_manager, cfg, db_func_tool=tool)
        node.input = SimpleNamespace(user_message="Query orders")
        assert "database: selected_db" in node._build_datasource_reminder(node.input)
        assert node._semantic_runtime_db_context()["database"] == "selected_db"
        assert requests == [("bank", "selected_db")]

    def test_adapter_namespace_hint_reaches_the_live_reminder(self, session_manager):
        services = SimpleNamespace(datasources={"main": SimpleNamespace(type="hana")})
        cfg = _agent_config(current_datasource="main", services=services)
        connector = SimpleNamespace(
            database_name="HXE",
            get_sql_generation_context=lambda **_: {
                "namespace_hint": "SQL object names use schema.table; do not prefix SQL object names with the tenant."
            },
        )
        node = _SnapshotNode(session_manager, cfg, db_func_tool=SimpleNamespace(connector=connector))
        line = node._build_datasource_reminder(SimpleNamespace(db_schema="APP"))
        assert "database: HXE" in line
        assert "schema: APP" in line
        assert "SQL object names use schema.table" in line
        assert "do not prefix SQL object names with the tenant" in line

    def test_target_is_independent_of_sql_tools(self, session_manager):
        services = SimpleNamespace(datasources={"main": SimpleNamespace(type="snowflake")})
        cfg = _agent_config(current_datasource="main", services=services)
        cfg.current_db_config = lambda _: SimpleNamespace(catalog="prod", database="sales", schema="orders")
        connector = SimpleNamespace(database_name="stale", get_sql_generation_context=lambda **_: {"server_type": "sf"})
        node = _SnapshotNode(session_manager, cfg)
        target = "Current datasource: main (dialect: snowflake, catalog: prod, database: sales, schema: orders)"
        assert node._build_datasource_reminder() == target + "."
        node.db_func_tool = SimpleNamespace(connector=connector)
        line = node._build_datasource_reminder()
        for detail in (
            "Current datasource: main",
            "dialect: snowflake",
            "catalog: prod",
            "database: sales",
            "schema: orders",
        ):
            assert detail in line
        assert "server type: sf" in line and "authoritative" in line
        assert node._semantic_runtime_db_context()["database"] == "sales"

    def test_cleared_coordinates_stay_empty_with_sql_tools(self, session_manager):
        cfg = _agent_config(current_datasource="warehouse")
        cfg.runtime_db_context = lambda: {"datasource": "warehouse", "database": "", "schema": ""}
        tool = SimpleNamespace(connector=SimpleNamespace(database_name="stale"))
        node = _SnapshotNode(session_manager, cfg, db_func_tool=tool)
        node.input = SimpleNamespace(database="previous", db_schema="previous")
        reminder = node._build_datasource_reminder(node.input)
        assert "Current datasource: warehouse." in reminder
        assert node._semantic_runtime_db_context()["database"] == ""

    def test_dialect_included_when_available(self, session_manager):
        services = SimpleNamespace(datasources={"main": SimpleNamespace(type="snowflake")})
        cfg = _agent_config(current_datasource="main", services=services)
        node = _SnapshotNode(session_manager, cfg, db_func_tool=object())
        line = node._build_datasource_reminder()
        assert "Current datasource: main (dialect: snowflake)" in line
        assert "generate SQL for THIS dialect" in line

    def test_empty_without_current_datasource(self, session_manager):
        node = _SnapshotNode(session_manager, _agent_config(current_datasource=None), db_func_tool=object())
        assert node._build_datasource_reminder() == ""

    def test_never_mentions_permission_profile(self, session_manager):
        """The profile is enforced by permission hooks, never prompted."""
        services = SimpleNamespace(datasources={"main": SimpleNamespace(type="duckdb")})
        cfg = _agent_config(current_datasource="main", services=services)
        cfg.active_profile_name = "dangerous"
        node = _SnapshotNode(session_manager, cfg, db_func_tool=object())
        line = node._build_datasource_reminder()
        assert "profile" not in line.lower()
        assert "dangerous" not in line

    def test_merges_catalog_database_schema_details(self, session_manager):
        """The reminder absorbs the legacy Database Context fields in one line."""
        services = SimpleNamespace(datasources={"main": SimpleNamespace(type="snowflake")})
        cfg = _agent_config(current_datasource="main", services=services)
        db_tool = SimpleNamespace(connector=SimpleNamespace(database_name="proddb"))
        node = _SnapshotNode(session_manager, cfg, db_func_tool=db_tool)

        user_input = SimpleNamespace(catalog="c1", database="", db_schema="s1")
        line = node._build_datasource_reminder(user_input)

        assert "Current datasource: main (dialect: snowflake, catalog: c1, database: proddb, schema: s1)" in line

    def test_explicit_database_overrides_connector_default(self, session_manager):
        services = SimpleNamespace(datasources={"main": SimpleNamespace(type="duckdb")})
        cfg = _agent_config(current_datasource="main", services=services)
        db_tool = SimpleNamespace(connector=SimpleNamespace(database_name="default_db"))
        node = _SnapshotNode(session_manager, cfg, db_func_tool=db_tool)

        user_input = SimpleNamespace(database="explicit_db")
        line = node._build_datasource_reminder(user_input)

        assert "database: explicit_db" in line
        assert "default_db" not in line

    def test_connector_sql_generation_context_is_included(self, session_manager):
        services = SimpleNamespace(datasources={"main": SimpleNamespace(type="dws")})
        cfg = _agent_config(current_datasource="main", services=services)
        requested_databases = []

        class Connector:
            database_name = "customer_db"

            def get_sql_generation_context(self, database_name=""):
                requested_databases.append(database_name)
                return {"compatibility_mode": "TD"}

        node = _SnapshotNode(
            session_manager,
            cfg,
            db_func_tool=SimpleNamespace(connector=Connector()),
        )

        line = node._build_datasource_reminder(SimpleNamespace(db_schema="test"))

        assert (
            "Current datasource: main "
            "(dialect: dws, database: customer_db, compatibility mode: TD, schema: test)" in line
        )
        assert requested_databases == ["customer_db"]

    def test_connector_sql_generation_context_ignores_whitespace_mode(self, session_manager):
        services = SimpleNamespace(datasources={"main": SimpleNamespace(type="dws")})
        cfg = _agent_config(current_datasource="main", services=services)
        requested_databases = []

        class Connector:
            database_name = "customer_db"

            def get_sql_generation_context(self, database_name=""):
                requested_databases.append(database_name)
                return {"compatibility_mode": "   "}

        node = _SnapshotNode(
            session_manager,
            cfg,
            db_func_tool=SimpleNamespace(connector=Connector()),
        )

        line = node._build_datasource_reminder(SimpleNamespace(db_schema="test"))

        assert "Current datasource: main (dialect: dws, database: customer_db, schema: test)" in line
        assert "compatibility mode:" not in line
        assert requested_databases == ["customer_db"]

    def test_connector_sql_generation_context_failure_is_non_blocking(self, session_manager):
        services = SimpleNamespace(datasources={"main": SimpleNamespace(type="dws")})
        cfg = _agent_config(current_datasource="main", services=services)

        class Connector:
            database_name = "customer_db"

            def get_sql_generation_context(self, database_name=""):
                raise RuntimeError("catalog unavailable")

        node = _SnapshotNode(
            session_manager,
            cfg,
            db_func_tool=SimpleNamespace(connector=Connector()),
        )

        line = node._build_datasource_reminder()

        assert "Current datasource: main (dialect: dws, database: customer_db)" in line
        assert "compatibility mode" not in line

    def test_connector_sql_generation_context_tracks_datasource_switch(self, session_manager):
        services = SimpleNamespace(
            datasources={
                "warehouse_td": SimpleNamespace(type="dws"),
                "warehouse_ora": SimpleNamespace(type="dws"),
            }
        )
        cfg = _agent_config(current_datasource="warehouse_td", services=services)

        def connector(database_name, compatibility_mode):
            return SimpleNamespace(
                database_name=database_name,
                get_sql_generation_context=lambda **_kwargs: {"compatibility_mode": compatibility_mode},
            )

        db_tool = SimpleNamespace(connector=connector("sales_td", "TD"))
        node = _SnapshotNode(session_manager, cfg, db_func_tool=db_tool)

        assert "database: sales_td, compatibility mode: TD" in node._build_datasource_reminder()

        cfg.current_datasource = "warehouse_ora"
        db_tool.connector = connector("sales_ora", "ORA")

        switched = node._build_datasource_reminder()
        assert "Current datasource: warehouse_ora" in switched
        assert "database: sales_ora, compatibility mode: ORA" in switched
        assert "TD" not in switched

    def test_explicit_datasource_uses_its_installed_skill(self, session_manager, snapshot_skills, snapshot_db_tools):
        from unittest.mock import Mock, patch

        from datus.agent.node.node_factory import create_node_input
        from datus.tools.db_tools.db_manager import DBManager
        from datus.tools.permission.permission_config import PermissionConfig, PermissionLevel, PermissionRule
        from datus.tools.permission.permission_manager import PermissionManager

        services = SimpleNamespace(
            datasources={"local": SimpleNamespace(type="sqlite"), "sales": SimpleNamespace(type="mssql")}
        )
        cfg = _agent_config(current_datasource="local", services=services)
        cfg.current_db_configs = lambda: services.datasources
        local = snapshot_db_tools["sqlite_a"]
        manager = Mock(spec=DBManager)
        sources = {"local": local.connector, "sales": SimpleNamespace(database_name="AdventureWorks2022")}
        manager.get_conn.side_effect = lambda name, database, **_: sources[name]
        with patch("datus.tools.func_tool.database.SchemaWithValueRAG"):
            routed = DBFuncTool(manager, agent_config=cfg, default_datasource="local")
        node = _DialectSnapshotNode(session_manager, cfg, snapshot_skills, db_func_tool=routed)
        from datus.tools.skill_tools.skill_func_tool import SkillFuncTool

        turn = create_node_input("Show sales", node, datasource="sales", db_schema="primary_only")
        node.tools = []
        assert "Load db-mssql-sql" not in node._build_datasource_reminder(turn)
        snapshot_skills.permission_manager = PermissionManager(
            PermissionConfig(
                rules=[PermissionRule(tool="skills", pattern="db-mssql-sql", permission=PermissionLevel.ALLOW)]
            )
        )
        node.tools = SkillFuncTool(snapshot_skills, node.get_node_name()).available_tools()
        prompt = node._get_session_system_prompt("1.2")
        assert "Instructions for db-mssql-sql" in prompt
        reminder = node._build_datasource_reminder(turn)
        assert "Current datasource: sales (dialect: mssql, database: AdventureWorks2022)" in reminder
        assert "primary_only" not in reminder
        assert "Pass datasource='sales' to database tools" in reminder
        assert "Load db-mssql-sql" not in reminder
        assert "Instructions for db-sqlite-sql" in node._get_session_system_prompt("1.2")

        node.node_config["skills"] = "db-sqlite-*"
        assert "Instructions for db-mssql-sql" not in node._get_session_system_prompt("1.2")
        assert "Load db-mssql-sql" not in node._build_datasource_reminder(turn)
        node.node_config.pop("skills")
        snapshot_skills.permission_manager = PermissionManager(
            PermissionConfig(
                rules=[PermissionRule(tool="skills", pattern="db-mssql-sql", permission=PermissionLevel.DENY)]
            )
        )
        assert "Instructions for db-mssql-sql" not in node._get_session_system_prompt("1.2")
        restricted = node._build_datasource_reminder(turn)
        assert "Current datasource: sales (dialect: mssql" in restricted
        assert "Load db-mssql-sql" not in restricted

        snapshot_skills.permission_manager = PermissionManager(
            PermissionConfig(
                rules=[PermissionRule(tool="skills", pattern="db-mssql-sql", permission=PermissionLevel.ASK)]
            )
        )
        assert "Instructions for db-mssql-sql" not in node._get_session_system_prompt("1.2")
        assert "Load db-mssql-sql" in node._build_datasource_reminder(turn)

        # Even when the primary identity is unavailable, sales is still subject to ASK.
        cfg.current_db_configs = lambda: {"sales": services.datasources["sales"]}
        with patch.object(local.connector, "get_type", return_value=""):
            assert node._get_database_skill_candidates() == ["db-mssql-sql"]
            assert "Instructions for db-mssql-sql" not in node._get_session_system_prompt("1.2")
            assert "Load db-mssql-sql" in node._build_datasource_reminder(turn)

        node.db_func_tool = local
        assert "Current datasource: local (dialect: sqlite" in node._build_datasource_reminder(turn)

    def test_enhanced_message_carries_reminder_in_envelope(self, session_manager):
        """The reminder rides inside the existing <system_reminder> envelope."""
        from datus.utils.message_utils import extract_enhanced_context, extract_user_input

        services = SimpleNamespace(datasources={"main": SimpleNamespace(type="snowflake")})
        cfg = _agent_config(current_datasource="main", services=services)
        node = _SnapshotNode(session_manager, cfg, db_func_tool=object())
        node.plan_mode_active = False
        node._plan_just_confirmed = False
        node.plan_file_path = None

        user_input = SimpleNamespace(user_message="show me revenue", plan_mode=False)
        message = node._build_enhanced_message(user_input)

        enhanced = extract_enhanced_context(message)
        assert "Current datasource: main (dialect: snowflake)" in enhanced
        assert extract_user_input(message) == "show me revenue"
        # Merged design: the dialect value is stated exactly once — no
        # separate legacy "Database Context" block when the reminder is present.
        assert "Database Context" not in enhanced
        assert enhanced.lower().count("dialect:") == 1

    def test_enhanced_message_without_db_tool(self, session_manager):
        """Generic inputs may carry an inherited database even for non-data tasks."""
        from datus.utils.message_utils import extract_enhanced_context

        cfg = _agent_config(current_datasource="main")
        cfg.db_type = "sqlite"
        node = _SnapshotNode(session_manager, cfg, db_func_tool=None)
        node.plan_mode_active = False
        node._plan_just_confirmed = False
        node.plan_file_path = None

        user_input = SimpleNamespace(user_message="hello", plan_mode=False, database="db1")
        message = node._build_enhanced_message(user_input)

        enhanced = extract_enhanced_context(message)
        assert "Database Context" in enhanced
        assert "**Dialect**: sqlite" in enhanced
        assert "**Database**: db1" in enhanced
        assert "Current datasource:" not in enhanced

        plain = SimpleNamespace(user_message="Summarize this text", plan_mode=False)
        assert node._build_enhanced_message(plain) == plain.user_message


class TestInjectRuntimeContext:
    def test_filesystem_roots_follow_policy_and_mounted_methods(self, session_manager, tmp_path):
        root = tmp_path / "work"
        hidden = root / ".datus" / "memory"
        project = tmp_path / "publisher"
        config = _agent_config()
        config.project_root = project
        node = _SnapshotNode(session_manager, config)
        node.filesystem_func_tool = FilesystemFuncTool(
            root_path=str(root),
            path_allowlist=PathAllowlist.from_dict(
                {"allow_read": [str(root), str(hidden), str(project)], "allow_write": [str(project)]}
            ),
        )
        config.filesystem_allowlist = node.filesystem_func_tool.path_allowlist
        node.tools = [
            tool for tool in node.filesystem_func_tool.available_tools() if tool.name in {"read_file", "write_file"}
        ]

        prompt = node._inject_filesystem_runtime_context("BASE")
        assert f"Working directory (`.`, writable): `{root}`" in prompt
        assert f"Additional writable root: `{project}`" in prompt
        assert prompt.count(str(project)) == 1
        assert str(hidden) not in prompt

        node.tools.clear()
        assert node._inject_filesystem_runtime_context("BASE") == "BASE"

    def test_appends_date_without_db_tool(self, session_manager):
        node = _SnapshotNode(session_manager, _agent_config(), db_func_tool=None)
        out = node._inject_runtime_context("BASE")
        assert out.startswith("BASE")
        assert "Current context:" in out
        assert re.search(r"Current date: \d{4}-\d{2}-\d{2}", out)
        assert "Available datasources:" not in out
        assert "Current sql files root directory:" not in out

    def test_runtime_context_render_failure_returns_base_prompt(self, session_manager, monkeypatch):
        from datus.agent.node import agentic_node as agentic_node_module

        calls = []

        class RaisingPromptManager:
            def render_template(self, **kwargs):
                calls.append(kwargs)
                raise RuntimeError("template unavailable")

        monkeypatch.setattr(
            agentic_node_module,
            "get_prompt_manager",
            lambda **_: RaisingPromptManager(),
        )

        node = _SnapshotNode(session_manager, _agent_config(), db_func_tool=None)
        node._runtime_context_current_date = lambda: "2024-06-15"

        assert node._inject_runtime_context("BASE") == "BASE"
        assert calls == [
            {
                "template_name": "runtime_context",
                "version": None,
                "current_date": "2024-06-15",
            }
        ]

    def test_skips_datasource_runtime_context_without_db_tool(self, session_manager):
        services = SimpleNamespace(datasources={"main": SimpleNamespace(type="snowflake")})
        cfg = _agent_config(current_datasource="main", services=services)
        node = _SnapshotNode(session_manager, cfg, db_func_tool=None)
        assert node._inject_datasource_runtime_context("BASE") == "BASE"

    def test_appends_datasource_catalog_for_db_tool(self, session_manager):
        services = SimpleNamespace(
            datasources={"main": SimpleNamespace(type="snowflake"), "dev": SimpleNamespace(type="duckdb")}
        )
        cfg = _agent_config(current_datasource="main", services=services)
        node = _SnapshotNode(session_manager, cfg, db_func_tool=object())
        out = node._inject_datasource_runtime_context("BASE")
        assert out.startswith("BASE")
        assert "Datasource context:" in out
        assert "Current date:" not in out
        assert "Available datasources:" in out
        assert "main (snowflake)" in out
        assert "dev (duckdb)" in out
        assert "/tmp/ws" not in out

    def test_datasource_runtime_context_render_failure_returns_base_prompt(self, session_manager, monkeypatch):
        from datus.agent.node import agentic_node as agentic_node_module

        calls = []

        class RaisingPromptManager:
            def render_template(self, **kwargs):
                calls.append(kwargs)
                raise RuntimeError("template unavailable")

        monkeypatch.setattr(
            agentic_node_module,
            "get_prompt_manager",
            lambda **_: RaisingPromptManager(),
        )

        services = SimpleNamespace(datasources={"main": SimpleNamespace(type="snowflake")})
        cfg = _agent_config(current_datasource="main", services=services)
        node = _SnapshotNode(session_manager, cfg, db_func_tool=object())

        assert node._inject_datasource_runtime_context("BASE") == "BASE"
        assert calls == [
            {
                "template_name": "datasource_runtime_context",
                "version": None,
                "available_datasources": {"main": "snowflake"},
                "workspace_root": "/tmp/ws",
            }
        ]

    def test_does_not_pin_current_datasource_selection(self, session_manager):
        """The frozen prompt lists the catalog but never the live selection."""
        services = SimpleNamespace(datasources={"main": SimpleNamespace(type="snowflake")})
        cfg = _agent_config(current_datasource="main", services=services)
        node = _SnapshotNode(session_manager, cfg, db_func_tool=object())
        out = node._inject_datasource_runtime_context("BASE")
        assert "Current datasource:" not in out

    def test_runtime_context_date_hook_is_overridable(self, session_manager):
        """Subclasses (GenSQL/AskMetrics) pin a reference date into the snapshot."""
        services = SimpleNamespace(datasources={"main": SimpleNamespace(type="duckdb")})
        cfg = _agent_config(current_datasource="main", services=services)
        node = _SnapshotNode(session_manager, cfg, db_func_tool=None)
        node._runtime_context_current_date = lambda: "1999-12-31"
        out = node._inject_runtime_context("BASE")
        assert "Current date: 1999-12-31" in out


class TestReferenceDateOverrides:
    def test_gen_sql_uses_date_parsing_reference_date(self):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        node = GenSQLAgenticNode.__new__(GenSQLAgenticNode)
        node.date_parsing_tools = SimpleNamespace(reference_date="2024-06-15")
        assert node._runtime_context_current_date() == "2024-06-15"

    def test_ask_metrics_uses_input_reference_date(self):
        from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode

        node = AskMetricsAgenticNode.__new__(AskMetricsAgenticNode)
        node.input = SimpleNamespace(reference_date="2024-06-15")
        assert node._runtime_context_current_date() == "2024-06-15"


class TestTemplateHygiene:
    """The active templates must not inline per-turn volatile variables."""

    @pytest.mark.parametrize("template", ACTIVE_TEMPLATES + DELIVERABLE_TEMPLATES)
    def test_no_inline_volatile_variables(self, template):
        source = (TEMPLATE_DIR / template).read_text(encoding="utf-8")
        assert "{{ current_date }}" not in source
        assert "{{ active_profile }}" not in source
        assert "Current datasource: {{ datasource }}" not in source

    @pytest.mark.parametrize("template", ACTIVE_TEMPLATES)
    def test_points_to_system_reminder(self, template):
        source = (TEMPLATE_DIR / template).read_text(encoding="utf-8")
        assert "<system_reminder>" in source

    def test_runtime_context_partial_has_no_current_selection(self):
        source = (TEMPLATE_DIR / "runtime_context_1.0.j2").read_text(encoding="utf-8")
        assert "{{ current_date }}" in source
        assert "available_datasources" not in source
        assert "workspace_root" not in source
        assert "Current datasource: {{ datasource }}" not in source

    def test_datasource_runtime_context_partial_has_no_current_selection(self):
        source = (TEMPLATE_DIR / "datasource_runtime_context_1.0.j2").read_text(encoding="utf-8")
        assert "{{ current_date }}" not in source
        assert "available_datasources" in source
        assert "Current datasource: {{ datasource }}" not in source


def test_mysql_source_switch_replaces_target_specific_prompt(session_manager):
    class TargetNode(_SnapshotNode):
        def _get_database_skill_candidates(self):
            return ["db-mysql-sql"]

        def _required_skill_context(self):
            return "unchanged modeling rules"

        def _get_system_prompt(self, prompt_version=None, template_context=None):
            return f"Active datasource: {self.agent_config.current_datasource}"

    a = TargetNode(session_manager, _agent_config(current_datasource="reca"))
    assert a._get_session_system_prompt() == "Active datasource: reca"
    b = TargetNode(session_manager, _agent_config(current_datasource="ik"))
    assert b._get_session_system_prompt() == "Active datasource: ik"


def test_resolved_api_context_is_authoritative_for_metric_tools(session_manager):
    config = _agent_config(current_datasource="warehouse")
    config.runtime_db_context = lambda: {
        "datasource": "warehouse",
        "catalog": "selected_catalog",
        "database": "selected_db",
        "schema": "selected_schema",
    }
    node = _SnapshotNode(session_manager, config)
    node.input = SimpleNamespace(database="stale_db", catalog="stale_catalog", db_schema="stale_schema")
    assert node._build_datasource_reminder(node.input) == (
        "Current datasource: warehouse (catalog: selected_catalog, database: selected_db, schema: selected_schema)."
    )
    assert node._semantic_runtime_db_context() == {
        "datasource": "warehouse",
        "catalog": "selected_catalog",
        "database": "selected_db",
        "schema": "selected_schema",
        "db_schema": "selected_schema",
    }


@pytest.mark.parametrize(
    "override,node_version,agent_version,selected",
    [
        (None, "9.9", "1.2", "9.9"),
        ("1.0", "9.9", "1.2", "1.0"),
        (None, None, "1.2", "1.2"),
        ("1.0", None, "1.2", "1.0"),
        (None, None, None, None),
    ],
)
def test_digest_and_render_use_the_same_resolved_template_version(
    session_manager, monkeypatch, override, node_version, agent_version, selected
):
    """Fingerprint, snapshot metadata and rendering honor request > node > agent precedence."""
    from unittest.mock import Mock, call

    from datus.prompts import prompt_manager

    manager = Mock()
    manager.template_fingerprint.return_value = "selected-template-digest"
    manager.render_template.return_value = "rendered prompt"
    monkeypatch.setattr(prompt_manager, "get_prompt_manager", lambda **kwargs: manager)
    monkeypatch.setattr("datus.agent.node.agentic_node.get_prompt_manager", lambda **kwargs: manager)
    config = _agent_config()
    config.prompt_version = agent_version
    node = _SnapshotNode(session_manager, config, node_config={"prompt_version": node_version})
    node._finalize_system_prompt = lambda prompt: prompt
    meta = node._system_prompt_snapshot_meta(override)
    assert AgenticNode._get_system_prompt(node, prompt_version=override) == "rendered prompt"
    # The memory section always renders its latest template, independent of the prompt version.
    assert manager.template_fingerprint.call_args_list == [
        call(node._system_prompt_template_name(), version=selected),
        call("memory_context"),
    ]
    assert manager.render_template.call_count == 1
    assert manager.render_template.call_args.kwargs["version"] == selected
    assert meta["prompt_version"] == (selected or "")
    assert meta["prompt_template_sha256"] == "selected-template-digest"


@pytest.mark.parametrize("operation", ["load_session_meta", "save_session_meta", "get_max_user_turn_number"])
def test_execution_context_metadata_database_failure_does_not_abort_the_turn(session_manager, monkeypatch, operation):
    import sqlite3
    from unittest.mock import Mock

    from datus.agent.node import agentic_node

    node = _SnapshotNode(session_manager, _agent_config(current_datasource="warehouse"))
    node.input = SimpleNamespace(database="analytics", catalog="", db_schema="")
    monkeypatch.setattr(session_manager, operation, Mock(side_effect=sqlite3.DatabaseError("metadata unavailable")))
    logger = Mock()
    monkeypatch.setattr(agentic_node, "logger", logger)
    node._record_execution_context()
    assert node._get_session_system_prompt() == "SYS#1"
    logger.debug.assert_called_once_with(
        "Failed to record execution context for session %s", node.session_id, exc_info=True
    )
