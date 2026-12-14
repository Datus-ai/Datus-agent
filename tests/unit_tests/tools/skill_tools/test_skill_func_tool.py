# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Unit tests for SkillFuncTool.

Tests the load_skill native tool functionality.
"""

import pytest

from datus.tools.permission.permission_config import PermissionConfig, PermissionLevel, PermissionRule
from datus.tools.permission.permission_manager import PermissionManager
from datus.tools.skill_tools.skill_config import SkillConfig
from datus.tools.skill_tools.skill_func_tool import SkillFuncTool
from datus.tools.skill_tools.skill_manager import SkillManager


@pytest.fixture
def temp_skills_dir(tmp_path):
    """Create a temporary skills directory with test skills."""
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()

    # Create a simple skill
    simple_dir = skills_dir / "simple-skill"
    simple_dir.mkdir()
    (simple_dir / "SKILL.md").write_text(
        """---
name: simple-skill
description: A simple test skill
tags:
  - test
---

# Simple Skill

This is a simple skill for testing.

## Instructions

1. Do this
2. Do that
"""
    )

    # Create a denied skill
    denied_dir = skills_dir / "internal-skill"
    denied_dir.mkdir()
    (denied_dir / "SKILL.md").write_text(
        """---
name: internal-skill
description: An internal skill
---

# Internal Skill
"""
    )

    # Create a skill scoped to the ``gen_table`` subagent — used to exercise
    # the ``authoring_mode`` bypass and ``node_class`` alias matching.
    scoped_dir = skills_dir / "scoped-table"
    scoped_dir.mkdir()
    (scoped_dir / "SKILL.md").write_text(
        """---
name: scoped-table
description: Only usable by the gen_table subagent
allowed_agents:
  - gen_table
---

# Scoped Table Skill
Body.
"""
    )

    return skills_dir


@pytest.fixture
def skill_manager(temp_skills_dir):
    """Create a skill manager for testing."""
    config = SkillConfig(directories=[str(temp_skills_dir)])
    perm_config = PermissionConfig(
        default_permission=PermissionLevel.ALLOW,
        rules=[
            PermissionRule(tool="skills", pattern="internal-*", permission=PermissionLevel.DENY),
        ],
    )
    perm_manager = PermissionManager(global_config=perm_config)
    return SkillManager(config=config, permission_manager=perm_manager)


@pytest.fixture
def skill_func_tool(skill_manager):
    """Create a SkillFuncTool for testing."""
    return SkillFuncTool(manager=skill_manager, node_name="chatbot")


class TestSkillFuncToolBasic:
    """Basic tests for SkillFuncTool."""

    def test_tool_creation(self, skill_manager):
        """Test creating a SkillFuncTool."""
        tool = SkillFuncTool(manager=skill_manager, node_name="chatbot")
        assert tool.node_name == "chatbot"

    def test_available_tools(self, skill_func_tool):
        """Test that available_tools returns only load_skill."""
        tools = skill_func_tool.available_tools()
        assert len(tools) == 1
        assert tools[0].name == "load_skill"

    def test_set_tool_context(self, skill_func_tool):
        """Test setting tool context."""
        mock_context = {"key": "value"}
        skill_func_tool.set_tool_context(mock_context)
        assert skill_func_tool._tool_context == mock_context


class TestSkillFuncToolLoadSkill:
    """Tests for load_skill method."""

    def test_load_skill_success(self, skill_func_tool):
        """Test loading a skill successfully."""
        result = skill_func_tool.load_skill("simple-skill")

        assert result.success == 1
        assert "Simple Skill" in result.result
        assert "Do this" in result.result

    def test_load_skill_not_found(self, skill_func_tool):
        """Test loading a nonexistent skill."""
        result = skill_func_tool.load_skill("nonexistent")

        assert result.success == 0
        assert "not found" in result.error.lower()

    def test_load_skill_denied(self, skill_func_tool):
        """Test loading a denied skill."""
        result = skill_func_tool.load_skill("internal-skill")

        assert result.success == 0
        assert "not available" in result.error.lower()

    def test_aliased_authoring_tool_can_load_scoped_skill(self, skill_manager):
        """End-to-end: an aliased ``gen_skill`` subagent (e.g.
        ``my_skill_editor`` with ``node_class: gen_skill``) instantiates
        ``SkillFuncTool`` with ``node_class="gen_skill"`` and
        ``authoring_mode=True``. It must then be able to ``load_skill`` a
        scoped skill (``allowed_agents: [gen_table]``) — proving that the
        alias-aware scope check and the authoring bypass are wired through
        the whole ``SkillFuncTool -> SkillManager -> registry`` chain.
        """
        tool = SkillFuncTool(
            manager=skill_manager,
            node_name="my_skill_editor",
            node_class="gen_skill",
            authoring_mode=True,
        )
        result = tool.load_skill("scoped-table")

        assert result.success == 1
        assert "Scoped Table Skill" in result.result

    def test_non_authoring_tool_is_still_blocked_by_scope(self, skill_manager):
        """Chat (no authoring mode) cannot bypass ``allowed_agents``."""
        tool = SkillFuncTool(
            manager=skill_manager,
            node_name="chat",
            node_class="chat",
        )
        result = tool.load_skill("scoped-table")

        assert result.success == 0
        assert "not available" in result.error.lower()

    def test_aliased_non_authoring_tool_passes_via_node_class(self, skill_manager):
        """An alias whose ``node_class`` matches the whitelist loads even
        without ``authoring_mode`` — scope check honours the class name."""
        tool = SkillFuncTool(
            manager=skill_manager,
            node_name="my_tables",
            node_class="gen_table",
        )
        result = tool.load_skill("scoped-table")

        assert result.success == 1
        assert "Scoped Table Skill" in result.result

    def test_load_skill_blocked_in_immutable_config_mode(self, skill_config_with_extra):
        """A ``requires_mutable_config`` skill is refused through the whole
        ``SkillFuncTool -> SkillManager`` chain when the config is read-only."""
        config, extra_dir = skill_config_with_extra
        setup_dir = extra_dir / "fake-setup"
        setup_dir.mkdir()
        (setup_dir / "SKILL.md").write_text(
            "---\n"
            "name: fake-setup\n"
            "description: Configure a plugin profile\n"
            "requires_mutable_config: true\n"
            "---\n"
            "# Fake Setup\nEdit agent.yml.\n",
            encoding="utf-8",
        )
        immutable_manager = SkillManager(config=config, config_mutable=False)
        tool = SkillFuncTool(manager=immutable_manager, node_name="chat")
        result = tool.load_skill("fake-setup")

        assert result.success == 0
        assert "read-only" in result.error
        assert "administrator" in result.error

        mutable_manager = SkillManager(config=config)
        ok_result = SkillFuncTool(manager=mutable_manager, node_name="chat").load_skill("fake-setup")
        assert ok_result.success == 1
        assert "Fake Setup" in ok_result.result


class TestSkillFuncToolPermissionCallback:
    """Tests for permission callback integration."""

    def test_set_permission_callback(self, skill_func_tool):
        """Test setting permission callback."""

        async def mock_callback(tool_category, tool_name, context):
            return True

        skill_func_tool.set_permission_callback(mock_callback)
        assert skill_func_tool._permission_callback is mock_callback


class TestSkillFuncToolEdgeCases:
    """Edge case tests for SkillFuncTool."""

    def test_load_skill_empty_name(self, skill_func_tool):
        """Test loading skill with empty name."""
        result = skill_func_tool.load_skill("")

        assert result.success == 0
        assert result.error == "Skill '' not found"

    def test_load_same_skill_twice(self, skill_func_tool):
        """Test loading the same skill twice."""
        result1 = skill_func_tool.load_skill("simple-skill")
        result2 = skill_func_tool.load_skill("simple-skill")

        assert result1.success == 1
        assert result2.success == 1
        # Content should be the same
        assert result1.result == result2.result


class TestSkillFuncToolLocationHeader:
    """``load_skill`` must say where the skill it just returned lives.

    SKILL.md bodies point at sibling files (``scripts/``, ``references/``) that only
    resolve against the skill directory, and the body never names that directory. A
    measured production run reconstructed it by guessing the interpreter version,
    guessed ``python3.11`` against a ``python3.12`` install, and paid a rejected
    ``read_file`` plus a ``bash`` round-trip to rediscover a path the loader held all
    along.
    """

    @pytest.mark.acceptance
    def test_load_skill_reports_where_the_skill_lives(self, skill_func_tool, temp_skills_dir):
        result = skill_func_tool.load_skill("simple-skill")

        assert result.success == 1
        expected = temp_skills_dir / "simple-skill"
        assert f"<skill_location>{expected}</skill_location>" in result.result

    @pytest.mark.acceptance
    def test_location_precedes_the_body_and_keeps_it_intact(self, skill_func_tool):
        result = skill_func_tool.load_skill("simple-skill")

        assert result.result.startswith("<skill_location>")
        # The body must survive the prefix verbatim, frontmatter included.
        assert "---\nname: simple-skill" in result.result
        assert result.result.rstrip().endswith("2. Do that")

    @pytest.mark.acceptance
    def test_a_lookup_failure_degrades_to_the_plain_body(self, skill_func_tool, monkeypatch):
        """The location is a convenience; it must never cost the caller the content.

        Exercised on the helper rather than through ``load_skill``: the load path
        resolves the skill through the same registry before any content exists, so a
        registry broken there fails earlier and for a different reason.
        """

        def boom(_name):
            raise RuntimeError("registry unavailable")

        monkeypatch.setattr(skill_func_tool.manager.registry, "get_skill", boom)

        assert skill_func_tool._with_location("simple-skill", "# body") == "# body"

    @pytest.mark.acceptance
    def test_a_skill_without_a_location_degrades_to_the_plain_body(self, skill_func_tool, monkeypatch):
        monkeypatch.setattr(skill_func_tool.manager.registry, "get_skill", lambda _name: object())

        assert skill_func_tool._with_location("simple-skill", "# body") == "# body"


def _write_skill(root, name: str, *, mutable: bool = False) -> None:
    directory = root / name
    directory.mkdir()
    extra = "requires_mutable_config: true\n" if mutable else ""
    (directory / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {name} test skill\n{extra}---\n\n# {name}\n")


class TestDashboardSubagentNamingTool:
    """resolve_dashboard_subagent_base_name: offered only where dashboard persistence can run."""

    @pytest.fixture
    def persistence_skills(self, tmp_path):
        root = tmp_path / "persistence-skills"
        root.mkdir()
        _write_skill(root, "dashboard-bootstrap")
        _write_skill(root, "create-subagent", mutable=True)
        return root

    def test_offered_when_bootstrap_and_create_subagent_are_loadable(self, persistence_skills):
        manager = SkillManager(config=SkillConfig(directories=[str(persistence_skills)]))
        names = [tool.name for tool in SkillFuncTool(manager=manager, node_name="chat").available_tools()]
        assert names == ["load_skill", "resolve_dashboard_subagent_base_name"]

    def test_not_offered_without_create_subagent(self, tmp_path):
        root = tmp_path / "bootstrap-only"
        root.mkdir()
        _write_skill(root, "dashboard-bootstrap")
        manager = SkillManager(config=SkillConfig(directories=[str(root)]))
        names = [tool.name for tool in SkillFuncTool(manager=manager, node_name="chat").available_tools()]
        assert names == ["load_skill"]

    def test_not_offered_when_config_is_read_only(self, persistence_skills):
        # create-subagent requires a mutable config, so persistence cannot run.
        manager = SkillManager(config=SkillConfig(directories=[str(persistence_skills)]), config_mutable=False)
        names = [tool.name for tool in SkillFuncTool(manager=manager, node_name="chat").available_tools()]
        assert names == ["load_skill"]

    def test_keeps_every_title_token_up_to_three(self, skill_func_tool):
        result = skill_func_tool.resolve_dashboard_subagent_base_name("superset", "Revenue Bootstrap c1a45a2981")
        assert result.success == 1
        assert result.result == {
            "base_name": "superset_revenue_bootstrap_c1a45a2981",
            "attribution_name": "superset_revenue_bootstrap_c1a45a2981_attribution",
        }

    @pytest.mark.parametrize(
        "platform,title",
        [
            ("superset", "Sales KPI Overview 2024 Q3"),
            ("grafana", "Q3 · Churn-Rate (EU)"),
            ("superset", "销售看板 2024"),
            ("", "2024 Revenue"),
            ("superset", ""),
            ("3d", "Revenue"),
        ],
    )
    def test_matches_the_picker_naming_convention(self, skill_func_tool, platform, title):
        """The shortcut path must name a dashboard exactly like the interactive picker does."""
        from datus.cli.bootstrap_bi_subagents import build_sub_agent_name

        expected = build_sub_agent_name(platform, title)
        assert skill_func_tool.resolve_dashboard_subagent_base_name(platform, title).result == {
            "base_name": expected,
            "attribution_name": f"{expected}_attribution",
        }
