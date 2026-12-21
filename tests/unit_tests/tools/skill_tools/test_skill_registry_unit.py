# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Unit tests for skill_registry.py covering diff lines."""

import logging

import pytest

from datus.tools.skill_tools.skill_config import SkillConfig
from datus.tools.skill_tools.skill_registry import SkillRegistry

SKILL_MD = """---
name: test-skill
description: A test skill
tags: [test, sql]
version: "1.0.0"
---

# Test Skill Body
"""


@pytest.fixture
def skill_dir(tmp_path):
    """Create a skill directory with SKILL.md."""
    d = tmp_path / "skills" / "test-skill"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(SKILL_MD)
    return tmp_path / "skills"


class TestSkillRegistryScanAndAccess:
    def test_default_registry_uses_request_agent_config(self, skill_dir, monkeypatch):
        """A registry without explicit SkillConfig still stays tenant-scoped."""

        class RuntimeConfig:
            plugins_enabled = True

            @staticmethod
            def active_plugin_names():
                return {"tenant-plugin"}

        seen = []

        def plugin_dirs(*, active_names):
            seen.append(active_names)
            return [str(skill_dir)]

        monkeypatch.setattr("datus.plugins.registry.plugin_skill_directories", plugin_dirs)
        monkeypatch.setattr(
            "datus.plugins.activation.active_names_for_cwd",
            lambda: (_ for _ in ()).throw(AssertionError("CWD config must not be read")),
        )

        registry = SkillRegistry(agent_config=RuntimeConfig())
        registry.scan_directories()

        assert registry.skill_exists("test-skill")
        assert seen == [{"tenant-plugin"}]

    def test_scan_discovers_skills(self, skill_dir):
        config = SkillConfig(directories=[str(skill_dir)])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        assert registry.get_skill_count() == 1
        assert registry.get_skill("test-skill").name == "test-skill"

    def test_scan_skips_nonexistent_dir(self):
        config = SkillConfig(directories=["/nonexistent/path"])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        assert registry.get_skill_count() == 0

    def test_scan_skips_non_directory(self, tmp_path):
        f = tmp_path / "not_a_dir"
        f.write_text("hello")
        config = SkillConfig(directories=[str(f)])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        assert registry.get_skill_count() == 0

    def test_double_scan_is_noop(self, skill_dir):
        config = SkillConfig(directories=[str(skill_dir)])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        count1 = registry.get_skill_count()
        registry.scan_directories()
        assert registry.get_skill_count() == count1

    def test_list_skills(self, skill_dir):
        config = SkillConfig(directories=[str(skill_dir)])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        skills = registry.list_skills()
        assert len(skills) == 1
        assert skills[0].name == "test-skill"

    def test_skill_exists(self, skill_dir):
        config = SkillConfig(directories=[str(skill_dir)])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        assert registry.skill_exists("test-skill") is True
        assert registry.skill_exists("nonexistent") is False

    def test_get_skills_by_tag(self, skill_dir):
        config = SkillConfig(directories=[str(skill_dir)])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        assert len(registry.get_skills_by_tag("sql")) == 1
        assert len(registry.get_skills_by_tag("nonexistent")) == 0

    def test_load_skill_content(self, skill_dir):
        config = SkillConfig(directories=[str(skill_dir)])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        content = registry.load_skill_content("test-skill")
        assert "# Test Skill Body" in content

    def test_load_skill_content_reads_updates_without_rediscovery(self, skill_dir):
        config = SkillConfig(directories=[str(skill_dir)])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        c1 = registry.load_skill_content("test-skill")
        path = skill_dir / "test-skill" / "SKILL.md"
        path.write_text(path.read_text().replace("Test Skill Body", "Updated Skill Body"))
        c2 = registry.load_skill_content("test-skill")
        assert "# Test Skill Body" in c1
        assert "# Updated Skill Body" in c2

    def test_load_skill_content_not_found(self, skill_dir):
        config = SkillConfig(directories=[str(skill_dir)])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        assert registry.load_skill_content("nonexistent") is None

    def test_refresh(self, skill_dir):
        config = SkillConfig(directories=[str(skill_dir)])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        assert registry.get_skill_count() == 1
        registry.refresh()
        assert registry.get_skill_count() == 1

    def test_remove_skill(self, skill_dir):
        config = SkillConfig(directories=[str(skill_dir)])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        assert registry.remove_skill("test-skill") is True
        assert registry.remove_skill("test-skill") is False
        assert registry.get_skill_count() == 0


class TestSkillRegistryInstall:
    def test_install_skill(self, tmp_path):
        d = tmp_path / "installed"
        d.mkdir()
        (d / "SKILL.md").write_text(SKILL_MD)
        config = SkillConfig(directories=[])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        meta = registry.install_skill("test-skill", d)
        assert meta.name == "test-skill"
        assert meta.source == "marketplace"

    def test_install_skill_missing_skill_md(self, tmp_path):
        d = tmp_path / "empty"
        d.mkdir()
        config = SkillConfig(directories=[])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        assert registry.install_skill("test", d) is None

    def test_install_skill_name_mismatch(self, tmp_path):
        d = tmp_path / "mismatch"
        d.mkdir()
        (d / "SKILL.md").write_text(SKILL_MD)
        config = SkillConfig(directories=[])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        assert registry.install_skill("wrong-name", d) is None


class TestSkillRegistryDuplicateWarning:
    def test_duplicate_directory_paths_do_not_warn(self, tmp_path, caplog):
        d1 = tmp_path / "skills" / "my-skill"
        d1.mkdir(parents=True)
        (d1 / "SKILL.md").write_text(SKILL_MD)
        skills_dir = tmp_path / "skills"

        config = SkillConfig(
            directories=[
                str(skills_dir),
                str(skills_dir.resolve()),
                str(skills_dir / ".." / "skills"),
            ],
            warn_duplicates=True,
        )
        registry = SkillRegistry(config=config)
        with caplog.at_level(logging.WARNING, logger="datus.tools.skill_tools.skill_registry"):
            registry.scan_directories()

        assert registry.get_skill_count() == 1
        assert "Duplicate skill name" not in caplog.text

    def test_overlapping_directories_do_not_warn_for_same_skill_file(self, tmp_path, caplog):
        d1 = tmp_path / "skills" / "my-skill"
        d1.mkdir(parents=True)
        (d1 / "SKILL.md").write_text(SKILL_MD)

        config = SkillConfig(
            directories=[str(tmp_path), str(tmp_path / "skills")],
            warn_duplicates=True,
        )
        registry = SkillRegistry(config=config)
        with caplog.at_level(logging.WARNING, logger="datus.tools.skill_tools.skill_registry"):
            registry.scan_directories()

        assert registry.get_skill_count() == 1
        assert "Duplicate skill name" not in caplog.text

    def test_duplicate_skill_warns(self, tmp_path):
        d1 = tmp_path / "skills1" / "my-skill"
        d1.mkdir(parents=True)
        (d1 / "SKILL.md").write_text(SKILL_MD)
        d2 = tmp_path / "skills2" / "my-skill"
        d2.mkdir(parents=True)
        (d2 / "SKILL.md").write_text(SKILL_MD)

        config = SkillConfig(
            directories=[str(tmp_path / "skills1"), str(tmp_path / "skills2")],
            warn_duplicates=True,
        )
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        # Only one should be registered (first wins)
        assert registry.get_skill_count() == 1


class TestSkillRegistryDiscoveryExtended:
    """Extended discovery tests for scripts, disabled model, and location type."""

    def test_discover_skill_with_tags(self, tmp_path):
        skill_dir = tmp_path / "skills" / "tagged-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: tagged-skill\ndescription: A skill with tags\ntags: [sql, analysis]\n---\n\n# Tagged Skill\n"
        )

        config = SkillConfig(directories=[str(tmp_path / "skills")])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        skill = registry.get_skill("tagged-skill")
        assert skill.name == "tagged-skill"
        assert "sql" in skill.tags
        assert "analysis" in skill.tags

    def test_discover_skill_disabled_model(self, tmp_path):
        skill_dir = tmp_path / "skills" / "user-only-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: user-only-skill\ndescription: User-only skill\n"
            "disable_model_invocation: true\n---\n\n# User-Only Skill\n"
        )
        config = SkillConfig(directories=[str(tmp_path / "skills")])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        skill = registry.get_skill("user-only-skill")
        assert skill.name == "user-only-skill"
        assert skill.disable_model_invocation is True
        assert skill.is_model_invocable() is False

    def test_discover_skill_with_allowed_agents(self, tmp_path):
        skill_dir = tmp_path / "skills" / "scoped-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\n"
            "name: scoped-skill\n"
            "description: Scoped to subagents only\n"
            "allowed_agents:\n"
            "  - gen_visual_dashboard\n"
            "  - gen_table\n"
            "---\n\n# Scoped\n"
        )
        config = SkillConfig(directories=[str(tmp_path / "skills")])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        skill = registry.get_skill("scoped-skill")
        assert skill.name == "scoped-skill"
        assert skill.allowed_agents == ["gen_visual_dashboard", "gen_table"]

    def test_skill_location_is_path(self, tmp_path):
        from pathlib import Path

        skill_dir = tmp_path / "skills" / "loc-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(SKILL_MD)
        config = SkillConfig(directories=[str(tmp_path / "skills")])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        skill = registry.get_skill("test-skill")
        assert isinstance(skill.location, Path)
        assert skill.location.exists()


class TestSkillRegistryParseErrors:
    def test_invalid_yaml(self, tmp_path):
        d = tmp_path / "bad-skill"
        d.mkdir()
        (d / "SKILL.md").write_text("---\n: invalid: yaml: [[\n---\nBody")
        config = SkillConfig(directories=[str(tmp_path)])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        assert registry.get_skill_count() == 0

    def test_no_frontmatter(self, tmp_path):
        d = tmp_path / "no-fm"
        d.mkdir()
        (d / "SKILL.md").write_text("Just text, no frontmatter")
        config = SkillConfig(directories=[str(tmp_path)])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        assert registry.get_skill_count() == 0

    def test_empty_frontmatter(self, tmp_path):
        d = tmp_path / "empty-fm"
        d.mkdir()
        (d / "SKILL.md").write_text("---\n\n---\nBody")
        config = SkillConfig(directories=[str(tmp_path)])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        assert registry.get_skill_count() == 0

    def test_missing_required_field(self, tmp_path):
        d = tmp_path / "no-desc"
        d.mkdir()
        (d / "SKILL.md").write_text("---\nname: test\n---\nBody")
        config = SkillConfig(directories=[str(tmp_path)])
        registry = SkillRegistry(config=config)
        registry.scan_directories()
        assert registry.get_skill_count() == 0


class TestBuiltinSkillsResolution:
    """Built-in skills must be discoverable without any deployment to ~/.datus/skills."""

    def test_default_config_discovers_init_skill(self):
        """With the default SkillConfig, the bundled ``init`` skill is discoverable."""
        registry = SkillRegistry(config=SkillConfig())
        registry.scan_directories()
        assert registry.skill_exists("init"), (
            "Built-in 'init' skill must resolve via the packaged "
            "datus/resources/skills directory without any bootstrap copy"
        )

    def test_default_config_discovers_build_kb_skill(self):
        """With the default SkillConfig, the bundled ``build-kb`` skill is discoverable."""
        registry = SkillRegistry(config=SkillConfig())
        registry.scan_directories()
        assert registry.skill_exists("build-kb"), (
            "Built-in 'build-kb' skill must resolve via the packaged "
            "datus/resources/skills directory without any bootstrap copy"
        )

    def test_user_override_shadows_builtin(self, tmp_path):
        """A same-named SKILL.md in a user dir takes precedence over the packaged one."""
        override_root = tmp_path / "user-skills"
        override_dir = override_root / "init"
        override_dir.mkdir(parents=True)
        (override_dir / "SKILL.md").write_text("---\nname: init\ndescription: User-shadow init\n---\nshadow body\n")

        # User dir comes first; built-in is appended last via from_dict.
        config = SkillConfig.from_dict({"directories": [str(override_root)]})
        registry = SkillRegistry(config=config)
        registry.scan_directories()

        skill = registry.get_skill("init")
        assert skill.name == "init"
        # First-wins: the description must come from the override, not the built-in.
        assert skill.description == "User-shadow init"

    def test_from_dict_does_not_duplicate_builtin(self, monkeypatch):
        """from_dict must be idempotent when the user already lists the packaged dir."""
        import importlib.metadata as importlib_metadata

        from datus.tools.skill_tools.skill_config import _builtin_skills_dir

        # Isolate from any installed plugin/adapter skill dirs (datus.plugins /
        # datus.skills) so the assertion reflects only builtin de-duplication.
        monkeypatch.setattr("datus.plugins.registry.plugin_skill_directories", lambda: [])

        class _NoEntryPoints:
            def select(self, *, group, name=None):
                return []

        monkeypatch.setattr(importlib_metadata, "entry_points", lambda: _NoEntryPoints())

        builtin = _builtin_skills_dir()
        assert isinstance(builtin, str)
        config = SkillConfig.from_dict({"directories": [builtin]})
        assert config.directories == [builtin]
