# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Integration of validation layer with SkillMetadata / SkillRegistry / SkillManager."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from datus.tools.skill_tools.skill_config import SkillConfig, SkillMetadata
from datus.tools.skill_tools.skill_manager import SkillManager
from datus.tools.skill_tools.skill_registry import SkillRegistry
from datus.validation.report import DBRef, TableTarget, TransferTarget, skill_matches_target


class TestSkillMetadataValidatorFields:
    def test_plain_skill_defaults(self):
        m = SkillMetadata.from_frontmatter({"name": "x", "description": "y"}, Path("/tmp/x"))
        assert not m.is_validator()
        assert m.kind == "skill"
        assert m.severity == "advisory"
        assert m.mode == "llm"
        assert m.targets == []

    def test_validator_fields_parsed(self):
        m = SkillMetadata.from_frontmatter(
            {
                "name": "x",
                "description": "y",
                "kind": "validator",
                "severity": "blocking",
                "mode": "llm",
                "targets": [
                    {"type": "table"},
                    {"type": "table", "schema": "public", "table_pattern": "rev_*"},
                ],
                "allowed_agents": ["gen_table"],
            },
            Path("/tmp/x"),
        )
        assert m.is_validator()
        assert m.severity == "blocking"
        assert len(m.targets) == 2
        # Second filter: schema alias → db_schema
        assert m.targets[1].db_schema == "public"
        assert m.targets[1].table_pattern == "rev_*"

    @pytest.mark.parametrize("target_types,matches_table", [(["table", "dashboard"], True), (["dashboard"], False)])
    def test_retired_target_filters_preserve_validator_scope(self, tmp_path, target_types, matches_table):
        skill_dir = tmp_path / "validate_delivery"
        skill_dir.mkdir()
        targets = "".join(f"  - type: {target_type}\n" for target_type in target_types)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: validate_delivery\ndescription: Validate delivery\nkind: validator\n"
            "allowed_agents: [gen_table, gen_job]\ntargets:\n"
            f"{targets}---\nCheck the delivered asset.\n",
            encoding="utf-8",
        )
        registry = SkillRegistry(config=SkillConfig(directories=[str(tmp_path)]))
        (skill,) = registry.get_validators("gen_table")
        table = TableTarget(database="warehouse", table="sales")
        transfer = TransferTarget(source=DBRef(name="staging"), target=table)

        assert skill_matches_target(skill.targets, table) is matches_table
        assert skill_matches_target(skill.targets, transfer) is False

    def test_stray_trigger_key_ignored(self):
        """Legacy `trigger:` in frontmatter is silently dropped (no longer a SkillMetadata field)."""
        m = SkillMetadata.from_frontmatter(
            {"name": "x", "description": "y", "kind": "validator", "trigger": ["on_end"]},
            Path("/tmp/x"),
        )
        assert m.is_validator()
        assert not hasattr(m, "trigger")

    def test_yaml_off_severity_coerced(self):
        """YAML parses bare ``off`` as False — from_frontmatter coerces back."""
        m = SkillMetadata.from_frontmatter(
            {"name": "x", "description": "y", "kind": "validator", "severity": False},
            Path("/tmp/x"),
        )
        assert m.severity == "off"

    def test_invalid_target_entry_raises(self):
        """Invalid ``targets`` entries surface as ``DatusException`` with the
        dedicated ``SKILL_FRONTMATTER_INVALID`` error code — the repo's
        guardrail forbids bare ``ValueError`` for expected config failures."""
        from datus.utils.exceptions import DatusException, ErrorCode

        with pytest.raises(DatusException) as exc:
            SkillMetadata.from_frontmatter(
                {"name": "x", "description": "y", "targets": [["not-a-dict"]]},
                Path("/tmp/x"),
            )
        assert exc.value.code == ErrorCode.SKILL_FRONTMATTER_INVALID


class TestSkillRegistryGetValidators:
    @pytest.fixture
    def registry(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "v1").mkdir()
            (base / "v1" / "SKILL.md").write_text(
                """---
name: v1
description: test
kind: validator
severity: blocking
allowed_agents: [gen_table, gen_job]
---
body
"""
            )
            (base / "v2").mkdir()
            (base / "v2" / "SKILL.md").write_text(
                """---
name: v2
description: test
kind: validator
severity: blocking
allowed_agents: [gen_job]
---
body
"""
            )
            (base / "v-off").mkdir()
            (base / "v-off" / "SKILL.md").write_text(
                """---
name: v-off
description: test
kind: validator
severity: off
allowed_agents: [gen_table]
---
body
"""
            )
            (base / "normal").mkdir()
            (base / "normal" / "SKILL.md").write_text(
                """---
name: normal
description: test
---
body
"""
            )
            yield SkillRegistry(config=SkillConfig(directories=[str(base)]))

    def test_get_validators_returns_all_matching_validator_skills(self, registry):
        """All kind=validator skills with matching allowed_agents and severity!=off are returned."""
        names = sorted(s.name for s in registry.get_validators("gen_table"))
        assert names == ["v1"]  # v-off excluded by severity; v2 disallows gen_table

        names = sorted(s.name for s in registry.get_validators("gen_job"))
        assert names == ["v1", "v2"]

    def test_allowed_agents_respected(self, registry):
        names = [s.name for s in registry.get_validators("gen_visual_dashboard")]
        assert names == []

    def test_off_severity_excluded(self, registry):
        names = [s.name for s in registry.get_validators("gen_table")]
        assert "v-off" not in names


class TestSkillManagerValidatorExclusion:
    def test_validator_skills_not_in_available(self):
        """``kind=validator`` skills are hook-driven and must NOT appear in the main agent's list."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "v1").mkdir()
            (base / "v1" / "SKILL.md").write_text(
                """---
name: v1
description: test
kind: validator
allowed_agents: [gen_table]
---
body
"""
            )
            (base / "n1").mkdir()
            (base / "n1" / "SKILL.md").write_text(
                """---
name: n1
description: normal skill
allowed_agents: [gen_table]
---
body
"""
            )
            reg = SkillRegistry(config=SkillConfig(directories=[str(base)]))
            mgr = SkillManager(registry=reg)
            names = [s.name for s in mgr.get_available_skills("gen_table")]
            assert "v1" not in names, "validator skill leaked into main agent's tool list"
            assert "n1" in names
