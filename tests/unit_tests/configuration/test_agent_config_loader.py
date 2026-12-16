# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Unit tests for datus/configuration/agent_config_loader.py

CI-level: zero external dependencies, all file I/O is mocked or uses tmp_path.
"""

import logging
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from datus.configuration.agent_config_loader import (
    ConfigurationManager,
    _apply_project_override,
    configuration_manager,
    load_agent_config,
    load_node_config,
    parse_config_path,
)
from datus.configuration.project_config import ProjectOverride
from datus.utils.exceptions import DatusException

# ---------------------------------------------------------------------------
# parse_config_path
# ---------------------------------------------------------------------------


class TestParseConfigPath:
    def test_explicit_existing_file(self, tmp_path):
        cfg = tmp_path / "agent.yml"
        cfg.write_text("agent: {}")
        result = parse_config_path(str(cfg))
        assert result == cfg

    def test_explicit_non_existing_non_default_raises(self):
        with pytest.raises(DatusException, match="not found"):
            parse_config_path("nonexistent_config.yml")

    def test_explicit_default_fallback(self, tmp_path, monkeypatch):
        """When config_file is 'conf/agent.yml' and doesn't exist anywhere, raises DatusException."""
        # chdir to tmp_path (no conf/agent.yml there) and patch home to nonexistent path
        monkeypatch.chdir(tmp_path)
        with patch("datus.configuration.agent_config_loader.Path.home", return_value=tmp_path / "noexist"):
            with pytest.raises(DatusException):
                parse_config_path("conf/agent.yml")

    def test_local_conf_found(self, tmp_path, monkeypatch):
        """Finds conf/agent.yml in the current working directory."""
        conf_dir = tmp_path / "conf"
        conf_dir.mkdir()
        cfg = conf_dir / "agent.yml"
        cfg.write_text("agent: {}")
        monkeypatch.chdir(tmp_path)
        result = parse_config_path("")
        assert result.name == "agent.yml"

    def test_home_config_found(self, tmp_path, monkeypatch):
        """Falls back to ~/.datus/conf/agent.yml."""
        # Use a directory without local conf
        monkeypatch.chdir(tmp_path)
        home_conf = tmp_path / ".datus" / "conf"
        home_conf.mkdir(parents=True)
        cfg = home_conf / "agent.yml"
        cfg.write_text("agent: {}")

        with patch("datus.configuration.agent_config_loader.Path.home", return_value=tmp_path):
            result = parse_config_path("")
        assert result.name == "agent.yml"

    def test_no_config_raises(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        # No conf/agent.yml and patch home to non-existent
        with patch("datus.configuration.agent_config_loader.Path.home", return_value=tmp_path / "noexist"):
            with pytest.raises(DatusException, match="not found"):
                parse_config_path("")


# ---------------------------------------------------------------------------
# ConfigurationManager
# ---------------------------------------------------------------------------


class TestConfigurationManager:
    def _make_config(self, tmp_path, data: dict | None = None) -> Path:
        cfg = tmp_path / "agent.yml"
        content = {"agent": data or {"target": "test"}}
        cfg.write_text(yaml.safe_dump(content))
        return cfg

    def test_load_basic(self, tmp_path):
        cfg = self._make_config(tmp_path, {"target": "test_db"})
        mgr = ConfigurationManager(str(cfg))
        assert mgr.get("target") == "test_db"

    def test_get_with_default(self, tmp_path):
        cfg = self._make_config(tmp_path, {})
        mgr = ConfigurationManager(str(cfg))
        assert mgr.get("missing_key", "default_val") == "default_val"

    def test_update_item_new_key(self, tmp_path):
        cfg = self._make_config(tmp_path, {"a": 1})
        mgr = ConfigurationManager(str(cfg))
        result = mgr.update_item("b", 2, save=True)
        assert result is True
        assert mgr.get("b") == 2
        # Verify persisted
        mgr2 = ConfigurationManager(str(cfg))
        assert mgr2.get("b") == 2

    def test_update_item_merge_dict(self, tmp_path):
        cfg = self._make_config(tmp_path, {"opts": {"x": 1}})
        mgr = ConfigurationManager(str(cfg))
        mgr.update_item("opts", {"y": 2}, save=False)
        assert mgr.get("opts") == {"x": 1, "y": 2}

    def test_update_item_delete_old_key(self, tmp_path):
        cfg = self._make_config(tmp_path, {"a": {"old": True}})
        mgr = ConfigurationManager(str(cfg))
        mgr.update_item("a", {"new": True}, delete_old_key=True, save=False)
        assert mgr.get("a") == {"new": True}

    def test_update_multiple(self, tmp_path):
        cfg = self._make_config(tmp_path, {"a": 1})
        mgr = ConfigurationManager(str(cfg))
        result = mgr.update({"a": 10, "b": 20}, save=False)
        assert result is True
        assert mgr.get("a") == 10
        assert mgr.get("b") == 20

    def test_remove_item_recursively(self, tmp_path):
        cfg = self._make_config(tmp_path, {"outer": {"inner": "value"}})
        mgr = ConfigurationManager(str(cfg))
        result = mgr.remove_item_recursively("outer", "inner")
        assert result is True
        assert "inner" not in mgr.get("outer", {})

    def test_remove_item_missing_path_raises(self, tmp_path):
        cfg = self._make_config(tmp_path, {"a": {}})
        mgr = ConfigurationManager(str(cfg))
        with pytest.raises(DatusException):
            mgr.remove_item_recursively("nonexistent", "key")

    def test_getitem(self, tmp_path):
        cfg = self._make_config(tmp_path, {"key1": "val1"})
        mgr = ConfigurationManager(str(cfg))
        assert mgr["key1"] == "val1"

    def test_setitem(self, tmp_path):
        cfg = self._make_config(tmp_path, {"key1": "val1"})
        mgr = ConfigurationManager(str(cfg))
        mgr["key2"] = "val2"
        assert mgr.get("key2") == "val2"

    def test_load_invalid_yaml(self, tmp_path):
        cfg = tmp_path / "agent.yml"
        cfg.write_text("agent: {invalid: yaml: content")
        # Should not raise — returns empty dict
        mgr = ConfigurationManager(str(cfg))
        assert mgr.data == {}

    def test_save_and_reload(self, tmp_path):
        cfg = self._make_config(tmp_path, {"x": 42})
        mgr = ConfigurationManager(str(cfg))
        mgr.update_item("x", 99, save=True)
        mgr2 = ConfigurationManager(str(cfg))
        assert mgr2.get("x") == 99


# ---------------------------------------------------------------------------
# configuration_manager singleton
# ---------------------------------------------------------------------------


class TestConfigurationManagerSingleton:
    def test_reload_creates_new_instance(self, tmp_path):
        cfg = tmp_path / "agent.yml"
        cfg.write_text(yaml.safe_dump({"agent": {"v": 1}}))
        m1 = configuration_manager(str(cfg), reload=True)
        m2 = configuration_manager(str(cfg), reload=True)
        # reload=True always creates a new instance
        assert m1 is not m2

    def test_no_reload_returns_cached(self, tmp_path):
        cfg = tmp_path / "agent.yml"
        cfg.write_text(yaml.safe_dump({"agent": {"v": 1}}))
        m1 = configuration_manager(str(cfg), reload=True)
        m2 = configuration_manager(str(cfg), reload=False)
        # Without reload, returns the same cached instance
        assert m1 is m2

    def test_explicit_different_path_replaces_cached_instance(self, tmp_path):
        cfg1 = tmp_path / "agent1.yml"
        cfg1.write_text(yaml.safe_dump({"agent": {"v": 1}}))
        cfg2 = tmp_path / "agent2.yml"
        cfg2.write_text(yaml.safe_dump({"agent": {"v": 2}}))

        m1 = configuration_manager(str(cfg1), reload=True)
        m2 = configuration_manager(str(cfg2), reload=False)

        assert m1 is not m2
        assert m2.get("v") == 2

    def test_same_file_with_different_path_forms_reuses_cached_instance(self, tmp_path, monkeypatch):
        cfg_dir = tmp_path / "conf"
        cfg_dir.mkdir()
        cfg = cfg_dir / "agent.yml"
        cfg.write_text(yaml.safe_dump({"agent": {"v": 1}}))

        monkeypatch.chdir(tmp_path)
        m1 = configuration_manager(str(cfg.resolve()), reload=True)
        m2 = configuration_manager("conf/agent.yml", reload=False)

        assert m1 is m2


# ---------------------------------------------------------------------------
# load_node_config
# ---------------------------------------------------------------------------


class TestApplyProjectOverride:
    """_apply_project_override validates & merges ./.datus/config.yml into agent_raw."""

    def _base_raw(self):
        return {
            "target": "openai",
            "models": {"openai": {"type": "openai"}, "deepseek": {"type": "deepseek"}},
            "services": {"datasources": {"db1": {"type": "sqlite"}, "db2": {"type": "duckdb"}}},
        }

    def test_no_override_is_noop(self):
        agent_raw = self._base_raw()
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=None,
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["target"] == "openai"
        assert "project_name" not in agent_raw

    def test_empty_override_is_noop(self):
        agent_raw = self._base_raw()
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["target"] == "openai"

    def test_target_merged_when_valid(self):
        agent_raw = self._base_raw()
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(target="deepseek"),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["target"] == "deepseek"

    def test_invalid_target_stored_with_warning(self):
        agent_raw = self._base_raw()
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(target="nonexistent"),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["target"] == "nonexistent"

    def test_project_name_merged(self):
        agent_raw = self._base_raw()
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(project_name="my_proj"),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["project_name"] == "my_proj"

    @pytest.mark.parametrize("value", [True, False])
    def test_sandbox_override_sets_bash_sandbox_enabled(self, value):
        agent_raw = self._base_raw()
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(sandbox=value),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["bash"]["sandbox"]["enabled"] is value

    def test_sandbox_override_preserves_existing_bash_section(self):
        # Only ``enabled`` is overridden; allow_read/allow_write and sibling
        # bash keys from the global agent.yml must survive.
        agent_raw = self._base_raw()
        agent_raw["bash"] = {
            "enabled": True,
            "allowed_patterns": ["datus*"],
            "sandbox": {"enabled": False, "allow_read": ["/data"]},
        }
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(sandbox=True),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["bash"]["sandbox"]["enabled"] is True
        assert agent_raw["bash"]["sandbox"]["allow_read"] == ["/data"]
        assert agent_raw["bash"]["allowed_patterns"] == ["datus*"]
        assert agent_raw["bash"]["enabled"] is True

    @pytest.mark.parametrize("mode", ["strict", "normal"])
    def test_sandbox_mode_string_enables_and_pins_mode(self, mode):
        agent_raw = self._base_raw()
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(sandbox=mode),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["bash"]["sandbox"]["enabled"] is True
        assert agent_raw["bash"]["sandbox"]["mode"] == mode

    def test_sandbox_bool_does_not_touch_mode(self):
        agent_raw = self._base_raw()
        agent_raw["bash"] = {"sandbox": {"enabled": False, "mode": "strict"}}
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(sandbox=True),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["bash"]["sandbox"]["enabled"] is True
        assert agent_raw["bash"]["sandbox"]["mode"] == "strict"

    def test_sandbox_override_tolerates_malformed_bash_section(self):
        agent_raw = self._base_raw()
        agent_raw["bash"] = "not-a-mapping"
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(sandbox=True),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["bash"]["sandbox"]["enabled"] is True

    def test_no_sandbox_override_leaves_bash_untouched(self):
        agent_raw = self._base_raw()
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(project_name="p"),
        ):
            _apply_project_override(agent_raw)
        assert "bash" not in agent_raw

    def test_valid_default_datasource_flips_default_flags(self):
        """default_datasource overlay is applied by flipping datasources[*].default
        so AgentConfig.services.default_datasource resolves to the override target
        uniformly across every entry point (REPL, datus-api, SDK)."""
        agent_raw = self._base_raw()
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(default_datasource="db2"),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["services"]["datasources"]["db2"]["default"] is True
        assert agent_raw["services"]["datasources"]["db1"]["default"] is False

    def test_default_datasource_overlay_clears_prior_default(self):
        """A base config marking db1 as default must have that flag cleared
        when the overlay points elsewhere, otherwise default_datasource would
        return the first match (db1) and ignore the overlay."""
        agent_raw = self._base_raw()
        agent_raw["services"]["datasources"]["db1"]["default"] = True
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(default_datasource="db2"),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["services"]["datasources"]["db1"]["default"] is False
        assert agent_raw["services"]["datasources"]["db2"]["default"] is True

    def test_invalid_default_datasource_raises(self):
        agent_raw = self._base_raw()
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(default_datasource="ghost_db"),
        ):
            with pytest.raises(DatusException) as exc:
                _apply_project_override(agent_raw)
        assert "default_datasource" in str(exc.value)

    def test_all_three_fields_merged(self):
        agent_raw = self._base_raw()
        override = ProjectOverride(target="deepseek", default_datasource="db1", project_name="p")
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=override,
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["target"] == "deepseek"
        assert agent_raw["project_name"] == "p"

    def test_plugins_pin_forwarded_as_active_plugins(self):
        """A ``plugins:`` pin rides into ``agent_raw["active_plugins"]`` so
        ``get_plugin_profile`` can resolve the project-selected profile."""
        agent_raw = self._base_raw()
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(plugins={"hello": "staging"}),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["active_plugins"] == {"hello": "staging"}

    def test_no_plugins_pin_leaves_active_plugins_unset(self):
        agent_raw = self._base_raw()
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(project_name="p"),
        ):
            _apply_project_override(agent_raw)
        assert "active_plugins" not in agent_raw

    def test_language_merged(self):
        agent_raw = self._base_raw()
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(language="zh"),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["language"] == "zh"

    def test_language_none_leaves_agent_raw_unchanged(self):
        agent_raw = self._base_raw()
        agent_raw["language"] = "en"
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(language=None),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["language"] == "en"

    def test_missing_models_section_target_stored_with_warning(self):
        agent_raw = {"services": {"datasources": {"db1": {}}}}
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(target="deepseek"),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["target"] == "deepseek"

    def test_missing_service_section_invalid_db_raises(self):
        agent_raw = {"models": {"openai": {}}}
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(default_datasource="db1"),
        ):
            with pytest.raises(DatusException):
                _apply_project_override(agent_raw)

    def test_dashboard_override_forwarded_as_active_dashboard(self):
        """Project-level ``dashboard:`` reaches AgentConfig via the
        ``active_dashboard`` kwarg so ``BIFuncTool._resolved_platform`` can
        consult it between explicit and unique-entry resolution."""
        agent_raw = self._base_raw()
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(dashboard="superset_prod"),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["active_dashboard"] == "superset_prod"
        assert "active_scheduler" not in agent_raw

    def test_scheduler_override_forwarded_as_active_scheduler(self):
        agent_raw = self._base_raw()
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(scheduler="airflow_dev"),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["active_scheduler"] == "airflow_dev"
        assert "active_dashboard" not in agent_raw

    def test_no_service_overrides_leaves_agent_raw_clean(self):
        agent_raw = self._base_raw()
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(),
        ):
            _apply_project_override(agent_raw)
        assert "active_dashboard" not in agent_raw
        assert "active_scheduler" not in agent_raw


class TestLoadNodeConfig:
    def test_with_model(self):
        """When 'model' key is present, it's extracted into NodeConfig.model."""
        data = {"model": "gpt-4o"}
        with patch("datus.configuration.agent_config_loader.NodeType.type_input", return_value={}):
            node_cfg = load_node_config("gen_sql", data)
        assert node_cfg.model == "gpt-4o"

    def test_without_model(self):
        """When 'model' key is absent, NodeConfig.model is empty string."""
        data = {}
        with patch("datus.configuration.agent_config_loader.NodeType.type_input", return_value={}):
            node_cfg = load_node_config("gen_sql", data)
        assert node_cfg.model == ""

    def test_none_data(self):
        """When data is None/falsy, NodeConfig.model is empty string."""
        with patch("datus.configuration.agent_config_loader.NodeType.type_input", return_value={}):
            node_cfg = load_node_config("gen_sql", None)
        assert node_cfg.model == ""


# ---------------------------------------------------------------------------
# load_agent_config — default database resolution tail
# ---------------------------------------------------------------------------


class TestLoadAgentConfigResolution:
    """Cover the post-override resolution that guarantees ``current_datasource``
    is populated for every entry point (REPL, datus-api, datus-gateway, SDK),
    regardless of whether ``override_by_args`` ran for the CLI ``action``.
    """

    def _write_base_yaml(self, tmp_path, datasources: dict) -> Path:
        """Write a minimal agent.yml with the given datasources map."""
        cfg = tmp_path / "agent.yml"
        cfg.write_text(
            yaml.safe_dump(
                {
                    "agent": {
                        "home": str(tmp_path),
                        "target": "mock",
                        "models": {
                            "mock": {
                                "type": "openai",
                                "api_key": "mock-api-key",
                                "model": "mock-model",
                                "base_url": "http://localhost:0",
                            }
                        },
                        "services": {"datasources": datasources},
                        "project_root": str(tmp_path / "workspace"),
                    }
                }
            )
        )
        (tmp_path / "workspace").mkdir(exist_ok=True)
        return cfg

    @pytest.mark.parametrize(
        "retired_nodes,expected_models,expected_warnings",
        [
            (
                {"gen_dashboard": {}, "scheduler": {}, "chat": {"model": "mock"}},
                {"chat": "mock"},
                ("gen_dashboard", "scheduler"),
            ),
            ("scheduler", {}, ("scheduler",)),
        ],
    )
    def test_warns_and_ignores_retired_nodes(
        self, tmp_path, reset_global_singletons, caplog, retired_nodes, expected_models, expected_warnings
    ):
        cfg = self._write_base_yaml(tmp_path, {"school": {"type": "sqlite", "uri": ":memory:"}})
        document = yaml.safe_load(cfg.read_text())
        document["agent"]["nodes"] = retired_nodes
        cfg.write_text(yaml.safe_dump(document))

        with caplog.at_level(logging.WARNING, logger="datus.configuration.agent_config_loader"):
            agent_config = load_agent_config(config=str(cfg), reload=True)

        assert agent_config.current_datasource == "school"
        assert {name: node.model for name, node in agent_config.nodes.items()} == expected_models
        assert all(f"agent.nodes.{name}" in caplog.text for name in expected_warnings)

    def test_unknown_node_type_is_still_invalid(self, tmp_path, reset_global_singletons):
        cfg = self._write_base_yaml(tmp_path, {})
        document = yaml.safe_load(cfg.read_text())
        document["agent"]["nodes"] = {"scheduler": {}, "unknown_node": {}}
        cfg.write_text(yaml.safe_dump(document))

        with pytest.raises(DatusException, match="unknown_node"):
            load_agent_config(config=str(cfg), reload=True)

    def test_resolves_from_default_flag(self, tmp_path, reset_global_singletons):
        """base has two DBs, one marked ``default: true`` → selected at bootstrap."""
        cfg = self._write_base_yaml(
            tmp_path,
            {
                "db_a": {"type": "sqlite", "uri": str(tmp_path / "a.sqlite"), "default": False},
                "db_b": {"type": "sqlite", "uri": str(tmp_path / "b.sqlite"), "default": True},
            },
        )
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=None,
        ):
            agent_config = load_agent_config(config=str(cfg), home=str(tmp_path), reload=True)
        assert agent_config.current_datasource == "db_b"

    def test_resolves_single_db_auto(self, tmp_path, reset_global_singletons):
        """base has a single DB and no explicit default → auto-selected."""
        cfg = self._write_base_yaml(
            tmp_path,
            {"only_db": {"type": "sqlite", "uri": str(tmp_path / "only.sqlite")}},
        )
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=None,
        ):
            agent_config = load_agent_config(config=str(cfg), home=str(tmp_path), reload=True)
        assert agent_config.current_datasource == "only_db"

    def test_project_overlay_wins_over_base_default(self, tmp_path, reset_global_singletons):
        """``.datus/config.yml::default_datasource`` overrides the base default flag."""
        cfg = self._write_base_yaml(
            tmp_path,
            {
                "db_a": {"type": "sqlite", "uri": str(tmp_path / "a.sqlite"), "default": True},
                "db_b": {"type": "sqlite", "uri": str(tmp_path / "b.sqlite")},
            },
        )
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(default_datasource="db_b", target="mock"),
        ):
            agent_config = load_agent_config(config=str(cfg), home=str(tmp_path), reload=True)
        assert agent_config.current_datasource == "db_b"
        assert agent_config.target == "mock"

    def test_raises_when_ambiguous_default(self, tmp_path, reset_global_singletons):
        """Multi-DB + no ``default`` flag + no overlay → startup-time error that
        tells the user how to fix it (run ``datus`` init wizard)."""
        cfg = self._write_base_yaml(
            tmp_path,
            {
                "db_a": {"type": "sqlite", "uri": str(tmp_path / "a.sqlite")},
                "db_b": {"type": "sqlite", "uri": str(tmp_path / "b.sqlite")},
            },
        )
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=None,
        ):
            with pytest.raises(DatusException) as exc:
                load_agent_config(config=str(cfg), home=str(tmp_path), reload=True, action="start")
        msg = str(exc.value)
        assert "./.datus/config.yml" in msg
        # The guidance must name the CLI command so users know how to recover.
        assert "datus" in msg

    def test_service_action_still_resolves(self, tmp_path, reset_global_singletons):
        """``action='service'`` previously skipped the datasource fallback in
        ``override_by_args``; the loader tail must still populate the default."""
        cfg = self._write_base_yaml(
            tmp_path,
            {
                "db_a": {"type": "sqlite", "uri": str(tmp_path / "a.sqlite"), "default": True},
                "db_b": {"type": "sqlite", "uri": str(tmp_path / "b.sqlite")},
            },
        )
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=None,
        ):
            agent_config = load_agent_config(
                config=str(cfg),
                home=str(tmp_path),
                reload=True,
                action="service",
            )
        assert agent_config.current_datasource == "db_a"

    def test_path_overrides_apply_before_storage_backend_init(self, tmp_path, reset_global_singletons):
        """Path-shaping overrides must bind storage before AgentConfig init.

        Applying ``home=`` after construction updates the returned config but
        leaves the backend singleton pointed at the YAML home, so tests that
        expect tmp_path isolation can read stale data from a shared directory.
        """
        cfg = self._write_base_yaml(
            tmp_path,
            {"only_db": {"type": "sqlite", "uri": str(tmp_path / "only.sqlite")}},
        )
        override_home = tmp_path / "override_home"
        override_project = tmp_path / "override_workspace"
        override_project.mkdir()

        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=None,
        ):
            agent_config = load_agent_config(
                config=str(cfg),
                home=str(override_home),
                project_root=str(override_project),
                reload=True,
            )

        from datus.storage import backend_holder

        assert agent_config.home == str(override_home)
        assert Path(agent_config.project_root) == override_project.resolve()
        assert backend_holder._data_dir == str(override_home / "data")

    def test_no_databases_is_tolerated(self, tmp_path, reset_global_singletons):
        """Deployments without any configured DB (pure KB / tool-only) must not
        crash at bootstrap; ``current_datasource`` simply stays empty."""
        cfg = self._write_base_yaml(tmp_path, {})
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=None,
        ):
            agent_config = load_agent_config(config=str(cfg), home=str(tmp_path), reload=True)
        assert agent_config.current_datasource == ""


class TestApplyProjectOverrideBashAllow:
    """bash_allow from .datus/config.yml merges into permissions.bash_commands.allow."""

    def test_bash_allow_merged_into_permissions(self):
        agent_raw = {"target": "openai", "models": {"openai": {}}}
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(bash_allow=["make:*", "uv run:*"]),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["permissions"]["bash_commands"]["allow"] == ["make:*", "uv run:*"]

    def test_bash_allow_appends_to_existing_allow(self):
        agent_raw = {
            "permissions": {"profile": "normal", "bash_commands": {"allow": ["git log:*"], "deny": ["rm:*"]}},
        }
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(bash_allow=["make:*", "git log:*"]),
        ):
            _apply_project_override(agent_raw)
        # appended without duplicating the existing entry; deny untouched
        assert agent_raw["permissions"]["bash_commands"]["allow"] == ["git log:*", "make:*"]
        assert agent_raw["permissions"]["bash_commands"]["deny"] == ["rm:*"]

    def test_malformed_permissions_replaced_not_crashed(self):
        """A non-dict ``permissions`` section must not crash config loading."""
        agent_raw = {"permissions": "oops"}
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(bash_allow=["make:*"]),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["permissions"] == {"bash_commands": {"allow": ["make:*"]}}

    def test_malformed_nested_bash_commands_replaced(self):
        agent_raw = {"permissions": {"profile": "normal", "bash_commands": ["not", "a", "dict"]}}
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(bash_allow=["make:*"]),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["permissions"]["profile"] == "normal"
        assert agent_raw["permissions"]["bash_commands"] == {"allow": ["make:*"]}

    def test_raw_grant_list_forwarded_for_ask_rule_bypass(self):
        """The raw bash_allow list also rides as ``project_bash_allow`` so
        PermissionManager can bypass ask-rule hits on an exact grant match
        (merged allow entries lose to ask rules at evaluation time)."""
        agent_raw = {"target": "openai", "models": {"openai": {}}}
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(bash_allow=["datus hello config set:*"]),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["project_bash_allow"] == ["datus hello config set:*"]

    def test_no_bash_allow_leaves_grant_list_unset(self):
        agent_raw = {"target": "openai", "models": {"openai": {}}}
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(project_name="p"),
        ):
            _apply_project_override(agent_raw)
        assert "project_bash_allow" not in agent_raw


class TestApplyProjectOverrideSqlAllow:
    """sql_allow rides as a raw grant list only — never merged into permissions."""

    def test_sql_allow_forwarded_as_raw_grant_list(self):
        agent_raw = {"target": "openai", "models": {"openai": {}}}
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(sql_allow=["insert", "drop"]),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["project_sql_allow"] == ["insert", "drop"]

    def test_sql_allow_does_not_touch_permissions(self):
        """Unlike bash_allow, SQL grants act only through the exact-match
        grant set — the permissions section must stay untouched."""
        agent_raw = {"permissions": {"profile": "normal"}}
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(sql_allow=["drop"]),
        ):
            _apply_project_override(agent_raw)
        assert agent_raw["permissions"] == {"profile": "normal"}
        assert agent_raw["project_sql_allow"] == ["drop"]

    def test_no_sql_allow_leaves_grant_list_unset(self):
        agent_raw = {"target": "openai", "models": {"openai": {}}}
        with patch(
            "datus.configuration.agent_config_loader.load_project_override",
            return_value=ProjectOverride(project_name="p"),
        ):
            _apply_project_override(agent_raw)
        assert "project_sql_allow" not in agent_raw


class TestPermissionModeCliOverride:
    """--permission-mode kwarg reshapes permissions.profile at load time."""

    def test_load_agent_config_applies_permission_mode(self, tmp_path, monkeypatch):
        cfg = tmp_path / "agent.yml"
        cfg.write_text("agent:\n  permissions:\n    profile: normal\n")
        monkeypatch.chdir(tmp_path)
        from datus.configuration.agent_config_loader import load_agent_config

        config = load_agent_config(reload=True, config=str(cfg), permission_mode="dangerous")
        assert config.active_profile_name == "dangerous"

    def test_load_agent_config_without_permissions_section(self, tmp_path, monkeypatch):
        cfg = tmp_path / "agent.yml"
        cfg.write_text("agent: {}\n")
        monkeypatch.chdir(tmp_path)
        from datus.configuration.agent_config_loader import load_agent_config

        config = load_agent_config(reload=True, config=str(cfg), permission_mode="auto")
        assert config.active_profile_name == "auto"


# ---------------------------------------------------------------------------
# get_plugin_paths
# ---------------------------------------------------------------------------


class TestGetPluginPaths:
    """``get_plugin_paths`` reads ``agent.plugin_paths`` without an AgentConfig."""

    def test_reads_string_entries(self, tmp_path):
        from datus.configuration.agent_config_loader import get_plugin_paths

        cfg = tmp_path / "agent.yml"
        cfg.write_text(yaml.safe_dump({"agent": {"plugin_paths": ["/opt/plugins/foo", "  ~/dev/bar ", "", 42, None]}}))
        assert get_plugin_paths(str(cfg)) == ["/opt/plugins/foo", "~/dev/bar"]

    def test_missing_key_returns_empty(self, tmp_path):
        from datus.configuration.agent_config_loader import get_plugin_paths

        cfg = tmp_path / "agent.yml"
        cfg.write_text(yaml.safe_dump({"agent": {}}))
        assert get_plugin_paths(str(cfg)) == []

    def test_non_list_value_returns_empty(self, tmp_path):
        from datus.configuration.agent_config_loader import get_plugin_paths

        cfg = tmp_path / "agent.yml"
        cfg.write_text(yaml.safe_dump({"agent": {"plugin_paths": "/opt/plugins/foo"}}))
        assert get_plugin_paths(str(cfg)) == []

    def test_unreadable_config_returns_empty(self, tmp_path, monkeypatch):
        from datus.configuration.agent_config_loader import get_plugin_paths

        monkeypatch.chdir(tmp_path)  # no conf/agent.yml anywhere
        with patch("datus.configuration.agent_config_loader.Path.home", return_value=tmp_path / "noexist"):
            assert get_plugin_paths() == []

    def test_invalid_yaml_returns_empty(self, tmp_path):
        from datus.configuration.agent_config_loader import get_plugin_paths

        cfg = tmp_path / "agent.yml"
        cfg.write_text("agent: [unbalanced")
        assert get_plugin_paths(str(cfg)) == []
