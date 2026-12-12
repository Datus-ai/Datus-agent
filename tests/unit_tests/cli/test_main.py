# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Unit tests for datus/cli/main.py — ArgumentParser, Application, main().

All external dependencies (DatusCLI, run_web_interface, configure_logging) are mocked.
"""

import argparse
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml

import datus
from datus.cli.main import Application, ArgumentParser

# ---------------------------------------------------------------------------
# Tests: ArgumentParser
# ---------------------------------------------------------------------------


class TestArgumentParser:
    def test_help_explains_headless_permission_modes(self, capsys):
        ap = ArgumentParser()
        with pytest.raises(SystemExit) as exc:
            ap.parser.parse_args(["--help"])
        assert exc.value.code == 0
        help_text = " ".join(capsys.readouterr().out.split())
        assert "'normal': ASK calls without automatic approval fail" in help_text
        assert "'auto': AI review for eligible Bash/SQL ASK calls" in help_text
        assert "'dangerous': allow actions by default" in help_text
        assert "Explicit deny rules and filesystem protections still apply" in help_text

    def test_init_creates_parser(self):
        ap = ArgumentParser()
        assert isinstance(ap.parser, argparse.ArgumentParser)

    def test_parse_args_defaults(self):
        ap = ArgumentParser()
        with patch.object(sys, "argv", ["datus"]):
            args = ap.parse_args()
        assert args.db_type == "sqlite"
        assert getattr(args, "debug", False) is False
        assert args.no_color is False
        assert args.datasource == ""
        assert args.print_mode is None
        assert args.web is False
        assert args.resume is None

    def test_parse_args_debug_flag(self):
        ap = ArgumentParser()
        with patch.object(sys, "argv", ["datus", "--debug", "--datasource", "ns1"]):
            args = ap.parse_args()
        assert args.debug is True
        assert args.datasource == "ns1"

    def test_parse_args_print(self):
        ap = ArgumentParser()
        with patch.object(sys, "argv", ["datus", "--datasource", "ns1", "--print", "hello"]):
            args = ap.parse_args()
        assert args.print_mode == "hello"

    def test_parse_args_print_short(self):
        ap = ArgumentParser()
        with patch.object(sys, "argv", ["datus", "--datasource", "ns1", "-p", "hello"]):
            args = ap.parse_args()
        assert args.print_mode == "hello"

    def test_parse_args_resume(self):
        ap = ArgumentParser()
        with patch.object(sys, "argv", ["datus", "--datasource", "ns1", "--print", "hello", "--resume", "sess_123"]):
            args = ap.parse_args()
        assert args.resume == "sess_123"

    def test_parse_args_orchestrator_tools(self):
        ap = ArgumentParser()
        with patch.object(sys, "argv", ["datus", "--datasource", "ns1", "--print", "hello", "--orchestrator-tools"]):
            args = ap.parse_args()
        assert args.orchestrator_tools is True

    def test_parse_args_plan_mode(self):
        ap = ArgumentParser()
        with patch.object(sys, "argv", ["datus", "--datasource", "ns1", "--print", "hello", "--plan-mode"]):
            args = ap.parse_args()
        assert args.plan_mode is True

    def test_parse_args_plan_mode_default_off(self):
        ap = ArgumentParser()
        with patch.object(sys, "argv", ["datus", "--datasource", "ns1", "--print", "hello"]):
            args = ap.parse_args()
        assert args.plan_mode is False

    def test_parse_args_web(self):
        ap = ArgumentParser()
        with patch.object(sys, "argv", ["datus", "--datasource", "ns1", "--web"]):
            args = ap.parse_args()
        assert args.web is True

    def test_print_and_web_are_mutually_exclusive(self):
        ap = ArgumentParser()
        with patch.object(sys, "argv", ["datus", "--web", "--print", "hello"]):
            with pytest.raises(SystemExit):
                ap.parse_args()


# ---------------------------------------------------------------------------
# Tests: Application.run
# ---------------------------------------------------------------------------


class TestApplicationRun:
    def test_run_no_datasource_repl_proceeds(self):
        """REPL mode proceeds even with no datasource (user configures via /datasource)."""
        app = Application()
        mock_args = SimpleNamespace(
            debug=False, datasource="", print_mode=None, web=False, resume=None, proxy_tools=None, config=None
        )
        mock_cli = MagicMock()
        mock_cli.agent_config.services.default_datasource = None
        with (
            patch.object(app.arg_parser, "parse_args", return_value=mock_args),
            patch("datus.cli.main.configure_entrypoint_logging"),
            patch.object(app, "_ensure_project_config"),
            patch("datus.cli.repl.DatusCLI", return_value=mock_cli) as mock_cli_cls,
        ):
            app.run()
        mock_cli_cls.assert_called_once_with(mock_args, reload_config=False)
        mock_cli.run.assert_called_once()

    def test_run_no_datasource_non_repl_exits(self):
        """Non-REPL modes (--print) exit when no datasource is found."""
        app = Application()
        mock_args = SimpleNamespace(
            debug=False, datasource="", print_mode="query", web=False, resume=None, proxy_tools=None, config=None
        )
        with (
            patch.object(app.arg_parser, "parse_args", return_value=mock_args),
            patch("datus.cli.main.configure_entrypoint_logging"),
            patch.object(app, "_resolve_default_datasource", return_value=""),
            patch("datus.cli.repl.DatusCLI") as mock_cli_cls,
        ):
            app.run()
        mock_cli_cls.assert_not_called()

    def test_resume_without_print_mode_enters_repl(self):
        """``--resume <id>`` without ``-p`` is now valid: it enters the REPL
        and the CLI's ``_auto_resume_if_requested`` replays the session before
        the first prompt (same effect as typing ``/resume <id>`` after start)."""
        app = Application()
        mock_args = SimpleNamespace(
            debug=False, datasource="ns1", print_mode=None, web=False, resume="sess_123", proxy_tools=None, config=None
        )
        with (
            patch.object(app.arg_parser, "parse_args", return_value=mock_args),
            patch("datus.cli.main.configure_entrypoint_logging"),
            patch.object(app, "_ensure_project_config"),
            patch("datus.cli.repl.DatusCLI") as mock_cli_cls,
        ):
            app.run()
        mock_cli_cls.assert_called_once_with(mock_args, reload_config=False)

    @pytest.mark.parametrize("datasource", ["", "ns1"])
    def test_proxy_tools_without_print_mode_errors(self, tmp_path, monkeypatch, capsys, datasource):
        from datus.configuration import agent_config_loader

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(agent_config_loader, "CONFIGURATION_MANAGER", None)
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
        project_override = tmp_path / ".datus" / "config.yml"
        project_override.parent.mkdir()
        project_override.write_text("{}\n", encoding="utf-8")
        argv = ["datus-cli", "--proxy_tools", "*"]
        if datasource:
            argv.extend(["--datasource", datasource])
        monkeypatch.setattr(sys, "argv", argv)

        with patch("datus.cli.main.configure_entrypoint_logging"), pytest.raises(SystemExit) as error:
            Application().run()

        assert error.value.code == 2
        assert "--proxy_tools requires --print mode" in capsys.readouterr().err
        assert (tmp_path / "home" / ".datus" / "conf" / "agent.yml").is_file() == (datasource == "")

    def test_orchestrator_tools_without_print_mode_errors(self):
        """Verify that --orchestrator-tools without --print raises SystemExit."""
        app = Application()
        mock_args = SimpleNamespace(
            debug=False,
            datasource="ns1",
            print_mode=None,
            web=False,
            resume=None,
            proxy_tools=None,
            orchestrator_tools=True,
            config=None,
        )
        with (
            patch.object(app.arg_parser, "parse_args", return_value=mock_args),
            patch("datus.cli.main.configure_entrypoint_logging"),
            patch.object(app, "_ensure_project_config"),
        ):
            with pytest.raises(SystemExit):
                app.run()

    def test_plan_mode_without_print_mode_errors(self):
        """Verify that --plan-mode without --print raises SystemExit."""
        app = Application()
        mock_args = SimpleNamespace(
            debug=False,
            datasource="ns1",
            print_mode=None,
            web=False,
            resume=None,
            proxy_tools=None,
            orchestrator_tools=False,
            plan_mode=True,
            config=None,
        )
        with (
            patch.object(app.arg_parser, "parse_args", return_value=mock_args),
            patch("datus.cli.main.configure_entrypoint_logging"),
            patch.object(app, "_ensure_project_config"),
        ):
            with pytest.raises(SystemExit):
                app.run()

    def test_run_print_mode(self):
        app = Application()
        mock_args = SimpleNamespace(
            debug=False,
            datasource="ns1",
            print_mode="hello world",
            web=False,
            resume=None,
            proxy_tools=None,
            config=None,
        )
        mock_runner = MagicMock()
        with (
            patch.object(app.arg_parser, "parse_args", return_value=mock_args),
            patch("datus.cli.main.configure_entrypoint_logging"),
            patch.object(app, "_ensure_project_config") as mock_ensure,
            patch("datus.cli.print_mode.PrintModeRunner", return_value=mock_runner) as MockRunner,
        ):
            app.run()
        # print_mode skips the project-config wizard
        mock_ensure.assert_not_called()
        MockRunner.assert_called_once_with(mock_args)
        mock_runner.run.assert_called_once()

    def test_run_interactive_mode(self):
        app = Application()
        mock_args = SimpleNamespace(
            debug=False, datasource="ns1", print_mode=None, web=False, resume=None, proxy_tools=None, config=None
        )
        mock_cli = MagicMock()
        with (
            patch.object(app.arg_parser, "parse_args", return_value=mock_args),
            patch("datus.cli.main.configure_entrypoint_logging"),
            patch.object(app, "_ensure_project_config") as mock_ensure,
            patch("datus.cli.repl.DatusCLI", return_value=mock_cli) as MockCLI,
        ):
            app.run()
        mock_ensure.assert_called_once_with(mock_args)
        MockCLI.assert_called_once_with(mock_args, reload_config=False)
        mock_cli.run.assert_called_once()

    @pytest.mark.parametrize(
        ("saved_default", "explicit_datasource", "config_builds", "yaml_reads"),
        [(None, "", 2, 2), ("project", "", 1, 1), ("project", "base", 1, 1), ("removed", "", 1, 2)],
    )
    def test_repl_reuses_config_for_datasource_selection(
        self, tmp_path, monkeypatch, saved_default, explicit_datasource, config_builds, yaml_reads
    ):
        from datus.cli.repl import DatusCLI
        from datus.configuration import agent_config_loader
        from datus.configuration.agent_config import AgentConfig
        from datus.tools.db_tools import db_manager

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(agent_config_loader, "CONFIGURATION_MANAGER", None)
        monkeypatch.setattr(db_manager, "_cli_cache", {})
        monkeypatch.setattr(DatusCLI, "_async_init_agent", lambda self: None)
        monkeypatch.setenv("DATUS_TUI", "0")
        datasources = {}
        for name in ("base", "project"):
            database = tmp_path / f"{name}.sqlite"
            with sqlite3.connect(database) as connection:
                connection.execute("CREATE TABLE sample(name TEXT)")
                connection.execute("INSERT INTO sample VALUES (?)", (name,))
            datasources[name] = {"type": "sqlite", "uri": str(database), "default": name == "base"}
        config_path = tmp_path / "agent.yml"

        def write_base_config():
            config = {"agent": {"home": str(tmp_path / "home"), "services": {"datasources": datasources}}}
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

        write_base_config()
        project_config_path = tmp_path / ".datus" / "config.yml"
        if saved_default:
            project_config_path.parent.mkdir()
            project_config_path.write_text(f"default_datasource: {saved_default}\n", encoding="utf-8")
        if saved_default == "removed":

            def select_replacement(*args, **kwargs):
                datasources["project"]["uri"] = datasources["base"]["uri"]
                write_base_config()
                return "project"

            monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
            monkeypatch.setattr("datus.cli._cli_utils.select_choice", select_replacement)

        project_default = "project" if saved_default else "base"
        expected_datasource = explicit_datasource or project_default
        expected_database = "base" if saved_default == "removed" else expected_datasource

        def check_repl(cli):
            try:
                assert cli.agent_config.current_datasource == expected_datasource
                assert cli.agent_config.filesystem_strict is True
                assert cli.cli_context.current_db_name == expected_database
                assert cli.db_connector.execute_query("SELECT name FROM sample", result_format="list").sql_return == [
                    {"name": expected_database}
                ]
            finally:
                cli.close()

        monkeypatch.setattr(DatusCLI, "run", check_repl)
        args = ["datus-cli", "--config", str(config_path), "--filesystem-strict"]
        if explicit_datasource:
            args.extend(["--datasource", explicit_datasource])
        monkeypatch.setattr(sys, "argv", args)
        manager = agent_config_loader.ConfigurationManager
        with (
            patch("datus.cli.main.configure_entrypoint_logging"),
            patch.object(AgentConfig, "__init__", autospec=True, side_effect=AgentConfig.__init__) as build_config,
            patch.object(manager, "_load", autospec=True, side_effect=manager._load) as read_config,
        ):
            Application().run()
        assert build_config.call_count == config_builds
        assert read_config.call_count == yaml_reads
        assert yaml.safe_load(project_config_path.read_text(encoding="utf-8"))["default_datasource"] == project_default

    def test_run_web_mode(self):
        app = Application()
        mock_args = SimpleNamespace(
            debug=False, datasource="ns1", print_mode=None, web=True, resume=None, proxy_tools=None, config=None
        )
        with (
            patch.object(app.arg_parser, "parse_args", return_value=mock_args),
            patch("datus.cli.main.configure_entrypoint_logging"),
            patch.object(app, "_ensure_project_config") as mock_ensure,
            patch.object(app, "_run_web_interface") as mock_web,
        ):
            app.run()
        # web mode also skips the wizard
        mock_ensure.assert_not_called()
        mock_web.assert_called_once_with(mock_args)


class TestEnsureProjectConfig:
    def test_creates_minimal_config_when_missing(self):
        app = Application()
        args = SimpleNamespace(config=None)
        mock_path = MagicMock()
        mock_path.exists.return_value = False
        mock_base = MagicMock()
        mock_base.services.default_datasource = "bench"
        mock_base.services.datasources = {"bench": MagicMock(type="sqlite")}
        with (
            patch("datus.configuration.project_config.project_config_path", return_value=mock_path),
            patch("datus.configuration.agent_config_loader.load_agent_config", return_value=mock_base) as mock_load,
            patch("datus.configuration.project_config.save_project_override") as mock_save,
        ):
            app._ensure_project_config(args)
        mock_load.assert_called_once()
        mock_save.assert_called_once()
        saved = mock_save.call_args.args[0]
        assert saved.target is None
        assert saved.default_datasource == "bench"

    def test_idempotent_when_file_exists(self):
        """File exists + override empty → neither wizard nor repair runs.

        ``load_project_override`` is mocked to ``None`` so the repair path
        short-circuits before touching the real YAML loader.
        """
        app = Application()
        args = SimpleNamespace(config=None)
        mock_path = MagicMock()
        mock_path.exists.return_value = True
        with (
            patch("datus.configuration.project_config.project_config_path", return_value=mock_path),
            patch("datus.configuration.agent_config_loader.load_agent_config") as mock_load,
            patch("datus.cli.project_init.run_project_init") as mock_wizard,
            patch("datus.configuration.project_config.load_project_override", return_value=None),
        ):
            app._ensure_project_config(args)
        mock_load.assert_not_called()
        mock_wizard.assert_not_called()

    def test_raises_when_base_config_fails(self):
        app = Application()
        args = SimpleNamespace(config=None)
        mock_path = MagicMock()
        mock_path.exists.return_value = False
        with (
            patch("datus.configuration.project_config.project_config_path", return_value=mock_path),
            patch(
                "datus.configuration.agent_config_loader.load_agent_config",
                side_effect=RuntimeError("boom"),
            ),
            patch("datus.configuration.project_config.save_project_override") as mock_save,
        ):
            with pytest.raises(RuntimeError, match="boom"):
                app._ensure_project_config(args)
        mock_save.assert_not_called()


class TestRepairProjectOverrides:
    """``_repair_project_overrides`` silently clears stale model targets
    and re-prompts only for stale default_database. The CLI starts with
    no active model and the user can configure one via ``/model``."""

    def _raw_agent(self, models, datasources):
        service_dbs = {name: {"type": db_type} for name, db_type in datasources.items()}
        return {"models": {name: {} for name in models}, "services": {"datasources": service_dbs}}

    def _mock_mgr(self, raw):
        mgr = MagicMock()
        mgr.data = raw
        return mgr

    def test_returns_when_override_is_none(self):
        """No overlay file → nothing to validate; must not touch loader."""
        app = Application()
        args = SimpleNamespace(config=None)
        with (
            patch("datus.configuration.project_config.load_project_override", return_value=None),
            patch("datus.configuration.agent_config_loader.configuration_manager") as mock_cfg_mgr,
            patch("datus.configuration.project_config.save_project_override") as mock_save,
        ):
            app._repair_project_overrides(args)
        mock_cfg_mgr.assert_not_called()
        mock_save.assert_not_called()

    def test_skips_when_all_valid(self):
        """All override values match the base config → no prompt, no save."""
        from datus.configuration.project_config import ProjectOverride

        app = Application()
        args = SimpleNamespace(config=None)
        override = ProjectOverride(target="claude", default_datasource="bench")
        raw = self._raw_agent(["claude", "deepseek"], {"bench": "sqlite"})
        with (
            patch("datus.configuration.project_config.load_project_override", return_value=override),
            patch(
                "datus.configuration.agent_config_loader.configuration_manager",
                return_value=self._mock_mgr(raw),
            ),
            patch("datus.cli._cli_utils.select_choice") as mock_pick,
            patch("datus.configuration.project_config.save_project_override") as mock_save,
        ):
            app._repair_project_overrides(args)
        mock_pick.assert_not_called()
        mock_save.assert_not_called()

    def test_clears_stale_target_silently(self):
        """Stale target → cleared to None (no prompt), db kept, config saved."""
        from datus.configuration.project_config import ProjectOverride

        app = Application()
        args = SimpleNamespace(config=None)
        override = ProjectOverride(target="claude-sonnet", default_datasource="bench")
        raw = self._raw_agent(["claude", "deepseek"], {"bench": "sqlite"})
        with (
            patch("datus.configuration.project_config.load_project_override", return_value=override),
            patch(
                "datus.configuration.agent_config_loader.configuration_manager",
                return_value=self._mock_mgr(raw),
            ),
            patch("datus.cli._cli_utils.select_choice") as mock_pick,
            patch("datus.configuration.project_config.save_project_override") as mock_save,
        ):
            app._repair_project_overrides(args)
        mock_pick.assert_not_called()
        mock_save.assert_called_once()
        (saved_override,) = mock_save.call_args.args
        assert saved_override.target is None
        assert saved_override.default_datasource == "bench"

    def test_repairs_stale_default_datasource(self):
        """Stale default_datasource → prompt only for db; keep valid target."""
        from datus.configuration.project_config import ProjectOverride

        app = Application()
        args = SimpleNamespace(config=None)
        override = ProjectOverride(target="claude", default_datasource="benchmark1")
        raw = self._raw_agent(["claude", "deepseek"], {"bench": "sqlite"})
        with (
            patch("datus.configuration.project_config.load_project_override", return_value=override),
            patch(
                "datus.configuration.agent_config_loader.configuration_manager",
                return_value=self._mock_mgr(raw),
            ),
            patch("datus.cli._cli_utils.select_choice", return_value="bench") as mock_pick,
            patch("datus.configuration.project_config.save_project_override") as mock_save,
            patch("sys.stdin") as mock_stdin,
        ):
            mock_stdin.isatty.return_value = True
            app._repair_project_overrides(args)
        assert mock_pick.call_count == 1
        mock_save.assert_called_once()
        (saved_override,) = mock_save.call_args.args
        assert saved_override.target == "claude"
        assert saved_override.default_datasource == "bench"

    def test_repairs_both_fields(self):
        """Both stale → target cleared silently, db prompted, both saved."""
        from datus.configuration.project_config import ProjectOverride

        app = Application()
        args = SimpleNamespace(config=None)
        override = ProjectOverride(target="claude1", default_datasource="benchmark1")
        raw = self._raw_agent(["claude", "deepseek"], {"bench": "sqlite"})
        with (
            patch("datus.configuration.project_config.load_project_override", return_value=override),
            patch(
                "datus.configuration.agent_config_loader.configuration_manager",
                return_value=self._mock_mgr(raw),
            ),
            patch("datus.cli._cli_utils.select_choice", return_value="bench") as mock_pick,
            patch("datus.configuration.project_config.save_project_override") as mock_save,
            patch("sys.stdin") as mock_stdin,
        ):
            mock_stdin.isatty.return_value = True
            app._repair_project_overrides(args)
        assert mock_pick.call_count == 1
        mock_save.assert_called_once()
        (saved_override,) = mock_save.call_args.args
        assert saved_override.target is None
        assert saved_override.default_datasource == "bench"

    def test_clears_target_when_base_has_no_models(self):
        """Base config has no models → target cleared silently, no error."""
        from datus.configuration.project_config import ProjectOverride

        app = Application()
        args = SimpleNamespace(config=None)
        override = ProjectOverride(target="claude-sonnet", default_datasource=None)
        raw = self._raw_agent([], {"bench": "sqlite"})
        with (
            patch("datus.configuration.project_config.load_project_override", return_value=override),
            patch(
                "datus.configuration.agent_config_loader.configuration_manager",
                return_value=self._mock_mgr(raw),
            ),
            patch("datus.cli._cli_utils.select_choice") as mock_pick,
            patch("datus.configuration.project_config.save_project_override") as mock_save,
        ):
            app._repair_project_overrides(args)
        mock_pick.assert_not_called()
        mock_save.assert_called_once()
        saved = mock_save.call_args.args[0]
        assert saved.target is None

    def test_stale_target_no_tty_still_clears(self):
        """Stale target + non-interactive stdin → target cleared silently (no prompt needed)."""
        from datus.configuration.project_config import ProjectOverride

        app = Application()
        args = SimpleNamespace(config=None)
        override = ProjectOverride(target="claude-sonnet", default_datasource=None)
        raw = self._raw_agent(["claude", "deepseek"], {"bench": "sqlite"})
        with (
            patch("datus.configuration.project_config.load_project_override", return_value=override),
            patch(
                "datus.configuration.agent_config_loader.configuration_manager",
                return_value=self._mock_mgr(raw),
            ),
            patch("datus.cli._cli_utils.select_choice") as mock_pick,
            patch("datus.configuration.project_config.save_project_override") as mock_save,
        ):
            app._repair_project_overrides(args)
        mock_pick.assert_not_called()
        mock_save.assert_called_once()
        saved = mock_save.call_args.args[0]
        assert saved.target is None

    def test_stale_db_no_tty_raises(self):
        """Stale default_database + non-interactive stdin → raise because db needs interactive prompt."""
        from datus.configuration.project_config import ProjectOverride
        from datus.utils.exceptions import DatusException

        app = Application()
        args = SimpleNamespace(config=None)
        override = ProjectOverride(target=None, default_datasource="gone_db")
        raw = self._raw_agent(["claude"], {"bench": "sqlite"})
        with (
            patch("datus.configuration.project_config.load_project_override", return_value=override),
            patch(
                "datus.configuration.agent_config_loader.configuration_manager",
                return_value=self._mock_mgr(raw),
            ),
            patch("datus.configuration.project_config.save_project_override") as mock_save,
            patch("sys.stdin") as mock_stdin,
        ):
            mock_stdin.isatty.return_value = False
            with pytest.raises(DatusException) as exc_info:
                app._repair_project_overrides(args)
        assert "stdin is not a TTY" in str(exc_info.value)
        mock_save.assert_not_called()


class TestResolveDefaultDatabase:
    def _make_config(self, datasources: dict, default: str = ""):
        cfg = MagicMock()
        cfg.services.datasources = datasources
        cfg.services.default_datasource = default
        return cfg

    def test_returns_service_default_datasource(self):
        """_resolve_default_datasource is now a thin wrapper over
        config.services.default_datasource — the overlay is applied upstream by
        _apply_project_override, so this function just reads the resolved
        value. We verify the resolved value wins regardless of the base
        agent.yml: the mock returns "b" directly."""
        app = Application()
        args = SimpleNamespace(config=None)
        config = self._make_config({"a": MagicMock(type="sqlite"), "b": MagicMock(type="duckdb")}, default="b")
        with patch("datus.configuration.agent_config_loader.load_agent_config", return_value=config):
            result = app._resolve_default_datasource(args)
        assert result == "b"

    def test_falls_through_to_base_default(self):
        app = Application()
        args = SimpleNamespace(config=None)
        config = self._make_config({"a": MagicMock(type="sqlite")}, default="a")
        with patch("datus.configuration.agent_config_loader.load_agent_config", return_value=config):
            result = app._resolve_default_datasource(args)
        assert result == "a"

    def test_no_databases_returns_empty(self):
        app = Application()
        args = SimpleNamespace(config=None)
        config = self._make_config({}, default="")
        with (
            patch("datus.configuration.agent_config_loader.load_agent_config", return_value=config),
        ):
            result = app._resolve_default_datasource(args)
        assert result == ""


# ---------------------------------------------------------------------------
# Tests: Application._run_web_interface
# ---------------------------------------------------------------------------


class TestRunWebInterface:
    def test_delegates_to_run_web_interface(self):
        app = Application()
        mock_args = SimpleNamespace(datasource="ns1")
        with patch("datus.cli.web.run_web_interface") as mock_web:
            with patch.dict("sys.modules", {"datus.cli.web": MagicMock(run_web_interface=mock_web)}):
                app._run_web_interface(mock_args)
        mock_web.assert_called_once_with(mock_args)


# ---------------------------------------------------------------------------
# Tests: main() entry point
# ---------------------------------------------------------------------------


class TestMain:
    @pytest.mark.parametrize(
        ("entrypoint", "arguments", "expected"),
        [
            ("cli_main", ["--help"], "usage:"),
            ("cli_main", ["-v"], "Datus CLI"),
            ("cli_main", ["plugin", "--help"], "usage: datus plugin"),
            ("cli_main", ["upgrade", "--help"], "usage: datus upgrade"),
            ("cli_main", ["skill", "--help"], "skill"),
            ("agent_main", ["--help"], "usage:"),
        ],
    )
    def test_help_and_version_leave_runtime_unloaded(self, tmp_path, entrypoint, arguments, expected):
        config_path = tmp_path / "agent.yml"
        config_path.write_text(
            "agent:\n  logging:\n    level: ${DATUS_STARTUP_TEST_LOG_LEVEL:-INFO}\n", encoding="utf-8"
        )
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import sys
from datus import entrypoints
from datus.utils.path_manager import set_current_path_manager

set_current_path_manager("test-home")
entrypoint, *arguments = sys.argv[1:]
sys.argv = ["datus", *arguments]
try:
    raise SystemExit(getattr(entrypoints, entrypoint)())
finally:
    runtime = {
        "datus.agent.agent", "datus.cli.autocomplete", "datus.multi_round_benchmark",
        "datus.observability.manager", "datus.tools.db_tools",
    }
    loaded = runtime.intersection(sys.modules)
    assert not loaded, sorted(loaded)
""",
                entrypoint,
                *arguments,
            ],
            cwd=tmp_path,
            env={
                **os.environ,
                "PYTHONPATH": str(Path(datus.__file__).resolve().parents[1]),
                "DATUS_CONFIG": str(config_path),
            },
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        assert expected in result.stdout

    def test_main_delegates_to_app_run(self):
        from datus.cli.main import main

        with (
            patch.object(sys, "argv", ["datus"]),
            patch("datus.cli.main.Application") as MockApp,
        ):
            mock_app = MagicMock()
            MockApp.return_value = mock_app
            main()
        mock_app.run.assert_called_once()

    def test_main_skill_subcommand(self):
        """main() delegates to skill handler when first arg is 'skill'.

        The mocked ``sys.exit`` must raise ``SystemExit`` (like the real one) so
        execution actually stops at the skill dispatch. A silent no-op lets
        ``main()`` fall through into ``Application().run()``, whose argparse
        rejects ``skill list`` and — because ``sys.exit`` is still a no-op —
        returns a partial Namespace that ends up launching the interactive REPL,
        which blocks on prompt_toolkit stdin.
        """
        from datus.cli.main import main

        mock_skill_args = SimpleNamespace(debug=False, subcommand="skill")
        mock_parser = MagicMock()
        mock_parser.parse_args.return_value = mock_skill_args

        mock_main_mod = MagicMock()
        mock_main_mod.create_parser.return_value = mock_parser

        mock_skill_cli = MagicMock()
        mock_skill_cli.run_skill_command.return_value = 0

        with (
            patch.object(sys, "argv", ["datus", "skill", "list"]),
            patch("datus.cli.main.configure_entrypoint_logging"),
            patch.dict(
                "sys.modules",
                {
                    "datus.main": mock_main_mod,
                    "datus.cli.skill_cli": mock_skill_cli,
                },
            ),
            patch("sys.exit", side_effect=SystemExit) as mock_exit,
        ):
            with pytest.raises(SystemExit):
                main()
        mock_exit.assert_any_call(0)
        mock_skill_cli.run_skill_command.assert_called_once_with(mock_skill_args)

    def test_main_package_subcommand(self):
        """main() delegates to the package handler when first arg is 'package'.

        Same ``sys.exit`` hazard as the skill test above: it must raise
        ``SystemExit`` so execution stops at the dispatch instead of falling
        through into the interactive REPL.
        """
        from datus.cli.main import main

        mock_package_cli = MagicMock()
        mock_package_cli.run_package_command.return_value = 0

        with (
            patch.object(sys, "argv", ["datus", "package", "--yes"]),
            patch("datus.cli.main.configure_entrypoint_logging"),
            patch.dict("sys.modules", {"datus.cli.package_cli": mock_package_cli}),
            patch("sys.exit", side_effect=SystemExit) as mock_exit,
        ):
            with pytest.raises(SystemExit):
                main()
        mock_exit.assert_any_call(0)
        mock_package_cli.run_package_command.assert_called_once_with(["--yes"])
