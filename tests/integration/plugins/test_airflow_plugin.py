# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Live Airflow plugin integration through the chat agent."""

import json
import os
import sqlite3

import pytest
import requests
import yaml

AIRFLOW_URL = os.environ.get("AIRFLOW_URL", "http://localhost:8080/api/v1")
AIRFLOW_USER = os.environ.get("AIRFLOW_USER", "admin")
AIRFLOW_PASS = os.environ.get("AIRFLOW_PASSWORD", "admin")


@pytest.fixture(scope="module")
def scheduler_deepseek_key():
    if not os.environ.get("DEEPSEEK_API_KEY"):
        if os.environ.get("DATUS_STRICT_NIGHTLY_REQUIREMENTS") == "1":
            pytest.fail("Scheduler nightly tests require DEEPSEEK_API_KEY", pytrace=False)
        pytest.skip("DEEPSEEK_API_KEY not set")


@pytest.mark.nightly
@pytest.mark.product_e2e
@pytest.mark.timeout(360)
def test_chat_reads_live_airflow_version_through_plugin(
    airflow_plugin_source, managed_plugin_runtime, scheduler_deepseek_key, tmp_path, monkeypatch
):
    """Exercise the documented main-agent/plugin entry point against the Compose service."""
    monkeypatch.setenv("AIRFLOW_PASSWORD", AIRFLOW_PASS)
    version = requests.get(f"{AIRFLOW_URL}/version", auth=(AIRFLOW_USER, AIRFLOW_PASS), timeout=10)
    version.raise_for_status()
    server_version = version.json()["version"]
    assert server_version

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with sqlite3.connect(workspace / "data.sqlite") as db:
        db.execute("CREATE TABLE sample(id INTEGER)")
    managed_plugin_runtime.install(airflow_plugin_source)
    plugin_home = managed_plugin_runtime.home / ".datus"
    config_file = plugin_home / "conf" / "agent.yml"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(
        yaml.safe_dump(
            {
                "agent": {
                    "home": str(plugin_home),
                    "project_root": str(workspace),
                    "project_name": "nightly_airflow",
                    "target": "deepseek",
                    "models": {
                        "deepseek": {
                            "type": "deepseek",
                            "model": "${CI_DEEPSEEK_MODEL_NAME:-deepseek-v4-flash}",
                            "api_key": "${DEEPSEEK_API_KEY}",
                        }
                    },
                    "nodes": {"chat": {"model": "deepseek"}},
                    "services": {"datasources": {"sample": {"type": "sqlite", "uri": str(workspace / "data.sqlite")}}},
                    "plugins": {
                        "airflow": {
                            "local": {
                                "default": True,
                                "api_base_url": AIRFLOW_URL,
                                "username": AIRFLOW_USER,
                                "password": "${AIRFLOW_PASSWORD}",
                                "allow_commands": "version",
                            }
                        }
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    # The config sits at the isolated HOME's default path, so the CLI and the plugin subprocess it
    # spawns resolve the same file without --config. Passing --config to the CLI invites the model to
    # copy it into `datus airflow ...`, which the permission rules never auto-allow by design.
    run = managed_plugin_runtime.run(
        "--datasource",
        "sample",
        "--print",
        "Use the installed Airflow plugin's version command on profile local, "
        "run as `datus airflow --profile local version` without `--config` "
        "(this session's configuration is already active). "
        "What exact Apache Airflow server version is running there?",
        cwd=workspace,
        timeout=300,
    )
    contents = [item for line in run.stdout.splitlines() if line.strip() for item in json.loads(line)["content"]]
    commands = [
        item["payload"].get("toolParams", {}).get("command", "")
        for item in contents
        if item["type"] == "call-tool" and item["payload"].get("toolName") == "bash"
    ]
    assert any("datus airflow" in command and "version" in command for command in commands), commands
    answers = [item["payload"]["content"] for item in contents if item["type"] == "markdown"]
    assert answers and server_version in answers[-1], answers
