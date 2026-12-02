"""Use the documented connector profiles on the credentialed nightly runner."""

import os
from pathlib import Path

import pytest
import yaml

from datus.configuration.agent_config import DbConfig
from datus.tools.db_tools.db_manager import DBManager

EXTERNAL_PROFILES = (
    "athena",
    "aurora_mysql",
    "aurora_postgresql",
    "bigquery",
    "clickzetta",
    "dws",
    "hologres",
    "maxcompute",
    "oracle",
    "redshift",
)


@pytest.mark.nightly
@pytest.mark.parametrize("profile_name", EXTERNAL_PROFILES)
def test_configured_datasource_executes_query(profile_name):
    path = os.environ.get("DATUS_E2E_DATASOURCES_FILE")
    assert path, "Set DATUS_E2E_DATASOURCES_FILE to a runner-owned YAML file with agent.services.datasources"
    profiles = yaml.safe_load(Path(path).read_text())["agent"]["services"]["datasources"]
    profile = profiles[profile_name]
    config = DbConfig.filter_kwargs(DbConfig, profile)
    assert config.type == profile_name.removeprefix("aurora_")
    assert (config.extra or {}).get("aurora", False) is profile_name.startswith("aurora_")
    manager = DBManager({profile_name: config})
    try:
        with manager.acquire_conn(profile_name) as connection:
            sql = "SELECT 17 + 25 AS result" + (" FROM dual" if profile_name == "oracle" else "")
            result = connection.execute_query(sql, result_format="list")
            assert result.success is True, f"{profile_name} could not execute the query"
            assert [list(row.values()) for row in result.sql_return] in ([[42]], [["42"]])
    finally:
        manager.close()
