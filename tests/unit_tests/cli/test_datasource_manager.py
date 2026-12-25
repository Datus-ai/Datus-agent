from unittest.mock import patch

import pytest
import yaml

from datus.cli.datasource_manager import DatasourceManager, serialize_datasources
from datus.cli.service_manager import ServiceManager
from datus.configuration.agent_config import AgentConfig, DbConfig, ServicesConfig
from datus.configuration.agent_config_loader import load_agent_config
from tests.conftest import TEST_CONF_DIR


@pytest.fixture
def agent_config(tmp_path) -> AgentConfig:
    # ``home=tmp_path`` pins every derived path inside the pytest-managed
    # tmp dir. The session-level ``_isolate_project_cwd`` autouse fixture
    # already chdir-s into tmp_path, so the yml's relative paths never
    # resolve under the repo root.
    return load_agent_config(config=str(TEST_CONF_DIR / "agent.yml"), home=str(tmp_path), reload=True)


@pytest.fixture
def config_path(tmp_path):
    """Create a temporary config file path for testing."""
    import shutil

    # Copy test config to temp location
    test_config = TEST_CONF_DIR / "agent.yml"
    temp_config = tmp_path / "agent.yml"
    shutil.copy(test_config, temp_config)
    return str(temp_config)


@pytest.fixture
def mock_console():
    """Mock the console to capture output."""
    with patch("datus.cli.datasource_manager.console") as mock_console:
        yield mock_console


@pytest.fixture
def mock_detect_db_connectivity():
    """Mock the database connectivity test."""
    with patch("datus.cli.datasource_manager.detect_db_connectivity") as mock_test:
        mock_test.return_value = (True, "")
        yield mock_test


@pytest.fixture
def mock_save_configuration():
    """Mock the save configuration method."""
    with patch("datus.cli.datasource_manager.DatasourceManager._save_configuration") as mock_save:
        mock_save.return_value = True
        yield mock_save


@pytest.fixture
def mock_prompt():
    """Mock the rich prompt for user input."""
    with (
        patch("datus.cli.datasource_manager.Prompt.ask") as mock_ask,
        patch("datus.cli.datasource_manager.getpass") as mock_getpass,
        patch("datus.cli.datasource_manager.Confirm.ask") as mock_confirm,
    ):
        # Default mocks
        mock_ask.return_value = "non_existent_datasource"
        mock_getpass.return_value = "test_password"
        mock_confirm.return_value = True

        yield mock_ask, mock_getpass, mock_confirm


class TestDatasourceManagerAdd:
    """Test cases for DatasourceManager.add method.

    These tests are marked as acceptance because they depend on:
    - Real connector registry and adapter metadata
    - Interactive prompting with variable number of fields per adapter
    - Database connectivity tests
    """

    def test_add_datasource_empty_name(self, config_path, mock_prompt, mock_console):
        """Test adding datasource with empty name."""
        mock_ask, _, _ = mock_prompt
        mock_ask.return_value = ""  # Empty datasource name

        nm = DatasourceManager(config_path)
        result = nm.add()

        assert result == 1  # 1 means failure
        mock_console.print.assert_called_with("❌ Datasource name cannot be empty")

    def test_add_datasource_already_exists(self, config_path, mock_prompt, mock_console):
        """Test adding datasource that already exists."""
        mock_ask, _, _ = mock_prompt
        nm = DatasourceManager(config_path)
        ns_key = list(nm.agent_config.datasource_configs.keys())[0]
        mock_ask.return_value = ns_key

        result = nm.add()

        assert result == 1  # 1 means failure
        mock_console.print.assert_called_with(f"❌ Datasource '{ns_key}' already exists")

    def test_add_duckdb_datasource_success(
        self, config_path, mock_prompt, mock_detect_db_connectivity, mock_save_configuration, mock_console
    ):
        """Test successfully adding a DuckDB datasource."""
        mock_ask, _, _ = mock_prompt

        # Mock the sequence of user inputs for DuckDB
        mock_ask.side_effect = [
            "test_duckdb",  # datasource name
            "duckdb",  # database type
            "/path/to/test.db",  # connection string
            "False",  # read_only
            "False",  # enable_external_access
            "",  # memory_limit
            "",  # iceberg
        ]

        nm = DatasourceManager(config_path)
        result = nm.add()

        assert result == 0  # 0 means success
        mock_ask.assert_any_call("- Enable external access", default="False")
        # After add, the new entry should be in services.datasources keyed by the requested logical name.
        db_names = set(nm.agent_config.services.datasources.keys())
        assert "test_duckdb" in db_names, f"Expected 'test_duckdb' in services.datasources, got: {db_names}"
        mock_console.print.assert_any_call("✔ Database connection test successful\n")
        mock_console.print.assert_any_call("✔ Datasource 'test_duckdb' added successfully")


class TestDatasourceManagerList:
    """Test cases for DatasourceManager.list method."""

    def test_list_no_datasources(self, config_path):
        """Test listing datasources when none are configured."""
        nm = DatasourceManager(config_path)
        nm.agent_config.services.datasources.clear()

        result = nm.list()

        assert result == 0

    def test_list_with_datasources(self, config_path):
        """Test listing datasources when some are configured."""
        nm = DatasourceManager(config_path)

        result = nm.list()

        assert result == 0


class TestDatasourceManagerDelete:
    """Test cases for DatasourceManager.delete method.

    These tests are marked as acceptance because they depend on real configuration file operations.
    """

    def test_delete_datasource_not_exists(self, config_path, mock_prompt, mock_console):
        """Test deleting datasource when it doesn't exist."""
        mock_ask, _, _ = mock_prompt
        mock_ask.return_value = "non_existent_datasource"

        nm = DatasourceManager(config_path)
        result = nm.delete()

        assert result == 1  # 1 means failure
        mock_console.print.assert_called_with("❌ Datasource 'non_existent_datasource' does not exist")

    def test_delete_datasource_empty_name(self, config_path, mock_prompt, mock_console):
        """Test deleting datasource with empty name."""
        mock_ask, _, _ = mock_prompt
        mock_ask.return_value = ""

        nm = DatasourceManager(config_path)
        result = nm.delete()

        assert result == 1  # 1 means failure
        mock_console.print.assert_called_with("❌ Datasource name cannot be empty")

    def test_delete_datasource_cancelled(self, config_path, mock_prompt, mock_console):
        """Test deleting datasource when user cancels confirmation."""
        mock_ask, _, mock_confirm = mock_prompt
        nm = DatasourceManager(config_path)
        ns_key = list(nm.agent_config.datasource_configs.keys())[0]
        mock_ask.return_value = ns_key
        mock_confirm.return_value = False  # User cancels

        result = nm.delete()

        assert result == 1  # 1 means failure (cancelled)
        mock_console.print.assert_called_with("❌ Datasource deletion cancelled")

    def test_delete_datasource_success(self, config_path, mock_prompt, mock_save_configuration, mock_console):
        """Test successfully deleting a datasource."""
        mock_ask, _, mock_confirm = mock_prompt
        nm = DatasourceManager(config_path)
        ns_key = list(nm.agent_config.datasource_configs.keys())[0]
        mock_ask.return_value = ns_key
        mock_confirm.return_value = True  # User confirms

        result = nm.delete()

        assert result == 0  # 0 means success
        mock_console.print.assert_called_with(f"✔ Datasource '{ns_key}' deleted successfully")

    def test_delete_datasource_save_failed(self, config_path, mock_prompt, mock_save_configuration, mock_console):
        """Test deleting datasource when save fails."""
        mock_ask, _, mock_confirm = mock_prompt
        nm = DatasourceManager(config_path)
        ns_key = list(nm.agent_config.datasource_configs.keys())[0]
        mock_ask.return_value = ns_key
        mock_confirm.return_value = True

        mock_save_configuration.return_value = False  # Save fails

        result = nm.delete()

        assert result == 1  # 1 means failure
        mock_console.print.assert_called_with("❌ Failed to save configuration after deletion")


@pytest.mark.parametrize("db_type", ["postgresql", "sqlite", "duckdb"])
def test_services_serialization_preserves_datasource_identity(db_type):
    """Configuration persistence retains routing identity without passing it to adapters."""

    entry = DbConfig(
        type=db_type, uri=":memory:", host="localhost", datasource_id="stable-source", impersonation_required=True
    )
    services = ServicesConfig(datasources={"warehouse": entry})
    saved = serialize_datasources(services)["warehouse"]
    assert saved["datasource_id"] == entry.datasource_id
    assert saved["impersonation_required"] is True
    assert "datasource_id" not in entry.to_dict()
    assert "impersonation_required" not in entry.to_dict()


def test_adding_sqlite_preserves_duckdb_external_access_on_reload(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "agent.yml"
    warehouse = {"type": "duckdb", "uri": "duckdb:///:memory:", "enable_external_access": True}
    config = {"home": str(tmp_path / "home"), "services": {"datasources": {"warehouse": warehouse}}}
    path.write_text(yaml.safe_dump({"agent": config}), encoding="utf-8")
    manager = DatasourceManager(str(path))
    manager.agent_config.services.datasources["scratch"] = DbConfig(
        type="sqlite", uri="sqlite:///:memory:", extra={"read_only": False}
    )

    assert manager._save_configuration() is True

    reloaded = DatasourceManager(str(path)).agent_config.services.datasources
    assert reloaded["warehouse"].extra["enable_external_access"] is True
    assert reloaded["scratch"].extra["read_only"] is False


@pytest.mark.parametrize("manager_type", [DatasourceManager, ServiceManager])
def test_datasource_save_preserves_raw_service_entries(tmp_path, monkeypatch, manager_type):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "agent.yml"
    config = {
        "home": str(tmp_path / "home"),
        "services": {
            "datasources": {"warehouse": {"type": "duckdb", "uri": "duckdb:///:memory:"}},
            "mcp_servers": {"docs": {"headers": {"Authorization": "Bearer ${MCP_TOKEN}"}}},
            "bi_platforms": {"reporting": {"password": "${BI_PASSWORD}"}},
            "bi_tools": {"legacy": {"api_key": "${BI_API_KEY}"}},
            "schedulers": {"jobs": {"password": "${SCHEDULER_PASSWORD}"}},
        },
    }
    path.write_text(yaml.safe_dump({"agent": config}), encoding="utf-8")
    manager = manager_type(str(path))
    manager.agent_config.services.datasources["warehouse"].default = True

    assert manager._save_configuration() is True

    config["services"]["datasources"]["warehouse"]["default"] = True
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["agent"]["services"] == config["services"]


@pytest.mark.parametrize("manager_type", [DatasourceManager, ServiceManager])
@pytest.mark.parametrize("operation", ["delete", "default"])
def test_datasource_save_preserves_env_credentials(tmp_path, monkeypatch, manager_type, operation):
    monkeypatch.chdir(tmp_path)
    client_secret = "test-databricks-client-secret"
    pg_password = "test-postgres-password"
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", client_secret)
    monkeypatch.setenv("PG_PASSWORD", pg_password)
    monkeypatch.delenv("OPTIONAL_TOKEN", raising=False)
    pg_uri = "postgresql://reader:${PG_PASSWORD}@localhost/warehouse"
    path = tmp_path / "agent.yml"
    config = {
        "home": str(tmp_path / "home"),
        "services": {
            "datasources": {
                "warehouse": {
                    "type": "databricks",
                    "default": True,
                    "extra": {
                        "client_secret": "${DATABRICKS_CLIENT_SECRET}",
                        "connection_options": {"auth": [{"token": "${DATABRICKS_CLIENT_SECRET}"}]},
                        "optional_token": "${OPTIONAL_TOKEN:-}",
                    },
                },
                "postgres": {"type": "postgresql", "password": "${PG_PASSWORD}", "uri": pg_uri},
                "scratch": {"type": "sqlite", "uri": "sqlite:///:memory:"},
            },
        },
    }
    path.write_text(yaml.safe_dump({"agent": config}), encoding="utf-8")
    manager = manager_type(str(path))
    datasources = manager.agent_config.services.datasources

    if operation == "delete":
        with (
            patch("rich.prompt.Prompt.ask", return_value="scratch"),
            patch("rich.prompt.Confirm.ask", return_value=True),
        ):
            assert manager.delete() == 0
    else:
        datasources["warehouse"].default = False
        datasources["postgres"].default = True
        assert manager._save_configuration() is True

    saved_text = path.read_text(encoding="utf-8")
    assert client_secret not in saved_text
    assert pg_password not in saved_text
    saved = yaml.safe_load(saved_text)["agent"]["services"]["datasources"]
    assert saved["warehouse"]["client_secret"] == "${DATABRICKS_CLIENT_SECRET}"
    assert saved["warehouse"]["connection_options"]["auth"] == [{"token": "${DATABRICKS_CLIENT_SECRET}"}]
    assert saved["warehouse"]["optional_token"] == "${OPTIONAL_TOKEN:-}"
    assert saved["postgres"]["password"] == "${PG_PASSWORD}"
    assert saved["postgres"]["uri"] == pg_uri
    assert datasources["warehouse"].extra["connection_options"]["auth"] == [{"token": client_secret}]
    if operation == "delete":
        assert set(saved) == {"warehouse", "postgres"}
    else:
        assert saved["postgres"]["default"] is True
        assert saved["warehouse"].get("default", False) is False
