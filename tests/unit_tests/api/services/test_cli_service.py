"""Tests for datus.api.services.cli_service — CLI command operations."""

import asyncio
import contextlib
import uuid
from unittest.mock import patch

import pytest

from datus.api.models.cli_models import ExecuteContextInput, ExecuteSQLInput
from datus.api.models.config_models import ErrorCode as ApiErrorCode
from datus.api.services.chat_service import ChatService
from datus.api.services.chat_task_manager import ChatTaskManager
from datus.api.services.cli_service import CLIService
from datus.utils.exceptions import DatusException


@pytest.fixture
def cli_svc(real_agent_config):
    """Create CLIService with real config for reuse."""
    chat_svc = ChatService(real_agent_config, ChatTaskManager(), "test-proj")
    return CLIService(agent_config=real_agent_config, chat_service=chat_svc)


class TestCLIServiceInit:
    """Tests for CLIService initialization."""

    def test_init_with_real_config(self, cli_svc, real_agent_config):
        """CLIService initializes with real agent config and connector."""
        from datus.tools.db_tools.db_manager import DBManager

        assert cli_svc.agent_config is real_agent_config
        assert isinstance(cli_svc.db_manager, DBManager)
        assert cli_svc.current_datasource == real_agent_config.current_datasource
        # Connector must expose execute() — the only contract CLIService relies on
        assert callable(getattr(cli_svc.current_db_connector, "execute", None))

    def test_init_without_config(self):
        """CLIService initializes without agent config."""
        svc = CLIService(agent_config=None, chat_service=None)
        assert svc.db_manager is None
        assert svc.current_datasource is None
        assert svc.current_db_connector is None

    def test_init_sets_cli_context(self, cli_svc):
        """CLIService initializes CLI context with california_schools database."""
        from datus.cli.cli_context import CliContext

        assert isinstance(cli_svc.cli_context, CliContext)
        assert cli_svc.cli_context.current_db_name == "california_schools"

    def test_init_sets_current_db_name(self, cli_svc):
        """Init resolves current_db_name to the default database in the datasource."""
        assert cli_svc.current_db_name == "california_schools"


class TestCLIServiceExecuteSQL:
    """Tests for execute_sql with real SQLite."""

    @pytest.mark.asyncio
    async def test_execute_sql_select_success(self, cli_svc):
        """execute_sql runs a SELECT query and returns data."""
        from datus.api.models.cli_models import ExecuteSQLData

        request = ExecuteSQLInput(sql_query="SELECT COUNT(*) as cnt FROM schools")
        result = await cli_svc.execute_sql(request)
        assert result.success is True
        assert isinstance(result.data, ExecuteSQLData)
        assert result.data.sql_query == "SELECT COUNT(*) as cnt FROM schools"
        assert result.data.execution_time > 0
        # Server-generated IDs are UUID4 strings (36 chars with dashes)
        assert isinstance(result.data.execute_task_id, str)
        assert len(result.data.execute_task_id) == 36
        assert result.data.execute_task_id.count("-") == 4

    @pytest.mark.asyncio
    async def test_execute_sql_returns_row_count(self, cli_svc):
        """execute_sql reports row count matching the LIMIT clause."""
        request = ExecuteSQLInput(sql_query="SELECT * FROM schools LIMIT 5")
        result = await cli_svc.execute_sql(request)
        assert result.success is True
        assert result.data.row_count == 5

    @pytest.mark.asyncio
    async def test_execute_sql_csv_format(self, cli_svc):
        """execute_sql with csv format returns CSV string with header and rows."""
        request = ExecuteSQLInput(sql_query="SELECT CDSCode, School FROM schools LIMIT 3", result_format="csv")
        result = await cli_svc.execute_sql(request)
        assert result.success is True
        # CSV writer emits header line + 3 data rows; assertion holds unconditionally
        csv_text = result.data.sql_return
        assert isinstance(csv_text, str)
        assert "CDSCode" in csv_text
        assert "School" in csv_text
        # Header + 3 rows => 4 newline-terminated lines
        assert csv_text.count("\n") == 4

    @pytest.mark.asyncio
    async def test_execute_sql_json_format(self, cli_svc):
        """execute_sql with json format returns JSON string."""
        request = ExecuteSQLInput(sql_query="SELECT CDSCode FROM schools LIMIT 2", result_format="json")
        result = await cli_svc.execute_sql(request)
        assert result.success is True

    @pytest.mark.asyncio
    async def test_execute_sql_invalid_sql_returns_error(self, cli_svc):
        """execute_sql with invalid SQL returns error."""
        request = ExecuteSQLInput(sql_query="SELCT INVALID SYNTAX")
        result = await cli_svc.execute_sql(request)
        assert result.success is False

    @pytest.mark.asyncio
    async def test_execute_sql_without_connector_returns_error(self):
        """execute_sql returns error when no connector available."""
        svc = CLIService(agent_config=None, chat_service=None)
        request = ExecuteSQLInput(sql_query="SELECT 1")
        result = await svc.execute_sql(request)
        assert result.success is False
        assert "No database connection" in result.errorMessage

    @pytest.mark.asyncio
    async def test_execute_sql_with_columns(self, cli_svc):
        """execute_sql returns column names when available."""
        request = ExecuteSQLInput(sql_query="SELECT CDSCode, School FROM schools LIMIT 1")
        result = await cli_svc.execute_sql(request)
        assert result.success is True

    @pytest.mark.asyncio
    async def test_execute_sql_arrow_default_format(self, cli_svc):
        """execute_sql with arrow format returns row_count matching LIMIT."""
        request = ExecuteSQLInput(sql_query="SELECT CDSCode FROM schools LIMIT 3", result_format="arrow")
        result = await cli_svc.execute_sql(request)
        assert result.success is True
        assert result.data.row_count == 3
        assert result.data.columns == ["CDSCode"]

    @pytest.mark.asyncio
    async def test_execute_sql_has_executed_at(self, cli_svc):
        """execute_sql result includes an ISO-8601 executed_at timestamp."""
        from datetime import datetime

        request = ExecuteSQLInput(sql_query="SELECT 1 as val")
        result = await cli_svc.execute_sql(request)
        assert result.success is True
        # ExecuteSQLData uses datetime.now().isoformat() + "Z"
        assert isinstance(result.data.executed_at, str)
        assert result.data.executed_at.endswith("Z")
        # Must parse as ISO-8601 after stripping the trailing Z
        datetime.fromisoformat(result.data.executed_at[:-1])

    @pytest.mark.asyncio
    async def test_execute_sql_with_database_name(self, cli_svc):
        """execute_sql with database_name parameter succeeds against that DB."""
        request = ExecuteSQLInput(
            sql_query="SELECT COUNT(*) FROM schools",
            database_name="california_schools",
        )
        result = await cli_svc.execute_sql(request)
        assert result.success is True
        assert result.data.sql_query == "SELECT COUNT(*) FROM schools"

    @pytest.mark.asyncio
    async def test_schema_root_editor_uses_the_requested_catalog_and_schema(self, cli_svc, monkeypatch, tmp_path):
        import sqlite3

        from datus.configuration.agent_config import DbConfig
        from datus.schemas.database_context import DatabaseExecutionContext
        from datus.tools.db_tools.config import SQLiteConfig
        from datus.tools.db_tools.sqlite_connector import SQLiteConnector

        path = tmp_path / "selected.sqlite"
        with contextlib.closing(sqlite3.connect(path)) as setup:
            setup.execute("CREATE TABLE scope_marker AS SELECT 17 AS value")
            setup.commit()
        cli_svc._db_tool()
        config = cli_svc.agent_config
        source = config.current_datasource
        monkeypatch.setitem(
            config.services.datasources, source, DbConfig(type="databricks", catalog="main", schema="analytics")
        )
        monkeypatch.setattr(cli_svc.current_db_connector, "get_effective_capabilities", lambda: {"catalog", "schema"})
        with (
            contextlib.closing(SQLiteConnector(SQLiteConfig(db_path=str(path)))) as selected,
            patch.object(cli_svc.db_manager, "acquire_conn", return_value=contextlib.nullcontext(selected)) as acquire,
        ):
            request = ExecuteSQLInput(
                sql_query="SELECT value FROM scope_marker", result_format="csv", catalog_name="other", schema_name=""
            )
            result = await cli_svc.execute_sql(request)
        assert result.success and result.data.sql_return.strip().splitlines() == ["value", "17"]
        acquire.assert_called_once_with(source, context=DatabaseExecutionContext(source, "other", "", ""))

        monkeypatch.setattr(cli_svc.current_db_connector, "dialect", "databricks")
        for coordinates in ({"database_name": "other"}, {"database_name": "other", "catalog_name": "main"}):
            rejected = await cli_svc.execute_sql(ExecuteSQLInput(sql_query="SELECT 1", **coordinates))
            assert rejected.success is False
            assert "Select a schema" in rejected.errorMessage

    @pytest.mark.asyncio
    async def test_execute_sql_with_the_current_datasource_named_explicitly(self, cli_svc, real_agent_config):
        """Naming the current datasource is the same as omitting it."""
        request = ExecuteSQLInput(
            sql_query="SELECT COUNT(*) FROM schools",
            datasource=real_agent_config.current_datasource,
        )
        result = await cli_svc.execute_sql(request)
        assert result.success is True

    @pytest.mark.asyncio
    async def test_execute_sql_rejects_an_unknown_datasource(self, cli_svc):
        """A datasource the project has not bound is refused.

        Running it on the project's default instead would answer the editor tab
        with plausible rows from the wrong warehouse.
        """
        request = ExecuteSQLInput(sql_query="SELECT 1", datasource="not_bound")
        result = await cli_svc.execute_sql(request)
        assert result.success is False
        assert "not_bound" in result.errorMessage

    def test_execution_target_defaults_to_current(self, cli_svc, real_agent_config):
        datasource, connector = cli_svc._execution_target(None)
        assert datasource == real_agent_config.current_datasource
        assert connector is cli_svc.current_db_connector

    def test_execution_target_reraises_a_structured_failure_as_is(self, cli_svc, real_agent_config):
        """A DatusException from the db manager is already the type the boundary
        maps, so it passes through rather than being re-wrapped and losing its
        original code."""
        from unittest.mock import patch

        from datus.utils.exceptions import DatusException, ErrorCode

        # `datasource_configs` is a property that copies, so registration has to
        # go through `services.datasources`.
        cli_svc.agent_config.services.datasources["broken"] = cli_svc.agent_config.services.datasources[
            real_agent_config.current_datasource
        ]
        with patch.object(
            cli_svc.db_manager,
            "first_conn_with_name",
            side_effect=DatusException(ErrorCode.COMMON_UNSUPPORTED, message_args={}),
        ):
            with pytest.raises(DatusException) as raised:
                cli_svc._execution_target("broken")

        assert raised.value.code is ErrorCode.COMMON_UNSUPPORTED
        # And nothing unusable was remembered for the next request.
        assert "broken" not in cli_svc._datasource_connectors

    @pytest.mark.asyncio
    async def test_execute_sql_on_an_unreachable_datasource_keeps_its_error_code(self, cli_svc, real_agent_config):
        from unittest.mock import patch

        from datus.api.models.config_models import ErrorCode as ApiErrorCode
        from datus.utils.exceptions import DatusException, ErrorCode

        # `datasource_configs` is a property that copies, so registration has to
        # go through `services.datasources`.
        cli_svc.agent_config.services.datasources["broken"] = cli_svc.agent_config.services.datasources[
            real_agent_config.current_datasource
        ]
        with patch.object(
            cli_svc.db_manager,
            "first_conn_with_name",
            side_effect=DatusException(ErrorCode.COMMON_UNSUPPORTED, message_args={}),
        ):
            result = await cli_svc.execute_sql(ExecuteSQLInput(sql_query="SELECT 1", datasource="broken"))

        assert result.success is False
        assert result.errorCode == ApiErrorCode.DATABASE_CONNECTION_ERROR


class TestCLIServiceConnectorSerialization:
    """The shared connector's mutable database context must not leak between
    concurrent requests."""

    @pytest.mark.asyncio
    async def test_the_connector_lock_is_held_while_the_statement_runs(self, cli_svc, real_agent_config):
        """The datasource's lock must be held across switch_context + execute.

        The connector is shared per datasource and `switch_context` mutates its
        database, so a request that ran without the lock held could execute
        under another request's database — a wrong answer with no error.

        Asserted by observing the lock from inside the guarded section rather
        than by racing two requests: a timing-based overlap test is
        non-deterministic in exactly the direction that makes it useless (it
        passes when the machine is slow enough).
        """
        ds = real_agent_config.current_datasource
        observed = []
        real = cli_svc._execute_resolved_sql

        def tracked(*args, **kwargs):
            observed.append(cli_svc._connector_lock(ds).locked())
            return real(*args, **kwargs)

        with patch.object(cli_svc, "_execute_resolved_sql", side_effect=tracked):
            result = await cli_svc.execute_sql(
                ExecuteSQLInput(
                    sql_query="SELECT COUNT(*) FROM schools",
                    database_name="california_schools",
                )
            )

        assert result.success is True
        assert observed == [True]
        # And released once the statement is done, so the next request can run.
        assert cli_svc._connector_lock(ds).locked() is False

    def test_execution_target_rejects_when_no_datasource_is_configured(self, cli_svc):
        cli_svc.current_datasource = None

        with pytest.raises(DatusException, match="No database connection available"):
            cli_svc._execution_target(None)

    def test_execution_target_rejects_a_current_datasource_with_no_connection(self, cli_svc):
        """Symmetric with the non-current branch, which also refuses rather than
        handing back a connector the caller would dereference."""
        cli_svc.current_db_connector = None

        with pytest.raises(DatusException, match="No database connection available"):
            cli_svc._execution_target(None)

    def test_execution_target_opens_and_remembers_another_datasource(self, cli_svc, real_agent_config):
        current = real_agent_config.current_datasource
        cli_svc.agent_config.services.datasources["second"] = cli_svc.agent_config.services.datasources[current]
        connector = object()

        with patch.object(cli_svc.db_manager, "first_conn_with_name", return_value=("db", connector)) as opened:
            assert cli_svc._execution_target("second") == ("second", connector)
            assert cli_svc._execution_target("second") == ("second", connector)

        assert opened.call_count == 1

    def test_execution_target_wraps_an_unstructured_failure(self, cli_svc, real_agent_config):
        """A plain exception from the db manager still reaches the caller as the
        structured database error, so the boundary maps one type — and the
        original message survives inside it."""
        current = real_agent_config.current_datasource
        cli_svc.agent_config.services.datasources["second"] = cli_svc.agent_config.services.datasources[current]

        with patch.object(cli_svc.db_manager, "first_conn_with_name", side_effect=ValueError("bad uri")):
            with pytest.raises(DatusException, match="bad uri"):
                cli_svc._execution_target("second")

        assert "second" not in cli_svc._datasource_connectors

    def test_execution_target_rejects_a_null_connector(self, cli_svc, real_agent_config):
        """Caching a None turned the next request's `connector.dialect` into an
        AttributeError instead of a reported connection failure."""
        current = real_agent_config.current_datasource
        cli_svc.agent_config.services.datasources["empty"] = cli_svc.agent_config.services.datasources[current]

        with patch.object(cli_svc.db_manager, "first_conn_with_name", return_value=("db", None)):
            with pytest.raises(DatusException, match="no usable connection"):
                cli_svc._execution_target("empty")

        assert "empty" not in cli_svc._datasource_connectors

    @pytest.mark.asyncio
    async def test_a_busy_datasource_is_refused_rather_than_queued_forever(self, cli_svc, real_agent_config):
        """Waiting for the connector is bounded.

        This runs on an asyncio.to_thread worker and the default executor has
        only min(32, cpu + 4); an unbounded queue on one datasource could starve
        every other to_thread caller in the process. It also bounds a cancelled
        request, since cancelling the asyncio task cannot interrupt a thread
        parked in acquire().
        """
        cli_svc.agent_config.api_config = {"sql_queue_budget_seconds": 0.05}
        held = cli_svc._connector_lock(real_agent_config.current_datasource)
        held.acquire()
        try:
            with patch.object(cli_svc, "_execute_resolved_sql") as ran:
                result = await cli_svc.execute_sql(ExecuteSQLInput(sql_query="SELECT 1"))
        finally:
            held.release()

        assert result.success is False
        assert result.errorCode == ApiErrorCode.DATASOURCE_BUSY
        # The property the contract rests on, not just the message: a refused
        # write is only safe to retry because nothing ran.
        ran.assert_not_called()
        assert "Nothing was executed" in result.errorMessage

    @pytest.mark.asyncio
    async def test_a_free_datasource_is_not_delayed_by_the_budget(self, cli_svc):
        cli_svc.agent_config.api_config = {"sql_queue_budget_seconds": 0.05}

        result = await cli_svc.execute_sql(ExecuteSQLInput(sql_query="SELECT COUNT(*) FROM schools"))

        assert result.success is True

    @pytest.mark.asyncio
    async def test_a_statement_cancelled_while_queued_never_executes(self, cli_svc, real_agent_config):
        """stop_execute_sql must actually stop a queued statement.

        Cancelling the asyncio task cannot interrupt the worker thread it
        dispatched: a worker parked in `execution_lock.acquire()` keeps waiting,
        then acquires and runs. For a write that means the statement landing
        *after* the caller was told it stopped.
        """
        cli_svc.agent_config.api_config = {"sql_queue_budget_seconds": 5}
        held = cli_svc._connector_lock(real_agent_config.current_datasource)
        held.acquire()

        with patch.object(cli_svc, "_execute_resolved_sql") as ran:
            task = asyncio.create_task(
                cli_svc.execute_sql(ExecuteSQLInput(sql_query="DELETE FROM schools", execute_task_id="queued-1"))
            )
            # Let the worker reach the lock and park there.
            while "queued-1" not in cli_svc._sql_tasks:
                await asyncio.sleep(0)
            await asyncio.sleep(0.05)

            stop = await cli_svc.stop_execute_sql("queued-1")
            assert stop.success is True

            held.release()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        # The point of the fix: told it stopped, so it must not have run.
        ran.assert_not_called()

    def test_lock_is_per_datasource(self, cli_svc, real_agent_config):
        """Different datasources must not block each other."""
        cli_svc.agent_config.services.datasources["other"] = cli_svc.agent_config.services.datasources[
            real_agent_config.current_datasource
        ]

        first = cli_svc._connector_lock(real_agent_config.current_datasource)
        second = cli_svc._connector_lock("other")

        assert first is not second
        assert first is cli_svc._connector_lock(real_agent_config.current_datasource)


class TestCLIServiceStopExecuteSQL:
    """Tests for stop_execute_sql."""

    @pytest.mark.asyncio
    async def test_stop_nonexistent_task_returns_error(self, cli_svc):
        """stop_execute_sql with unknown task_id returns error."""
        result = await cli_svc.stop_execute_sql("nonexistent-task-id")
        assert result.success is False
        assert result.data.stopped is False
        assert "No running SQL execution" in result.errorMessage

    @pytest.mark.asyncio
    async def test_stop_completed_task_returns_error(self, cli_svc):
        """stop_execute_sql on a completed task returns already-completed error."""
        request = ExecuteSQLInput(sql_query="SELECT 1 as val")
        exec_result = await cli_svc.execute_sql(request)
        assert exec_result.success is True
        task_id = exec_result.data.execute_task_id

        # Task is already completed and cleaned up
        stop_result = await cli_svc.stop_execute_sql(task_id)
        assert stop_result.success is False
        assert stop_result.data.stopped is False

    @pytest.mark.asyncio
    async def test_execute_sql_returns_execute_task_id(self, cli_svc):
        """execute_sql result contains a UUID4-formatted execute_task_id."""
        request = ExecuteSQLInput(sql_query="SELECT 1 as val")
        result = await cli_svc.execute_sql(request)
        assert result.success is True
        # Server-generated IDs are canonical UUID4 strings
        task_id = result.data.execute_task_id
        assert isinstance(task_id, str)
        assert len(task_id) == 36
        assert task_id.count("-") == 4
        uuid.UUID(task_id, version=4)

    @pytest.mark.asyncio
    async def test_stop_running_task(self):
        """stop_execute_sql cancels a running task."""
        svc = CLIService(agent_config=None, chat_service=None)

        # Manually inject a long-running task to simulate a slow SQL execution
        async def _slow_task():
            await asyncio.sleep(60)

        task = asyncio.create_task(_slow_task())
        task_id = "test-stop-task"
        svc._sql_tasks[task_id] = task

        stop_result = await svc.stop_execute_sql(task_id)
        assert stop_result.success is True
        assert stop_result.data.stopped is True
        assert stop_result.data.execute_task_id == task_id

        # Give the event loop a chance to process the cancellation
        await asyncio.sleep(0)
        assert task.cancelled()

    @pytest.mark.asyncio
    async def test_execute_sql_honors_caller_supplied_task_id(self, cli_svc):
        """Caller-supplied execute_task_id is returned unchanged."""
        caller_task_id = "caller-supplied-abc-123"
        request = ExecuteSQLInput(sql_query="SELECT 1 as val", execute_task_id=caller_task_id)
        result = await cli_svc.execute_sql(request)
        assert result.success is True
        assert result.data.execute_task_id == caller_task_id

    @pytest.mark.asyncio
    async def test_stop_execute_sql_uses_caller_supplied_task_id(self):
        """stop_execute_sql can cancel a task registered with a caller-supplied ID."""
        svc = CLIService(agent_config=None, chat_service=None)

        async def _slow_task():
            await asyncio.sleep(60)

        caller_task_id = "caller-cancel-id"
        svc._sql_tasks[caller_task_id] = asyncio.create_task(_slow_task())

        stop_result = await svc.stop_execute_sql(caller_task_id)
        assert stop_result.success is True
        assert stop_result.data.execute_task_id == caller_task_id
        assert stop_result.data.stopped is True

    @pytest.mark.asyncio
    async def test_execute_sql_rejects_duplicate_task_id(self):
        """execute_sql rejects a caller-supplied task_id that is already in use."""
        svc = CLIService(agent_config=None, chat_service=None)

        async def _slow_task():
            await asyncio.sleep(60)

        in_use_id = "in-use-task-id"
        existing = asyncio.create_task(_slow_task())
        svc._sql_tasks[in_use_id] = existing

        try:
            result = await svc.execute_sql(ExecuteSQLInput(sql_query="SELECT 1", execute_task_id=in_use_id))
            assert result.success is False
            assert "already in use" in (result.errorMessage or "")
        finally:
            existing.cancel()
            await asyncio.sleep(0)


class TestCLIServiceExecuteContext:
    """Tests for execute_context — context commands with real DB."""

    def test_context_tables(self, cli_svc):
        """execute_context 'tables' returns table list with expected entries."""
        from datus.api.models.cli_models import ExecuteContextData, TableInfo

        request = ExecuteContextInput(context_type="tables")
        result = cli_svc.execute_context("tables", request)
        assert result.success is True
        assert isinstance(result.data, ExecuteContextData)
        tables = result.data.result.tables
        assert isinstance(tables, list)
        # california_schools SQLite DB has schools/satscores/frpm tables
        assert len(tables) >= 3
        assert all(isinstance(t, TableInfo) for t in tables)

    def test_context_tables_has_schools(self, cli_svc):
        """execute_context 'tables' includes schools table."""
        request = ExecuteContextInput(context_type="tables")
        result = cli_svc.execute_context("tables", request)
        table_names = [t.table_name for t in result.data.result.tables]
        assert "schools" in table_names

    def test_context_catalogs(self, cli_svc):
        """execute_context 'catalogs' returns catalog info as a dict."""
        request = ExecuteContextInput(context_type="tables")
        result = cli_svc.execute_context("catalogs", request)
        assert result.success is True
        assert isinstance(result.data.result.context_info, dict)

    def test_context_context(self, cli_svc):
        """execute_context 'context' returns connection context."""
        request = ExecuteContextInput(context_type="tables")
        result = cli_svc.execute_context("context", request)
        assert result.success is True
        info = result.data.result.context_info
        assert "current_datasource" in info
        assert "database" in info

    def test_context_catalog(self, cli_svc):
        """execute_context 'catalog' returns catalog context."""
        request = ExecuteContextInput(context_type="tables")
        result = cli_svc.execute_context("catalog", request)
        assert result.success is True

    def test_context_subject(self, cli_svc):
        """execute_context 'subject' returns metrics context."""
        request = ExecuteContextInput(context_type="tables")
        result = cli_svc.execute_context("subject", request)
        assert result.success is True

    def test_context_tables_without_connector(self):
        """execute_context 'tables' without connector returns empty."""
        svc = CLIService(agent_config=None, chat_service=None)
        request = ExecuteContextInput(context_type="tables")
        result = svc.execute_context("tables", request)
        assert result.success is True
        assert result.data.result.total_count == 0


class TestCLIServiceExecuteContextMore:
    """Additional context command tests."""

    def test_context_sql(self, cli_svc):
        """execute_context 'sql' returns historical SQL context."""
        request = ExecuteContextInput(context_type="sql")
        result = cli_svc.execute_context("sql", request)
        assert result.success is True

    def test_context_unsupported_type(self, cli_svc):
        """execute_context with unsupported type returns error."""
        request = ExecuteContextInput(context_type="unknown")
        result = cli_svc.execute_context("unknown_context", request)
        assert result.success is False
        assert "not supported" in result.errorMessage

    def test_context_catalogs_without_connector(self):
        """execute_context 'catalogs' without connector returns error info."""
        svc = CLIService(agent_config=None, chat_service=None)
        request = ExecuteContextInput(context_type="catalogs")
        result = svc.execute_context("catalogs", request)
        assert result.success is True
        assert "error" in result.data.result.context_info

    def test_context_context_without_connector(self):
        """execute_context 'context' without connector returns disconnected."""
        svc = CLIService(agent_config=None, chat_service=None)
        request = ExecuteContextInput(context_type="context")
        result = svc.execute_context("context", request)
        assert result.success is True
        assert result.data.result.context_info["database"]["connection_status"] == "disconnected"


class TestCLIServiceExecuteInternalCommand:
    """Tests for execute_internal_command — CLI commands."""

    def test_help_command(self, cli_svc):
        """help command returns available commands."""
        from datus.api.models.cli_models import InternalCommandInput

        request = InternalCommandInput(command="help")
        result = cli_svc.execute_internal_command("help", request)
        assert result.success is True
        assert "help" in result.data.result.command_output.lower()
        assert result.data.result.action_taken == "display_help"

    def test_databases_command(self, cli_svc):
        """databases command lists available databases."""
        from datus.api.models.cli_models import InternalCommandInput

        request = InternalCommandInput(command="databases")
        result = cli_svc.execute_internal_command("databases", request)
        assert result.success is True
        assert result.data.result.action_taken == "list_databases"
        assert isinstance(result.data.result.data, dict)
        assert "databases" in result.data.result.data

    def test_tables_command(self, cli_svc):
        """tables command lists available tables."""
        from datus.api.models.cli_models import InternalCommandInput

        request = InternalCommandInput(command="tables")
        result = cli_svc.execute_internal_command("tables", request)
        assert result.success is True
        assert result.data.result.action_taken == "list_tables"
        assert "schools" in result.data.result.command_output

    def test_exit_command(self, cli_svc):
        """exit command returns goodbye message."""
        from datus.api.models.cli_models import InternalCommandInput

        request = InternalCommandInput(command="exit")
        result = cli_svc.execute_internal_command("exit", request)
        assert result.success is True
        assert result.data.result.action_taken == "exit_program"
        assert "goodbye" in result.data.result.command_output.lower()

    def test_quit_command(self, cli_svc):
        """quit command works same as exit."""
        from datus.api.models.cli_models import InternalCommandInput

        request = InternalCommandInput(command="quit")
        result = cli_svc.execute_internal_command("quit", request)
        assert result.success is True
        assert result.data.result.action_taken == "exit_program"

    def test_unsupported_command(self, cli_svc):
        """Unsupported command returns error."""
        from datus.api.models.cli_models import InternalCommandInput

        request = InternalCommandInput(command="nonexistent_cmd")
        result = cli_svc.execute_internal_command("nonexistent_cmd", request)
        assert result.success is False
        assert "not supported" in result.errorMessage

    def test_chat_info_no_active_session(self, cli_svc):
        """chat_info command without active session returns message."""
        from datus.api.models.cli_models import InternalCommandInput

        request = InternalCommandInput(command="chat_info")
        result = cli_svc.execute_internal_command("chat_info", request)
        assert result.success is True
        assert result.data.result.action_taken == "show_chat_info"

    def test_sessions_command(self, cli_svc):
        """sessions command lists chat sessions."""
        from datus.api.models.cli_models import InternalCommandInput

        request = InternalCommandInput(command="sessions")
        result = cli_svc.execute_internal_command("sessions", request)
        assert result.success is True
        assert "sessions" in result.data.result.action_taken

    def test_clear_command_without_session_id(self, cli_svc):
        """clear command without session ID returns usage message."""
        from datus.api.models.cli_models import InternalCommandInput

        request = InternalCommandInput(command="clear", args="")
        result = cli_svc.execute_internal_command("clear", request)
        assert result.success is True
        assert "clear" in result.data.result.action_taken

    def test_clear_command_with_session_id(self, cli_svc):
        """clear command with session ID attempts to clear session."""
        from datus.api.models.cli_models import InternalCommandInput

        request = InternalCommandInput(command="clear", args="some-session-id")
        result = cli_svc.execute_internal_command("clear", request)
        assert result.success is True
        assert "clear" in result.data.result.action_taken

    def test_tables_command_without_connector(self):
        """tables command without connector returns no connection."""
        from datus.api.models.cli_models import InternalCommandInput

        svc = CLIService(agent_config=None, chat_service=None)
        request = InternalCommandInput(command="tables")
        result = svc.execute_internal_command("tables", request)
        assert result.success is True
        assert "no database connection" in result.data.result.command_output.lower()

    def test_databases_command_without_manager(self):
        """databases command without db_manager returns message."""
        from datus.api.models.cli_models import InternalCommandInput

        svc = CLIService(agent_config=None, chat_service=None)
        request = InternalCommandInput(command="databases")
        result = svc.execute_internal_command("databases", request)
        assert result.success is True
        assert "no database" in result.data.result.command_output.lower()


class TestCLIServiceInitializeConnection:
    """Tests for _initialize_connection paths."""

    def test_initialize_connection_updates_cli_context(self, cli_svc):
        """_initialize_connection updates CLI context with database info."""
        from datus.cli.cli_context import CliContext

        assert isinstance(cli_svc.cli_context, CliContext)
        # CLI context should have been updated during init with the default DB
        assert cli_svc.current_db_name == "california_schools"
        assert cli_svc.cli_context.current_db_name == "california_schools"


@pytest.fixture
def writable_cli_svc(mutable_real_agent_config):
    """CLIService over a per-test writable SQLite copy, so a refused write and an
    allowed write are distinguishable (``real_agent_config`` opens the DB
    read-only, which would mask the gate under test)."""
    chat_svc = ChatService(mutable_real_agent_config, ChatTaskManager(), "test-proj")
    return CLIService(agent_config=mutable_real_agent_config, chat_service=chat_svc)


class TestCLIServiceReadOnlyDeployment:
    """``agent.sql_read_only`` on POST /sql/execute.

    This route reaches the connector directly and never constructs a
    ``DBFuncTool``, so it needs its own gate — the ``execute_sql`` tool check
    does not cover it.
    """

    @pytest.mark.asyncio
    async def test_profile_only_masking_rejects_copying_raw_rows(self, writable_cli_svc, monkeypatch):
        from types import SimpleNamespace

        config = writable_cli_svc.agent_config
        monkeypatch.setattr(config, "active_plugin_names", lambda: {"sql-policy"})
        monkeypatch.setattr(
            config, "get_plugin_profile", lambda _: {"column_masking": [{"column": "schools.School", "mask": "redact"}]}
        )
        runtime = SimpleNamespace(
            validate_context=lambda _: SimpleNamespace(allowed=True), requires_bound_read=lambda _: True
        )
        monkeypatch.setattr(
            "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
            lambda _: {"sql-policy": lambda _: runtime},
        )
        _, connector = writable_cli_svc._execution_target(None)
        with patch.object(connector, "execute", wraps=connector.execute) as execute:
            result = await writable_cli_svc.execute_sql(
                ExecuteSQLInput(sql_query="CREATE TABLE mask_copy AS SELECT School FROM schools"), policy_context={}
            )
        assert not result.success
        assert "column masking" in result.errorMessage
        execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_select_is_allowed(self, writable_cli_svc, mutable_real_agent_config):
        mutable_real_agent_config.harden_sql_read_only()

        result = await writable_cli_svc.execute_sql(ExecuteSQLInput(sql_query="SELECT COUNT(*) FROM schools"))

        assert result.success is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "sql",
        [
            "INSERT INTO schools (CDSCode) VALUES ('x')",
            "UPDATE schools SET City = 'x'",
            "DELETE FROM schools",
            "CREATE TABLE t_new (id INT)",
            "DROP TABLE schools",
            "TRUNCATE TABLE schools",
        ],
    )
    async def test_writes_and_ddl_are_refused(self, writable_cli_svc, mutable_real_agent_config, sql):
        from datus.api.models.config_models import ErrorCode

        mutable_real_agent_config.harden_sql_read_only()

        result = await writable_cli_svc.execute_sql(ExecuteSQLInput(sql_query=sql))

        assert result.success is False
        assert result.errorCode == ErrorCode.SQL_READ_ONLY

    @pytest.mark.asyncio
    async def test_multi_statement_with_read_prefix_is_refused(self, writable_cli_svc, mutable_real_agent_config):
        """The regression that classifying by statement type alone would miss:
        ``parse_sql_type`` only inspects the FIRST statement, so this reads as a
        harmless SELECT unless multi-statement input is rejected separately.
        """
        from datus.api.models.config_models import ErrorCode

        mutable_real_agent_config.harden_sql_read_only()

        result = await writable_cli_svc.execute_sql(ExecuteSQLInput(sql_query="SELECT 1; DROP TABLE schools"))

        assert result.success is False
        assert result.errorCode == ErrorCode.SQL_READ_ONLY
        assert "Multi-statement" in result.errorMessage

        # And the table is still there.
        survived = await writable_cli_svc.execute_sql(ExecuteSQLInput(sql_query="SELECT COUNT(*) FROM schools"))
        assert survived.success is True

    @pytest.mark.asyncio
    async def test_writable_pragma_is_refused(self, writable_cli_svc, mutable_real_agent_config):
        """``PRAGMA journal_mode=WAL`` classifies as METADATA_SHOW but writes."""
        from datus.api.models.config_models import ErrorCode

        mutable_real_agent_config.harden_sql_read_only()

        result = await writable_cli_svc.execute_sql(ExecuteSQLInput(sql_query="PRAGMA journal_mode=WAL"))

        assert result.success is False
        assert result.errorCode == ErrorCode.SQL_READ_ONLY

    @pytest.mark.asyncio
    @pytest.mark.parametrize("sql", ["SET foo = 1", "%%not sql at all%%"])
    async def test_content_set_and_unparseable_are_refused(self, writable_cli_svc, mutable_real_agent_config, sql):
        """Fail-closed: anything not positively classified as a read is refused."""
        from datus.api.models.config_models import ErrorCode

        mutable_real_agent_config.harden_sql_read_only()

        result = await writable_cli_svc.execute_sql(ExecuteSQLInput(sql_query=sql))

        assert result.success is False
        assert result.errorCode == ErrorCode.SQL_READ_ONLY

    @pytest.mark.asyncio
    async def test_scoped_write_cannot_copy_rows_on_a_writable_deployment(
        self, writable_cli_svc, mutable_real_agent_config
    ):
        mutable_real_agent_config.agentic_nodes["reader"] = {
            "scoped_context": {"datasource": mutable_real_agent_config.current_datasource, "tables": "copies"}
        }
        execute = writable_cli_svc.execute_sql
        created = await execute(ExecuteSQLInput(sql_query="CREATE TABLE copies (total INTEGER)"))
        assert created.success is True

        copy = ExecuteSQLInput(sql_query="INSERT INTO copies SELECT COUNT(*) FROM schools")
        denied = await execute(copy, sub_agent_name="reader")
        assert not denied.success
        assert denied.errorCode == ApiErrorCode.SQL_READ_ONLY

        rows = await execute(ExecuteSQLInput(sql_query="SELECT total FROM copies"))
        assert rows.data.row_count == 0
        assert (await execute(copy)).success is True

    @pytest.mark.asyncio
    async def test_writes_succeed_when_the_flag_is_off(self, writable_cli_svc):
        """Default posture is unchanged — the gate is opt-in."""
        result = await writable_cli_svc.execute_sql(
            ExecuteSQLInput(sql_query="CREATE TABLE t_default_posture (id INT)")
        )

        assert result.success is True

    @pytest.mark.asyncio
    async def test_flag_is_read_per_request_not_snapshotted(self, writable_cli_svc, mutable_real_agent_config):
        """CLIService is built from the shared service-level config, so hardening
        it at runtime must take effect without rebuilding the service.
        """
        from datus.api.models.config_models import ErrorCode

        before = await writable_cli_svc.execute_sql(ExecuteSQLInput(sql_query="CREATE TABLE t_before (id INT)"))
        assert before.success is True

        mutable_real_agent_config.harden_sql_read_only()

        after = await writable_cli_svc.execute_sql(ExecuteSQLInput(sql_query="CREATE TABLE t_after (id INT)"))
        assert after.success is False
        assert after.errorCode == ErrorCode.SQL_READ_ONLY


def test_duckdb_services_recover_after_initial_lock_conflict(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace

    import duckdb

    from datus.api.models.database_models import ListDatabasesInput
    from datus.api.services.database_service import DatasourceService
    from datus.configuration.agent_config import DbConfig
    from datus.utils.exceptions import ErrorCode

    path = str(tmp_path / "warehouse.duckdb")
    config = SimpleNamespace(
        current_datasource="warehouse",
        datasource_configs={"warehouse": DbConfig(type="duckdb", uri=path, extra={"close_after_use": True})},
    )

    monkeypatch.setattr("datus.tools.db_tools.duckdb_connector._sleep", lambda _: None)

    original = duckdb.connect

    def busy(database, **kwargs):
        # duckdb_engine can probe an in-memory connection on first import.
        if database != path:
            return original(database, **kwargs)
        raise duckdb.IOException(f'IO Error: Could not set lock on file "{path}": Conflicting lock is held in PID 42.')

    with monkeypatch.context() as patcher:
        patcher.setattr(duckdb, "connect", busy)
        cli = CLIService(config)
        catalog = DatasourceService(config)
        with pytest.raises(DatusException) as exc:
            cli._execution_target()
        assert exc.value.code is ErrorCode.DB_FILE_LOCKED
        # Stop an actual retry during backoff, then reuse this service once free.
        cancelled = threading.Event()
        with patch.object(cancelled, "wait", side_effect=lambda _: cancelled.set()):
            stopped = cli._execute_sql_sync(
                ExecuteSQLInput(sql_query="CREATE TABLE cancelled(id INT)"), "cancel", cancelled=cancelled
            )
        assert cancelled.is_set()
        assert stopped.success is False
        with pytest.raises(DatusException) as exc:
            catalog._connector_for()
        assert exc.value.code is ErrorCode.DB_FILE_LOCKED
        config.api_config = {"prefetch_budget_seconds": 0.03}
        with patch.object(duckdb, "connect", wraps=busy) as opening:
            assert catalog.get_tables_columns(["orders", "items"]).data.tables == []
            assert opening.call_count == 1
    try:
        retried = cli._execute_sql_sync(ExecuteSQLInput(sql_query="CREATE TABLE orders(id INT)"), "retry")
        assert retried.success is True
        assert cli._file_locked is False
        reader, _ = catalog._connector_for()
        assert reader.get_tables() == ["warehouse.main.orders"]
        with monkeypatch.context() as patcher:
            patcher.setattr(duckdb, "connect", busy)
            result = catalog.list_databases(ListDatabasesInput(datasource_id="warehouse"))
            assert result.success is True
            (row,) = result.data.databases
            assert (row.name, row.connection_status) == ("warehouse", "disconnected")
            assert ErrorCode.DB_FILE_LOCKED.code in row.error
    finally:
        cli.close()
        catalog.close()


@pytest.mark.parametrize("during_open", [False, True], ids=["retry-wait", "opened"])
def test_cancelled_duckdb_write_never_runs_after_lock_wait(tmp_path, monkeypatch, during_open):
    import threading
    from types import SimpleNamespace

    import duckdb

    from datus.configuration.agent_config import DbConfig

    path = str(tmp_path / "warehouse.duckdb")
    config = SimpleNamespace(
        current_datasource="warehouse",
        datasource_configs={"warehouse": DbConfig(type="duckdb", uri=path, extra={"close_after_use": True})},
    )
    cli = CLIService(config)
    cancelled = threading.Event()
    original = duckdb.connect
    attempts = []

    def open_db(path, **kwargs):
        attempts.append(path)
        if len(attempts) == 1:
            if not during_open:
                cancelled.set()
            raise duckdb.IOException(
                f'IO Error: Could not set lock on file "{path}": Conflicting lock is held in PID 1.'
            )
        session = original(path, **kwargs)
        cancelled.set()
        return session

    try:
        assert cli.current_db_connector.execute_ddl("CREATE TABLE orders(id INT)").success is True
        with monkeypatch.context() as patcher:
            patcher.setattr(duckdb, "connect", open_db)
            result = cli._execute_sql_sync(
                ExecuteSQLInput(sql_query="INSERT INTO orders VALUES (1)"), "cancel", cancelled=cancelled
            )
        assert len(attempts) == (2 if during_open else 1)
        assert result.success is False
        assert cli.current_db_connector.execute_query("SELECT * FROM orders", "list").sql_return == []
    finally:
        cli.close()
