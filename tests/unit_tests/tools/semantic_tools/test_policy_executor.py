# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Real local Dosi/SQL execution with fake host policy decisions; no external services."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import duckdb
import pytest

from datus.configuration.agent_config import AgentConfig
from datus.tools.semantic_tools.dosi.runtime import DosiRuntime
from datus.tools.semantic_tools.policy_executor import PolicyMetricExecutor
from datus.utils.exceptions import DatusException

MODEL = """version: 0.2.0.dev0
name: sales
datasets:
  - name: orders
    source: orders
    fields:
      - name: day
        datatype: Date
        dimension:
          is_time: true
        expression:
          dialects:
            - dialect: DUCKDB
              expression: day
      - name: region
        expression:
          dialects:
            - dialect: DUCKDB
              expression: region
      - name: amount
        expression:
          dialects:
            - dialect: DUCKDB
              expression: amount
metrics:
  - name: revenue
    expression:
      dialects:
        - dialect: DUCKDB
          expression: SUM(amount)
    custom_extensions:
      - vendor_name: DATUS
        data: '{\"uid\":\"metric\",\"dataset\":\"orders\",\"time_dimension\":\"day\"}'
"""


@pytest.fixture
def execution(tmp_path, monkeypatch):
    """Create a real local Dosi model and DuckDB containing two independent regions."""
    database = tmp_path / "local.duckdb"
    with duckdb.connect(str(database)) as conn:
        conn.execute("CREATE TABLE orders(day DATE, region VARCHAR, amount DOUBLE)")
        conn.execute(
            "INSERT INTO orders VALUES ('2026-11-02','west',10),('2026-11-03','west',8),('2026-11-02','east',100),('2026-11-03','east',200)"
        )
    config = AgentConfig(
        nodes={},
        models={},
        services={"datasources": {"warehouse": {"type": "duckdb", "uri": str(database)}}},
        home=str(tmp_path),
        project_root=str(tmp_path),
        project_name="policytest",
        skip_init_dirs=True,
        agentic_nodes={},
        channels={},
    )
    config.current_datasource = "warehouse"
    model = config.path_manager.semantic_models_dir / "warehouse" / "sales.yml"
    model.parent.mkdir(parents=True)
    model.write_text(MODEL)
    monkeypatch.chdir(tmp_path)
    return config, PolicyMetricExecutor(config, DosiRuntime.from_agent_config(config)), model


def native_request(**extra):
    """Dosi's request for ``attribute_metrics`` / ``attribute_dimensions``, adjacent daily periods."""
    return {
        "metric": "revenue",
        "baseline": {"start": "2026-11-02", "end": "2026-11-03"},
        "current": {"start": "2026-11-03", "end": "2026-11-04"},
        **extra,
    }


async def attribute_by(executor, method, region):
    """One attribution through the executor, by either of the two tools."""
    request = native_request(dimensions=["orders.region"]) if method == "attribute_dimensions" else native_request()
    return await getattr(executor, method)(request, policy_context={"region": region})


def install_policy(monkeypatch, *, kind="metric", deny=None):
    """Install observable policy hooks for scoped execution and independent denial tests."""
    calls = []

    class Policy:
        runtime_names = ("sql-policy",)
        has_bound_read_provider = False

        def __init__(self, config):
            """Accept the production policy constructor contract without external plugins."""
            pass

        def validate_context(self, context, *, datasource):
            """Record validation and optionally reject the supplied execution context."""
            calls.append(("validate", context))
            return SimpleNamespace(allowed=deny != "context")

        def before_metric_read(self, **kwargs):
            """Apply a region metric filter or reject the metric read."""
            calls.append(("metric", kwargs))
            where = f"orders.region = '{kwargs['policy_context']['region']}'" if kind == "metric" else kwargs["where"]
            return SimpleNamespace(allowed=deny != "metric", where=where)

        def before_sql_read(self, sql, **kwargs):
            """Rewrite each orders source with the SQL row policy or reject it."""
            from sqlglot import exp, parse_one

            calls.append(("sql", kwargs))
            assert kwargs["connector"].dialect == "duckdb"
            if kind == "sql":
                tree = parse_one(sql)
                for table in list(tree.find_all(exp.Table)):
                    if table.name == "orders":
                        table.replace(
                            parse_one(
                                f"SELECT * FROM orders WHERE region = '{kwargs['policy_context']['region']}'"
                            ).subquery(table.alias_or_name)
                        )
                sql = tree.sql(dialect="duckdb")
            return SimpleNamespace(allowed=deny != "sql", sql=sql, applied_policies=[], reason="denied")

        def after_read_result(self, result, **kwargs):
            """Record the result-policy boundary and optionally reject its rows."""
            calls.append(("result", kwargs))
            return SimpleNamespace(allowed=deny != "result", result=result, applied_policies=[], reason="denied")

    monkeypatch.setattr("datus.tools.semantic_tools.policy_executor.PolicyRuntime", Policy)
    monkeypatch.setattr("datus.tools.policy_runtime.PolicyRuntime", Policy)
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["metric", "sql"])
async def test_query_and_attribution_share_scope_and_do_not_mutate_shared_model(execution, monkeypatch, kind):
    """Real query and attribution results obey each region scope without model mutation."""
    _, executor, model = execution
    calls = install_policy(monkeypatch, kind=kind)
    # Engine startup may migrate legacy authored YAML to the current root-model
    # format. Policy execution must preserve the initialized shared model.
    await asyncio.to_thread(executor.runtime._handle_for_metric, "revenue")
    original = model.read_bytes()
    for region, expected, baseline in [("west", 8, 10), ("east", 200, 100)]:
        result = await executor.query_metrics(
            "revenue",
            policy_context={"region": region},
            dimensions=["metric_time"],
            time_start="2026-11-03",
            time_end="2026-11-04",
            time_granularity="day",
        )
        assert len(result.data) == 1
        assert result.data[0]["revenue"] == expected
        by_formula = await attribute_by(executor, "attribute_metrics", region)
        assert by_formula["status"] == "complete"
        assert (by_formula["tree"]["baseline"], by_formula["tree"]["current"]) == (baseline, expected)
        by_region = await attribute_by(executor, "attribute_dimensions", region)
        assert by_region["status"] == "complete"
        assert [group["label"] for group in by_region["tree"]["children"]] == [region]
        assert by_region["tree"]["children"][0]["effect"] == expected - baseline
    assert {call[0] for call in calls} == {"validate", "metric", "sql", "result"}
    assert model.read_bytes() == original


@pytest.mark.asyncio
@pytest.mark.parametrize("denied", ["context", "metric", "sql", "result"])
async def test_query_denial_never_returns_rows(execution, monkeypatch, denied):
    """Every query policy stage can independently prevent result disclosure."""
    _, executor, _ = execution
    install_policy(monkeypatch, deny=denied)
    with pytest.raises(DatusException):
        await executor.query_metrics("revenue", policy_context={"region": "west"})


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["attribute_metrics", "attribute_dimensions"])
@pytest.mark.parametrize("denied", ["context", "metric", "sql"])
async def test_attribution_denial_never_returns_evidence(execution, monkeypatch, denied, method):
    """Each supported attribution policy stage fails closed when denied."""
    _, executor, _ = execution
    install_policy(monkeypatch, deny=denied)
    with pytest.raises(DatusException):
        await attribute_by(executor, method, "west")


@pytest.mark.asyncio
async def test_the_request_where_goes_through_the_metric_policy(execution, monkeypatch):
    """The caller's where reaches the metric policy, whose condition is what the engine runs, as for the shipped method.

    The caller's condition would drop east's baseline row (100): the values show it did not run beside the policy's."""
    _, executor, _ = execution
    calls = install_policy(monkeypatch, kind="metric")
    result = await executor.attribute_metrics(
        native_request(where_sql="orders.amount > 150"), policy_context={"region": "east"}
    )
    metric_calls = [kwargs for stage, kwargs in calls if stage == "metric"]
    assert metric_calls[0]["where"] == "orders.amount > 150"
    assert (result["tree"]["baseline"], result["tree"]["current"]) == (100, 200)


@pytest.mark.parametrize(
    "names,policies",
    [(("unknown",), []), (("sql-policy",), [{"type": "column_mask"}]), (("sql-policy",), [{"type": "result_filter"}])],
)
def test_attribution_rejects_unrepresentable_policy(names, policies):
    """Unknown plugins and non-row policies disable native attribution."""
    config = SimpleNamespace(get_plugin_profile=lambda _: {"policies": policies})
    with pytest.raises(DatusException, match="analysis_runtime_unavailable"):
        PolicyMetricExecutor.validate_attribution_support(config, SimpleNamespace(runtime_names=names))


def test_attribution_accepts_only_known_row_policy_forms():
    """Known SQL and metric row policies remain eligible for native attribution."""
    config = SimpleNamespace(
        get_plugin_profile=lambda _: {"policies": [{"type": "row_filter"}, {"type": "metric_row_filter"}]}
    )
    assert (
        PolicyMetricExecutor.validate_attribution_support(config, SimpleNamespace(runtime_names=("sql-policy",)))
        is None
    )
    assert PolicyMetricExecutor.validate_attribution_support(config, SimpleNamespace(runtime_names=())) is None


@pytest.mark.asyncio
async def test_dry_run_and_missing_dataset_are_denied_before_execution(execution, monkeypatch):
    """Dry-run SQL exposure and unresolved metric scope fail before query execution."""
    _, executor, _ = execution
    install_policy(monkeypatch)
    query = AsyncMock()
    monkeypatch.setattr(executor.runtime, "query_metrics", query)
    with pytest.raises(DatusException, match="dry-run"):
        await executor.query_metrics("revenue", policy_context={}, dry_run=True)
    monkeypatch.setattr(executor.runtime, "artifact_metric_binding", lambda _: {"datasets": []})
    with pytest.raises(DatusException, match="datasets"):
        await executor.query_metrics("revenue", policy_context={})
    query.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["query", "attribute_metrics", "attribute_dimensions"])
@pytest.mark.parametrize("selection", ["datasource", "database", "default_database"])
async def test_policy_reads_use_runtime_connection_scope(execution, tmp_path, monkeypatch, operation, selection):
    """Native execution, SQL-policy evaluation and connectors use the same selected scope."""
    from datus.configuration.agent_config import DbConfig
    from datus.tools.func_tool.database import DBFuncTool

    config, executor, _ = execution
    decoy = tmp_path / "decoy.duckdb"
    with duckdb.connect(str(decoy)) as conn:
        conn.execute("CREATE TABLE orders(day DATE, region VARCHAR, amount DOUBLE)")
        conn.execute("INSERT INTO orders VALUES ('2026-11-03','west',999)")
    if selection == "datasource":
        config.services.datasources["other"] = DbConfig(type="duckdb", uri=str(decoy))
        config.current_datasource = "other"
    elif selection == "database":
        config.services.datasources["warehouse"] = DbConfig(
            type="duckdb", path_pattern=str(tmp_path / "*.duckdb"), database="decoy"
        )
        executor.runtime.config.db_config["database"] = "local"
    else:
        executor.runtime.config.db_config.pop("database", None)
    calls = install_policy(monkeypatch, kind="sql")
    connectors = []
    get_connector = DBFuncTool._get_connector

    def capture_connector(tool, datasource=None, database=""):
        """Observe routing while retaining the real local database connector."""
        connectors.append((datasource, database))
        return get_connector(tool, datasource, database)

    monkeypatch.setattr(DBFuncTool, "_get_connector", capture_connector)
    if operation == "query":
        result = await executor.query_metrics(
            "revenue", policy_context={"region": "west"}, time_start="2026-11-03", time_end="2026-11-04"
        )
        assert result.data[0]["revenue"] == 8
    else:
        result = await attribute_by(executor, operation, "west")
        assert (result["tree"]["baseline"], result["tree"]["current"]) == (10, 8)
    assert connectors and set(connectors) == {("warehouse", "local")}
    sql_calls = [kwargs for stage, kwargs in calls if stage == "sql"]
    assert sql_calls and all(kwargs["datasource"] == "warehouse" for kwargs in sql_calls)


@pytest.mark.asyncio
async def test_unmatched_attribution_uses_original_engine(execution, datasource_policy, monkeypatch):
    _, executor, _ = execution
    monkeypatch.setattr(executor, "_scoped_engine", lambda *args: pytest.fail("unexpected private model"))
    monkeypatch.setattr(executor.runtime, "artifact_metric_binding", lambda _: pytest.fail("unexpected dataset lookup"))
    result = await executor.attribute_metrics(native_request(), policy_context={})
    assert (result["tree"]["baseline"], result["tree"]["current"]) == (110, 208)
    with pytest.raises(DatusException, match="does not allow metric reads"):
        await executor.attribute_metrics(native_request(), policy_context={"row_filter": {"access_mode": "denied"}})


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["missing", "resolved", "old_runtime"])
@pytest.mark.parametrize("path", ["native", "compiled"])
@pytest.mark.parametrize(
    ("dialect", "mode", "target"),
    [("trino", "user", "alice@corp.com"), ("postgresql", "role", "analyst"), ("clickhouse", "role", "analyst")],
)
async def test_impersonation_dosi_uses_asset_identity_with_profile_alias(
    execution, monkeypatch, state, path, dialect, mode, target
):
    from contextlib import contextmanager
    from contextvars import ContextVar

    from datus.configuration.agent_config import DbConfig, _db_config_to_dosi_profile
    from datus.schemas.node_models import ExecuteSQLResult
    from datus.tools.db_tools.db_manager import DBManager
    from datus.utils.exceptions import ErrorCode

    config, executor, _ = execution
    warehouse = DbConfig(type=dialect, datasource_id="protected-id")
    warehouse.impersonation_required = True
    config.services.datasources["warehouse"] = warehouse
    executor.runtime.config.db_config = _db_config_to_dosi_profile(warehouse)
    executor.runtime.config.connection = "profile_alias"
    seen = []
    sent = []
    active = ContextVar("test_policy_identity", default=None)

    class Driver:
        supports_impersonation = True

        @contextmanager
        def impersonation_scope(self, identity):
            token = active.set(identity.target)
            try:
                yield
            finally:
                active.reset(token)

        def execute_query(self, sql, **kwargs):
            sent.append((active.get(), sql))
            return ExecuteSQLResult(success=True, sql_query=sql, sql_return=[{"revenue": 1}])

        def close(self):
            pass

    Driver.dialect = dialect
    if dialect == "postgresql":
        Driver.impersonated_session = Driver.impersonation_scope
    manager = DBManager(config.datasource_configs)
    monkeypatch.setattr(manager, "_build_conn", lambda cfg: Driver())
    monkeypatch.setattr("datus.tools.func_tool.database.db_manager_instance", lambda configs: manager)

    class Legacy:
        def execute(self, query, *, connection, timeout_secs, cancellation=None):
            seen.append((connection, None, query))
            return {
                "columns": ["revenue"],
                "rows": [{"revenue": 1}],
                "sql": "SELECT 1",
                "dialect": "postgres" if dialect == "postgresql" else dialect,
                "row_count": 1,
            }

        def compile(self, query, *, dialect, connection, pretty=True):
            seen.append((connection, None, query))
            return {"sql": "SELECT 1", "dialect": "postgres" if dialect == "postgresql" else dialect}

        def dimensions(self, *args):
            return []

        def metrics(self):
            return [{"name": "revenue"}]

    class Native(Legacy):
        def execute(self, query, *, impersonation=None, **kwargs):
            result = super().execute(query, **kwargs)
            seen[-1] = (kwargs["connection"], impersonation, query)
            return result

        def compile(self, query, *, impersonation=None, **kwargs):
            result = super().compile(query, **kwargs)
            seen[-1] = (kwargs["connection"], impersonation, query)
            return result

    engine = Legacy() if state == "old_runtime" else Native()
    fake_handle = SimpleNamespace(get=lambda: engine, has_ontology=False, profile_name="profile_alias")
    monkeypatch.setattr(executor.runtime, "_handle_for_metrics", lambda values: fake_handle)
    from datus.tools.db_impersonation import db_impersonation_scope

    payload = (
        None
        if state == "missing"
        else {
            "version": 1,
            "datasources": {
                "protected-id": {
                    "datasourceId": "protected-id",
                    "datasourceName": "warehouse",
                    "dialect": dialect,
                    "status": "resolved",
                    "mode": mode,
                    "target": target,
                }
            },
        }
    )

    async def query():
        if path == "compiled":
            return await executor.query_metrics("revenue", policy_context={})
        return await executor.runtime.query_metrics(["revenue"])

    with db_impersonation_scope(payload):
        if state == "resolved":
            queried = await query()
            assert queried.data == [{"revenue": 1}]
            assert seen[0][:2] == ("profile_alias", {"mode": mode, "target": target})
            assert sent == ([(target, "SELECT 1")] if path == "compiled" else [])
        else:
            with pytest.raises(DatusException, match="impersonation") as failure:
                await query()
            assert failure.value.code == ErrorCode.DB_PERMISSION_DENIED
            assert seen == []
            assert sent == []


@pytest.mark.parametrize("method", ["compile_ossie", "execute_ossie"])
@pytest.mark.parametrize(
    ("dialect", "native_dialect", "mode", "target"),
    [
        ("trino", "trino", "user", "alice@corp.com"),
        ("starrocks", "starrocks", "user", "alice"),
        ("postgresql", "postgres", "role", "analyst"),
        ("clickhouse", "clickhouse", "role", "analyst"),
    ],
)
def test_impersonation_wide_table_binding_uses_request_identity(
    execution, monkeypatch, method, dialect, native_dialect, mode, target
):
    from datus.configuration.agent_config import DbConfig, _db_config_to_dosi_profile
    from datus.tools.db_impersonation import db_impersonation_scope
    from datus.tools.semantic_tools.dosi import engine

    _, executor, model = execution
    config = executor.runtime.config.model_copy(
        update={
            "semantic_model_path": str(model),
            "db_config": _db_config_to_dosi_profile(
                DbConfig(type=dialect, impersonation_required=True, datasource_id="protected-id")
            ),
        }
    )
    handle = engine.EngineHandle(config)
    sent = []
    profiles = []

    def native(query, *, impersonation=None):
        sent.append((query, impersonation))
        return {"sql": "SELECT 1"}

    def build_engine(*, connections, **kwargs):
        profiles.append(connections)
        return SimpleNamespace(**{method: native})

    monkeypatch.setattr(engine, "load_binding", lambda: SimpleNamespace(Engine=build_engine, OsiError=RuntimeError))
    payload = {
        "version": 1,
        "datasources": {
            "protected-id": {
                "datasourceId": "protected-id",
                "datasourceName": "warehouse",
                "dialect": dialect,
                "status": "resolved",
                "mode": mode,
                "target": target,
            }
        },
    }
    with db_impersonation_scope(payload):
        run = getattr(handle.get(), method)
        assert run({"from": "Order"}) == {"sql": "SELECT 1"}

    assert profiles == [{"warehouse": {"type": native_dialect, "impersonation_required": True, "default": True}}]
    assert sent == [({"from": "Order"}, {"mode": mode, "target": target})]
    with pytest.raises(DatusException, match="impersonation"):
        run({"from": "Order"})
    assert len(sent) == 1


@pytest.mark.parametrize("dialect", ["greenplum", "gaussdb", "hologres", "dws"])
@pytest.mark.parametrize("required", [True, False], ids=["configured", "request-only"])
def test_impersonation_refuses_unsupported_dialect_before_dosi_runtime(execution, monkeypatch, dialect, required):
    from datus.configuration.agent_config import DbConfig
    from datus.tools.db_impersonation import db_impersonation_scope
    from datus.tools.semantic_tools.dosi import runtime
    from datus.utils.exceptions import ErrorCode

    config, _, _ = execution
    config.services.datasources["warehouse"] = DbConfig(type=dialect, impersonation_required=required)
    payload = {
        "version": 1,
        "datasources": {
            "warehouse": {
                "datasourceId": "warehouse",
                "datasourceName": "warehouse",
                "dialect": "postgres" if dialect == "greenplum" else dialect,
                "status": "resolved",
                "mode": "role",
                "target": "analyst",
            }
        },
    }
    profiles = []
    make_profile = runtime.DosiConfig

    def record_profile(**kwargs):
        profiles.append(kwargs)
        return make_profile(**kwargs)

    monkeypatch.setattr(runtime, "DosiConfig", record_profile)
    with db_impersonation_scope(None if required else payload):
        with pytest.raises(DatusException, match="unsupported") as error:
            DosiRuntime.from_agent_config(config)
    assert error.value.code == ErrorCode.DB_PERMISSION_DENIED
    assert profiles == []


def test_impersonation_refuses_raw_greenplum_before_dosi_engine(execution, monkeypatch):
    from datus.tools.semantic_tools.dosi import engine
    from datus.utils.exceptions import ErrorCode

    _, executor, model = execution
    config = executor.runtime.config.model_copy(
        update={"semantic_model_path": str(model), "db_config": {"type": "greenplum", "impersonation_required": True}}
    )
    built = []

    def build_engine(**kwargs):
        built.append(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(engine, "load_binding", lambda: SimpleNamespace(Engine=build_engine, OsiError=RuntimeError))
    with pytest.raises(DatusException, match="unsupported") as error:
        engine.EngineHandle(config).get()
    assert error.value.code == ErrorCode.DB_PERMISSION_DENIED
    assert built == []
