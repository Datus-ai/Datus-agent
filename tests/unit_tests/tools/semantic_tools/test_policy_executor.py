# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Real local Dosi/SQL execution with fake host policy decisions; no external services."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import duckdb
import pytest
from sqlglot import exp, parse_one

from datus.configuration.agent_config import AgentConfig
from datus.tools.policy_runtime import PolicyRuntime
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


@pytest.fixture
def mapping_policy(execution, monkeypatch):
    """Use the real Agent policy lifecycle with a stand-in for the SQL policy plugin."""
    config, _, _ = execution
    config.plugin_services["sql-policy"] = {
        "default": {
            "policies": [
                {
                    "id": "region_scope",
                    "type": "row_filter",
                    "applies_to": {"datasources": ["warehouse"], "tables": ["orders"]},
                    "condition": {"column": "region", "operator": "in_mapping"},
                }
            ]
        }
    }

    def restrict_orders(sql, target):
        tree = parse_one(sql, read=target)
        for table in list(tree.find_all(exp.Table)):
            if table.name == "orders":
                allowed = parse_one("SELECT * FROM orders WHERE region = 'west'")
                table.replace(allowed.subquery(table.alias_or_name))
        return tree.sql(dialect=target)

    bound = SimpleNamespace(target="duckdb", rewrite_sql=Mock(side_effect=restrict_orders), verify_context=Mock())
    provider = SimpleNamespace(
        bind_read=Mock(return_value=bound),
        before_metric_read=Mock(return_value=SimpleNamespace(allowed=False, reason="Native enforcement required")),
    )
    monkeypatch.setattr(
        "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
        lambda _: {"sql-policy": lambda _: provider},
    )
    scope_calls = []
    before_metric_read = PolicyRuntime.before_metric_read

    def capture_scope(policy, **kwargs):
        scope_calls.append(kwargs)
        return before_metric_read(policy, **kwargs)

    monkeypatch.setattr(PolicyRuntime, "before_metric_read", capture_scope)
    return provider, bound, scope_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["attribute_metrics", "attribute_dimensions"])
@pytest.mark.parametrize("failure", [None, "unsupported_wheel", "binding_denied", "ontology"])
async def test_bound_mapping_attribution_requires_native_enforcement(
    execution, mapping_policy, monkeypatch, method, failure
):
    _, executor, _ = execution
    provider, bound, scope_calls = mapping_policy
    context = {"row_filter": {"access_mode": "scoped"}}
    request = native_request(where_sql="orders.amount > 0")
    if method == "attribute_dimensions":
        request["dimensions"] = ["orders.region"]
    evidence = {"tree": {"baseline": 10, "current": 8}}
    execute = Mock(return_value=evidence)

    def native(request, *, connection, timeout_secs, policy, policy_required):
        return execute(
            request, connection=connection, timeout_secs=timeout_secs, policy=policy, policy_required=policy_required
        )

    def legacy(request, *, connection, timeout_secs):
        return execute(request, connection=connection, timeout_secs=timeout_secs)

    engine = type("Engine", (), {method: staticmethod(legacy if failure == "unsupported_wheel" else native)})
    monkeypatch.setattr(
        "datus.tools.semantic_tools.policy_executor.load_binding", lambda: SimpleNamespace(Engine=engine)
    )
    monkeypatch.setattr(
        executor.runtime,
        "_handle_for_metric",
        lambda _: SimpleNamespace(get=engine, profile_name="warehouse", has_ontology=failure == "ontology"),
    )
    if failure == "binding_denied":
        provider.bind_read.return_value = None

    if failure:
        reason = {
            "unsupported_wheel": "analysis_runtime_unavailable",
            "binding_denied": "returned no bound policy",
            "ontology": "MAPPING_UNSUPPORTED",
        }[failure]
        with pytest.raises(DatusException, match=reason):
            await getattr(executor, method)(request, policy_context=context)
        execute.assert_not_called()
    else:
        result = await getattr(executor, method)(request, policy_context=context)
        assert result == evidence
        assert scope_calls == [
            {
                "datasets": {"orders"},
                "where": request["where_sql"],
                "policy_context": context,
                "datasource": "warehouse",
                "native_sql_execution": True,
            }
        ]
        binding = provider.bind_read.call_args.kwargs
        assert binding["policy_context"] == context
        assert binding["read_context"].datasource == "warehouse"
        execute.assert_called_once_with(
            request, connection="warehouse", timeout_secs=30.0, policy=bound, policy_required=True
        )
        provider.before_metric_read.assert_not_called()
        bound.rewrite_sql.assert_not_called()


@pytest.mark.asyncio
async def test_bound_mapping_query_uses_sql_enforcement(execution, mapping_policy, monkeypatch):
    _, executor, _ = execution
    provider, bound, scope_calls = mapping_policy
    ambient_provider = Mock(side_effect=AssertionError("Expected policy enforcement on the final SQL read"))
    monkeypatch.setattr(executor.runtime, "_read_policy_provider", ambient_provider)
    result = await executor.query_metrics(
        "revenue", where="orders.amount > 9", policy_context={"row_filter": {"access_mode": "scoped"}}
    )
    assert result.data == [{"revenue": 10.0}]
    assert scope_calls[0]["native_sql_execution"] is True
    ambient_provider.assert_not_called()
    provider.before_metric_read.assert_not_called()
    bound.rewrite_sql.assert_called_once()
    bound.verify_context.assert_called_once_with()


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
