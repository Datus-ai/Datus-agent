# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Runtime behavior against the fake binding: query construction, slicing,
dry-run shape, engine lifecycle, and connections wiring."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from datus.tools.semantic_tools.dosi.errors import SemanticValidationException
from datus.tools.semantic_tools.exceptions import SemanticCoreException
from tests.unit_tests.tools.semantic_tools.dosi_fakes import (
    DIMENSION_ROWS,
    METRIC_ROWS,
    FakeEngine,
    QueryError,
    build_fake_module,
)


@pytest.fixture(autouse=True)
def fake_binding(monkeypatch):
    """Scope the engine test double to this module's tests."""
    FakeEngine.instances.clear()
    binding = build_fake_module()
    monkeypatch.setitem(sys.modules, "dosi_engine", binding)
    yield binding
    FakeEngine.instances.clear()


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "model.yaml"
    path.write_text("version: 0.2.0.dev0\nname: model\ndatasets: []\n")
    return path


@pytest.fixture
def make_runtime(model_file):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    def make(**overrides):
        return DosiRuntime(DosiConfig(semantic_model_path=str(model_file), **overrides))

    return make


def _write_model(path: Path, model_name: str, metric_names: list[str]) -> None:
    metrics = "\n".join(f"  - name: {name}" for name in metric_names)
    path.write_text(f"version: '0.2.0.dev0'\nname: {model_name}\ndatasets: []\nmetrics:\n{metrics}\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("level", [logging.DEBUG, logging.INFO])
@pytest.mark.parametrize("dry_run", [False, True])
async def test_sql_debug_logging_uses_native_result_without_an_extra_compile(make_runtime, caplog, level, dry_run):
    runtime = make_runtime(datasource="warehouse")
    with caplog.at_level(level):
        result = await runtime.query_metrics(["revenue"], dry_run=dry_run)
    engine = FakeEngine.instances[-1]
    assert len(engine.compile_calls) == (1 if dry_run else 0)
    assert len(engine.execute_calls) == (0 if dry_run else 1)
    event = "sql.dosi.compile" if dry_run else "sql.dosi.execute"
    messages = [record.getMessage() for record in caplog.records if event in record.getMessage()]
    if level == logging.INFO:
        assert messages == []
    else:
        assert len(messages) == 1
        assert result.metadata["sql"] in messages[0]
        assert "warehouse" in messages[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["metrics", "dry_run", "attribute_metrics", "attribute_dimensions"])
async def test_native_read_paths_receive_one_request_local_policy(make_runtime, monkeypatch, operation):
    runtime = make_runtime()
    bound = SimpleNamespace(snapshot_json='{"version":"v1"}', context_json='{"datasource":"warehouse"}')
    bindings, calls = [], []

    def provider():
        bindings.append(bound)
        return bound

    runtime._read_policy_provider = provider
    for name in ("compile", "execute", "attribute_metrics", "attribute_dimensions"):
        original = getattr(FakeEngine, name)

        def protected(self, *args, _name=name, _original=original, policy=None, policy_required=False, **kwargs):
            calls.append((_name, policy, policy_required))
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(FakeEngine, name, protected)
    if operation.startswith("attribute"):
        await getattr(runtime, operation)(
            {
                "metric": "revenue",
                "dimensions": ["orders.status"],
                "baseline": {"start": "2026-01-01", "end": "2026-01-08"},
                "current": {"start": "2026-01-08", "end": "2026-01-15"},
            }
        )
    else:
        await runtime.query_metrics(["revenue"], dry_run=operation == "dry_run")
    assert bindings == [bound]
    assert calls and all(policy is bound and required for _, policy, required in calls)


@pytest.mark.asyncio
async def test_external_sql_compilation_does_not_bind_or_mutate_native_policy(make_runtime, monkeypatch):
    runtime = make_runtime()
    bound = SimpleNamespace(snapshot_json="{}", context_json="{}")
    provider = MagicMock(return_value=bound)
    runtime._read_policy_provider = provider
    calls = []
    original = FakeEngine.compile

    def compile(self, *args, policy=None, policy_required=False, **kwargs):
        calls.append((policy, policy_required))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(FakeEngine, "compile", compile)
    await runtime.compile_for_sql_execution(metrics=["revenue"], dry_run=True)
    provider.assert_not_called()
    assert runtime._read_policy_provider is provider
    assert calls == [(None, False)]
    await runtime.query_metrics(["revenue"], dry_run=True)
    provider.assert_called_once()
    assert calls[-1] == (bound, True)
    with pytest.raises(ValueError, match="compile-only"):
        await runtime.compile_for_sql_execution(metrics=["revenue"], dry_run=False)


def _install_file_catalog(monkeypatch, metrics_by_stem: dict[str, list[str]]) -> None:
    def metrics(engine):
        stem = Path(engine.model_path).stem
        return [
            {
                "name": name,
                "kind": "aggregate",
                "datasets": [stem],
                "measures": [name],
                "time_dimension": f"{stem}.event_date",
                "description": f"Metric from {stem}",
            }
            for name in metrics_by_stem[stem]
        ]

    def datasets(engine):
        stem = Path(engine.model_path).stem
        return [
            {
                "name": stem,
                "source": f"main.{stem}",
                "primary_key": ["id"],
                "fields": 2,
                "time_dimensions": ["event_date"],
                "primary_time_dimension": "event_date",
            }
        ]

    def dimensions(engine, metric=None):
        stem = Path(engine.model_path).stem
        return [
            {"name": f"{stem}.status", "is_time": False},
            {
                "name": f"{stem}.event_date",
                "is_time": True,
                "time_granularity": "day",
            },
        ]

    monkeypatch.setattr(FakeEngine, "metrics", metrics)
    monkeypatch.setattr(FakeEngine, "datasets", datasets)
    monkeypatch.setattr(FakeEngine, "dimensions", dimensions)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["attribute_metrics", "attribute_dimensions"])
async def test_attribution_delegates_to_native_engine(make_runtime, method):
    runtime = make_runtime(connection="warehouse", timeout_seconds=42)
    request = {
        "metric": "revenue",
        "dimensions": ["orders.status"],
        "baseline": {"start": "2026-01-01", "end": "2026-01-08"},
        "current": {"start": "2026-01-08", "end": "2026-01-15"},
        "where_sql": "orders.status IS NOT NULL",
    }

    result = await getattr(runtime, method)(request)

    # Dosi's result comes back as is: the tool layer renders it.
    assert result["schema_version"] == 3
    assert result["status"] == "complete"
    call = FakeEngine.instances[-1].attribute_calls[-1]
    assert call["method"] == method
    assert call["connection"] == "warehouse"
    assert call["timeout_secs"] == 42.0
    assert call["request"] == request
    assert call["dry_run"] is False


@pytest.mark.asyncio
async def test_attribution_request_error_keeps_code_and_candidates(make_runtime):
    runtime = make_runtime()
    request = {
        "metric": "revenue",
        "dimensions": [],
        "baseline": {"start": "2026-01-01", "end": "2026-01-08"},
        "current": {"start": "2026-01-08", "end": "2026-01-15"},
    }

    with pytest.raises(SemanticValidationException) as exc_info:
        await runtime.attribute_dimensions(request)

    payload = exc_info.value.payload
    assert payload.code == "dimensions_required"
    assert payload.metrics == ["revenue"]
    assert payload.candidates == ["orders.status", "customers.region"]
    assert payload.detail == {"field_path": "dimensions"}
    assert "candidates: orders.status, customers.region" in payload.message


@pytest.mark.asyncio
async def test_attribution_unknown_metric_is_refused_before_the_engine(make_runtime):
    runtime = make_runtime()

    with pytest.raises(SemanticValidationException) as exc_info:
        await runtime.attribute_metrics(
            {
                "metric": "nope",
                "baseline": {"start": "2026-01-01", "end": "2026-01-08"},
                "current": {"start": "2026-01-08", "end": "2026-01-15"},
            }
        )

    assert exc_info.value.payload.code == "unknown_metric"


@pytest.mark.asyncio
async def test_list_metrics_maps_rows_and_slices(make_runtime, monkeypatch):
    rows = [dict(row, display_name=label) for row, label in zip(METRIC_ROWS, (" Orders ", "  ", 42))]
    monkeypatch.setattr(FakeEngine, "metrics", lambda self: rows)
    runtime = make_runtime()
    metrics = await runtime.list_metrics()
    assert [m.name for m in metrics] == [
        "order_count",
        "revenue",
        "running_revenue",
    ]
    assert [m.display_name for m in metrics] == ["Orders", None, None]
    assert metrics[0].type == "aggregate"
    assert metrics[0].measures == ["order_count"]
    assert metrics[0].metadata == {
        "datasets": ["orders"],
        "base_kind": "aggregate",
        "required_dimensions": [],
        "datus_ext_version": "1.2",
        "time_dimension": "orders.order_date",
    }
    assert metrics[0].dimensions == []

    assert [m.name for m in await runtime.list_metrics(limit=1)] == ["order_count"]
    assert [m.name for m in await runtime.list_metrics(limit=5, offset=1)] == [
        "revenue",
        "running_revenue",
    ]


@pytest.mark.asyncio
async def test_sync_metric_listing_preserves_metadata_and_reenters_the_writer_lock(make_runtime, model_file):
    from datus.storage.semantic_model.artifact_file import semantic_artifact_lock

    runtime = make_runtime()
    expected = await runtime.list_metrics(limit=1, offset=1)
    # Exercise the real registry, EngineHandle.get, and _metric_snapshot, not
    # just the catalog seam: all three must retain the writer's thread.
    with semantic_artifact_lock(model_file):
        actual = runtime.list_metrics_sync(limit=1, offset=1)
    assert [metric.model_dump() for metric in actual] == [metric.model_dump() for metric in expected]
    assert actual[0].name == "revenue"
    with semantic_artifact_lock(model_file):
        assert runtime.list_metrics_sync(path=["not-present"]) == []


@pytest.mark.asyncio
async def test_list_metrics_exposes_parameter_schema(make_runtime, monkeypatch):
    rows = [
        {
            **METRIC_ROWS[0],
            "params": {"status": "paid"},
            "param_schema": {
                "status": {
                    "type": "string",
                    "required": False,
                    "default": "paid",
                }
            },
        }
    ]
    monkeypatch.setattr(FakeEngine, "metrics", lambda self: rows)

    (metric,) = await make_runtime().list_metrics()

    assert metric.metadata["params"] == {"status": "paid"}
    assert metric.metadata["param_schema"]["status"]["type"] == "string"


@pytest.mark.asyncio
async def test_list_metrics_exposes_native_window_metadata(make_runtime, model_file):
    model_file.write_text(
        """
version: 0.2.0.dev0
name: orders_model
datasets: []
metrics:
  - name: running_revenue
    expression:
      dialects: [{dialect: ANSI_SQL, expression: 'SUM(orders.amount)'}]
    custom_extensions:
      - vendor_name: DATUS
        data: >-
          {\"v\":\"1.2\",
          \"window\":{\"type\":\"cumulative\",\"function\":\"sum\"},
          \"subject_path\":[\"sales\",\"revenue\"],\"unit\":\"USD\"}
""".lstrip()
    )
    metrics = {metric.name: metric for metric in await make_runtime().list_metrics()}
    running = metrics["running_revenue"]
    assert running.type == "window"
    assert running.path == ["sales", "revenue"]
    assert running.unit == "USD"
    # The listing compiles nothing; get_dimensions answers the time axis.
    assert "requires_time_axis" not in running.metadata
    assert FakeEngine.instances[-1].compile_calls == []
    assert running.metadata["window"] == {
        "type": "cumulative",
        "function": "sum",
    }


@pytest.mark.asyncio
async def test_window_axis_probe_uses_configured_target(make_runtime):
    runtime = make_runtime(dialect="starrocks", connection="warehouse")

    await runtime.get_dimensions("running_revenue")

    calls = FakeEngine.instances[-1].compile_calls
    assert calls
    assert {call["dialect"] for call in calls} == {"starrocks"}
    assert {call["connection"] for call in calls} == {"warehouse"}


@pytest.mark.asyncio
async def test_list_metrics_exposes_native_window_family_and_axis(make_runtime, model_file, monkeypatch):
    model_file.write_text(
        """
version: 0.2.0.dev0
name: orders_model
datasets: []
metrics:
  - name: order_rank
    custom_extensions:
      - vendor_name: DATUS
        data: '{\"v\":\"1.3\",\"window\":{\"rank\":{\"function\":\"rank\"}}}'
  - name: first_revenue
    custom_extensions:
      - vendor_name: DATUS
        data: '{\"v\":\"1.3\",\"window\":{\"value\":{\"function\":\"first_value\"}}}'
  - name: revenue_range
    custom_extensions:
      - vendor_name: DATUS
        data: >-
          {\"v\":\"1.3\",\"window\":{\"frame\":{\"function\":\"count\",
          \"preceding\":\"unbounded\",\"units\":\"range\",
          \"order\":{\"by\":\"value\",\"direction\":\"asc\"}}}}
""".lstrip()
    )
    rows = [
        {
            "name": "order_rank",
            "kind": "aggregate",
            "datasets": ["orders"],
            "measures": ["revenue"],
            "window_family": "rank",
            "window_function": "rank",
        },
        {
            "name": "first_revenue",
            "kind": "aggregate",
            "datasets": ["orders"],
            "measures": ["revenue"],
            "window_family": "value",
            "window_function": "first_value",
        },
        {
            "name": "revenue_range",
            "kind": "aggregate",
            "datasets": ["orders"],
            "measures": ["revenue"],
            "window_family": "frame",
            "window_function": "count",
        },
    ]
    monkeypatch.setattr(FakeEngine, "metrics", lambda self: [dict(row) for row in rows])
    monkeypatch.setattr(FakeEngine, "time_axis_metrics", {"first_revenue"})

    runtime = make_runtime()
    metrics = {metric.name: metric for metric in await runtime.list_metrics()}
    assert metrics["order_rank"].metadata["window_family"] == "rank"
    assert metrics["order_rank"].metadata["window_function"] == "rank"

    def axis_required(dimensions):
        return any(d.time_axis_required for d in dimensions)

    assert not axis_required(await runtime.get_dimensions("order_rank"))
    assert axis_required(await runtime.get_dimensions("first_revenue"))
    assert not axis_required(await runtime.get_dimensions("revenue_range"))


@pytest.mark.asyncio
async def test_list_metrics_exposes_derive_discriminators(make_runtime, monkeypatch):
    rows = [
        {
            "name": "new_revenue",
            "kind": "aggregate",
            "datasets": ["orders"],
            "measures": ["revenue"],
            "derive_family": "filter",
            "derive_base": "revenue",
            "subset_of": "revenue",
            "attribution": "exact",
        },
        {
            "name": "net_revenue",
            "kind": "aggregate",
            "datasets": ["orders", "refunds"],
            "measures": ["revenue", "total_refunds"],
            "derive_family": "compose",
            "derive_expr": "revenue - total_refunds",
            "derive_members": [
                {"metric": "revenue", "coefficient": 1.0},
                {"metric": "total_refunds", "coefficient": -1.0},
            ],
            "leaf_measures": [
                {
                    "measure": "orders_amount_sum",
                    "dataset": "orders",
                    "coefficient": 1.0,
                }
            ],
            "conformed_dimensions": ["stores.region"],
            "attribution": "exact",
        },
        {
            "name": "revenue",
            "kind": "aggregate",
            "datasets": ["orders"],
            "measures": ["revenue"],
            "derive_family": None,
            "derive_base": None,
            "subset_of": None,
        },
        {
            "name": "falsy_derive_scalar",
            "kind": "aggregate",
            "datasets": ["orders"],
            "measures": ["revenue"],
            "derive_family": "filter",
            "derive_base": "revenue",
            "subset_of": "",
        },
    ]
    monkeypatch.setattr(FakeEngine, "metrics", lambda self: [dict(r) for r in rows])

    metrics = {metric.name: metric for metric in await make_runtime().list_metrics()}

    assert metrics["new_revenue"].metadata["derive_family"] == "filter"
    assert metrics["new_revenue"].metadata["derive_base"] == "revenue"
    assert metrics["new_revenue"].metadata["subset_of"] == "revenue"
    assert metrics["net_revenue"].metadata["derive_family"] == "compose"
    # The authored formula: the only field that says how a composite is
    # assembled. `derive_members` folds coefficients across inlined levels and
    # keeps none for a non-linear member, so it cannot answer that.
    assert metrics["net_revenue"].metadata["derive_expr"] == "revenue - total_refunds"
    assert metrics["falsy_derive_scalar"].metadata["subset_of"] == ""
    # The structural columns stay off the catalog listing.
    for heavy in (
        "derive_members",
        "leaf_measures",
        "conformed_dimensions",
        "attribution",
    ):
        assert heavy not in metrics["net_revenue"].metadata
    # NULL derive columns on a plain metric add no metadata keys. `derive_expr`
    # is absent for every non-compose metric, plain or derived: a filter states
    # a predicate and a window a partition rule, neither of which is a formula.
    for key in ("derive_family", "derive_base", "subset_of", "derive_expr"):
        assert key not in metrics["revenue"].metadata
    assert "derive_expr" not in metrics["new_revenue"].metadata


@pytest.mark.asyncio
async def test_get_dimensions_uses_native_metric_catalog(make_runtime):
    runtime = make_runtime()
    dimensions = await runtime.get_dimensions("revenue")
    assert [dimension.name for dimension in dimensions] == [
        "metric_time",
        "orders.order_date",
        "orders.status",
        "customers.region",
        "orders.amount",
        "orders.order_id",
    ]
    dims = {d.name: d for d in dimensions}
    assert FakeEngine.instances[-1].dimension_calls[-1] == "revenue"
    assert dims["metric_time"].type == "time"
    assert dims["metric_time"].is_primary_time is True
    assert dims["metric_time"].recommended is True
    assert dims["metric_time"].recommendation_source == "inferred:time"
    assert dims["orders.order_date"].type == "time"
    assert dims["orders.order_date"].is_primary_time is False
    assert dims["orders.order_date"].time_granularities == [
        "day",
        "week",
        "month",
        "quarter",
        "year",
    ]
    assert dims["orders.status"].type is None
    assert dims["orders.status"].is_primary_time is False
    assert dims["orders.amount"].recommended is False
    assert dims["orders.amount"].recommendation_source == "inferred:measure"
    assert dims["orders.order_id"].recommended is False
    assert dims["orders.order_id"].recommendation_source == "inferred:primary_key"

    # Native Dosi owns non-time membership and recommendation. Runtime probes
    # only enrich time rows with supported grains.
    probed = {
        item["field"] for call in FakeEngine.instances[-1].compile_calls for item in call["query"].get("group_by") or []
    }
    assert probed <= {"metric_time", "orders.order_date"}


@pytest.mark.asyncio
async def test_get_dimensions_keeps_grains_for_other_time_dimensions(make_runtime, monkeypatch):
    original_dimensions = FakeEngine.dimensions

    def dimensions(self, metric=None):
        return original_dimensions(self, metric) + [
            {
                "name": "customers.signup_date",
                "is_time": True,
                "is_dimension": True,
                "source": "inferred:time",
                "time_granularity": "month",
                "description": "Signup month",
            }
        ]

    monkeypatch.setattr(FakeEngine, "dimensions", dimensions)

    dims = {d.name: d for d in await make_runtime().get_dimensions("revenue")}

    assert dims["customers.signup_date"].time_granularities == [
        "month",
        "quarter",
        "year",
    ]


@pytest.mark.asyncio
async def test_unknown_native_grain_is_left_to_planner_probing(make_runtime, monkeypatch):
    original_dimensions = FakeEngine.dimensions

    def dimensions(self, metric=None):
        rows = original_dimensions(self, metric)
        for row in rows:
            if row["name"] == "orders.order_date":
                row["time_granularity"] = "hour"
        return rows

    monkeypatch.setattr(FakeEngine, "dimensions", dimensions)

    dims = {d.name: d for d in await make_runtime().get_dimensions("revenue")}

    assert dims["orders.order_date"].time_granularities == [
        "day",
        "week",
        "month",
        "quarter",
        "year",
    ]


@pytest.mark.asyncio
async def test_missing_axis_grains_returns_structured_error(make_runtime, monkeypatch):
    import datus.tools.semantic_tools.dosi.runtime as runtime_module

    monkeypatch.setattr(runtime_module, "queryable_grains", lambda _grain: [])

    with pytest.raises(SemanticValidationException) as exc:
        await make_runtime().get_dimensions("running_revenue")

    assert exc.value.payload.code == "no_primary_time_dimension"
    assert exc.value.payload.metrics == ["running_revenue"]


@pytest.mark.asyncio
async def test_get_dimensions_trusts_native_membership_without_non_time_probes(make_runtime, monkeypatch):
    native_rows = [
        {
            "name": "orders.status",
            "is_time": False,
            "is_dimension": True,
            "source": "declared",
        },
        {
            "name": "orders.amount",
            "is_time": False,
            "is_dimension": False,
            "source": "inferred:measure",
        },
    ]

    def dimensions(self, metric=None):
        self.dimension_calls.append(metric)
        return [dict(row) for row in native_rows]

    monkeypatch.setattr(FakeEngine, "dimensions", dimensions)

    result = await make_runtime().get_dimensions("revenue")

    assert [(d.name, d.recommended, d.recommendation_source) for d in result] == [
        ("orders.status", True, "declared"),
        ("orders.amount", False, "inferred:measure"),
    ]
    engine = FakeEngine.instances[-1]
    assert engine.dimension_calls[-1] == "revenue"
    # The time-axis requirement is Dosi's (Engine.metric); no non-time row is compiled to find it.
    assert engine.compile_calls == []


@pytest.mark.asyncio
async def test_list_metrics_passes_through_what_dosi_gathers_over_the_tree(make_runtime, monkeypatch):
    """`required_dimensions` is gathered by Dosi over every metric a value is
    computed from; rebuilding it here would miss what a member's member
    declares. A level-of-detail metric states its declaration as `derive_expr`."""
    rows = [
        {
            "name": "revenue_share",
            "kind": "ratio",
            "datasets": ["orders"],
            "measures": ["revenue"],
            "derive_family": "compose",
            "derive_expr": "revenue / revenue_company_total",
            "required_dimensions": ["stores.region"],
        },
        {
            "name": "revenue_company_total",
            "kind": "aggregate",
            "datasets": ["orders"],
            "measures": ["revenue"],
            "derive_family": "lod",
            "derive_base": "revenue",
            "derive_expr": "fixed(revenue)",
            "required_dimensions": [],
        },
    ]
    monkeypatch.setattr(FakeEngine, "metrics", lambda self: [dict(r) for r in rows])

    metrics = {metric.name: metric for metric in await make_runtime().list_metrics()}

    share = metrics["revenue_share"].metadata
    assert share["required_dimensions"] == ["stores.region"]
    total = metrics["revenue_company_total"].metadata
    assert total["derive_family"] == "lod"
    assert total["derive_expr"] == "fixed(revenue)"
    assert total["required_dimensions"] == []


@pytest.mark.asyncio
async def test_get_dimensions_states_a_fixed_fields_definition_and_passes_its_params(make_runtime, monkeypatch):
    params = [{"name": "window_start", "type": "string", "default": "1970-01-01", "declared_on": "days_in_window"}]
    native_rows = [
        {
            "name": "orders.window_days",
            "is_time": False,
            "lod_mode": "fixed",
            "lod_dims": ["orders.user_id"],
            "lod_base": "days_in_window",
            "params": params,
        },
        {
            "name": "orders.company_revenue",
            "is_time": False,
            "lod_mode": "fixed",
            "lod_dims": [],
            "lod_base": "revenue",
        },
        {"name": "orders.status", "is_time": False},
    ]

    def dimensions(self, metric=None):
        self.dimension_calls.append(metric)
        return [dict(row) for row in native_rows]

    monkeypatch.setattr(FakeEngine, "dimensions", dimensions)

    window_days, company_revenue, status = await make_runtime().get_dimensions("revenue")

    assert window_days.definition == "fixed(days_in_window, orders.user_id)"
    assert window_days.params == params
    assert company_revenue.definition == "fixed(revenue)"
    assert status.definition is None
    assert status.params is None


@pytest.mark.asyncio
async def test_get_dimensions_preserves_native_empty_conformed_set(make_runtime, monkeypatch):
    def dimensions(self, metric=None):
        self.dimension_calls.append(metric)
        return [] if metric == "revenue" else [dict(row) for row in DIMENSION_ROWS]

    monkeypatch.setattr(FakeEngine, "dimensions", dimensions)

    assert await make_runtime().get_dimensions("revenue") == []


@pytest.mark.asyncio
async def test_window_dimension_discovery_includes_required_time_axis(make_runtime):
    dimensions = {dimension.name: dimension for dimension in await make_runtime().get_dimensions("running_revenue")}

    assert "orders.status" in dimensions
    assert "customers.region" in dimensions
    assert dimensions["metric_time"].is_primary_time is True
    assert dimensions["metric_time"].time_axis_required is True
    assert dimensions["metric_time"].required is True
    assert dimensions["metric_time"].required_reason == "time_axis"
    assert dimensions["metric_time"].time_granularities == [
        "day",
        "week",
        "month",
        "quarter",
        "year",
    ]


@pytest.mark.asyncio
async def test_window_dimension_discovery_falls_back_to_physical_time_axis(make_runtime, monkeypatch):
    original_dimensions = FakeEngine.dimensions

    def dimensions(self, metric=None):
        return [row for row in original_dimensions(self, metric) if row["name"] != "metric_time"]

    monkeypatch.setattr(FakeEngine, "dimensions", dimensions)

    result = {dimension.name: dimension for dimension in await make_runtime().get_dimensions("running_revenue")}

    assert "metric_time" not in result
    assert result["orders.order_date"].is_primary_time is True
    assert result["orders.order_date"].time_axis_required is True
    assert result["orders.order_date"].required is True
    assert result["orders.order_date"].required_reason == "time_axis"
    assert result["orders.order_date"].time_granularities == [
        "day",
        "week",
        "month",
        "quarter",
        "year",
    ]


@pytest.mark.asyncio
async def test_window_dimension_discovery_probes_each_grain(make_runtime, monkeypatch):
    original_compile = FakeEngine.compile

    def compile_query(self, query, dialect=None, connection=None, pretty=False):
        metric_time = next(
            (item for item in query.get("group_by") or [] if item.get("field") == "metric_time"),
            None,
        )
        if metric_time and metric_time.get("grain") in {"quarter", "year"}:
            raise QueryError(
                "reset is finer than the query grain",
                code="window_reset_too_fine",
            )
        return original_compile(
            self,
            query,
            dialect=dialect,
            connection=connection,
            pretty=pretty,
        )

    monkeypatch.setattr(FakeEngine, "compile", compile_query)

    dimensions = {dimension.name: dimension for dimension in await make_runtime().get_dimensions("running_revenue")}

    assert dimensions["metric_time"].time_granularities == [
        "day",
        "week",
        "month",
    ]


@pytest.mark.asyncio
async def test_describe_metric_returns_the_engine_description(make_runtime):
    detail = await make_runtime().describe_metric("running_revenue")

    assert detail["name"] == "running_revenue"
    assert detail["expr"] == "SUM(orders.running_revenue)"
    assert detail["requires_time_axis"] is True


@pytest.mark.asyncio
async def test_describe_metric_unknown_name_is_structured(make_runtime):
    with pytest.raises(SemanticValidationException) as exc:
        await make_runtime().describe_metric("revenues")
    assert exc.value.payload.code == "unknown_metric"


@pytest.mark.asyncio
async def test_describe_dataset_finds_the_dataset_or_lists_the_names(make_runtime):
    runtime = make_runtime()
    name = FakeEngine(model_path="x").datasets()[0]["name"]

    detail = await runtime.describe_dataset(name)
    assert detail["name"] == name

    with pytest.raises(SemanticValidationException) as exc:
        await runtime.describe_dataset("nope")
    assert exc.value.payload.code == "unknown_dataset"
    assert name in exc.value.payload.message


def test_where_needs_context_keeps_the_condition(fake_binding):
    from datus.tools.semantic_tools.dosi.errors import validation_error_from_query_error

    error = fake_binding.QueryError(
        "the where condition t.c = 1 applies to every metric",
        code="where_needs_context",
        condition="t.c = 1",
        hint="move t.c = 1 to context_filter: it applies to t.customer_value, which can read it",
    )

    payload = validation_error_from_query_error(error, requested_metrics=["m"])

    assert payload.code == "where_needs_context"
    assert payload.condition == "t.c = 1"
    assert "condition: t.c = 1" in payload.message
    assert "applies to t.customer_value" in payload.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message,hint",
    [
        (
            "the group-by contains 2 time dimensions; name the one the time range applies to",
            "pass time_dimension (e.g. --time-dimension orders.order_date, or metric_time)",
        ),
        ("group_by has several time items; name time_range.dimension", None),
    ],
    ids=["legacy", "v2"],
)
async def test_query_time_range_error_guidance(make_runtime, monkeypatch, message, hint):
    candidates = ["orders.order_date", "orders.ship_date"]

    def fail(*args, **kwargs):
        raise QueryError(message, code="time_range_needs_dimension", candidates=candidates, hint=hint)

    monkeypatch.setattr(FakeEngine, "compile", fail)
    with pytest.raises(SemanticValidationException) as exc:
        await make_runtime().query_metrics(
            ["revenue"], dimensions=candidates, time_start="2025-01-01", time_end="2025-02-01", dry_run=True
        )

    payload = exc.value.payload
    assert payload.code == "time_range_needs_dimension"
    assert payload.candidates == candidates
    serialized = payload.model_dump_json()
    assert "time_dimension" not in serialized
    assert "--time-dimension" not in serialized
    assert "time_range.dimension" not in serialized
    assert payload.suggested_retry is None
    assert "dimensions" in payload.message
    assert "time_start" in payload.hint and "time_end" in payload.hint
    assert "where" in payload.hint and "lookback" in payload.hint


@pytest.mark.asyncio
async def test_non_ambiguous_time_range_error_keeps_native_guidance(make_runtime, monkeypatch):
    message = "time_range.dimension names orders.amount, which is not a time field"
    candidates = ["orders.order_date", "orders.ship_date"]

    def fail(*args, **kwargs):
        raise QueryError(message, code="time_range_needs_dimension", candidates=candidates)

    monkeypatch.setattr(FakeEngine, "compile", fail)
    with pytest.raises(SemanticValidationException) as exc:
        await make_runtime().query_metrics(["revenue"], dimensions=candidates, time_start="2025-01-01", dry_run=True)

    payload = exc.value.payload
    assert payload.code == "time_range_needs_dimension"
    assert payload.candidates == candidates
    assert message in payload.message
    assert payload.hint is None


@pytest.mark.parametrize("code", ["lod_dimension_not_grouped", "window_exclude_not_grouped"])
def test_a_missing_required_dimension_becomes_a_concrete_retry(fake_binding, code):
    from datus.tools.semantic_tools.dosi.errors import validation_error_from_query_error

    error = fake_binding.QueryError(
        "exclude(revenue, orders.region) names orders.region, which the query does not group by",
        code=code,
        hint='add "orders.region" to group_by',
        missing_dimensions=["orders.region"],
    )

    payload = validation_error_from_query_error(
        error, requested_metrics=["region_share"], requested_dimensions=["orders.channel"]
    )

    assert payload.required_dimensions == ["orders.region"]
    assert payload.suggested_retry == {
        "metrics": ["region_share"],
        "dimensions": ["orders.channel", "orders.region"],
    }
    assert 'add "orders.region" to group_by' in payload.message


def test_a_missing_time_axis_is_retried_on_metric_time(fake_binding):
    from datus.tools.semantic_tools.dosi.errors import validation_error_from_query_error

    error = fake_binding.QueryError(
        "window metrics order by their time axis orders.created_at, which is not in the group-by with a grain",
        code="time_axis_not_grouped",
        candidates=["orders.created_at", "metric_time"],
        missing_dimensions=["orders.created_at"],
    )

    payload = validation_error_from_query_error(
        error,
        requested_metrics=["revenue_mom"],
        requested_dimensions=["orders.region"],
        requested_time_granularity="month",
    )

    # Datus groups the axis as metric_time at a grain, whichever field the engine names.
    assert payload.required_dimensions == ["metric_time"]
    assert payload.suggested_retry == {
        "metrics": ["revenue_mom"],
        "dimensions": ["orders.region", "metric_time"],
        "time_granularity": "month",
    }


@pytest.mark.asyncio
async def test_get_dimensions_unknown_metric_is_structured(make_runtime):
    runtime = make_runtime()
    with pytest.raises(SemanticValidationException) as exc:
        await runtime.get_dimensions("revenues")
    payload = exc.value.payload
    assert payload.code == "unknown_metric"
    assert payload.metrics == ["revenues"]
    assert "order_count" in payload.message


@pytest.mark.asyncio
async def test_query_metrics_builds_metric_query(make_runtime):
    runtime = make_runtime()
    await runtime.query_metrics(
        metrics=["revenue"],
        dimensions=["orders.status", "orders.order_date"],
        time_start="2025-01-01",
        time_end="2025-02-01",
        time_granularity="month",
        where="status <> 'void'",
        limit=10,
        order_by=["-revenue", "status"],
    )
    engine = FakeEngine.instances[-1]
    (call,) = engine.execute_calls
    assert call["query"] == {
        "metrics": ["revenue"],
        "group_by": [
            {"field": "orders.status"},
            {"field": "orders.order_date", "grain": "month"},
        ],
        "where_sql": "status <> 'void'",
        "time_range": {"start": "2025-01-01", "end": "2025-02-01"},
        "order_by": [
            {"key": "revenue", "desc": True},
            {"key": "status", "desc": False},
        ],
        "limit": 10,
    }
    assert call["timeout_secs"] == 30.0
    assert call["connection"] is None


@pytest.mark.asyncio
async def test_query_metrics_bare_time_dimension_gets_grain(make_runtime):
    runtime = make_runtime()
    await runtime.query_metrics(metrics=["revenue"], dimensions=["order_date"], time_granularity="day")
    engine = FakeEngine.instances[-1]
    assert engine.execute_calls[0]["query"]["group_by"] == [{"field": "order_date", "grain": "day"}]


@pytest.mark.asyncio
async def test_query_metrics_uses_native_metric_time_input(make_runtime):
    runtime = make_runtime()
    await runtime.query_metrics(
        metrics=["running_revenue"],
        dimensions=["metric_time"],
        time_granularity="month",
    )
    engine = FakeEngine.instances[-1]
    assert engine.execute_calls[0]["query"]["group_by"] == [{"field": "metric_time", "grain": "month"}]


@pytest.mark.asyncio
async def test_bare_ambiguous_dimension_is_forwarded_to_dosi(make_runtime):
    runtime = make_runtime()

    await runtime.query_metrics(metrics=["revenue"], dimensions=["status"])

    engine = FakeEngine.instances[-1]
    assert engine.execute_calls[0]["query"]["group_by"] == [{"field": "status"}]


@pytest.mark.asyncio
async def test_time_range_without_time_grouping_binds_metric_time_dimension(
    make_runtime,
):
    """A time filter with no time grouping resolves the metric's time dimension.

    The engine otherwise rejects the query with time_range_needs_dimension —
    but "total for September" style asks are the most common Datus shape.
    """
    runtime = make_runtime()
    await runtime.query_metrics(metrics=["revenue"], time_start="2025-09-01", time_end="2025-10-01")
    engine = FakeEngine.instances[-1]
    assert engine.execute_calls[0]["query"]["time_range"] == {
        "start": "2025-09-01",
        "end": "2025-10-01",
        "dimension": "metric_time",
    }


def test_time_range_with_ambiguous_time_dimensions_delegates_to_metric_time(
    make_runtime,
):
    runtime = make_runtime()
    query = runtime._build_query(
        [
            {"name": "orders.order_date", "is_time": True},
            {"name": "orders.ship_date", "is_time": True},
        ],
        {},
        metrics=["revenue"],
        dimensions=[],
        time_start="2025-09-01",
        time_end="2025-10-01",
        time_granularity=None,
        where=None,
        limit=None,
        order_by=None,
    )
    assert query["time_range"]["dimension"] == "metric_time"


def test_time_range_with_no_reachable_time_dimension_uses_metric_time(make_runtime):
    """The engine reports no_primary_time_dimension from its compiled IR."""
    runtime = make_runtime()
    query = runtime._build_query(
        [{"name": "orders.status", "is_time": False}],
        {},
        metrics=["revenue"],
        dimensions=[],
        time_start="2025-09-01",
        time_end="2025-10-01",
        time_granularity=None,
        where=None,
        limit=None,
        order_by=None,
    )
    assert query["time_range"] == {
        "start": "2025-09-01",
        "end": "2025-10-01",
        "dimension": "metric_time",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metrics,expected",
    [
        (["revenue"], ["orders.booked_on", "orders.shipped_on"]),
        (["revenue", "order_count"], ["orders.booked_on"]),
        (["running_revenue"], []),
        (["revenue", "running_revenue"], []),
    ],
)
async def test_time_granularity_without_time_dimension_is_structured(make_runtime, monkeypatch, metrics, expected):
    metric_time_fields = {
        "revenue": ["orders.booked_on", "orders.shipped_on"],
        "order_count": ["orders.booked_on", "refunds.created_on"],
        "running_revenue": [],
    }
    original = FakeEngine.dimensions

    def dimensions(engine, metric=None):
        if metric is None:
            return original(engine)
        return [{"name": name, "is_time": True} for name in metric_time_fields[metric]]

    monkeypatch.setattr(FakeEngine, "dimensions", dimensions)
    with pytest.raises(SemanticValidationException) as exc:
        await make_runtime().query_metrics(metrics=metrics, dimensions=["orders.status"], time_granularity="day")
    payload = exc.value.payload
    assert payload.code == "time_grain_required"
    assert payload.required_dimensions == expected
    assert payload.suggested_retry is None
    assert "time_granularity" in payload.message
    assert "dimensions" in payload.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config,target",
    [
        ({"db_config": {"type": "postgresql"}}, "postgres"),
        ({"db_config": {"type": "external_sql"}}, "external_sql"),
        ({"dialect": "External_SQL"}, "external_sql"),
    ],
)
async def test_dry_run_returns_sql_contract(make_runtime, fake_binding, config, target):
    fake_binding.DIALECTS.append("external_sql")
    runtime = make_runtime(**config)
    result = await runtime.query_metrics(metrics=["revenue"], dry_run=True)
    assert result.columns == ["sql"]
    assert result.data == [{"sql": "SELECT 1 AS compiled"}]
    assert result.metadata["dry_run"] is True
    assert result.metadata["sql"] == "SELECT 1 AS compiled"
    assert result.metadata["outputs"] == [{"name": "revenue", "type": "metric"}]
    engine = FakeEngine.instances[-1]
    (call,) = engine.compile_calls
    assert call["dialect"] == target
    assert call["pretty"] is True
    assert not engine.execute_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("server_type,target", [(None, "hive"), ("hive", "hive"), ("inceptor", "inceptor")])
async def test_hive_profile_selects_the_same_compile_and_execution_target(
    make_runtime, fake_binding, server_type, target
):
    fake_binding.DIALECTS.extend(["hive", "inceptor"])
    profile = {"type": "hive", "host": "localhost", "auth": "KERBEROS", "kerberos_service_name": "hive"}
    if server_type:
        profile["server_type"] = server_type
    runtime = make_runtime(db_config=profile, datasource="warehouse", timeout_seconds=2.5)
    await runtime.query_metrics(metrics=["revenue"], dry_run=True)
    engine = FakeEngine.instances[-1]
    assert engine.compile_calls[-1]["dialect"] == target
    assert engine.connections["warehouse"]["type"] == "hive"
    assert engine.connections["warehouse"].get("server_type") == server_type
    await runtime.query_metrics(metrics=["revenue"])
    assert engine.execute_calls[-1]["connection"] == "warehouse"
    assert engine.execute_calls[-1]["timeout_secs"] == 2.5


@pytest.mark.asyncio
async def test_hive_profile_rejects_an_old_binding_before_generating_wrong_sql(make_runtime):
    runtime = make_runtime(db_config={"type": "hive", "server_type": "inceptor"})
    with pytest.raises(SemanticCoreException, match="does not support inceptor"):
        await runtime.query_metrics(metrics=["revenue"], dry_run=True)


@pytest.mark.asyncio
async def test_query_cancellation_signals_only_its_native_request(make_runtime, fake_binding, monkeypatch):
    started, release = threading.Event(), threading.Event()
    tokens = []

    class Token:
        def __init__(self):
            self.cancelled = False
            tokens.append(self)

        def cancel(self):
            self.cancelled = True

    original = FakeEngine.execute

    def execute(engine, query, **kwargs):
        kwargs.pop("cancellation")
        started.set()
        assert release.wait(5), "test worker was not released"
        return original(engine, query, **kwargs)

    fake_binding.CancellationToken = Token
    monkeypatch.setattr(FakeEngine, "execute", execute)
    runtime = make_runtime()
    task = asyncio.create_task(runtime.query_metrics(metrics=["revenue"]))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert tokens[0].cancelled
    finally:
        release.set()
    await runtime.query_metrics(metrics=["revenue"])
    assert len(tokens) == 2 and not tokens[1].cancelled


@pytest.mark.asyncio
async def test_query_metrics_preserves_positional_dry_run(make_runtime):
    runtime = make_runtime(db_config={"type": "postgresql"})

    result = await runtime.query_metrics(
        ["revenue"],
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        True,
    )

    assert result.metadata["dry_run"] is True
    engine = FakeEngine.instances[-1]
    assert engine.compile_calls
    assert not engine.execute_calls


@pytest.mark.asyncio
async def test_execute_result_maps_to_query_result(make_runtime):
    runtime = make_runtime()
    result = await runtime.query_metrics(metrics=["order_count"], dimensions=["orders.status"])
    assert result.columns == ["status", "order_count"]
    assert result.data == [{"status": "paid", "order_count": 2}]
    assert result.metadata["row_count"] == 1
    assert "sql" in result.metadata
    assert result.metadata["outputs"] == [{"name": "order_count", "type": "metric"}]


@pytest.mark.asyncio
async def test_query_metrics_passes_scalar_and_list_params(make_runtime):
    runtime = make_runtime()

    await runtime.query_metrics(
        metrics=["revenue"],
        params={"region": ["APAC", "EMEA"], "threshold": 100},
        dry_run=True,
    )

    query = FakeEngine.instances[-1].compile_calls[0]["query"]
    assert query["params"] == {
        "region": ["APAC", "EMEA"],
        "threshold": 100,
    }


@pytest.mark.asyncio
async def test_metric_history_uses_the_executing_engine_across_reload(make_runtime, model_file, monkeypatch):
    runtime = make_runtime()
    await runtime.list_metrics()
    original = FakeEngine.instances[-1]
    execute = original.execute

    def execute_and_edit(*args, **kwargs):
        rows = execute(*args, **kwargs)
        model_file.write_text(model_file.read_text() + "# Updated model\n")
        return rows

    def original_metric(name):
        if name == "order_count":
            raise QueryError("unavailable")
        return {"expr": "SUM(old_amount)", "sql": "private", "datasets": ["orders"]}

    monkeypatch.setattr(original, "execute", execute_and_edit)
    monkeypatch.setattr(original, "metric", original_metric)
    result = await runtime.query_metrics(["revenue", "order_count"])
    current = await runtime.describe_metric("revenue")
    assert current["expr"] == "SUM(orders.revenue)"
    assert result.metadata["_metric_definitions"] == {"revenue": {"expr": "SUM(old_amount)", "datasets": ["orders"]}}


@pytest.mark.asyncio
async def test_engine_rebuilds_on_model_mtime_change(make_runtime, model_file):
    runtime = make_runtime()
    await runtime.list_metrics()
    await runtime.list_metrics()
    assert len(FakeEngine.instances) == 1

    model_file.write_text("version: 0.2.0.dev0\nname: model\ndatasets: []\n")
    os.utime(model_file, (0, 0))  # force a different mtime regardless of clock
    await runtime.list_metrics()
    assert len(FakeEngine.instances) == 2


@pytest.mark.asyncio
async def test_db_config_passed_as_runtime_datasources(make_runtime):
    runtime = make_runtime(
        db_config={"type": "postgresql", "host": "db.local", "port": 5432},
        datasource="warehouse",
    )
    await runtime.query_metrics(metrics=["revenue"])
    engine = FakeEngine.instances[-1]
    assert engine.execute_calls[0]["connection"] == "warehouse"
    assert engine.connections == {
        "warehouse": {
            "type": "postgres",
            "host": "db.local",
            "port": 5432,
            "default": True,
        }
    }


@pytest.mark.parametrize(
    ("service_name", "database", "expected_database"),
    [
        ("FREEPDB1", None, "FREEPDB1"),
        (None, "DATABASEPDB", "DATABASEPDB"),
        ("FREEPDB1", "DATABASEPDB", "FREEPDB1"),
    ],
)
@pytest.mark.asyncio
async def test_oracle_service_name_is_mapped_for_native_executor(
    make_runtime, service_name, database, expected_database
):
    db_config = {
        "type": "oracle",
        "host": "db.local",
        "port": 1521,
    }
    if service_name:
        db_config["service_name"] = service_name
    if database:
        db_config["database"] = database
    runtime = make_runtime(db_config=db_config, datasource="oracle_hr")

    await runtime.query_metrics(metrics=["revenue"])

    engine = FakeEngine.instances[-1]
    datasource = engine.connections["oracle_hr"]
    if service_name:
        assert datasource["service_name"] == service_name
    else:
        assert "service_name" not in datasource
    assert datasource["database"] == expected_database


@pytest.mark.asyncio
async def test_explicit_connection_selects_inline_profile(make_runtime):
    runtime = make_runtime(
        db_config={"type": "mysql"},
        connection="prod",
    )
    await runtime.query_metrics(metrics=["revenue"])
    engine = FakeEngine.instances[-1]
    assert engine.connections == {"prod": {"type": "mysql", "default": True}}
    assert engine.execute_calls[0]["connection"] == "prod"


def test_list_semantic_models_maps_datasets(make_runtime):
    runtime = make_runtime()
    models = runtime.list_semantic_models()
    assert [m.name for m in models] == ["orders", "customers"]
    assert models[0].table_name == "main.orders"
    assert models[0].extra["primary_key"] == ["order_id"]

    assert runtime.get_semantic_model("orders").name == "orders"
    assert runtime.get_semantic_model("main.customers").name == "customers"
    assert runtime.get_semantic_model("nope") is None


@pytest.mark.asyncio
async def test_validate_semantic_maps_issues(tmp_path, fake_binding):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    def failing_validate(text):
        return {
            "valid": False,
            "issues": [
                {
                    "severity": "warning",
                    "code": "missing_sql_dialect",
                    "location": "<document>",
                    "message": "field has no SQL dialect",
                }
            ],
            "compile_errors": [
                {
                    "code": "unknown_column",
                    "location": "metrics[0]",
                    "message": "no such column",
                    "hint": "did you mean amount?",
                },
                {
                    "code": "unknown_column",
                    "location": "metrics[1]",
                    "message": "unknown field total",
                    "hint": "did you mean amount?",
                },
                {
                    "code": "unknown_column",
                    "location": "metrics[2]",
                    "message": "unknown field area",
                    "hint": "did you mean region?",
                },
            ],
        }

    fake_binding.validate = failing_validate
    _write_model(tmp_path / "orders.yaml", "orders_model", ["orders"])
    _write_model(tmp_path / "users.yaml", "users_model", ["users"])
    runtime = DosiRuntime(DosiConfig(semantic_models_path=str(tmp_path)))
    result = await runtime.validate_semantic()
    assert result.valid is False
    assert len(result.issues) == 8
    assert result.issues[0].severity == "warning"
    assert result.issues[0].location == "<document>"
    assert "unknown_column" in result.issues[1].message
    assert "did you mean amount?" in result.issues[1].message
    assert result.issues[2].location == "metrics[1]"
    assert "unknown field total" in result.issues[2].message
    assert "did you mean region?" in result.issues[3].message
    assert sum(issue.message.count("did you mean amount?") for issue in result.issues) == 1
    assert sum(issue.message.count("did you mean region?") for issue in result.issues) == 1
    for filename in ("orders.yaml", "users.yaml"):
        assert sum(f"[semantic_model_file={filename}]" in issue.message for issue in result.issues) == 4


@pytest.mark.asyncio
async def test_validate_semantic_ok(make_runtime):
    runtime = make_runtime()
    result = await runtime.validate_semantic()
    assert result.valid is True
    assert result.issues == []


@pytest.mark.asyncio
async def test_validate_semantic_returns_same_compile_evidence(make_runtime, model_file):
    runtime = make_runtime()

    result = await runtime.validate_semantic(metric_names=["revenue"])

    assert result.valid is True
    assert [row["name"] for row in result.metadata["compiled_metrics"]] == ["revenue"]
    assert result.metadata["compiled_metric_digests"] == {"revenue": "sha256:revenue"}
    assert result.metadata["contract_digest"] == "sha256:" + "a" * 64
    assert result.metadata["metric_names"] == ["revenue"]
    assert list(result.metadata["artifact_sha256"]) == [str(model_file.resolve())]


@pytest.mark.asyncio
async def test_validate_semantic_rejects_missing_requested_metric(make_runtime):
    result = await make_runtime().validate_semantic(metric_names=["missing"])

    assert result.valid is False
    assert result.metadata == {}
    assert "compiled_metric_not_found" in result.issues[-1].message


@pytest.mark.asyncio
async def test_validate_semantic_returns_structured_invalid_yaml_issue(make_runtime, model_file):
    model_file.write_text("datasets: [\n")

    result = await make_runtime().validate_semantic()

    assert result.valid is False
    assert len(result.issues) == 1
    assert "invalid_yaml" in result.issues[0].message


@pytest.mark.asyncio
async def test_validate_semantic_rejects_legacy_window_hints(make_runtime, model_file):
    model_file.write_text(
        """
version: 0.2.0.dev0
name: orders_model
datasets: []
metrics:
  - name: legacy_revenue
    expression:
      dialects: [{dialect: ANSI_SQL, expression: 'SUM(orders.amount)'}]
    custom_extensions:
      - vendor_name: DATUS
        data: '{\"grain_to_date\":\"year\",\"window_aggregation\":\"sum\"}'
""".lstrip()
    )

    result = await make_runtime().validate_semantic()

    assert result.valid is False
    assert len(result.issues) == 1
    assert "legacy_window_hint" in result.issues[0].message


@pytest.mark.asyncio
async def test_validate_semantic_supports_targeted_single_model(make_runtime, model_file):
    model_file.write_text("version: '0.2.0.dev0'\nname: activity_management\n")
    runtime = make_runtime()

    matched = await runtime.validate_semantic(
        scope="semantic_model",
        semantic_model_name="activity_management",
    )
    missing = await runtime.validate_semantic(
        scope="semantic_model",
        semantic_model_name="missing_model",
    )

    assert matched.valid is True
    assert matched.issues == []
    assert missing.valid is False
    assert len(missing.issues) == 1
    assert "semantic_model_not_found" in missing.issues[0].message


@pytest.mark.asyncio
async def test_validate_semantic_preserves_positional_model_name(make_runtime, model_file):
    model_file.write_text("version: '0.2.0.dev0'\nname: activity_management\n")

    result = await make_runtime().validate_semantic(
        "semantic_model",
        "activity_management",
        metric_names=[],
    )

    assert result.valid is True


@pytest.mark.asyncio
async def test_semantic_models_path_directory_single_file(tmp_path):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    (tmp_path / "model.yaml").write_text("version: 0.2.0.dev0\nname: model\ndatasets: []\n")
    runtime = DosiRuntime(DosiConfig(semantic_models_path=str(tmp_path)))
    await runtime.list_metrics()  # builds the engine
    assert FakeEngine.instances[-1].model_path == str(tmp_path / "model.yaml")


@pytest.mark.asyncio
async def test_semantic_models_path_routes_metrics_across_files(tmp_path, monkeypatch):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    _write_model(tmp_path / "orders.yaml", "orders_model", ["order_count"])
    _write_model(tmp_path / "users.yml", "users_model", ["active_users"])
    _install_file_catalog(
        monkeypatch,
        {"orders": ["order_count"], "users": ["active_users"]},
    )
    runtime = DosiRuntime(DosiConfig(semantic_models_path=str(tmp_path)))

    assert [metric.name for metric in await runtime.list_metrics()] == [
        "order_count",
        "active_users",
    ]
    assert [metric.name for metric in await runtime.list_metrics(limit=1, offset=1)] == ["active_users"]
    assert {model.name for model in runtime.list_semantic_models()} == {
        "orders",
        "users",
    }

    await runtime.get_dimensions("active_users")
    users_engine = next(engine for engine in FakeEngine.instances if Path(engine.model_path).name == "users.yml")
    assert users_engine.compile_calls

    await runtime.query_metrics(metrics=["order_count"], dry_run=True)
    orders_engine = next(engine for engine in FakeEngine.instances if Path(engine.model_path).name == "orders.yaml")
    assert orders_engine.compile_calls


@pytest.mark.asyncio
async def test_semantic_models_path_rejects_cross_model_query(tmp_path, monkeypatch):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    _write_model(tmp_path / "orders.yaml", "orders_model", ["order_count"])
    _write_model(tmp_path / "users.yaml", "users_model", ["active_users"])
    _install_file_catalog(
        monkeypatch,
        {"orders": ["order_count"], "users": ["active_users"]},
    )
    runtime = DosiRuntime(DosiConfig(semantic_models_path=str(tmp_path)))

    with pytest.raises(SemanticValidationException) as exc:
        await runtime.query_metrics(metrics=["order_count", "active_users"])

    assert exc.value.payload.code == "cross_semantic_model_query_unsupported"
    assert exc.value.payload.metrics == ["order_count", "active_users"]
    assert "order_count -> orders_model" in exc.value.payload.message
    assert "active_users -> users_model" in exc.value.payload.message


def _orders_and_users_runtime(tmp_path, monkeypatch):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    _write_model(tmp_path / "orders.yaml", "orders_model", ["order_count", "revenue"])
    _write_model(tmp_path / "users.yaml", "users_model", ["active_users"])
    _install_file_catalog(monkeypatch, {"orders": ["order_count", "revenue"], "users": ["active_users"]})
    return DosiRuntime(DosiConfig(semantic_models_path=str(tmp_path)))


@pytest.mark.asyncio
async def test_a_field_asked_for_as_a_metric_is_named_a_field(tmp_path, monkeypatch):
    """Beside the whole metric catalog, a field in ``metrics`` read as "pick another metric"."""
    runtime = _orders_and_users_runtime(tmp_path, monkeypatch)

    with pytest.raises(SemanticValidationException) as exc:
        await runtime.query_metrics(metrics=["order_count", "orders.status"], dry_run=True)

    payload = exc.value.payload
    assert (payload.code, payload.metrics) == ("unknown_metric", ["orders.status"])
    assert "orders.status is a field, not a metric: group by it in `dimensions`" in payload.message
    assert "candidates" not in payload.message


@pytest.mark.asyncio
async def test_a_model_whose_dimensions_fail_leaves_the_unknown_metric_message(tmp_path, monkeypatch):
    """The field check is only a hint: a model it cannot read keeps the plain refusal."""
    runtime = _orders_and_users_runtime(tmp_path, monkeypatch)

    def dimensions(engine, metric=None):
        raise RuntimeError("model unreadable")

    monkeypatch.setattr(FakeEngine, "dimensions", dimensions)

    with pytest.raises(SemanticValidationException) as exc:
        await runtime.query_metrics(metrics=["order_count", "orders.status"], dry_run=True)

    message = exc.value.payload.message
    assert "is a field" not in message
    assert message.endswith("candidates: active_users, order_count, revenue")


@pytest.mark.asyncio
async def test_an_unknown_name_beside_a_field_keeps_the_metric_candidates(tmp_path, monkeypatch):
    runtime = _orders_and_users_runtime(tmp_path, monkeypatch)

    with pytest.raises(SemanticValidationException) as exc:
        await runtime.query_metrics(metrics=["order_count", "status", "nope"], dry_run=True)

    message = exc.value.payload.message
    assert "status is a field" in message
    assert "nope" not in message.split("|")[1]
    assert message.endswith("candidates: active_users, order_count, revenue")


@pytest.mark.asyncio
async def test_semantic_models_path_rejects_duplicate_metric_names(tmp_path, monkeypatch):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    _write_model(tmp_path / "orders.yaml", "orders_model", ["total"])
    _write_model(tmp_path / "users.yaml", "users_model", ["total"])
    _install_file_catalog(monkeypatch, {"orders": ["total"], "users": ["total"]})
    runtime = DosiRuntime(DosiConfig(semantic_models_path=str(tmp_path)))

    with pytest.raises(SemanticCoreException, match=r"metric 'total'.*must be unique"):
        await runtime.list_metrics()


@pytest.mark.asyncio
async def test_catalog_wraps_malformed_sibling_document(tmp_path, monkeypatch):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    (tmp_path / "broken.yaml").write_text("datasets: [\n")
    _write_model(tmp_path / "orders.yaml", "orders_model", ["order_count"])
    _install_file_catalog(monkeypatch, {"orders": ["order_count"]})
    runtime = DosiRuntime(DosiConfig(semantic_models_path=str(tmp_path)))

    issues = runtime.initialize()
    assert str(tmp_path / "broken.yaml") in issues
    metrics = await runtime.list_metrics()
    assert [metric.name for metric in metrics] == ["order_count"]


@pytest.fixture
def unavailable_model_runtime(tmp_path, monkeypatch, fake_binding):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    broken = tmp_path / "goods.yaml"
    _write_model(broken, "goods_model", ["loss_rate", "sales_aum"])
    broken.write_text(broken.read_text() + "# missing_price\n")
    _write_model(tmp_path / "orders.yaml", "orders_model", ["order_count"])
    _install_file_catalog(monkeypatch, {"goods": ["loss_rate", "sales_aum"], "orders": ["order_count"]})
    original_init = FakeEngine.__init__

    def load(engine, model_path=None, **kwargs):
        if "missing_price" in Path(model_path).read_text():
            raise fake_binding.ModelError("UnknownColumn in metric 'sales_aum': missing_price")
        original_init(engine, model_path=model_path, **kwargs)

    monkeypatch.setattr(FakeEngine, "__init__", load)
    return DosiRuntime(DosiConfig(semantic_models_path=str(tmp_path))), broken


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["dimensions", "describe", "query"])
async def test_unavailable_metric_preserves_its_model_load_error(unavailable_model_runtime, operation):
    runtime, broken = unavailable_model_runtime
    with pytest.raises(SemanticValidationException) as exc:
        if operation == "dimensions":
            await runtime.get_dimensions("loss_rate")
        elif operation == "describe":
            await runtime.describe_metric("loss_rate")
        else:
            await runtime.query_metrics(["order_count", "loss_rate"], dry_run=True)

    error = exc.value.payload
    assert error.code == "model_load_error"
    assert error.metrics == ["loss_rate"]
    assert "UnknownColumn in metric 'sales_aum': missing_price" in error.message
    assert str(broken) in error.message
    assert "missing_price" in error.detail["model_errors"][str(broken)]
    assert error.suggested_retry is None


@pytest.mark.asyncio
async def test_broken_model_does_not_replace_unrelated_unknown_metric_errors(unavailable_model_runtime):
    runtime, _ = unavailable_model_runtime
    assert [metric.name for metric in await runtime.list_metrics()] == ["order_count"]
    assert (await runtime.query_metrics(["order_count"], dry_run=True)).metadata["sql"]
    with pytest.raises(SemanticValidationException) as exc:
        await runtime.get_dimensions("does_not_exist")
    assert exc.value.payload.code == "unknown_metric"
    assert "candidates: order_count" in exc.value.payload.message


@pytest.mark.asyncio
async def test_unavailable_metric_diagnostics_refresh_after_repair(unavailable_model_runtime):
    runtime, broken = unavailable_model_runtime
    with pytest.raises(SemanticValidationException) as exc:
        await runtime.get_dimensions("loss_rate")
    assert exc.value.payload.code == "model_load_error"

    broken.write_text(broken.read_text().replace("missing_price", "unit_price"))
    assert [metric.name for metric in await runtime.list_metrics()] == ["loss_rate", "sales_aum", "order_count"]
    assert [dimension.name for dimension in await runtime.get_dimensions("loss_rate")] == [
        "goods.status",
        "goods.event_date",
    ]

    broken.write_text(broken.read_text().replace("unit_price", "missing_price"))
    with pytest.raises(SemanticValidationException) as exc:
        await runtime.get_dimensions("loss_rate")
    assert exc.value.payload.code == "model_load_error"
    assert "missing_price" in exc.value.payload.message


@pytest.mark.asyncio
async def test_semantic_models_path_refreshes_when_file_is_added(tmp_path, monkeypatch):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    metrics_by_stem = {"orders": ["order_count"]}
    _write_model(tmp_path / "orders.yaml", "orders_model", ["order_count"])
    _install_file_catalog(monkeypatch, metrics_by_stem)
    runtime = DosiRuntime(DosiConfig(semantic_models_path=str(tmp_path)))
    assert [metric.name for metric in await runtime.list_metrics()] == ["order_count"]

    metrics_by_stem["users"] = ["active_users"]
    _write_model(tmp_path / "users.yaml", "users_model", ["active_users"])

    assert [metric.name for metric in await runtime.list_metrics()] == [
        "order_count",
        "active_users",
    ]


@pytest.mark.asyncio
async def test_semantic_model_path_remains_an_explicit_single_file_pin(tmp_path, monkeypatch):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    orders = tmp_path / "orders.yaml"
    _write_model(orders, "orders_model", ["order_count"])
    _write_model(tmp_path / "users.yaml", "users_model", ["active_users"])
    _install_file_catalog(
        monkeypatch,
        {"orders": ["order_count"], "users": ["active_users"]},
    )
    runtime = DosiRuntime(
        DosiConfig(
            semantic_model_path=str(orders),
            semantic_models_path=str(tmp_path),
        )
    )

    assert [metric.name for metric in await runtime.list_metrics()] == ["order_count"]
    with pytest.raises(SemanticValidationException) as exc:
        await runtime.query_metrics(metrics=["active_users"])
    assert exc.value.payload.code == "unknown_metric"


@pytest.mark.asyncio
async def test_validate_semantic_validates_all_files_and_supports_targeting(tmp_path, fake_binding):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    _write_model(tmp_path / "orders.yaml", "orders_model", ["order_count"])
    _write_model(tmp_path / "users.yaml", "users_model", ["active_users"])
    validated = []

    def validate(model_text):
        validated.append(model_text)
        if "users_model" in model_text:
            return {
                "valid": False,
                "issues": [
                    {
                        "severity": "error",
                        "code": "invalid_users_model",
                        "location": "<document>",
                        "message": "users model is invalid",
                    }
                ],
                "compile_errors": [],
            }
        return {"valid": True, "issues": [], "compile_errors": []}

    fake_binding.validate = validate
    runtime = DosiRuntime(DosiConfig(semantic_models_path=str(tmp_path)))

    all_models = await runtime.validate_semantic()
    assert all_models.valid is False
    assert len(validated) == 2
    assert "[semantic_model_file=users.yaml]" in all_models.issues[0].message

    validated.clear()
    orders_only = await runtime.validate_semantic(
        scope="semantic_model",
        semantic_model_name="orders_model",
    )
    assert orders_only.valid is True
    assert len(validated) == 1
    assert "orders_model" in validated[0]


@pytest.mark.asyncio
async def test_validate_semantic_rejects_cross_file_duplicate_identities(tmp_path):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    _write_model(tmp_path / "a.yaml", "shared_model", ["shared_metric"])
    _write_model(tmp_path / "b.yaml", "shared_model", ["shared_metric"])
    runtime = DosiRuntime(DosiConfig(semantic_models_path=str(tmp_path)))

    result = await runtime.validate_semantic()

    assert result.valid is False
    messages = [issue.message for issue in result.issues]
    assert any("duplicate_semantic_model" in message for message in messages)
    assert any("duplicate_metric" in message for message in messages)


@pytest.mark.asyncio
async def test_targeted_validation_rejects_duplicate_metric_in_sibling_file(
    tmp_path,
):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    _write_model(tmp_path / "orders.yaml", "orders_model", ["shared_metric"])
    _write_model(tmp_path / "users.yaml", "users_model", ["shared_metric"])
    _write_model(tmp_path / "audit.yaml", "audit_model", ["audit_count"])
    runtime = DosiRuntime(DosiConfig(semantic_models_path=str(tmp_path)))

    result = await runtime.validate_semantic(
        scope="semantic_model",
        semantic_model_name="orders_model",
    )

    assert result.valid is False
    assert any("duplicate_metric" in issue.message for issue in result.issues)

    unrelated = await runtime.validate_semantic(
        scope="semantic_model",
        semantic_model_name="audit_model",
    )
    assert unrelated.valid is True
    assert unrelated.issues == []


@pytest.mark.asyncio
async def test_pinned_validation_checks_live_nested_identity_without_compiling_siblings(make_runtime, model_file):
    subdir = model_file.parent / "nested"
    subdir.mkdir()
    _write_model(model_file, "sales", ["revenue"])
    _write_model(subdir / "unrelated.yaml", "other", ["orders_count"])
    _write_model(subdir / "other.yaml", "other", ["orders_count"])
    runtime = make_runtime(semantic_models_path=str(model_file.parent / ".." / model_file.parent.name))

    initial = await runtime.validate_semantic()
    assert initial.valid is True
    assert set(initial.metadata["artifact_sha256"]) == {str(model_file.resolve())}

    _write_model(subdir / "private.yaml", "private", ["revenue"])
    result = await runtime.validate_semantic()
    assert result.valid is False
    assert len(result.issues) == 1
    assert "duplicate_metric: 'revenue' conflicts with another artifact in this datasource" in result.issues[0].message
    assert "private.yaml" not in result.issues[0].message


# ---------------------------------------------------------------------------
# lineage_graph passthrough
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lineage_graph_passes_through_engine_payload(make_runtime):
    runtime = make_runtime()
    graphs = await runtime.lineage_graph()
    assert len(graphs) == 1
    assert graphs[0]["version"] == 2
    assert FakeEngine.instances[-1].lineage_calls == [{"redact_sql": False}]


@pytest.mark.asyncio
async def test_lineage_graph_forwards_redact_sql(make_runtime):
    runtime = make_runtime()
    graphs = await runtime.lineage_graph(redact_sql=True)
    assert graphs[0]["nodes"][0]["detail"]["source"] == "<redacted>"
    assert FakeEngine.instances[-1].lineage_calls == [{"redact_sql": True}]


@pytest.mark.asyncio
async def test_lineage_graph_model_filter_selects_owning_file(tmp_path, monkeypatch):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    _write_model(tmp_path / "orders.yaml", "orders_model", ["order_count"])
    _write_model(tmp_path / "users.yml", "users_model", ["active_users"])
    _install_file_catalog(
        monkeypatch,
        {"orders": ["order_count"], "users": ["active_users"]},
    )
    runtime = DosiRuntime(DosiConfig(semantic_models_path=str(tmp_path)))

    graphs = await runtime.lineage_graph(model="users_model")

    assert len(graphs) == 1
    called = [e for e in FakeEngine.instances if e.lineage_calls]
    assert [Path(e.model_path).name for e in called] == ["users.yml"]


@pytest.mark.asyncio
async def test_lineage_graph_unknown_model_lists_candidates(tmp_path, monkeypatch):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    _write_model(tmp_path / "orders.yaml", "orders_model", ["order_count"])
    _install_file_catalog(monkeypatch, {"orders": ["order_count"]})
    runtime = DosiRuntime(DosiConfig(semantic_models_path=str(tmp_path)))

    with pytest.raises(SemanticCoreException, match=r"'nope' not found.*orders_model"):
        await runtime.lineage_graph(model="nope")


@pytest.mark.asyncio
async def test_lineage_graph_rejects_pre_lineage_binding(make_runtime, monkeypatch):
    runtime = make_runtime()
    monkeypatch.delattr(FakeEngine, "lineage")
    with pytest.raises(SemanticCoreException, match=r"dosi-engine>=0\.1\.9"):
        await runtime.lineage_graph()


def _execute_calls() -> list[dict]:
    return [call for engine in FakeEngine.instances for call in engine.execute_calls]


@pytest.mark.asyncio
async def test_query_metrics_passes_context_filter_only_when_set(make_runtime):
    runtime = make_runtime()
    await runtime.query_metrics(
        metrics=["revenue"],
        dimensions=["orders.status"],
        where="orders.status <> 'void'",
        context_filter="orders.region = 'east'",
    )
    await runtime.query_metrics(metrics=["revenue"], dimensions=["orders.status"])
    scoped, plain = _execute_calls()
    assert scoped["query"]["where_sql"] == "(orders.region = 'east') AND (orders.status <> 'void')"
    assert "context_filter" not in scoped["query"]
    assert "context_filter" not in plain["query"]
    assert "where_sql" not in plain["query"]
    assert "having" not in plain["query"]


@pytest.mark.asyncio
async def test_result_filter_metric_not_selected_suggests_selecting_it(make_runtime, monkeypatch):
    def execute(self, query, **kwargs):
        raise QueryError(
            'having names metric "order_count", which the query does not select',
            code="result_filter_metric_not_selected",
            metrics=["order_count"],
            candidates=["revenue"],
            hint='add "order_count" to `metrics`',
        )

    monkeypatch.setattr(FakeEngine, "execute", execute)
    with pytest.raises(SemanticValidationException) as exc:
        await make_runtime().query_metrics(metrics=["revenue"], dimensions=["orders.status"], where="order_count > 1")
    payload = exc.value.payload
    assert payload.code == "result_filter_metric_not_selected"
    assert payload.suggested_retry == {"metrics": ["revenue", "order_count"]}
    assert "order_count" in payload.message


def test_artifact_metric_binding_pins_model_content_and_connection(make_runtime, model_file):
    import hashlib

    runtime = make_runtime(datasource="warehouse", connection="warehouse")
    binding = runtime.artifact_metric_binding("revenue")
    assert binding["model_path"] == str(model_file)
    assert binding["datasource"] == "warehouse"
    assert binding["model_revision"] == hashlib.sha256(model_file.read_bytes()).hexdigest()
    model_file.write_text(model_file.read_text() + "# Updated definition snapshot\n", encoding="utf-8")
    revised = runtime.artifact_metric_binding("revenue")
    assert revised["model_revision"] != binding["model_revision"]


def test_artifact_metric_binding_uses_one_catalog_snapshot(make_runtime, model_file, tmp_path, monkeypatch):
    import hashlib

    runtime = make_runtime()
    original_handle = make_runtime(connection="original")._catalog()[0][0][1]
    updated = tmp_path / "updated.yaml"
    updated.write_text("# A later registry snapshot\n", encoding="utf-8")
    snapshots = [
        (((str(model_file), original_handle),), {"revenue": str(model_file)}, {}),
        (((str(updated), SimpleNamespace(profile_name="updated")),), {"revenue": str(updated)}, {}),
    ]
    catalog = MagicMock(side_effect=snapshots)
    monkeypatch.setattr(runtime, "_catalog", catalog)
    assert runtime.artifact_metric_binding("revenue") == {
        "datasets": ["orders"],
        "model_path": str(model_file),
        "model_revision": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "datasource": "original",
    }
    catalog.assert_called_once()


def test_artifact_metric_binding_unknown_metric_preserves_validation_error(make_runtime):
    with pytest.raises(SemanticValidationException) as exc:
        make_runtime().artifact_metric_binding("unknown")
    assert exc.value.payload.code == "unknown_metric"
    assert exc.value.payload.metrics == ["unknown"]


@pytest.mark.asyncio
@pytest.mark.parametrize("metric_name", ["revenue", "running_revenue"])
async def test_required_grouping_reaches_discovery_and_compile_probes(make_runtime, monkeypatch, metric_name):
    """Native requirements survive discovery and do not break time-grain probes."""
    original_metrics = FakeEngine.metrics
    original_compile = FakeEngine.compile

    def metrics(engine):
        return [
            {**row, "required_dimensions": ["orders.status"]} if row["name"] == metric_name else row
            for row in original_metrics(engine)
        ]

    def compile_query(engine, query, **kwargs):
        fields = [item["field"] for item in query.get("group_by") or []]
        if "orders.status" not in fields:
            raise QueryError("required grouping is missing", code="window_exclusion_not_grouped")
        return original_compile(engine, query, **kwargs)

    monkeypatch.setattr(FakeEngine, "metrics", metrics)
    monkeypatch.setattr(FakeEngine, "compile", compile_query)
    runtime = make_runtime()
    dimensions = await runtime.get_dimensions(metric_name)
    required = [dimension for dimension in dimensions if dimension.required]
    expected_required = {"orders.status", "metric_time"} if metric_name == "running_revenue" else {"orders.status"}
    assert {dimension.name for dimension in required} == expected_required
    assert next(d for d in required if d.name == "orders.status").required_reason == "metric_definition"
    assert all(d.required_reason is None for d in dimensions if not d.required)
    time_dimension = next(d for d in dimensions if d.name == "metric_time")
    assert time_dimension.time_granularities == ["day", "week", "month", "quarter", "year"]
    detail = next(metric for metric in await runtime.list_metrics() if metric.name == metric_name)
    assert detail.metadata["required_dimensions"] == ["orders.status"]


@pytest.mark.asyncio
async def test_dimensions_without_native_requirements_remain_optional(make_runtime):
    dimensions = await make_runtime().get_dimensions("revenue")
    assert dimensions
    assert all(
        not dimension.required and dimension.required_reason is None and not dimension.time_axis_required
        for dimension in dimensions
    )


@pytest.mark.asyncio
async def test_query_metrics_preserves_warehouse_execution_diagnostics(make_runtime, monkeypatch):
    original = FakeEngine.execute
    info = [{"query_execution_id": "athena-1", "state": "SUCCEEDED", "scanned_bytes": 123}]

    def execute(self, *args, **kwargs):
        return {**original(self, *args, **kwargs), "execution_info": info}

    monkeypatch.setattr(FakeEngine, "execute", execute)
    result = await make_runtime().query_metrics(metrics=["order_count"])
    assert result.metadata["execution_info"] == info


@pytest.mark.asyncio
async def test_execution_failure_preserves_cancellation_diagnostics(make_runtime, monkeypatch, fake_binding):
    info = [{"query_execution_id": "athena-1", "cancellation_requested": True, "cancellation_confirmed": False}]
    error = fake_binding.ExecuteError("deadline exceeded", code="timeout")
    error.execution_info = info

    def execute(self, *args, **kwargs):
        raise error

    monkeypatch.setattr(FakeEngine, "execute", execute)
    with pytest.raises(SemanticCoreException) as caught:
        await make_runtime().query_metrics(metrics=["order_count"])
    assert caught.value.execution_info == info


@pytest.mark.asyncio
async def test_dashboard_compilers_share_one_catalog_per_revision(make_runtime, model_file, monkeypatch):
    """Independent binding and compile requests must not enumerate a model per call."""
    reads = []
    original = FakeEngine.metrics

    def metrics(engine, *, include_hidden=False):
        assert include_hidden
        reads.append(engine)
        return original(engine)

    monkeypatch.setattr(FakeEngine, "metrics", metrics)

    async def compile_panel():
        runtime = make_runtime(datasource="a")
        binding = await asyncio.to_thread(runtime.artifact_metric_binding, "revenue")
        assert binding["datasets"] == ["orders"]
        binding["datasets"].clear()
        result = await runtime.compile_for_sql_execution(metrics=["revenue"], dry_run=True, where="status = 'paid'")
        return result.metadata["sql"]

    results = await asyncio.gather(*(compile_panel() for _ in range(8)))
    assert len(set(results)) == 1
    assert len(reads) == 1
    assert len(reads[0].compile_calls) == 8

    make_runtime(datasource="b").artifact_metric_binding("revenue")
    assert len(reads) == 2
    model_file.write_text(model_file.read_text() + "# next version\n")
    assert await compile_panel() == results[0]
    assert len(set(reads)) == len(reads) == 3


def test_dashboard_catalog_retries_failed_read_and_keeps_hidden_metrics_private(make_runtime, monkeypatch):
    reads = []

    def metrics(engine, *, include_hidden=False):
        reads.append(include_hidden)
        if len(reads) == 1:
            raise RuntimeError("transient")
        return METRIC_ROWS if include_hidden else []

    monkeypatch.setattr(FakeEngine, "metrics", metrics)
    with pytest.raises(RuntimeError, match="transient"):
        make_runtime().metric_artifact_paths()
    assert make_runtime().artifact_metric_binding("revenue")["datasets"] == ["orders"]
    assert make_runtime().list_metrics_sync() == []
    assert reads == [True, True, False]


def test_transient_type_error_does_not_cache_visible_only_metrics(make_runtime, monkeypatch):
    calls = []

    def metrics(engine, *, include_hidden=False):
        calls.append(include_hidden)
        if len(calls) == 1:
            raise TypeError("transient decoding error")
        return METRIC_ROWS if include_hidden else []

    monkeypatch.setattr(FakeEngine, "metrics", metrics)
    with pytest.raises(TypeError, match="transient decoding"):
        make_runtime().metric_artifact_paths()
    assert "revenue" in make_runtime().metric_artifact_paths()
    assert calls == [True, True]


def test_shared_relative_model_stays_in_original_directory(model_file, monkeypatch, make_runtime):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    monkeypatch.chdir(model_file.parent)
    first = DosiRuntime(DosiConfig(semantic_model_path=model_file.name)).artifact_metric_binding("revenue")
    other = model_file.parent / "other"
    other.mkdir()
    (other / model_file.name).write_bytes(model_file.read_bytes() + b"# different model\n")
    monkeypatch.chdir(other)
    assert make_runtime().artifact_metric_binding("revenue") == first


@pytest.mark.asyncio
@pytest.mark.parametrize("relative_first", [True, False])
async def test_binding_accepts_equivalent_paths_but_checks_revision(model_file, monkeypatch, relative_first):
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    monkeypatch.chdir(model_file.parent)
    paths = [model_file.name, str(model_file)]
    if not relative_first:
        paths.reverse()
    first, second = (DosiRuntime(DosiConfig(semantic_model_path=p)) for p in paths)
    first.artifact_metric_binding("revenue")
    binding = second.artifact_metric_binding("revenue")
    expected = (binding["model_path"], binding["model_revision"])
    result = await second.compile_for_sql_execution(metrics=["revenue"], dry_run=True, expected_model=expected)
    assert result.metadata["sql"]
    assert len(FakeEngine.instances) == 1

    model_file.write_bytes(model_file.read_bytes() + b"# revision changed\n")
    with pytest.raises(SemanticCoreException, match="changed after binding"):
        await second.query_metrics(["revenue"], dry_run=True, expected_model=expected)
    assert not FakeEngine.instances[-1].compile_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [True, False])
async def test_binding_revision_is_pinned_until_compile(make_runtime, model_file, monkeypatch, native):
    import hashlib

    runtime = make_runtime()
    model_file.write_bytes(model_file.read_bytes().replace(b"\n", b"\r\n"))
    original = model_file.read_bytes()
    handle = runtime._catalog()[0][0][1]
    read = handle.get_with_catalog

    def replace_after_read():
        result = read()
        model_file.write_bytes(original + b"# new revision\n")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(handle, "get_with_catalog", replace_after_read)
        binding = runtime.artifact_metric_binding("revenue")
    assert binding["model_revision"] == hashlib.sha256(original).hexdigest()
    compile_query = runtime.compile_for_sql_execution if native else runtime.query_metrics
    with pytest.raises(SemanticCoreException, match="changed after binding"):
        await compile_query(
            metrics=["revenue"],
            dry_run=True,
            expected_model=(binding["model_path"], binding["model_revision"]),
        )
    assert not any(engine.compile_calls for engine in FakeEngine.instances)
