"""Read-only result comparisons against independently executed SQLite SQL."""

import json
import sqlite3
from datetime import date
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from datus.tools.func_tool.base import FuncToolResult
from datus.tools.func_tool.generation_evidence import GenerationEvidence
from datus.tools.func_tool.semantic_verification_tools import SemanticVerificationTools, compare_output_rows

REFERENCE = """
    SELECT m.name AS market, COUNT(t.id) AS complaint_num
    FROM markets m LEFT JOIN tickets t ON t.market=m.name
    GROUP BY m.name
"""


@pytest.fixture
def setup_verifier(tmp_path):
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.executescript("""
        CREATE TABLE markets(name TEXT);
        INSERT INTO markets VALUES ('A'), ('B'), ('C');
        CREATE TABLE tickets(id INTEGER, market TEXT);
        INSERT INTO tickets VALUES (1,'A'),(2,'A'),(3,'B');
    """)
    reads = []

    def execute(sql, **kwargs):
        assert kwargs == {"compress": False}
        reads.append(sql)
        try:
            return FuncToolResult(result=[dict(row) for row in connection.execute(sql)])
        except sqlite3.Error as exc:
            return FuncToolResult(success=0, error=str(exc))

    sql_by_metric = {
        "good": REFERENCE.replace("complaint_num", "good"),
        "bad": "SELECT market, COUNT(*) AS bad FROM tickets GROUP BY market",
    }
    cache = {}

    def query(metrics, **kwargs):
        assert len(metrics) == 1
        assert "limit" not in kwargs and "dry_run" not in kwargs
        metric = metrics[0]
        rows = [dict(row) for row in connection.execute(sql_by_metric[metric])]
        columns = list(rows[0]) if rows else ["market", metric]
        cache[metric] = {
            "data": rows,
            "columns": columns,
            "metadata": {
                "time_dimensions": {
                    name: kwargs.get("time_granularity")
                    for name in kwargs.get("dimensions", [])
                    if name == "metric_time"
                }
            },
        }
        # The text deliberately previews one group; comparison must use full rows.
        preview = [",".join(columns)] + [",".join(str(row[c]) for c in columns) for row in rows[:1]]
        return FuncToolResult(result=f"result_id: {metric}\nrows: {len(rows)}\n\n" + "\n".join(preview))

    artifact = tmp_path / "model.yml"
    artifact.write_text("name: model\ndatasets: []\n")

    def binding(metric):
        snapshot = GenerationEvidence._semantic_artifact_state(artifact)
        return {"model_path": snapshot["path"], "model_revision": snapshot["sha256"]}

    semantic = SimpleNamespace(
        query_metrics=MagicMock(side_effect=query),
        get_cached_query_metrics_result=cache.get,
        runtime=SimpleNamespace(artifact_metric_binding=binding),
    )
    evidence = GenerationEvidence()
    verifier = SemanticVerificationTools(SimpleNamespace(read_query=execute), semantic, evidence, lambda: artifact)
    yield SimpleNamespace(
        verifier=verifier,
        evidence=evidence,
        artifact=artifact,
        semantic=semantic,
        connection=connection,
        reads=reads,
        sql_by_metric=sql_by_metric,
    )
    connection.close()


def check(metric="good", **kwargs):
    return {
        "name": "Complaint count",
        "metric": metric,
        "reference_sql": REFERENCE,
        "reference_column": "complaint_num",
        "query": {"dimensions": ["complaints.market"]},
        "dimension_mapping": {"market": "complaints.market"},
        **kwargs,
    }


@pytest.mark.parametrize("semantic_model_file", ["subject/semantic_models/other.yaml", None])
def test_standalone_verification_rejects_explicit_model_file(setup_verifier, semantic_model_file):
    state = setup_verifier
    rejected = state.verifier.verify_semantic_outputs([check()], semantic_model_file=semantic_model_file)
    assert rejected.success == 0
    assert rejected.error == "semantic_model_file requires a semantic authoring session"
    assert state.semantic.query_metrics.call_count == 0
    assert state.reads == []

    verified = state.verifier.verify_semantic_outputs([check()])
    assert verified.success == 1, verified.error
    assert verified.result["checks"][0]["status"] == "passed"
    assert state.reads == [REFERENCE]


def test_outputs_are_queried_independently_and_missing_zero_groups_fail(setup_verifier):
    state = setup_verifier
    good, bad = state.verifier.verify_semantic_outputs([check(), check("bad")]).result["checks"]
    assert good["status"] == "passed" and good["reference_groups"] == 3
    assert bad["status"] == "failed" and bad["missing_groups"] == 1
    assert bad["examples"]["missing"] == [["C"]]
    assert len(state.reads) == 2 and state.semantic.query_metrics.call_count == 2
    assert all(call.kwargs["metrics"] in (["good"], ["bad"]) for call in state.semantic.query_metrics.call_args_list)


def test_explicit_results_compare_transformed_keys_and_nested_calculations(setup_verifier):
    state = setup_verifier
    sql = "SELECT COALESCE(market,'unknown') market,n complaint_num FROM (SELECT market,COUNT(*) n FROM tickets GROUP BY market)t"
    state.sql_by_metric["good"] = sql.replace("complaint_num", "good")
    result = state.verifier.verify_semantic_outputs([check(reference_sql=sql)]).result["checks"][0]
    assert result["status"] == "passed" and result["reference_groups"] == 2
    assert state.reads == [sql]


def test_redundant_reference_keys_do_not_change_metric_query_dimensions(setup_verifier):
    state = setup_verifier
    sql = REFERENCE.replace("m.name AS market", "m.name AS market,m.name || '_code' AS market_code")
    request = check(reference_sql=sql)
    result = state.verifier.verify_semantic_outputs([request]).result["checks"][0]
    assert result["status"] == "passed"
    assert state.semantic.query_metrics.call_args.kwargs["dimensions"] == ["complaints.market"]
    assert state.reads == [sql]


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["reference_sql", "reference_column"])
async def test_tool_requires_an_explicit_reference_before_executing(setup_verifier, missing):
    state = setup_verifier
    request = check()
    del request[missing]
    tool = state.verifier.available_tools()[0]
    result = await tool.on_invoke_tool(None, json.dumps({"checks": [request]}))
    assert result["success"] == 0 and missing in result["error"]
    state.semantic.query_metrics.assert_not_called()
    assert not state.reads


@pytest.mark.parametrize("stage", ["metric", "reference", "full_result"])
def test_query_and_full_result_errors_are_reported_without_numerical_passes(setup_verifier, stage):
    state = setup_verifier
    if stage == "metric":
        state.semantic.query_metrics.side_effect = lambda **kw: FuncToolResult(success=0, error="Invalid dimension")
        request = check()
    elif stage == "reference":
        request = check(reference_sql="SELECT * FROM unavailable_table")
    else:
        state.semantic.get_cached_query_metrics_result = lambda _: None
        request = check()
    result = state.verifier.verify_semantic_outputs([request]).result["checks"][0]
    assert result["status"] == "unverified"
    assert {
        "metric": "Metric query failed",
        "reference": "Reference query failed",
        "full_result": "Complete metric result",
    }[stage] in result["reason"]


@pytest.mark.parametrize(
    "mapping,value,missing",
    [
        ({"complaints.market": "market"}, "complaint_num", "complaints.market"),
        ({"market": "complaints.market"}, "N", "N"),
    ],
)
def test_reference_alias_error_reports_submitted_mapping(setup_verifier, mapping, value, missing):
    result = setup_verifier.verifier.verify_semantic_outputs([check(reference_column=value, dimension_mapping=mapping)])
    row = result.result["checks"][0]
    assert row["status"] == "unverified"
    assert f"missing columns: {missing}" in row["reason"]
    assert "['market', 'complaint_num']" in row["reason"]
    assert str(mapping) in row["reason"]


@pytest.mark.parametrize("metric_empty,status", [(False, "failed"), (True, "unverified")])
def test_empty_reference_keeps_comparison_outcome(setup_verifier, metric_empty, status):
    state = setup_verifier
    empty = "SELECT market, 1 AS complaint_num FROM tickets WHERE 0"
    if metric_empty:
        state.sql_by_metric["good"] = empty.replace("complaint_num", "good")
    result = state.verifier.verify_semantic_outputs([check(reference_sql=empty)]).result["checks"][0]
    assert result["status"] == status
    assert "reference_sql returned []" in result["reason"]


@pytest.mark.parametrize(
    "dimension,mapped_key,columns,expected",
    [
        ("metric_time", "metric_time", ["other"], "No match"),
        ("shop.market", "shop.market", ["shop.market", "market"], "Multiple matches"),
        ("missing", "missing", ["market"], "No match"),
        ("market", "good", ["market"], "No match"),
    ],
)
def test_unresolved_metric_keys_show_query_and_returned_columns(
    setup_verifier, dimension, mapped_key, columns, expected
):
    state = setup_verifier
    state.sql_by_metric["good"] = "SELECT " + ", ".join(f'1 AS "{c}"' for c in [*columns, "good"])
    request = check(
        query={"dimensions": [dimension]},
        dimension_mapping={"market": mapped_key},
        reference_sql="SELECT 1 AS market, 1 AS complaint_num",
    )
    result = state.verifier.verify_semantic_outputs([request]).result["checks"][0]
    assert result["status"] == "unverified"
    assert result["reference_status"] == "not_run" and state.reads == []
    assert expected in result["reason"]
    assert f"query.dimensions: {[dimension]}" in result["reason"]
    assert f"returned columns: {[*columns, 'good']}" in result["reason"]


@pytest.mark.parametrize("mapping_value", ["metric_time", "metric_time__month"])
def test_monthly_mapping_resolves_requested_or_returned_key(setup_verifier, mapping_value):
    state = setup_verifier
    state.sql_by_metric["good"] = "SELECT '2026-08-01' AS metric_time__month, 1 AS good"
    request = check(
        reference_sql="SELECT '2026-08' AS month, 1 AS n",
        reference_column="n",
        query={"dimensions": ["metric_time"], "time_granularity": "month"},
        dimension_mapping={"month": mapping_value},
    )
    assert state.verifier.verify_semantic_outputs([request]).result["checks"][0]["status"] == "passed"


def test_batch_summary_counts_checks_after_revision_and_groups_by_runtime_code(setup_verifier):
    state = setup_verifier
    original = state.semantic.query_metrics.side_effect
    diagnostic = {
        "code": "metric_time_conflict",
        "required_dimensions": ["orders.day"],
        "suggested_retry": {"dimensions": ["orders.day"]},
    }

    def query(**kwargs):
        binding = kwargs["params"].get("region")
        if binding == "changed":
            state.artifact.write_text("name: edited")
        elif binding:
            return FuncToolResult(success=0, error="Conflicting axes", result=diagnostic)
        return original(**kwargs)

    state.semantic.query_metrics.side_effect = query
    batch = state.verifier.verify_semantic_outputs(
        [
            check(),
            check("bad"),
            check(reference_sql=REFERENCE.replace("COUNT(t.id)", "COUNT(t.id) + 1")),
            *(
                check(query={"dimensions": ["complaints.market"], "params": {"region": region}})
                for region in ["A", "B", "changed"]
            ),
        ]
    )
    assert batch.success == 1
    summary = batch.result["summary"]
    assert {k: summary[k] for k in ("total", "passed", "failed", "unverified")} == {
        "total": 6,
        "passed": 1,
        "failed": 2,
        "unverified": 3,
    }
    groups = {g["cause"]: (g["count"], g["metrics"]) for g in summary["common_reasons"]}
    assert groups == {
        "metric_time_conflict": (2, ["good"]),
        "group_mismatch": (1, ["bad"]),
        "value_mismatch": (1, ["good"]),
        "artifact_revision": (1, ["good"]),
    }
    assert batch.result["checks"][3]["query_diagnostic"] == diagnostic


def test_summary_bounds_metric_names_without_truncating_check_count(setup_verifier):
    state = setup_verifier
    metrics = [f"count_{index}" for index in range(7)]
    for metric in metrics:
        state.sql_by_metric[metric] = state.sql_by_metric["bad"].replace(" AS bad", f" AS {metric}")
    batch = state.verifier.verify_semantic_outputs([check(metric) for metric in metrics])
    (reason,) = batch.result["summary"]["common_reasons"]
    assert reason["count"] == len(metrics)
    assert reason["metrics"] == metrics[:5]


def test_result_key_mapping_and_parameterized_output_aliases(setup_verifier):
    state = setup_verifier
    original = state.semantic.query_metrics.side_effect
    cache = {}

    def query(**kwargs):
        original(**kwargs)
        cached = state.semantic.get_cached_query_metrics_result("good")
        cache.update(
            columns=["Market", "good__brand_KFC"],
            data=[{"Market": row["market"], "good__brand_KFC": row["good"]} for row in cached["data"]],
            metadata={"outputs": [{"metric": "good", "column": "good__brand_KFC"}]},
        )
        return FuncToolResult(result="result_id: aliased\nrows: 1\n\nMarket,good__brand_KFC\nNorth,1")

    state.semantic.query_metrics.side_effect = query
    reader = state.semantic.get_cached_query_metrics_result
    state.semantic.get_cached_query_metrics_result = lambda key: cache if key == "aliased" else reader(key)
    result = state.verifier.verify_semantic_outputs(
        [
            check(
                query={"dimensions": ["complaints.Market"], "params": {"brand": "KFC"}},
                dimension_mapping={"market": "Market"},
            )
        ]
    ).result["checks"][0]
    assert result["status"] == "passed"
    assert state.semantic.query_metrics.call_args.kwargs["params"] == {"brand": "KFC"}


def test_latest_check_is_reported_and_model_changes_invalidate_its_result(setup_verifier):
    state = setup_verifier
    state.verifier.verify_semantic_outputs([check(dimension_mapping={"market": "missing"})])
    state.verifier.verify_semantic_outputs([check()])
    summary = state.evidence.business_verification_summary(state.artifact)
    assert len(summary) == 1 and summary[0]["status"] == "passed"
    state.artifact.write_text("name: changed\n")
    assert state.evidence.business_verification_summary(state.artifact)[0]["status"] == "unverified"


@pytest.mark.parametrize("change", ["model", "request"])
def test_changes_during_execution_cannot_publish_current_success(setup_verifier, change):
    state = setup_verifier
    original = state.semantic.query_metrics.side_effect

    def changed(**kwargs):
        response = original(**kwargs)
        if change == "model":
            state.artifact.write_text("name: changed\n")
        else:
            state.evidence.reset()
        return response

    state.semantic.query_metrics.side_effect = changed
    result = state.verifier.verify_semantic_outputs([check()]).result["checks"][0]
    summary = state.evidence.business_verification_summary(state.artifact)
    if change == "model":
        assert result["status"] == "unverified" and "Model changed" in result["reason"]
        assert summary[0]["status"] == "unverified"
    else:
        assert not summary


@pytest.mark.parametrize(
    "expected,actual,reason,cause",
    [
        ([], [], "Empty", "empty_results"),
        ([{"k": "A", "v": None}], [{"k": "A", "v": None}], "NULL", "all_null"),
        ([{"k": "A", "v": 1}, {"k": "A", "v": 1}], [{"k": "A", "v": 1}], "duplicate", "duplicate_keys"),
        ([{"k": "A", "v": 1}], [{"k": "A", "wrong": 1}], "missing columns", "missing_columns"),
    ],
)
def test_incomparable_results_are_not_passes(expected, actual, reason, cause):
    result = compare_output_rows(expected, actual, "v", "v", {"k": "k"})
    assert result["status"] == "unverified" and reason in result["reason"]
    assert result["cause"] == cause


def test_null_zero_extra_groups_and_decimal_tolerance_are_compared_explicitly():
    result = compare_output_rows(
        [{"k": "A", "v": None}, {"k": "B", "v": "0.333333"}],
        [{"k": "A", "v": 0}, {"k": "B", "v": Decimal("0.3333333")}, {"k": "C", "v": 1}],
        "v",
        "v",
        {"k": "k"},
    )
    assert result["status"] == "failed"
    assert result["extra_groups"] == 1 and result["value_differences"] == 1


@pytest.mark.parametrize("expected", [100, 100.0, Decimal("100"), "100"])
@pytest.mark.parametrize(
    "actual,absolute,relative,status",
    [
        ("100.01", "0.1", "0", "passed"),
        ("100.01", "0", "0.001", "passed"),
        ("100.01", "0", "0", "failed"),
        ("100.2", "0.1", "0", "failed"),
    ],
)
def test_numeric_tolerances_do_not_depend_on_connector_result_type(expected, actual, absolute, relative, status):
    result = compare_output_rows(
        [{"v": expected}],
        [{"v": actual}],
        "v",
        "v",
        {},
        absolute_tolerance=Decimal(absolute),
        relative_tolerance=Decimal(relative),
    )
    assert result["status"] == status


def test_planner_v2_result_types_compare_with_connector_rows():
    # Planner v2 returns a time bucket as a date, a decimal as Decimal and a
    # boolean as bool; reference rows from a connector hold text, floats and 0/1.
    result = compare_output_rows(
        [{"month": "2026-08", "day": "2026-08-31", "flag": 1, "v": 0.97}],
        [{"metric_time__month": date(2026, 8, 1), "d": date(2026, 8, 31), "f": True, "m": Decimal("0.970")}],
        "v",
        "m",
        {"month": "metric_time__month", "day": "d", "flag": "f"},
        time_dimensions={"month": "month"},
    )
    assert result["status"] == "passed"


def test_explicit_time_key_normalization():
    result = compare_output_rows(
        [{"month": "2026-08", "v": 1}],
        [{"metric_time__month": "2026-08-01", "m": 1}],
        "v",
        "m",
        {"month": "metric_time__month"},
        time_dimensions={"month": "month"},
    )
    assert result["status"] == "passed"


@pytest.mark.parametrize(
    "dimension,actual_key,status",
    [
        ("metric_time", "2026-08-01", "passed"),
        ("metric_time", "2026-08-02", "failed"),
        ("batch_code", "2026-08-01", "failed"),
    ],
)
def test_implicit_metric_time_normalizes_format_without_changing_grain(setup_verifier, dimension, actual_key, status):
    state = setup_verifier
    state.sql_by_metric["good"] = f"SELECT '{actual_key}' AS {dimension}, 1 AS good"
    result = state.verifier.verify_semantic_outputs(
        [
            check(
                reference_sql="SELECT '2026-08' AS month, 1 AS complaint_num",
                query={"dimensions": [dimension]},
                dimension_mapping={"month": dimension},
            )
        ]
    ).result["checks"][0]
    assert result["status"] == status
    assert "time_granularity" not in state.semantic.query_metrics.call_args.kwargs


@pytest.mark.parametrize("value", [float("inf"), "NaN"])
def test_nonfinite_results_are_not_a_numerical_pass(value):
    assert compare_output_rows([{"v": value}], [{"v": value}], "v", "v", {})["status"] == "unverified"


def test_value_difference_count_is_complete_while_examples_are_bounded():
    result = compare_output_rows(
        [{"k": i, "v": 1} for i in range(10)], [{"k": i, "v": 2} for i in range(10)], "v", "v", {"k": "k"}
    )
    assert result["value_differences"] == 10 and len(result["examples"]["different"]) == 5
