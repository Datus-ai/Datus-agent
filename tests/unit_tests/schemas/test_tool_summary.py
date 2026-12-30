# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Unit tests for the unified per-tool summary registry.

These tests pin the wording produced by every registered formatter so a
future formatter regression is caught before it reaches the CLI compact
line or the SSE ``shortDesc`` payload.

Contract: summaries are normally ≤ ``SUMMARY_TEXT_MAX_CHARS`` (19)
characters. Tools whose compact summaries require complete identifiers,
including filesystem tools and the attribution tools, bypass the clip.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from datus.schemas.tool_summary import (
    SUMMARY_TEXT_MAX_CHARS,
    SUMMARY_TOOLS_NO_CLIP,
    TOOL_SUMMARY_REGISTRY,
    ToolSummaryRegistry,
    detect_tool_failure,
    format_failure,
    format_generic_result,
    format_list_envelope,
    is_empty_result,
    looks_like_failure,
    pluralize,
    truncate_text,
)

# ── Helpers (public API) ────────────────────────────────────────────────


class TestPublicHelpers:
    def test_pluralize(self):
        assert pluralize(0, "row") == "0 rows"
        assert pluralize(1, "row") == "1 row"
        assert pluralize(2, "row") == "2 rows"

    def test_truncate_text_short_returns_first_nonempty_line(self):
        assert truncate_text("\n\nhello world\nfoo") == "hello world"

    def test_truncate_text_long_uses_ellipsis(self):
        long = "x" * 90
        out = truncate_text(long, limit=80)
        assert out.endswith("…")
        assert len(out) <= 80

    def test_truncate_text_default_limit_clips_to_19(self):
        long = "x" * 50
        out = truncate_text(long)
        assert len(out) == SUMMARY_TEXT_MAX_CHARS == 19
        assert out.endswith("…")

    def test_truncate_text_empty_returns_sentinel(self):
        assert truncate_text("\n  \n") == "Empty result"

    def test_looks_like_failure_recognizes_zero_success(self):
        assert looks_like_failure({"success": 0}) is True
        assert looks_like_failure({"success": False}) is True

    def test_looks_like_failure_recognizes_non_empty_error(self):
        assert looks_like_failure({"error": "boom"}) is True
        assert looks_like_failure({"error": "  "}) is False

    def test_looks_like_failure_default_false(self):
        assert looks_like_failure({"success": 1}) is False
        assert looks_like_failure({}) is False

    def test_detect_tool_failure_dict_payload(self):
        assert detect_tool_failure({"success": 0, "error": "boom"}) is True
        assert detect_tool_failure({"success": False}) is True
        assert detect_tool_failure({"error": "connection refused"}) is True
        assert detect_tool_failure({"success": 1, "result": [1, 2]}) is False
        assert detect_tool_failure({"success": 1, "error": "  "}) is False

    def test_detect_tool_failure_json_string_payload(self):
        # Claude-native path stores raw_output as a JSON string.
        assert detect_tool_failure(json.dumps({"success": 0, "error": "x"})) is True
        assert detect_tool_failure(json.dumps({"success": 1})) is False

    def test_detect_tool_failure_non_json_string_is_not_failure(self):
        # A Python repr (single quotes) or plain text is not JSON-parseable and
        # must NOT be misread — return False rather than raising.
        assert detect_tool_failure("{'success': 0}") is False
        assert detect_tool_failure("ok") is False
        assert detect_tool_failure("") is False

    def test_detect_tool_failure_other_types(self):
        assert detect_tool_failure(None) is False
        assert detect_tool_failure([{"success": 0}]) is False

    def test_detect_tool_failure_real_functoolresult_contract(self):
        """Contract test: the exact payload model backends receive from a
        FuncToolResult (its model_dump) must be detected. This locks the
        producer (func_tool) ↔ consumer (detect_tool_failure) shape so a
        rejected write never renders a green ✓."""
        from datus.tools.func_tool.base import FuncToolResult

        failed = FuncToolResult(success=0, error="File type not allowed: x.sh").model_dump(mode="json")
        ok = FuncToolResult(success=1, result="File written successfully").model_dump(mode="json")
        assert detect_tool_failure(failed) is True
        assert detect_tool_failure(ok) is False
        # Claude-native serializes the same payload as a JSON string.
        assert detect_tool_failure(json.dumps(failed)) is True
        assert detect_tool_failure(json.dumps(ok)) is False

    def test_format_failure_with_message(self):
        # Error text is clipped to SUMMARY_ERROR_MAX_CHARS (19).
        assert format_failure({"error": "table missing"}) == "Failed: table missing"

    def test_format_failure_clips_long_error(self):
        out = format_failure({"error": "x" * 200})
        assert out.startswith("Failed: ")
        # `Failed: ` (8) + truncate_text("xxx...", 19) → ≤27 chars total.
        assert len(out) <= 8 + SUMMARY_TEXT_MAX_CHARS

    def test_format_failure_without_message(self):
        assert format_failure({"success": 0}) == "Failed"

    def test_is_empty_result(self):
        assert is_empty_result(None) is True
        assert is_empty_result([]) is True
        assert is_empty_result({}) is True
        assert is_empty_result("") is True
        assert is_empty_result([1]) is False
        assert is_empty_result(0) is False

    def test_format_list_envelope(self):
        # Compact format: "N noun" / "N/total noun" / "N noun+".
        assert format_list_envelope({"items": [1, 2, 3]}) == "3 items"
        assert format_list_envelope({"items": [1], "total": 10}) == "1/10 item"
        assert format_list_envelope({"items": [1, 2], "has_more": True}) == "2 items+"

    def test_format_generic_result_dict_with_items(self):
        assert format_generic_result({"items": [1, 2]}) == "2 items"

    def test_format_generic_result_count_keys(self):
        assert format_generic_result({"row_count": 7}) == "7 rows"
        assert format_generic_result({"affected_rows": 1}) == "1 row"
        assert format_generic_result({"count": 4}) == "4 items"
        assert format_generic_result({"rows": 2}) == "2 rows"

    def test_format_generic_result_primitive_shapes(self):
        assert format_generic_result([1, 2]) == "2 items"
        assert format_generic_result(True) == "OK"
        assert format_generic_result(False) == "Failed"
        assert format_generic_result(5) == "5 rows"
        assert format_generic_result("hi") == "hi"
        assert format_generic_result({"foo": "bar"}) == "OK"


# ── Registry routing ────────────────────────────────────────────────────


class TestRegistryRouting:
    def test_failure_short_circuits_per_tool_formatter(self):
        out = TOOL_SUMMARY_REGISTRY.summarize_dict(
            {"success": 0, "error": "missing", "result": {"original_rows": 99}},
            "read_query",
        )
        assert out == "Failed: missing"

    def test_unknown_tool_falls_back_to_generic(self):
        out = TOOL_SUMMARY_REGISTRY.summarize_dict(
            {"success": 1, "result": {"items": [1, 2]}},
            "tool_that_does_not_exist",
        )
        assert out == "2 items"

    def test_empty_envelope_passes_through_to_formatter(self):
        # ``{"items": [], "total": 0}`` is *not* the same as a missing
        # payload — the formatter still has the noun, so we get a
        # meaningful "0 metrics" rather than the generic sentinel.
        out = TOOL_SUMMARY_REGISTRY.summarize_dict({"success": 1, "result": {"items": []}}, "list_metrics")
        assert out == "0 metrics"

    def test_truly_empty_result_returns_sentinel(self):
        out = TOOL_SUMMARY_REGISTRY.summarize_dict({"success": 1, "result": {}}, "list_metrics")
        assert out == "Empty result"

    def test_formatter_returning_empty_falls_back(self):
        local = ToolSummaryRegistry()
        local.register("dummy", lambda _r: "")
        out = local.summarize_dict({"success": 1, "result": {"row_count": 4}}, "dummy")
        assert out == "4 rows"

    def test_formatter_exception_falls_back(self):
        local = ToolSummaryRegistry()

        def boom(_r: Any) -> str:
            raise RuntimeError("formatter bug")

        local.register("dummy", boom)
        out = local.summarize_dict({"success": 1, "result": {"row_count": 4}}, "dummy")
        assert out == "4 rows"

    def test_summarize_content_decodes_json(self):
        payload = json.dumps({"success": 1, "result": {"original_rows": 9}})
        assert TOOL_SUMMARY_REGISTRY.summarize_content(payload, "read_query") == "9 rows"

    def test_summarize_content_plain_string(self):
        assert TOOL_SUMMARY_REGISTRY.summarize_content("just a note", "tool") == "just a note"

    @pytest.mark.parametrize("tool", ["attribute_metrics", "attribute_dimensions"])
    def test_summarize_content_bare_attribution_text(self, tool):
        text = "status complete\n\nm by region | 2 → 3 | change +1\n- east | 1 → 1.8 | +0.8 (80.0%)"
        expected = "complete · Δ +1 · east +0.8 (80.0%)"
        wrapped = json.dumps({"success": 1, "result": text})
        assert TOOL_SUMMARY_REGISTRY.summarize_content(wrapped, tool) == expected
        assert TOOL_SUMMARY_REGISTRY.summarize_content(text, tool) == expected
        assert TOOL_SUMMARY_REGISTRY.summarize_content(json.dumps(text), tool) == expected

    def test_summarize_content_empty_string(self):
        assert TOOL_SUMMARY_REGISTRY.summarize_content("", "tool") == "Empty result"

    def test_summarize_content_json_list(self):
        assert TOOL_SUMMARY_REGISTRY.summarize_content("[1, 2, 3]", "tool") == "3 items"

    def test_singleton_covers_all_planned_tools(self):
        names = set(TOOL_SUMMARY_REGISTRY.names())
        must_have = {
            # database
            "read_query",
            "execute_write",
            "execute_ddl",
            "describe_table",
            "list_tables",
            "list_databases",
            "list_schemas",
            "search_table",
            # bi
            "list_dashboards",
            "create_dashboard",
            "write_query",
            # semantic
            "list_metrics",
            "query_metrics",
            "validate_semantic",
            # gen / scheduler
            "submit_sql_job",
            "list_scheduler_jobs",
            "get_run_log",
            # context / template
            "list_subject_tree",
            "search_reference_template",
            "execute_reference_template",
            # filesystem / plan
            "read_file",
            "glob",
            "todo_read",
            # misc
            "ask_user",
            "task",
            "load_skill",
            "list_document_nav",
        }
        missing = must_have - names
        assert not missing, f"Registry missing formatters for: {sorted(missing)}"
        assert len(names) >= 80, f"Expected ~85 formatters, only got {len(names)}"


# ── Per-tool formatters (success path) ─────────────────────────────────


def _summarize(tool: str, payload: dict) -> str:
    return TOOL_SUMMARY_REGISTRY.summarize_dict(payload, tool)


class TestDatabaseFormatters:
    def test_read_query_rows_only(self):
        assert _summarize("read_query", {"success": 1, "result": {"original_rows": 3}}) == "3 rows"

    def test_read_query_rows_and_columns(self):
        out = _summarize(
            "read_query",
            {"success": 1, "result": {"original_rows": 7, "column_count": 5}},
        )
        assert out == "7×5 rows"

    def test_read_query_columns_inferred_from_compressed(self):
        out = _summarize(
            "read_query",
            {"success": 1, "result": {"original_rows": 2, "compressed_data": "a,b,c\n1,2,3\n4,5,6"}},
        )
        assert out == "2×3 rows"

    def test_query_alias_routes_to_read_query(self):
        assert _summarize("query", {"success": 1, "result": {"original_rows": 1}}) == "1 row"

    def test_execute_write(self):
        assert _summarize("execute_write", {"success": 1, "result": {"row_count": 5}}) == "+5 rows"

    def test_execute_ddl(self):
        out = _summarize("execute_ddl", {"success": 1, "result": {"message": "DDL executed"}})
        assert out == "DDL OK"

    def test_describe_table(self):
        cols = [{"name": "id"}, {"name": "name"}, {"name": "email"}]
        assert _summarize("describe_table", {"success": 1, "result": {"columns": cols}}) == "3 cols"

    def test_list_tables_no_preview(self):
        out = _summarize(
            "list_tables",
            {"success": 1, "result": [{"name": "orders"}, {"name": "customers"}, {"name": "products"}]},
        )
        assert out == "3 tables"

    def test_list_tables_count_only_when_many(self):
        out = _summarize(
            "list_tables",
            {"success": 1, "result": [{"name": str(i)} for i in range(5)]},
        )
        assert out == "5 tables"

    @pytest.mark.parametrize(
        "name,noun", [("list_tables", "tables"), ("list_databases", "dbs"), ("list_schemas", "schemas")]
    )
    def test_native_catalog_page_summary(self, name, noun):
        page = {"items": [{"name": "a"}, {"name": "b"}], "total": 2000, "has_more": True}
        assert _summarize(name, {"success": 1, "result": page}) == f"2/2000 {noun}+"

    def test_list_databases(self):
        assert _summarize("list_databases", {"success": 1, "result": ["a", "b"]}) == "2 dbs"

    def test_list_schemas_singular(self):
        assert _summarize("list_schemas", {"success": 1, "result": ["public"]}) == "1 schema"

    def test_search_table_with_samples(self):
        out = _summarize(
            "search_table",
            {
                "success": 1,
                "result": {
                    "metadata": [
                        {"table_name": "orders", "sample_rows": [{"id": i} for i in range(3)]},
                        {"table_name": "customers", "sample_rows": [{"id": i} for i in range(2)]},
                    ],
                },
            },
        )
        assert out == "2 tbls, 5 rows"

    def test_search_table_no_samples(self):
        out = _summarize(
            "search_table",
            {"success": 1, "result": {"metadata": [{"table_name": "t"}]}},
        )
        assert out == "1 tbl"

    def test_search_table_with_inline_sample_rows(self):
        out = _summarize(
            "search_table",
            {
                "success": 1,
                "result": {
                    "metadata": [
                        {"table_name": "orders", "sample_rows": [{"id": 1}, {"id": 2}]},
                        {"table_name": "customers", "sample_rows": [{"id": 3}]},
                    ]
                },
            },
        )
        assert out == "2 tbls, 3 rows"

    def test_search_table_empty(self):
        out = _summarize("search_table", {"success": 1, "result": {"metadata": []}})
        assert out == "no matches"


class TestBIFormatters:
    def test_list_dashboards_no_preview(self):
        out = _summarize(
            "list_dashboards",
            {
                "success": 1,
                "result": {"items": [{"title": "Sales"}, {"title": "Ops"}], "total": 2, "has_more": False},
            },
        )
        assert out == "2 dashboards"

    def test_get_dashboard(self):
        out = _summarize(
            "get_dashboard",
            {"success": 1, "result": {"title": "Sales", "charts": [1, 2, 3]}},
        )
        assert out == "dash: Sales (3)"

    def test_get_chart(self):
        # `chart: Revenue trend` is 20 chars → registry exit clips to 19.
        out = _summarize(
            "get_chart",
            {"success": 1, "result": {"name": "Revenue trend", "chart_type": "line"}},
        )
        assert out == "chart: Revenue tre…"
        assert len(out) == SUMMARY_TEXT_MAX_CHARS

    def test_get_chart_data_with_columns(self):
        out = _summarize(
            "get_chart_data",
            {"success": 1, "result": {"row_count": 30, "column_names": ["d", "v"]}},
        )
        assert out == "30r × 2c"

    def test_create_dashboard(self):
        out = _summarize("create_dashboard", {"success": 1, "result": {"title": "Q1", "dashboard_id": "42"}})
        assert out == "created: Q1"

    def test_delete_dashboard(self):
        out = _summarize(
            "delete_dashboard",
            {"success": 1, "result": {"deleted": True, "dashboard_id": "42"}},
        )
        assert out == "deleted: 42"

    def test_create_chart_with_dashboard(self):
        out = _summarize(
            "create_chart",
            {"success": 1, "result": {"name": "Trend", "dashboard_id": "42", "chart_id": "c1"}},
        )
        assert out == "created: Trend"

    def test_write_query(self):
        out = _summarize(
            "write_query",
            {"success": 1, "result": {"table_name": "facts.sales", "rows_written": 100}},
        )
        assert out == "+100→facts.sales"


class TestSemanticFormatters:
    def test_list_metrics_with_total_and_more(self):
        out = _summarize(
            "list_metrics",
            {
                "success": 1,
                "result": {"items": [{"name": "revenue"}, {"name": "gmv"}], "total": 5, "has_more": True},
            },
        )
        assert out == "2/5 metrics+"

    def test_list_metrics_text_page(self):
        page = "Sales:\n- revenue -- Net revenue\n- gmv\nmore: 2 of 5 metrics shown; call again with offset=2"
        assert _summarize("list_metrics", {"success": 1, "result": page}) == "2 metrics+"
        assert _summarize("list_metrics", {"success": 1, "result": "Sales:\n- revenue"}) == "1 metric"

    def test_get_metric(self):
        out = _summarize(
            "get_metric",
            {"success": 1, "result": {"name": "revenue", "dimensions": [{"name": "region"}]}},
        )
        assert out == "1 dimension"

    def test_get_metric_without_resolvable_dimensions(self):
        out = _summarize(
            "get_metric",
            {"success": 1, "result": {"name": "revenue", "dimensions_error": "planner unavailable"}},
        )
        assert out == "no dims"

    def test_query_metrics_rows_and_cols(self):
        out = _summarize(
            "query_metrics",
            {"success": 1, "result": "result_id: query_metrics:1\nrows: 12\n\na,b,c\n1,2,3"},
        )
        assert out == "12r × 3c"

    def test_validate_semantic_valid(self):
        out = _summarize("validate_semantic", {"success": 1, "result": {"valid": True, "issues": []}})
        assert out == "valid"

    def test_validate_semantic_invalid_with_issues(self):
        out = _summarize(
            "validate_semantic",
            {"success": 1, "result": {"valid": False, "issues": [1, 2, 3]}},
        )
        assert out == "3 issues"

    def test_attribute_metrics_names_the_input_with_the_largest_total(self):
        text = "\n".join(
            [
                "status complete",
                "",
                "ratio | 144.239 → 145.32 | +1.08095 (100.0%)",
                "  a | 1019954026 → 1024805507 | +0.68702 (63.6%)",
                "  c | 707127542 → 705206136 | +0.393926 (36.4%)",
                "    w | 373090522 → 365010650 | +0.552182 (51.1%)",
                "    a | 1019954026 → 1024805507 | -0.331556 (-30.7%)",
            ]
        )
        out = _summarize("attribute_metrics", {"success": 1, "result": text})
        # ``a`` totals 0.355 over its two lines, less than ``w``.
        assert out == "complete · Δ +1.08095 · w +0.552 (51.1%)"
        assert len(out) > SUMMARY_TEXT_MAX_CHARS

    def test_attribute_dimensions_names_the_largest_first_level_group(self):
        text = "\n".join(
            [
                "status complete, accuracy mixed",
                "",
                "ratio by item.category > item.class | 144.238 → 145.314 | change +1.07549",
                "- Home | 143.428 → 145.888 | +0.248937 (23.1%) | 16 below, none listed",
                "- Children | 143.824 → 144.9 | +0.105782 (9.8%) | 4 below",
                "  - infants | 142.752 → 147.015 | +0.301707 (28.0%)",
                "  - 3 others | +0.00407507 (0.4%)",
                "- 3 others | +0.9 (83.7%)",
            ]
        )
        out = _summarize("attribute_dimensions", {"success": 1, "result": text})
        assert out == "complete · Δ +1.07549 · Home +0.249 (23.1%)"

    def test_attribution_without_effects_is_its_status_and_code(self):
        text = "status unsupported\nissue error insufficient_state: counts distinct values"
        out = _summarize("attribute_dimensions", {"success": 1, "result": text})
        assert out == "unsupported · insufficient_state"


class TestGenerationFormatters:
    def test_check_object_exists_true(self):
        out = _summarize(
            "check_semantic_object_exists",
            {"success": 1, "result": {"exists": True, "kind": "table"}},
        )
        assert out == "table exists"

    def test_check_object_exists_false(self):
        out = _summarize(
            "check_semantic_object_exists",
            {"success": 1, "result": {"exists": False, "kind": "metric"}},
        )
        assert out == "metric not found"

    def test_publish_semantic_model(self):
        out = _summarize(
            "publish_semantic_model",
            {"success": 1, "result": {"semantic_model_files": ["a.yml", "b.yml"]}},
        )
        assert out == "2 semantic files"

    def test_publish_metrics(self):
        out = _summarize(
            "publish_metrics",
            {"success": 1, "result": {"metric_file": "m.yml", "sync": {"success": True}}},
        )
        assert out == "metric synced"

    def test_generate_sql_summary_id(self):
        out = _summarize("generate_sql_summary_id", {"success": 1, "result": "abc12345"})
        assert out == "id: abc12345"

    def test_profile_semantic_model_evidence(self):
        out = _summarize(
            "profile_semantic_model_evidence",
            {
                "success": 1,
                "result": {
                    "data_profiled": True,
                    "tables": {"orders": {}, "customers": {}},
                },
            },
        )
        assert out == "2 tables profiled…"


class TestSchedulerFormatters:
    def test_submit_sql_job(self):
        out = _summarize(
            "submit_sql_job",
            {"success": 1, "result": {"job_id": "dag_42", "job_name": "daily_etl", "status": "submitted"}},
        )
        assert out == "+job dag_42"

    def test_submit_sparksql_job(self):
        out = _summarize(
            "submit_sparksql_job",
            {"success": 1, "result": {"job_id": "spark_1", "job_name": "agg"}},
        )
        assert out == "+spark spark_1"

    def test_trigger_scheduler_job(self):
        out = _summarize(
            "trigger_scheduler_job",
            {"success": 1, "result": {"run_id": "r99", "job_id": "dag_42", "status": "running"}},
        )
        assert out == "dag_42→r99"

    def test_get_scheduler_job_found(self):
        out = _summarize(
            "get_scheduler_job",
            {"success": 1, "result": {"found": True, "job_id": "j", "job_name": "daily", "status": "active"}},
        )
        assert out == "daily: active"

    def test_get_scheduler_job_not_found(self):
        out = _summarize(
            "get_scheduler_job",
            {"success": 1, "result": {"found": False, "job_id": "ghost"}},
        )
        assert out == "ghost not found"

    def test_list_scheduler_jobs(self):
        out = _summarize(
            "list_scheduler_jobs",
            {"success": 1, "result": {"items": [{"job_name": "a"}, {"job_name": "b"}], "total": 2, "has_more": False}},
        )
        assert out == "2 jobs"

    def test_pause_resume_delete_update(self):
        for tool in ("pause_job", "resume_job", "delete_job", "update_job"):
            assert _summarize(tool, {"success": 1, "result": {"job_id": "x", "status": "paused"}}).endswith("x")

    def test_get_run_log_with_lines(self):
        log = "line1\nline2\nline3"
        out = _summarize("get_run_log", {"success": 1, "result": {"run_id": "r1", "log": log}})
        assert out == "r1: 3 lines"

    def test_list_scheduler_connections(self):
        out = _summarize(
            "list_scheduler_connections",
            {"success": 1, "result": {"total": 4, "connections": []}},
        )
        assert out == "4 connections"


class TestContextSearchFormatters:
    def test_list_subject_tree_aggregates_total_count(self):
        tree = {
            "Finance": {
                "Revenue": {"metrics": ["revenue", "gmv"], "reference_sql": ["q1"]},
                "Cost": {"metrics": ["cogs"]},
            },
            "Marketing": {"reference_template": ["t1", "t2"]},
        }
        out = _summarize("list_subject_tree", {"success": 1, "result": tree})
        assert out == "6 items"

    def test_list_subject_tree_counts_metrics_in_ask_metrics_entries(self):
        tree = {
            "entries": [
                {"path": ["Sales"], "metrics": ["gmv", "revenue"]},
                {"path": ["Orders"], "metrics": ["order_count"]},
            ],
            "total_entries": 2,
        }
        assert _summarize("list_subject_tree", {"success": 1, "result": tree}) == "3 items"

    def test_list_subject_tree_empty(self):
        out = _summarize("list_subject_tree", {"success": 1, "result": {}})
        assert out == "Empty result"

    def test_get_metrics_single(self):
        out = _summarize("get_metrics", {"success": 1, "result": {"name": "revenue"}})
        assert out == 'metric "revenue"'

    def test_get_reference_sql_single(self):
        out = _summarize("get_reference_sql", {"success": 1, "result": {"name": "top_users"}})
        assert out == "SQL: top_users"


class TestReferenceTemplateFormatters:
    def test_search_reference_template(self):
        out = _summarize(
            "search_reference_template",
            {"success": 1, "result": [{"name": "t1"}, {"name": "t2"}]},
        )
        assert out == "2 templates"

    def test_get_reference_template(self):
        assert _summarize("get_reference_template", {"success": 1, "result": {"name": "tpl"}}) == 'template "tpl"'

    def test_render_reference_template(self):
        out = _summarize(
            "render_reference_template",
            {"success": 1, "result": {"rendered_sql": "SELECT 1", "template_name": "x"}},
        )
        assert out == 'rendered "x"'

    def test_execute_reference_template_with_rows(self):
        out = _summarize(
            "execute_reference_template",
            {
                "success": 1,
                "result": {
                    "rendered_sql": "SELECT 1",
                    "template_name": "x",
                    "query_result": {"original_rows": 9},
                },
            },
        )
        assert out == "9 rows: x"


class TestFilesystemFormatters:
    """Filesystem formatters are exempt from the ≤19 clip."""

    def test_read_file_string_lines(self):
        out = _summarize("read_file", {"success": 1, "result": "line1\nline2\nline3\n"})
        assert out == "read 3 lines"

    def test_write_file(self):
        out = _summarize("write_file", {"success": 1, "result": "File written successfully: /tmp/x.txt"})
        assert out == "wrote /tmp/x.txt"

    def test_edit_file(self):
        out = _summarize("edit_file", {"success": 1, "result": "File edited successfully: /tmp/y.py"})
        assert out == "edited /tmp/y.py"

    def test_delete_file(self):
        out = _summarize("delete_file", {"success": 1, "result": "File deleted successfully: /tmp/z.txt"})
        assert out == "deleted /tmp/z.txt"

    def test_delete_file_unrecognized_string_falls_through(self):
        # No success marker -> the formatter returns the (truncated) raw string.
        from datus.schemas.tool_summary import _fmt_delete_file

        assert _fmt_delete_file("scratch removed") == "scratch removed"

    def test_delete_file_non_string_result_empty(self):
        # Non-string result -> formatter yields "" so the generic path takes over.
        from datus.schemas.tool_summary import _fmt_delete_file

        assert _fmt_delete_file({"deleted": True}) == ""

    def test_glob(self):
        out = _summarize(
            "glob",
            {"success": 1, "result": {"files": ["a.py", "b.py", "c.py"], "truncated": False}},
        )
        assert out == "3 files"

    def test_glob_truncated_exceeds_clip_limit(self):
        # 21 chars — survives because fs tools bypass the clip.
        out = _summarize(
            "glob",
            {"success": 1, "result": {"files": ["a"] * 200, "truncated": True}},
        )
        assert out == "200 files (truncated)"
        assert len(out) > SUMMARY_TEXT_MAX_CHARS

    def test_grep(self):
        out = _summarize(
            "grep",
            {"success": 1, "result": {"matches": [{"file": "a", "line": 1}], "truncated": False}},
        )
        assert out == "1 match"

    @pytest.mark.parametrize(
        "count, skipped, truncated, expected",
        [
            (0, True, False, "0 matches"),
            (0, 1, False, "0 matches · 1 large file skipped"),
            (12, 2, False, "12 matches · 2 large files skipped"),
            (100, 5, True, "100 matches (truncated) · 5 large files skipped"),
        ],
    )
    def test_grep_skipped_files(self, count, skipped, truncated, expected):
        result = {"matches": [{}] * count, "truncated": truncated, "skipped_large_files_count": skipped}
        assert _summarize("grep", {"success": 1, "result": result}) == expected


class TestPlanFormatters:
    def test_todo_list_progress(self):
        out = _summarize(
            "todo_list",
            {
                "success": 1,
                "result": {
                    "items": [
                        {"id": 1, "title": "a", "status": "completed"},
                        {"id": 2, "title": "b", "status": "completed"},
                        {"id": 3, "title": "c", "status": "pending"},
                    ],
                    "total": 3,
                    "completed": 2,
                },
            },
        )
        assert out == "2/3 todos"

    def test_todo_list_empty(self):
        out = _summarize(
            "todo_list",
            {"success": 1, "result": {"items": [], "total": 0, "completed": 0}},
        )
        assert out == "0/0 todos"

    def test_todo_read_single_item(self):
        out = _summarize(
            "todo_read",
            {
                "success": 1,
                "result": {
                    "id": 2,
                    "title": "Step two",
                    "status": "pending",
                    "content": "Body text",
                },
            },
        )
        assert out == "Step two: pending"

    def test_todo_write(self):
        out = _summarize(
            "todo_write",
            {"success": 1, "result": {"items": [{"id": 1}, {"id": 2}, {"id": 3}]}},
        )
        assert out == "3 todos"

    def test_todo_update_clipped(self):
        # `Run report: completed` is 21 chars → clipped at registry exit.
        out = _summarize(
            "todo_update",
            {"success": 1, "result": {"updated_item": {"title": "Run report", "status": "completed"}}},
        )
        assert out == "Run report: comple…"
        assert len(out) <= SUMMARY_TEXT_MAX_CHARS


class TestDateAndSessionFormatters:
    def test_parse_temporal_expressions(self):
        out = _summarize(
            "parse_temporal_expressions",
            {"success": 1, "result": {"extracted_dates": [1, 2]}},
        )
        assert out == "parsed 2 dates"

    def test_get_current_date(self):
        out = _summarize("get_current_date", {"success": 1, "result": {"current_date": "2026-04-25"}})
        assert out == "2026-04-25"

    def test_search_skill_usage(self):
        out = _summarize(
            "search_skill_usage",
            {"success": 1, "result": {"matches": [{"session_id": "s1"}, {"session_id": "s2"}]}},
        )
        assert out == "2 sessions"


class TestSkillAskUserAndTask:
    def test_load_skill(self):
        out = _summarize(
            "load_skill",
            {"success": 1, "result": {"metadata": {"name": "sql-optimization"}}},
        )
        assert out == "+sql-optimization"

    def test_validate_skill_clean(self):
        out = _summarize(
            "validate_skill",
            {"success": 1, "result": {"skill_name": "x", "warnings": 0}},
        )
        assert out == "x valid"

    def test_validate_skill_with_warnings(self):
        out = _summarize(
            "validate_skill",
            {"success": 1, "result": {"skill_name": "x", "warnings": 2}},
        )
        assert out == "x valid (2 warns)"

    def test_ask_user_json_array_single(self):
        payload = json.dumps([{"question": "DB?", "answer": "PostgreSQL"}])
        out = _summarize("ask_user", {"success": 1, "result": payload})
        assert out == '"PostgreSQL"'

    def test_ask_user_multiple_questions(self):
        payload = json.dumps(
            [
                {"question": "DB?", "answer": "PostgreSQL"},
                {"question": "Schema?", "answer": "public"},
            ]
        )
        out = _summarize("ask_user", {"success": 1, "result": payload})
        assert out == "PostgreSQL +1"

    def test_task_with_sql(self):
        out = _summarize("task", {"success": 1, "result": {"sql": "SELECT 1", "response": "done"}})
        assert out == "SQL generated"

    def test_task_with_dashboard(self):
        out = _summarize(
            "task",
            {"success": 1, "result": {"dashboard_result": {"id": 7}, "response": "ok"}},
        )
        assert out == "dashboard updated"

    def test_task_generic_response(self):
        out = _summarize("task", {"success": 1, "result": {"response": "Found 3 tables"}})
        assert out == '"Found 3 tables"'


class TestPlatformDocFormatters:
    def test_list_document_nav(self):
        out = _summarize(
            "list_document_nav",
            {"success": 1, "result": {"platform": "snowflake", "total_docs": 42, "nav_tree": {}}},
        )
        assert out == "snowflake: 42 docs"

    def test_get_document(self):
        out = _summarize(
            "get_document",
            {"success": 1, "result": {"platform": "duckdb", "chunk_count": 3, "chunks": []}},
        )
        assert out == "duckdb: 3 chunks"

    def test_search_document(self):
        out = _summarize(
            "search_document",
            {"success": 1, "result": {"docs": [1, 2], "doc_count": 2}},
        )
        assert out == "2 doc matches"


# ── Failure path covers all tools uniformly ─────────────────────────────


@pytest.mark.parametrize(
    "tool",
    [
        "read_query",
        "list_metrics",
        "submit_sql_job",
        "ask_user",
        "task",
        "list_document_nav",
    ],
)
def test_failure_path_uniform(tool: str):
    out = TOOL_SUMMARY_REGISTRY.summarize_dict({"success": 0, "error": "boom"}, tool)
    assert out == "Failed: boom"


# ── Per-tool fallback / branch coverage ─────────────────────────────────


@pytest.mark.parametrize(
    "tool, payload, expected",
    [
        # BI fallbacks
        ("get_dashboard", {"title": "Sales", "charts": "broken"}, "dash: Sales"),
        ("get_dashboard", {"dashboard_id": "d99"}, "dash d99"),
        ("get_chart", {"name": "Trend"}, "chart: Trend"),
        ("get_chart", {"chart_id": "c7"}, "chart c7"),
        ("get_chart_data", {"row_count": 4}, "4 rows"),
        ("get_chart_data", {"rows": [1, 2], "column_names": ["a", "b"]}, "2r × 2c"),
        ("create_dashboard", {"title": "Sales"}, "created: Sales"),
        ("create_dashboard", {"dashboard_id": "d1"}, "created: d1"),
        ("update_dashboard", {"title": "X"}, "updated: X"),
        ("update_dashboard", {"dashboard_id": "d2"}, "updated: d2"),
        ("delete_dashboard", {"deleted": False, "dashboard_id": "d3"}, "not deleted: d3"),
        ("delete_dashboard", {"deleted": True}, "deleted dashboard"),
        ("create_chart", {"name": "T"}, "created: T"),
        ("create_chart", {"chart_id": "c"}, "created: c"),
        ("update_chart", {"chart_id": "c1"}, "updated: c1"),
        ("add_chart_to_dashboard", {"chart_id": "c", "dashboard_id": "d"}, "chart c→dash d"),
        ("delete_chart", {"chart_id": "c5"}, "deleted: c5"),
        ("delete_chart", {"deleted": True}, "deleted chart"),
        ("create_dataset", {"name": "ds"}, "created: ds"),
        ("create_dataset", {"dataset_id": "7"}, "created: 7"),
        ("delete_dataset", {"dataset_id": "9"}, "deleted: 9"),
        ("delete_dataset", {"deleted": True}, "deleted dataset"),
        ("write_query", {"rows_written": 5}, "+5 rows"),
        ("list_bi_databases", [{"id": 1}, {"id": 2}], "2 BI dbs"),
        # Database fallbacks
        ("read_query", [1, 2, 3], "3 rows"),
        ("describe_table", {"schema": [{"name": "id"}, {"name": "v"}]}, "2 cols"),
        ("list_tables", [{"name": "orders"}], "1 table"),
        ("list_databases", ["mydb"], "1 db"),
        # Semantic fallbacks
        ("validate_semantic", {"valid": False, "issues": []}, "invalid"),
        # Records written before results became text
        ("query_metrics", {"columns": ["a", "b"]}, "2 cols"),
        ("query_metrics", {"data": {"original_rows": 7}}, "7 rows"),
        ("query_metrics", {"columns": ["a", "b", "c"], "data": {"original_rows": 12}}, "12r × 3c"),
        ("select_records", "result_id: select_records:1\nrows: 2\n\nid\n1\n2", "2r × 1c"),
        # Generation fallbacks
        ("check_semantic_object_exists", {"exists": True}, "object exists"),
        ("check_semantic_model_exists", {"exists": True}, "table exists"),
        ("check_semantic_model_exists", {"exists": False}, "table not found"),
        ("publish_metrics", {"metric_file": "m.yml"}, "metric generated"),
        (
            "profile_semantic_model_evidence",
            {"data_profiled": False, "tables": {"orders": {}}},
            "1 table profiled",
        ),
        # Scheduler fallbacks
        ("submit_sql_job", {"job_id": "j"}, "+job j"),
        ("submit_sparksql_job", {"job_id": "j2"}, "+spark j2"),
        ("trigger_scheduler_job", {"job_id": "j3"}, "trig j3"),
        ("get_scheduler_job", {"job_id": "j4"}, "job j4"),
        ("get_run_log", {"run_id": "r2"}, "log: r2"),
        # Context search fallbacks
        ("get_metrics", [{"name": "a"}, {"name": "b"}], "2 metrics"),
        ("get_reference_sql", [{"name": "s"}], "1 SQL"),
        # Reference template fallback
        ("execute_reference_template", {"template_name": "x"}, 'executed "x"'),
        # Filesystem fallbacks (exempt from clip)
        ("read_file", "single line no newline", "read 1 line"),
        ("write_file", "Some other format", "Some other format"),
        ("edit_file", "Some other edit msg", "Some other edit msg"),
        ("grep", {"matches": [{"f": "a"}, {"f": "b"}], "truncated": True}, "2 matches (truncated)"),
        # Plan fallbacks
        ("todo_list", {"items": [], "total": 0, "completed": 0}, "0/0 todos"),
        ("todo_update", {"updated_item": {"status": "pending"}}, "todo: pending"),
        # Skill / ask user fallbacks
        ("validate_skill", {"warnings": 1}, "skill valid (1 war…"),
        ("ask_user", "free-text answer", '"free-text answer"'),
        ("ask_user", {"answer": "yes"}, '"yes"'),
        # Sub-agent task fallbacks
        ("task", {"sql_file_path": "/tmp/q.sql"}, "SQL file generated"),
        ("task", {"semantic_models": ["a.yml", "b.yml"]}, "2 semantic models"),
        ("task", {"sql_summary_file": "x"}, "SQL summary saved"),
        ("task", {"report_slug": "sales"}, "report ready"),
        ("task", {"skill_path": "/tmp", "skill_name": "x"}, 'skill "x" generated'),
        ("task", {"scheduler_result": {}}, "scheduler updated"),
        ("task", {"items_saved": 3}, "feedback saved"),
        # Platform docs fallbacks
        ("list_document_nav", {"total_docs": 5}, "5 docs"),
        ("get_document", {"chunks": [1, 2, 3]}, "3 chunks"),
        ("search_document", {"docs": [1]}, "1 doc match"),
        # Canonical web_search schema (query/results keys) → labelled summary.
        (
            "web_search",
            {"query": "q", "result_count": 1, "results": [{"title": "T", "url": "https://u", "snippet": "s"}]},
            "1 web result: T",
        ),
        # web_search / web_fetch legacy fallbacks (bare list / docs shape, no
        # canonical query/results keys).
        ("web_search", [1, 2, 3], "3 web results"),
        ("web_search", {"docs": [1, 2]}, "2 web results"),
        # Canonical web_fetch schema → "<label> (N chars)" (web tools bypass the
        # 19-char clip, like filesystem tools).
        ("web_fetch", {"content": "abcde"}, "fetched (5 chars)"),
        ("web_fetch", {"content": "abcde", "truncated": True}, "fetched (5 chars) (truncated)"),
    ],
)
def test_per_tool_fallback_branches(tool: str, payload: Any, expected: str):
    out = TOOL_SUMMARY_REGISTRY.summarize_dict({"success": 1, "result": payload}, tool)
    assert out == expected, f"tool={tool!r}, payload={payload!r}, got={out!r}"


# ── Length contract: every non-fs summary must be ≤ 19 characters ───────


_LENGTH_CONTRACT_SAMPLES: list[tuple[str, Any]] = [
    # database
    ("read_query", {"original_rows": 1234567, "column_count": 9999}),
    ("query", {"original_rows": 1234567}),
    ("execute_write", {"row_count": 9999999}),
    ("execute_ddl", {"message": "ok"}),
    ("describe_table", {"columns": [{"name": str(i)} for i in range(99)]}),
    ("list_tables", [{"name": str(i)} for i in range(50)]),
    ("table_overview", [{"name": str(i)} for i in range(50)]),
    ("list_databases", [str(i) for i in range(99)]),
    ("list_schemas", [str(i) for i in range(99)]),
    (
        "search_table",
        {"metadata": [{"name": str(i), "sample_rows": [{} for _ in range(50)]} for i in range(20)]},
    ),
    ("transfer_query_result", {"row_count": 99999, "target_table": "very_long_target_table_name"}),
    # bi
    ("list_dashboards", {"items": [{"title": "x"} for _ in range(99)], "total": 999, "has_more": True}),
    ("get_dashboard", {"title": "Very Long Dashboard Title Here", "charts": [1, 2, 3]}),
    ("list_charts", {"items": [{"name": "x"} for _ in range(99)]}),
    ("get_chart", {"name": "Very Long Chart Name Here", "chart_type": "line"}),
    ("get_chart_data", {"row_count": 99999, "column_names": ["x"] * 99}),
    ("list_datasets", {"items": [{"name": "x"} for _ in range(50)]}),
    ("create_dashboard", {"title": "Very Long Dashboard Title", "dashboard_id": "12345"}),
    ("update_dashboard", {"title": "Very Long Dashboard Title"}),
    ("delete_dashboard", {"deleted": True, "dashboard_id": "12345", "title": "VeryLongTitle"}),
    ("create_chart", {"name": "Very Long Chart Name", "dashboard_id": "42"}),
    ("update_chart", {"name": "Very Long Chart Name"}),
    ("add_chart_to_dashboard", {"chart_id": "very_long_chart_id", "dashboard_id": "very_long_dash_id"}),
    ("delete_chart", {"chart_id": "very_long_chart_id_here", "name": "Very Long Chart Name"}),
    ("create_dataset", {"name": "very_long_dataset_name_here"}),
    ("list_bi_databases", [{"id": i} for i in range(99)]),
    ("delete_dataset", {"dataset_id": "very_long_dataset_id"}),
    ("write_query", {"rows_written": 99999, "table_name": "schema.very_long_table"}),
    # semantic
    ("list_metrics", {"items": [{"name": "m"} for _ in range(50)], "total": 9999, "has_more": True}),
    ("get_metric", {"name": "m", "dimensions": [{"name": "d"} for _ in range(50)]}),
    ("query_metrics", "rows: 99999\n\n" + ",".join(["x"] * 50)),
    ("validate_semantic", {"valid": False, "issues": list(range(999))}),
    ("search_metrics", [{}] * 99),
    ("search_reference_sql", [{}] * 99),
    ("search_semantic_objects", [{}] * 99),
    # generation
    ("check_semantic_object_exists", {"exists": True, "kind": "long_kind_name"}),
    ("check_semantic_model_exists", {"exists": False}),
    ("publish_semantic_model", {"semantic_model_files": ["a"] * 99}),
    ("publish_metrics", {"sync": {"success": True}}),
    ("generate_sql_summary_id", "very_long_summary_id_12345"),
    ("profile_semantic_model_evidence", {"data_profiled": True, "tables": {str(i): {} for i in range(99)}}),
    # scheduler
    ("submit_sql_job", {"job_id": "very_long_job_id_here"}),
    ("submit_sparksql_job", {"job_id": "very_long_spark_id_here"}),
    ("trigger_scheduler_job", {"job_id": "long_job", "run_id": "long_run"}),
    ("get_scheduler_job", {"found": True, "job_id": "j", "job_name": "long_name", "status": "running"}),
    ("get_scheduler_job", {"found": False, "job_id": "very_long_job_id"}),
    ("list_scheduler_jobs", {"items": [{}] * 99, "total": 9999, "has_more": True}),
    ("pause_job", {"job_id": "very_long_job_id_here"}),
    ("resume_job", {"job_id": "very_long_job_id_here"}),
    ("delete_job", {"job_id": "very_long_job_id_here"}),
    ("delete_scheduler_job", {"job_id": "very_long_job_id_here"}),
    ("update_job", {"job_id": "very_long_job_id_here"}),
    ("list_job_runs", {"items": [{}] * 99}),
    ("get_run_log", {"run_id": "very_long_run_id", "log": "line\n" * 999}),
    ("list_scheduler_connections", {"total": 99999}),
    # context search
    ("list_subject_tree", {"a": {"metrics": ["m"] * 999}}),
    ("get_metrics", {"name": "very_long_metric_name_here"}),
    ("get_reference_sql", {"name": "very_long_sql_name_here"}),
    # reference templates
    ("search_reference_template", [{}] * 99),
    ("get_reference_template", {"name": "very_long_template_name_here"}),
    ("render_reference_template", {"template_name": "very_long_template_name"}),
    ("execute_reference_template", {"template_name": "very_long", "query_result": {"original_rows": 9999}}),
    # plan / todo
    ("todo_read", {"lists": [{"items": [{"status": "completed"}] * 99}]}),
    ("todo_write", {"todo_list": {"items": list(range(999))}}),
    ("todo_update", {"updated_item": {"content": "Very long todo content here", "status": "completed"}}),
    # date / session
    ("parse_temporal_expressions", {"extracted_dates": list(range(99))}),
    ("get_current_date", {"current_date": "2026-04-25"}),
    ("search_skill_usage", {"matches": [{}] * 99}),
    # skill
    ("load_skill", {"metadata": {"name": "very-long-skill-name-here"}}),
    ("validate_skill", {"skill_name": "very_long_skill_name", "warnings": 99}),
    # ask user
    ("ask_user", json.dumps([{"answer": "Very long answer text here"} for _ in range(5)])),
    # task
    ("task", {"semantic_models": [{}] * 999}),
    ("task", {"response": "Very long task response that exceeds the limit"}),
    # docs
    ("list_document_nav", {"platform": "snowflake", "total_docs": 99999}),
    ("get_document", {"platform": "snowflake", "chunk_count": 99999}),
    ("search_document", {"docs": [{}] * 999}),
    # web_search / web_fetch are intentionally exempt (in FS_TOOLS_NO_CLIP) so
    # their result titles / page label stay visible — not part of this contract.
]


@pytest.mark.parametrize("tool, result", _LENGTH_CONTRACT_SAMPLES)
def test_summary_length_contract_under_20(tool: str, result: Any):
    """Every normally clipped tool summary must be at most 19 characters."""
    out = TOOL_SUMMARY_REGISTRY.summarize_dict({"success": 1, "result": result}, tool)
    assert tool not in SUMMARY_TOOLS_NO_CLIP, "unclipped tools are not part of this contract"
    assert len(out) <= SUMMARY_TEXT_MAX_CHARS, f"{tool}: {out!r} ({len(out)} chars)"


def test_failure_summary_length_contract():
    """Failure path is also clipped to ≤ SUMMARY_TEXT_MAX_CHARS for non-fs tools."""
    out = TOOL_SUMMARY_REGISTRY.summarize_dict({"success": 0, "error": "x" * 200}, "read_query")
    assert len(out) <= SUMMARY_TEXT_MAX_CHARS


def test_filesystem_tools_bypass_clip():
    """Filesystem tools return long output verbatim — they're exempt by design."""
    out = TOOL_SUMMARY_REGISTRY.summarize_dict(
        {"success": 1, "result": "File written successfully: /very/long/absolute/path/to/file.txt"},
        "write_file",
    )
    assert len(out) > SUMMARY_TEXT_MAX_CHARS
    assert out.startswith("wrote /")


def test_summarize_dict_passes_non_dict_to_generic():
    assert TOOL_SUMMARY_REGISTRY.summarize_dict([1, 2], "any") == "2 items"


def test_summarize_dict_none_returns_sentinel():
    assert TOOL_SUMMARY_REGISTRY.summarize_dict(None, "any") == "Empty result"


def test_summarize_content_int_and_bool():
    assert TOOL_SUMMARY_REGISTRY.summarize_content("true", "x") == "OK"
    assert TOOL_SUMMARY_REGISTRY.summarize_content("false", "x") == "Failed"
    assert TOOL_SUMMARY_REGISTRY.summarize_content("7", "x") == "7 rows"


def test_registry_register_and_has():
    local = ToolSummaryRegistry()
    assert local.has("foo") is False
    local.register("foo", lambda r: "custom")
    assert local.has("foo") is True
    assert local.summarize_dict({"success": 1, "result": {"x": 1}}, "foo") == "custom"
