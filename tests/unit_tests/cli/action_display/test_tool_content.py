# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Unit tests for datus/cli/action_display/tool_content.py."""

import json
import uuid
from datetime import datetime, timedelta

import pytest

from datus.cli.action_display.tool_content import (
    ToolCallContent,
    ToolCallContentBuilder,
    _build_ask_user,
    _build_attribution,
    _build_bash,
    _build_check_exists,
    _build_describe_table,
    _build_doc_search_result,
    _build_generate_sql_summary_id,
    _build_get_detail,
    _build_get_document,
    _build_get_metric,
    _build_get_metrics,
    _build_get_reference_sql,
    _build_glob,
    _build_grep,
    _build_list_databases,
    _build_list_document_nav,
    _build_list_metrics_semantic,
    _build_list_schemas,
    _build_list_subject_tree,
    _build_list_tables,
    _build_load_skill,
    _build_parse_dates,
    _build_profile_semantic_model_evidence,
    _build_publish_metrics,
    _build_publish_semantic_model,
    _build_query_metrics,
    _build_read_file,
    _build_read_query,
    _build_search_documents,
    _build_search_metrics,
    _build_search_reference_sql,
    _build_search_semantic_objects,
    _build_search_table,
    _build_simple_action,
    _build_simple_list,
    _build_todo_list,
    _build_todo_read,
    _build_todo_update,
    _build_todo_write,
    _build_validate_semantic,
    _build_web_fetch,
    _build_web_search,
    _build_write_file,
    _format_csv_preview,
    _format_describe_table_output_verbose,
    _format_read_query_output_verbose,
    _format_result_only_markup,
    _format_value_markup,
    _metric_page_from_text,
    calc_duration,
    extract_args,
    format_generic_preview,
    format_output_verbose,
    format_review_line,
    make_base_content,
    parse_output_data,
    tool_specific_args_summary,
)
from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus
from datus.schemas.tool_summary import TOOL_SUMMARY_REGISTRY


def _make(
    status=ActionStatus.SUCCESS,
    messages="",
    input_data=None,
    output_data=None,
    start_time=None,
    end_time=None,
) -> ActionHistory:
    return ActionHistory(
        action_id=str(uuid.uuid4()),
        role=ActionRole.TOOL,
        messages=messages,
        action_type="test",
        input=input_data,
        output=output_data,
        status=status,
        start_time=start_time or datetime.now(),
        end_time=end_time,
        depth=0,
    )


# ── ToolCallContent dataclass ──────────────────────────────────────


@pytest.mark.ci
class TestToolCallContent:
    def test_defaults(self):
        tc = ToolCallContent(label="t", status_mark="\u2713", duration_str="")
        assert tc.output_preview == ""
        assert tc.args_lines == []
        assert tc.output_lines == []

    def test_all_fields(self):
        tc = ToolCallContent(
            label="search_table",
            status_mark="\u2713",
            duration_str=" (1.2s)",
            output_preview="\u2713 3 tables",
            args_lines=["query: SELECT 1"],
            output_lines=["success: true"],
        )
        assert tc.duration_str == " (1.2s)"
        assert len(tc.args_lines) == 1


# ── Shared helpers ─────────────────────────────────────────────────


@pytest.mark.ci
class TestSharedHelpers:
    def test_calc_duration_with_times(self):
        now = datetime.now()
        a = _make(start_time=now, end_time=now + timedelta(seconds=2.5))
        assert "2.5s" in calc_duration(a)

    def test_calc_duration_no_end(self):
        assert calc_duration(_make()) == ""

    def test_format_running_duration_seconds(self):
        from datus.cli.action_display.tool_content import format_running_duration

        assert format_running_duration(datetime.now() - timedelta(seconds=3)) == "3s"

    def test_format_running_duration_minutes(self):
        from datus.cli.action_display.tool_content import format_running_duration

        assert format_running_duration(datetime.now() - timedelta(seconds=61)) == "1m1s"

    def test_format_running_duration_none_and_future(self):
        from datus.cli.action_display.tool_content import format_running_duration

        assert format_running_duration(None) == "0s"
        assert format_running_duration(datetime.now() + timedelta(seconds=5)) == "0s"

    def test_extract_args_dict(self):
        a = _make(input_data={"function_name": "f", "arguments": {"a": 1, "b": "x"}})
        lines = extract_args(a)
        assert lines == ["a: 1", "b: x"]

    def test_extract_args_json_string_parsed_to_kv(self):
        """Verify JSON string args are parsed into key: value lines."""
        a = _make(input_data={"function_name": "f", "arguments": '{"table_name": "t1", "database": "db"}'})
        lines = extract_args(a)
        assert lines == ["table_name: t1", "database: db"]

    def test_extract_args_non_json_string(self):
        """Verify non-JSON string args fall back to 'args: ...' format."""
        a = _make(input_data={"function_name": "f", "arguments": "raw"})
        assert extract_args(a) == ["args: raw"]

    def test_extract_args_empty(self):
        assert extract_args(_make(input_data={})) == []

    def test_make_base_content_success(self):
        a = _make(input_data={"function_name": "list_tables"})
        tc = make_base_content(a)
        assert tc.label == "list_tables"
        assert tc.status_mark == "\u2713"

    def test_make_base_content_failed(self):
        a = _make(status=ActionStatus.FAILED, messages="fallback_msg", input_data={})
        tc = make_base_content(a)
        assert tc.label == "fallback_msg"
        assert tc.status_mark == "\u2717"

    def test_parse_output_data_none(self):
        assert parse_output_data(None) is None
        assert parse_output_data("") is None

    def test_parse_output_data_string_json(self):
        assert parse_output_data('{"k": "v"}') == {"k": "v"}

    def test_parse_output_data_string_invalid(self):
        assert parse_output_data("not json") is None

    def test_parse_output_data_non_dict(self):
        assert parse_output_data(42) is None

    def test_parse_output_data_raw_output(self):
        d = parse_output_data({"raw_output": '{"a": 1}'})
        assert d == {"a": 1}

    def test_parse_output_data_raw_output_invalid(self):
        assert parse_output_data({"raw_output": "not json"}) is None

    def test_parse_output_data_raw_output_non_dict(self):
        assert parse_output_data({"raw_output": "[1,2]"}) is None


# ── format_output_verbose ──────────────────────────────────────────


@pytest.mark.ci
class TestFormatOutputVerbose:
    def test_empty(self):
        assert format_output_verbose(None) == []
        assert format_output_verbose("") == []
        assert format_output_verbose({}) == []

    @pytest.mark.parametrize("payload", ['{"k": "v"}', {"raw_output": '{"k": "v"}'}])
    def test_string_json(self, payload):
        assert format_output_verbose(payload) == ["k: v"]

    def test_string_invalid(self):
        assert format_output_verbose("bad") == ["output: bad"]

    def test_non_dict(self):
        assert format_output_verbose(42) == ["output: 42"]
        assert format_output_verbose([1, 2, 3]) == ["output: [1, 2, 3]"]

    def test_raw_output_invalid_string(self):
        lines = format_output_verbose({"raw_output": "bad"})
        assert lines == ["output: bad"]

    def test_raw_output_non_dict_parsed(self):
        lines = format_output_verbose({"raw_output": "[1]"})
        assert lines == ["output: [1]"]

    def test_multiline_value(self):
        lines = format_output_verbose({"raw_output": {"sql": "SELECT\n  col\nFROM t"}}, indent=">>")
        assert lines == [">>sql:", ">>  SELECT", ">>    col", ">>  FROM t"]

    def test_non_dict_inner_data(self):
        assert format_output_verbose({"raw_output": '"just a string"'}) == ["output: just a string"]


# ── format_generic_preview ─────────────────────────────────────────


@pytest.mark.ci
class TestFormatGenericPreview:
    def test_empty(self):
        assert format_generic_preview(None) == ""
        assert format_generic_preview("") == ""

    def test_unparseable(self):
        assert "preview unavailable" in format_generic_preview("not json")

    def test_non_dict(self):
        assert "preview unavailable" in format_generic_preview(42)

    def test_failed_with_error(self):
        r = format_generic_preview({"success": False, "error": "timeout"})
        assert "Failed" in r and "timeout" in r

    def test_failed_long_error(self):
        r = format_generic_preview({"success": False, "error": "x" * 100})
        assert "..." in r

    def test_failed_no_error(self):
        assert "Failed" in format_generic_preview({"success": False})

    def test_list_items(self):
        r = format_generic_preview({"result": [1, 2, 3]})
        assert "3 items" in r

    def test_text_json_array(self):
        r = format_generic_preview({"text": '[{"a":1}]'})
        assert "1 items" in r

    def test_text_plain_short(self):
        assert format_generic_preview({"text": "hello"}, enable_truncation=True) == "hello"

    def test_text_plain_long_truncated(self):
        r = format_generic_preview({"text": "x" * 100}, enable_truncation=True)
        assert r.endswith("...")

    def test_success_fallback(self):
        assert "Success" in format_generic_preview({"success": True})

    def test_completed_fallback(self):
        assert "Completed" in format_generic_preview({"some_key": 1})

    def test_raw_output_unparseable(self):
        r = format_generic_preview({"raw_output": "bad"})
        assert "preview unavailable" in r


# ── Per-tool builders ──────────────────────────────────────────────


@pytest.mark.ci
class TestBuildListTables:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "list_tables"},
            output_data={"result": [1, 2]},
        )
        tc = _build_list_tables(a, verbose=False)
        assert "2 tables" in tc.compact_result

    def test_verbose(self):
        a = _make(
            input_data={"function_name": "list_tables", "arguments": {"db": "main"}},
            output_data={"raw_output": '{"success": 1, "result": [{"type": "table", "name": "t1"}]}'},
        )
        tc = _build_list_tables(a, verbose=True)
        assert len(tc.args_lines) == 1
        assert tc.output_lines == ["[bold]type[/bold]: table, [bold]name[/bold]: t1"]
        # Should not contain success/error metadata
        assert not any("success" in line.lower() for line in tc.output_lines)
        assert tc.output_preview == ""

    def test_native_page(self):
        a = _make(
            input_data={"function_name": "list_tables"},
            output_data={
                "success": 1,
                "result": {"items": [{"qualified_name": "orders"}], "total": 2000, "has_more": True},
            },
        )
        assert _build_list_tables(a, verbose=False).compact_result == "1/2000 table+"

    def test_no_items(self):
        a = _make(input_data={"function_name": "list_tables"}, output_data={"some": "data"})
        tc = _build_list_tables(a, verbose=False)
        assert tc.output_preview == ""


@pytest.mark.ci
class TestBuildDescribeTable:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "describe_table"},
            output_data={"result": ["c1", "c2", "c3"]},
        )
        tc = _build_describe_table(a, verbose=False)
        assert "3 columns" in tc.compact_result


@pytest.mark.ci
class TestBuildReadQuery:
    def test_compact_original_rows(self):
        a = _make(
            input_data={"function_name": "read_query"},
            output_data={"original_rows": 42},
        )
        tc = _build_read_query(a, verbose=False)
        assert "42 rows" in tc.compact_result

    def test_compact_list_fallback(self):
        a = _make(
            input_data={"function_name": "read_query"},
            output_data={"result": [1, 2]},
        )
        tc = _build_read_query(a, verbose=False)
        assert "2 items" in tc.compact_result

    def test_compact_no_data(self):
        a = _make(input_data={"function_name": "read_query"}, output_data={"k": "v"})
        tc = _build_read_query(a, verbose=False)
        assert tc.output_preview == ""

    def test_compact_infers_cols_from_compressed_data(self):
        """When column_count is absent, infer column count from the first CSV header row."""
        a = _make(
            input_data={"function_name": "read_query"},
            output_data={
                "raw_output": (
                    '{"success": 1, "result": {"original_rows": 7, '
                    '"compressed_data": "id,name,created_at\\n1,a,2024\\n2,b,2025"}}'
                )
            },
        )
        tc = _build_read_query(a, verbose=False)
        assert tc.compact_result == "7 \u00d7 3 result"


@pytest.mark.ci
class TestBuildSearchTable:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "search_table"},
            output_data={
                "metadata": [
                    {"table_name": "orders", "sample_rows": [{"id": 1}]},
                    {"table_name": "customers"},
                ]
            },
        )
        tc = _build_search_table(a, verbose=False)
        assert "2 tables" in tc.compact_result
        assert "1 sample row" in tc.compact_result

    def test_compact_with_func_tool_envelope_and_inline_sample_rows(self):
        a = _make(
            input_data={"function_name": "search_table"},
            output_data={
                "raw_output": {
                    "success": 1,
                    "error": None,
                    "result": {
                        "metadata": [
                            {"table_name": "orders", "sample_rows": [{"id": 1}, {"id": 2}]},
                            {"table_name": "customers", "sample_rows": [{"id": 3}]},
                        ]
                    },
                }
            },
        )
        tc = _build_search_table(a, verbose=False)
        assert tc.compact_result == "2 tables and 3 sample rows"

    def test_compact_no_data(self):
        a = _make(input_data={"function_name": "search_table"})
        tc = _build_search_table(a, verbose=False)
        assert tc.output_preview == ""


@pytest.mark.ci
class TestBuildSearchGeneric:
    """Test search_metrics, search_reference_sql, search_documents."""

    @pytest.mark.parametrize(
        "fn, builder, unit",
        [
            ("search_metrics", _build_search_metrics, "metrics"),
            ("search_reference_sql", _build_search_reference_sql, "reference SQLs"),
            ("search_documents", _build_search_documents, "documents"),
        ],
    )
    def test_compact_with_items(self, fn, builder, unit):
        a = _make(input_data={"function_name": fn}, output_data={"result": [1, 2, 3]})
        tc = builder(a, verbose=False)
        assert f"3 {unit}" in tc.compact_result

    @pytest.mark.parametrize(
        "fn, builder",
        [
            ("search_metrics", _build_search_metrics),
            ("search_documents", _build_search_documents),
        ],
    )
    def test_compact_no_items(self, fn, builder):
        a = _make(input_data={"function_name": fn}, output_data={"k": "v"})
        tc = builder(a, verbose=False)
        # Shape-aware: "0 <noun(s)> matched" so a stray "0 " elsewhere won't pass.
        assert tc.compact_result.startswith("0 ")
        assert tc.compact_result.endswith(" matched")


# ── Builder class ──────────────────────────────────────────────────


@pytest.mark.ci
class TestToolCallContentBuilderDefault:
    """Test the default (unregistered) build path."""

    def test_compact_success(self):
        now = datetime.now()
        a = _make(
            input_data={"function_name": "unknown_tool"},
            output_data={"success": True},
            start_time=now,
            end_time=now + timedelta(seconds=1),
        )
        builder = ToolCallContentBuilder()
        tc = builder.build(a, verbose=False)
        assert tc.label == "unknown_tool"
        assert "Success" in tc.compact_result
        assert "1.0s" in tc.duration_str

    def test_compact_failed_no_preview(self):
        a = _make(
            status=ActionStatus.FAILED,
            input_data={"function_name": "unknown"},
            output_data={"error": "boom"},
        )
        tc = ToolCallContentBuilder().build(a, verbose=False)
        assert tc.output_preview == ""

    def test_verbose(self):
        a = _make(
            input_data={"function_name": "f", "arguments": {"sql": "SELECT 1"}},
            output_data={"raw_output": '{"ok": true}'},
        )
        tc = ToolCallContentBuilder().build(a, verbose=True)
        # SQL key produces header line + value line (2 lines)
        assert len(tc.args_lines) >= 1
        assert any("sql" in line for line in tc.args_lines)
        assert any("SELECT 1" in line for line in tc.args_lines)
        assert tc.output_lines == ["[bold]ok[/bold]: True"]
        assert tc.output_preview == ""


@pytest.mark.ci
class TestToolCallContentBuilderRegistry:
    def test_builtin_registered(self):
        """Built-in tools are auto-registered."""
        builder = ToolCallContentBuilder()
        assert "list_tables" in builder._registry
        assert "search_table" in builder._registry

    def test_custom_builder_called(self):
        def custom(action, verbose):
            return ToolCallContent(label="custom", status_mark="*", duration_str="")

        builder = ToolCallContentBuilder()
        builder.register("my_tool", custom)
        a = _make(input_data={"function_name": "my_tool"})
        tc = builder.build(a, verbose=False)
        assert tc.label == "custom"

    def test_unregistered_uses_default(self):
        a = _make(input_data={"function_name": "brand_new_tool"}, output_data={"success": True})
        tc = ToolCallContentBuilder().build(a, verbose=False)
        assert tc.label == "brand_new_tool"
        assert "Success" in tc.compact_result

    def test_override_builtin(self):
        """Can override a built-in registration."""
        builder = ToolCallContentBuilder()
        builder.register(
            "list_tables", lambda a, v: ToolCallContent(label="overridden", status_mark="", duration_str="")
        )
        a = _make(input_data={"function_name": "list_tables"})
        tc = builder.build(a, verbose=False)
        assert tc.label == "overridden"

    def test_builtin_dispatches_correctly(self):
        """list_tables dispatched to _build_list_tables producing table count."""
        a = _make(input_data={"function_name": "list_tables"}, output_data={"result": [1, 2]})
        tc = ToolCallContentBuilder().build(a, verbose=False)
        assert "2 tables" in tc.compact_result


# ── Parity: main/sub produce same content ──────────────────────────


@pytest.mark.ci
class TestMainSubParity:
    def test_same_content_compact(self):
        from datus.cli.action_display.renderers import ActionContentGenerator

        cg = ActionContentGenerator(enable_truncation=True)
        now = datetime.now()
        a = _make(
            input_data={"function_name": "list_tables"},
            output_data={"result": [1, 2, 3]},
            start_time=now,
            end_time=now + timedelta(seconds=1),
        )
        tc1 = cg.tool_content_builder.build(a, verbose=False)
        tc2 = cg.tool_content_builder.build(a, verbose=False)
        assert tc1.label == tc2.label
        assert tc1.output_preview == tc2.output_preview

    def test_same_content_verbose(self):
        from datus.cli.action_display.renderers import ActionContentGenerator

        cg = ActionContentGenerator(enable_truncation=True)
        now = datetime.now()
        a = _make(
            input_data={"function_name": "read_query", "arguments": {"sql": "SELECT 1"}},
            output_data={"raw_output": '{"success": true}'},
            start_time=now,
            end_time=now + timedelta(seconds=0.3),
        )
        tc1 = cg.tool_content_builder.build(a, verbose=True)
        tc2 = cg.tool_content_builder.build(a, verbose=True)
        assert tc1.args_lines == tc2.args_lines
        assert tc1.output_lines == tc2.output_lines


# ── _format_csv_preview ───────────────────────────────────────────


@pytest.mark.ci
class TestFormatCsvPreview:
    """Tests for _format_csv_preview: CSV text -> readable table."""

    def test_simple_csv_produces_header_separator_and_data(self):
        """Verify basic CSV renders with header, separator, and data rows."""
        csv = "name,age\nAlice,30\nBob,25"
        lines = _format_csv_preview(csv)
        assert lines[0] == "data:"
        assert "name" in lines[1]
        assert "age" in lines[1]
        # tabulate uses "---" separator
        assert "---" in lines[2]
        assert "Alice" in lines[3]
        assert "Bob" in lines[4]

    def test_placeholder_rows_rendered_as_ellipsis(self):
        """Verify '...' placeholder rows are rendered as ellipsis."""
        csv = "a,b\n1,2\n...,...\n3,4"
        lines = _format_csv_preview(csv)
        assert any("..." in line and "1" not in line and "3" not in line for line in lines[3:])

    def test_placeholder_at_start_is_skipped(self):
        """Verify placeholder rows before any data row are skipped."""
        csv = "a,b\n...,...\n1,2"
        lines = _format_csv_preview(csv)
        assert any("1" in line for line in lines)
        # Only one data row (placeholder at start skipped)
        data_lines = [
            line
            for line in lines
            if line.strip()
            and not line.strip().startswith("---")
            and "data:" not in line
            and "a" not in line.split()[0]
            if len(line.split()) > 0
        ]
        assert len(data_lines) >= 1

    def test_max_rows_truncation(self):
        """Verify large datasets show truncation message."""
        rows = ["col"] + [str(i) for i in range(20)]
        csv = "\n".join(rows)
        lines = _format_csv_preview(csv, max_rows=5)
        assert any("20 rows total" in line for line in lines)

    def test_max_cols_truncation(self):
        """Verify wide datasets show column truncation message."""
        header = ",".join([f"c{i}" for i in range(12)])
        data = ",".join(["v"] * 12)
        csv = f"{header}\n{data}"
        lines = _format_csv_preview(csv)
        assert any("more columns not shown" in line for line in lines)

    def test_column_value_truncation(self):
        """Verify long column values are truncated with '...'."""
        long_val = "x" * 50
        csv = f"col\n{long_val}"
        lines = _format_csv_preview(csv, max_col_width=10)
        assert any("..." in line for line in lines[2:])

    def test_empty_csv_returns_empty(self):
        """Verify empty input returns empty list."""
        assert _format_csv_preview("") == []

    def test_header_only_csv(self):
        """Verify CSV with only header (no data) renders correctly."""
        lines = _format_csv_preview("a,b,c")
        assert lines[0] == "data:"
        assert "a" in lines[1]


# ── _format_read_query_output_verbose ─────────────────────────────


@pytest.mark.ci
class TestFormatReadQueryOutputVerbose:
    """Tests for structured read_query verbose output."""

    def test_shows_only_data_preview(self):
        """Verify read_query verbose only shows CSV data preview."""
        output = {
            "raw_output": '{"success": 1, "error": null, "result": '
            '{"original_rows": 3, "original_columns": ["id", "name"], '
            '"compressed_data": "index,id,name\\n0,1,Alice\\n1,2,Bob\\n2,3,Carol", '
            '"removed_columns": ["age"], "compression_type": "columns"}}'
        }
        lines = _format_read_query_output_verbose(output)
        assert lines[0] == "data:"
        assert any("Alice" in line for line in lines)
        # Should NOT contain metadata lines
        assert not any("success:" in line for line in lines)
        assert not any("rows:" in line for line in lines)
        assert not any("columns:" in line for line in lines)
        assert not any("removed_columns:" in line for line in lines)

    def test_error_in_output(self):
        """Verify error message is shown when present."""
        output = {"raw_output": '{"success": 0, "error": "table not found", "result": null}'}
        lines = _format_read_query_output_verbose(output)
        assert lines == ["error: table not found"]

    def test_non_dict_result_fallback(self):
        """Verify non-dict result is shown as raw string."""
        output = {"raw_output": '{"success": 1, "result": "some text result"}'}
        lines = _format_read_query_output_verbose(output)
        assert lines == ["result: some text result"]

    def test_unparseable_falls_back_to_generic(self):
        """Verify unparseable output falls back to format_output_verbose."""
        lines = _format_read_query_output_verbose("not json")
        assert lines == ["output: not json"]


# ── _format_describe_table_output_verbose ─────────────────────────


@pytest.mark.ci
class TestFormatDescribeTableOutputVerbose:
    """Tests for structured describe_table verbose output."""

    def test_columns_displayed_with_alignment(self):
        """Verify columns are formatted with name, type, and comment aligned."""
        output = {
            "raw_output": '{"success": 1, "result": {"columns": ['
            '{"name": "id", "type": "int", "comment": "primary key"},'
            '{"name": "username", "type": "varchar(100)", "comment": "user name"}'
            "]}}"
        }
        lines = _format_describe_table_output_verbose(output)
        assert "success: 1" in lines[0]
        assert "columns (2):" in lines[1]
        # Check alignment: longer name 'username' should pad 'id'
        id_line = lines[2]
        username_line = lines[3]
        assert "id" in id_line
        assert "int" in id_line
        assert "primary key" in id_line
        assert "username" in username_line
        assert "varchar(100)" in username_line

    def test_column_without_comment(self):
        """Verify columns without comment are displayed without trailing spaces issue."""
        output = {
            "raw_output": '{"success": 1, "result": {"columns": [{"name": "col1", "type": "int", "comment": ""}]}}'
        }
        lines = _format_describe_table_output_verbose(output)
        assert "columns (1):" in lines[1]
        col_line = lines[2]
        assert "col1" in col_line
        assert "int" in col_line

    def test_non_dict_columns_fallback(self):
        """Verify non-dict column entries are rendered as raw strings."""
        output = {"raw_output": '{"success": 1, "result": {"columns": ["col1", "col2"]}}'}
        lines = _format_describe_table_output_verbose(output)
        assert any("col1" in line for line in lines)
        assert any("col2" in line for line in lines)

    def test_result_without_columns_key(self):
        """Verify result without 'columns' key falls back to key-value pairs."""
        output = {"raw_output": '{"success": 1, "result": {"table_name": "t1", "row_count": 100}}'}
        lines = _format_describe_table_output_verbose(output)
        assert any("table_name: t1" in line for line in lines)
        assert any("row_count: 100" in line for line in lines)

    def test_non_dict_result_fallback(self):
        """Verify non-dict result returns only success line."""
        output = {"raw_output": '{"success": 1, "result": "some string"}'}
        lines = _format_describe_table_output_verbose(output)
        assert lines == ["success: 1"]

    def test_error_shown(self):
        """Verify error message is included in output."""
        output = {"raw_output": '{"success": 0, "error": "access denied", "result": null}'}
        lines = _format_describe_table_output_verbose(output)
        assert any("error: access denied" in line for line in lines)


# ── _build_write_file ─────────────────────────────────────────────


@pytest.mark.ci
class TestBuildWriteFile:
    """Tests for the write_file builder function."""

    def test_compact_success_with_result_message(self):
        """Verify compact mode shows 'File written' on success result string."""
        a = _make(
            input_data={"function_name": "write_file"},
            output_data={"raw_output": '{"success": 1, "result": "File written successfully: /tmp/f.sql"}'},
        )
        tc = _build_write_file(a, verbose=False)
        assert "File written" in tc.compact_result

    def test_compact_success_with_success_flag(self):
        """Verify compact mode shows 'File written' when success flag is true."""
        a = _make(
            input_data={"function_name": "write_file"},
            output_data={"raw_output": '{"success": 1, "result": {"path": "/tmp/f.sql"}}'},
        )
        tc = _build_write_file(a, verbose=False)
        assert "File written" in tc.compact_result

    def test_compact_no_data(self):
        """Verify compact mode with no output produces empty preview."""
        a = _make(input_data={"function_name": "write_file"})
        tc = _build_write_file(a, verbose=False)
        assert tc.output_preview == ""

    def test_verbose_truncates_long_content(self):
        """Verify verbose mode truncates content with more than 5 lines."""
        long_content = "\n".join([f"line {i}" for i in range(10)])
        a = _make(
            input_data={
                "function_name": "write_file",
                "arguments": {"path": "/tmp/test.sql", "content": long_content, "file_type": "sql"},
            },
            output_data={"raw_output": '{"success": 1}'},
        )
        tc = _build_write_file(a, verbose=True)
        assert any("/tmp/test.sql" in line for line in tc.args_lines)
        assert any("file_type" in line and "sql" in line for line in tc.args_lines)
        assert any("content" in line and "10 lines" in line for line in tc.args_lines)
        assert any("5 more lines" in line for line in tc.args_lines)

    def test_verbose_short_content_shown_fully(self):
        """Verify verbose mode shows short content fully without truncation."""
        content = "SELECT 1;\nSELECT 2;"
        a = _make(
            input_data={
                "function_name": "write_file",
                "arguments": {"path": "/tmp/q.sql", "content": content},
            },
            output_data={"raw_output": '{"success": 1}'},
        )
        tc = _build_write_file(a, verbose=True)
        assert any("content" in line for line in tc.args_lines)
        assert any("SELECT 1;" in line for line in tc.args_lines)
        assert any("SELECT 2;" in line for line in tc.args_lines)

    def test_verbose_no_arguments(self):
        """Verify verbose mode handles missing arguments gracefully."""
        a = _make(input_data={"function_name": "write_file"})
        tc = _build_write_file(a, verbose=True)
        assert tc.args_lines == []

    def test_compact_soft_failure_flips_mark_and_shows_error(self):
        """FuncToolResult(success=0) with no raised exception (status SUCCESS)
        must still render ✗ and surface the error, not a fabricated
        'wrote N lines' from the input content."""
        a = _make(
            status=ActionStatus.SUCCESS,
            input_data={
                "function_name": "write_file",
                "arguments": {"path": "infra/x.sh", "content": "#!/bin/sh\necho hi"},
            },
            output_data={"raw_output": '{"success": 0, "error": "File type not allowed: infra/x.sh"}'},
        )
        tc = _build_write_file(a, verbose=False)
        assert tc.status_mark == "✗"
        assert tc.compact_result == "File type not allowed: infra/x.sh"
        assert "wrote" not in tc.compact_result

    def test_compact_error_only_payload_flips_mark(self):
        """An error-only payload (no success field) is also a failure."""
        a = _make(
            input_data={
                "function_name": "write_file",
                "arguments": {"path": "x.sql", "content": "SELECT 1"},
            },
            output_data={"raw_output": '{"error": "Permission denied: x.sql"}'},
        )
        tc = _build_write_file(a, verbose=False)
        assert tc.status_mark == "✗"
        assert tc.compact_result == "Permission denied: x.sql"

    def test_compact_failed_status_shows_error(self):
        """When the backend already marked the action FAILED, the compact line
        reflects the failure rather than fabricating a write count."""
        a = _make(
            status=ActionStatus.FAILED,
            input_data={
                "function_name": "write_file",
                "arguments": {"path": "x.sql", "content": "SELECT 1"},
            },
            output_data={"raw_output": '{"success": 0, "error": "disk full"}'},
        )
        tc = _build_write_file(a, verbose=False)
        assert tc.status_mark == "✗"
        assert "wrote" not in (tc.compact_result or "")


# ── Builder registry: new tools registered ────────────────────────


@pytest.mark.ci
class TestNewToolsRegistered:
    """Verify newly added tools are registered in the builder."""

    def test_write_file_registered(self):
        """Verify write_file is auto-registered."""
        builder = ToolCallContentBuilder()
        assert "write_file" in builder._registry

    def test_write_file_dispatches_correctly(self):
        """Verify write_file dispatched via builder produces correct output."""
        a = _make(
            input_data={"function_name": "write_file"},
            output_data={"raw_output": '{"success": 1, "result": "File written successfully"}'},
        )
        tc = ToolCallContentBuilder().build(a, verbose=False)
        assert "File written" in tc.compact_result


# ── read_query compact: nested original_rows ──────────────────────


@pytest.mark.ci
class TestBuildReadQueryNestedRows:
    """Tests for read_query compact mode with nested original_rows in result."""

    def test_compact_nested_original_rows(self):
        """Verify compact mode finds original_rows inside nested result dict."""
        a = _make(
            input_data={"function_name": "read_query"},
            output_data={"raw_output": '{"success": 1, "result": {"original_rows": 15, "compressed_data": "a\\n1"}}'},
        )
        tc = _build_read_query(a, verbose=False)
        # Column count is inferred from the compressed_data header line.
        assert tc.compact_result == "15 \u00d7 1 result"

    def test_verbose_shows_only_data(self):
        """Verify verbose mode only shows CSV data preview with markup."""
        a = _make(
            input_data={"function_name": "read_query", "arguments": {"sql": "SELECT 1", "database": "db"}},
            output_data={
                "raw_output": '{"success": 1, "result": '
                '{"original_rows": 2, "original_columns": ["id", "val"], '
                '"compressed_data": "index,id,val\\n0,1,a\\n1,2,b", '
                '"removed_columns": [], "compression_type": "none"}}'
            },
        )
        tc = _build_read_query(a, verbose=True)
        assert any("data" in line for line in tc.output_lines)
        assert any("a" in line for line in tc.output_lines)
        assert not any("rows:" in line for line in tc.output_lines)

    def test_describe_table_verbose_structured(self):
        """Verify describe_table verbose uses structured column display with markup."""
        a = _make(
            input_data={"function_name": "describe_table", "arguments": {"table_name": "t1"}},
            output_data={
                "raw_output": '{"success": 1, "result": {"columns": [{"name": "id", "type": "int", "comment": "pk"}]}}'
            },
        )
        tc = _build_describe_table(a, verbose=True)
        assert any("columns" in line and "(1)" in line for line in tc.output_lines)
        assert any("id" in line and "int" in line and "pk" in line for line in tc.output_lines)


# ── _format_result_only_markup ────────────────────────────────────


@pytest.mark.ci
class TestFormatResultOnlyMarkup:
    """Tests for _format_result_only_markup — skips success/error metadata."""

    def test_skips_success_and_null_error(self):
        output = {"raw_output": '{"success": 1, "error": null, "result": [{"name": "t1"}]}'}
        lines = _format_result_only_markup(output)
        assert not any("success" in line.lower() for line in lines)
        assert not any("error" in line.lower() for line in lines)
        assert any("t1" in line for line in lines)

    def test_shows_error_when_present(self):
        output = {"raw_output": '{"success": 0, "error": "access denied", "result": null}'}
        lines = _format_result_only_markup(output)
        assert any("access denied" in line for line in lines)

    def test_dict_result_shows_keys(self):
        output = {"raw_output": '{"success": 1, "result": {"name": "metric1", "description": "test"}}'}
        lines = _format_result_only_markup(output)
        assert any("name" in line and "metric1" in line for line in lines)
        assert any("description" in line and "test" in line for line in lines)

    def test_string_result(self):
        output = {"raw_output": '{"success": 1, "result": "File created"}'}
        lines = _format_result_only_markup(output)
        assert any("File created" in line for line in lines)

    def test_no_result_key_shows_non_metadata(self):
        output = {"raw_output": '{"success": 1, "message": "done"}'}
        lines = _format_result_only_markup(output)
        assert any("message" in line and "done" in line for line in lines)
        assert not any("success" in line.lower() for line in lines)

    def test_unparseable_falls_back(self):
        lines = _format_result_only_markup("not json")
        assert lines == ["output: not json"]


@pytest.mark.ci
class TestFormatValueMarkup:
    """Tests for _format_value_markup helper."""

    def test_list_of_dicts(self):
        lines = _format_value_markup([{"name": "a"}, {"name": "b"}])
        assert len(lines) == 2
        assert any("a" in line for line in lines)

    def test_dict_with_sql(self):
        lines = _format_value_markup({"sql": "SELECT 1"})
        assert any("SELECT 1" in line for line in lines)

    def test_string_value(self):
        lines = _format_value_markup("hello world")
        assert lines == ["hello world"]

    def test_multiline_string(self):
        lines = _format_value_markup("line1\nline2")
        assert len(lines) == 2


# ── Shared builder patterns ───────────────────────────────────────


@pytest.mark.ci
class TestBuildSimpleList:
    """Tests for _build_simple_list shared builder."""

    def test_compact_with_list_result(self):
        a = _make(
            input_data={"function_name": "test"},
            output_data={"raw_output": '{"success": 1, "result": ["a", "b", "c"]}'},
        )
        tc = _build_simple_list(a, verbose=False, unit="items")
        assert "3 items" in tc.compact_result

    def test_compact_no_list(self):
        a = _make(input_data={"function_name": "test"}, output_data={"raw_output": '{"success": 1}'})
        tc = _build_simple_list(a, verbose=False, unit="items")
        assert tc.output_preview == ""

    def test_verbose(self):
        a = _make(
            input_data={"function_name": "test", "arguments": {"x": 1}},
            output_data={"raw_output": '{"success": 1, "result": ["a"]}'},
        )
        tc = _build_simple_list(a, verbose=True, unit="items")
        assert len(tc.args_lines) >= 1
        assert tc.output_lines == ["a"]


@pytest.mark.ci
class TestBuildGetDetail:
    """Tests for _build_get_detail shared builder."""

    def test_compact_with_name(self):
        a = _make(
            input_data={"function_name": "test"},
            output_data={"raw_output": '{"success": 1, "result": {"name": "my_metric", "description": "desc"}}'},
        )
        tc = _build_get_detail(a, verbose=False)
        assert "my_metric" in tc.compact_result

    def test_compact_no_name(self):
        a = _make(
            input_data={"function_name": "test"},
            output_data={"raw_output": '{"success": 1, "result": {"description": "no name"}}'},
        )
        tc = _build_get_detail(a, verbose=False)
        assert "Retrieved" in tc.compact_result


@pytest.mark.ci
class TestBuildSimpleAction:
    """Tests for _build_simple_action shared builder."""

    def test_compact_success(self):
        a = _make(
            input_data={"function_name": "test"},
            output_data={"raw_output": '{"success": 1, "result": "ok"}'},
        )
        tc = _build_simple_action(a, verbose=False, success_label="Done")
        assert "Done" in tc.compact_result

    def test_compact_no_data(self):
        a = _make(input_data={"function_name": "test"})
        tc = _build_simple_action(a, verbose=False, success_label="Done")
        assert tc.output_preview == ""

    def test_compact_func_tool_result_success_zero_flips_icon(self):
        """A FuncToolResult(success=0) payload must flip the icon to ✗ even though
        ``action.status`` is still SUCCESS — the tool call didn't raise, but the
        tool itself reported failure."""
        a = _make(
            input_data={"function_name": "test"},
            output_data={"raw_output": '{"success": 0, "error": "something bad"}'},
        )
        tc = _build_simple_action(a, verbose=False, success_label="Done")
        assert "Done" not in tc.compact_result
        assert "something bad" in tc.compact_result
        assert tc.status_mark == "✗"

    def test_compact_success_zero_without_error_falls_back_to_Failed(self):
        """success=0 without an error string falls back to a generic 'Failed'."""
        a = _make(
            input_data={"function_name": "test"},
            output_data={"raw_output": '{"success": 0}'},
        )
        tc = _build_simple_action(a, verbose=False, success_label="Done")
        assert tc.compact_result == "Failed"
        assert tc.status_mark == "✗"


@pytest.mark.ci
class TestBuildDocSearchResult:
    """Tests for _build_doc_search_result shared builder."""

    def test_compact_with_doc_count(self):
        a = _make(
            input_data={"function_name": "search_document"},
            output_data={"raw_output": '{"success": 1, "result": {"docs": [], "doc_count": 5}}'},
        )
        tc = _build_doc_search_result(a, verbose=False)
        assert "5 docs found" in tc.compact_result

    def test_compact_fallback_list(self):
        a = _make(
            input_data={"function_name": "search_document"},
            output_data={"result": [1, 2]},
        )
        tc = _build_doc_search_result(a, verbose=False)
        assert "2 docs found" in tc.compact_result


# ── Database tools ────────────────────────────────────────────────


@pytest.mark.ci
class TestBuildListDatabases:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "list_databases"},
            output_data={"raw_output": '{"success": 1, "result": ["db1", "db2"]}'},
        )
        tc = _build_list_databases(a, verbose=False)
        assert "2 databases" in tc.compact_result


@pytest.mark.ci
class TestBuildListSchemas:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "list_schemas"},
            output_data={"raw_output": '{"success": 1, "result": ["public", "dbo"]}'},
        )
        tc = _build_list_schemas(a, verbose=False)
        assert "2 schemas" in tc.compact_result


# ── Context search tools ──────────────────────────────────────────


@pytest.mark.ci
class TestBuildListSubjectTree:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "list_subject_tree"},
            output_data={"raw_output": '{"success": 1, "result": {"domain1": {}, "domain2": {}}}'},
        )
        tc = _build_list_subject_tree(a, verbose=False)
        assert "2 domains" in tc.compact_result

    def test_compact_no_result(self):
        a = _make(input_data={"function_name": "list_subject_tree"})
        tc = _build_list_subject_tree(a, verbose=False)
        assert tc.output_preview == ""

    def test_verbose_tree_structure(self):
        import json

        tree = {
            "Game_Analytics": {
                "User_Classification": {
                    "metrics": ["dau", "retention"],
                    "reference_sql": ["top_users"],
                }
            },
            "Sales": {"Revenue": {"metrics": ["gmv"]}},
        }
        a = _make(
            input_data={"function_name": "list_subject_tree"},
            output_data={"raw_output": json.dumps({"success": 1, "result": tree})},
        )
        tc = _build_list_subject_tree(a, verbose=True)
        lines = tc.output_lines
        # Tree connectors present
        assert any("\u251c" in line or "\u2514" in line for line in lines)
        # Domain names
        assert any("Game_Analytics" in line for line in lines)
        assert any("Sales" in line for line in lines)
        # Leaf counts
        assert any("metrics" in line and "2" in line for line in lines)
        assert any("reference_sql" in line and "1" in line for line in lines)


@pytest.mark.ci
class TestBuildGetMetrics:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "get_metrics"},
            output_data={"raw_output": '{"success": 1, "result": {"name": "revenue", "description": "total"}}'},
        )
        tc = _build_get_metrics(a, verbose=False)
        assert "revenue" in tc.compact_result


@pytest.mark.ci
class TestBuildGetReferenceSQL:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "get_reference_sql"},
            output_data={"raw_output": '{"success": 1, "result": {"name": "top_sales", "sql": "SELECT 1"}}'},
        )
        tc = _build_get_reference_sql(a, verbose=False)
        assert "top_sales" in tc.compact_result


@pytest.mark.ci
class TestBuildSearchSemanticObjects:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "search_semantic_objects"},
            output_data={"result": [{"kind": "table", "name": "t1"}, {"kind": "metric", "name": "m1"}]},
        )
        tc = _build_search_semantic_objects(a, verbose=False)
        assert "2 semantic objects" in tc.compact_result


# ── Semantic tools ────────────────────────────────────────────────


@pytest.mark.ci
class TestBuildListMetricsSemantic:
    def _envelope(self, items, **envelope):
        payload = {"items": items, "total": None, "has_more": False, "extra": None}
        payload.update(envelope)
        return _make(
            input_data={"function_name": "list_metrics"},
            output_data={"raw_output": json.dumps({"success": 1, "result": payload})},
        )

    def test_compact_counts_the_paginated_envelope(self):
        """list_metrics answers with a FuncToolListResult, never a bare list.

        Counting it as a list finds no items at all, so every call — however
        many metrics it returned — reported zero.
        """
        a = self._envelope([{"name": f"m{i}"} for i in range(3)])
        tc = _build_list_metrics_semantic(a, verbose=False)
        assert tc.compact_result == "3 metrics"

    def test_compact_reports_the_next_page(self):
        a = self._envelope(
            [{"name": f"m{i}"} for i in range(20)],
            total=78,
            has_more=True,
            extra={"next_offset": 60},
        )
        tc = _build_list_metrics_semantic(a, verbose=False)
        assert tc.compact_result == "20/78 metrics · more from 60"

    def test_compact_distinguishes_an_empty_page(self):
        tc = _build_list_metrics_semantic(self._envelope([]), verbose=False)
        assert tc.compact_result == "no metrics"

    def test_verbose_lists_every_metric_with_its_description(self):
        """Verbose is the mode opened to see what came back, so it shows all of
        it — a metric left out sends the reader to the raw JSON instead."""
        items = [{"name": f"metric_{i}", "kind": "aggregate", "description": f"desc {i}"} for i in range(30)]
        tc = _build_list_metrics_semantic(self._envelope(items), verbose=True)
        rendered = "\n".join(tc.output_lines)
        for i in range(30):
            assert f"metric_{i}" in rendered
            assert f"desc {i}" in rendered

    def test_verbose_gives_a_composite_its_whole_formula(self):
        """The formula is the decomposition — the reason to open verbose on a
        scorecard — so the cell wraps it rather than clipping it."""
        formula = "kp_store_fault * 0.15 + kp_store_issue * 0.1 + kp_top_issue * 0.2 + kp_over7d * 0.1"
        items = [
            {"name": "area_score", "kind": "expression", "derive_family": "compose", "derive_expr": formula},
            {"name": "rank_it", "kind": "ratio", "derive_family": "window", "derive_base": "area_score"},
        ]
        tc = _build_list_metrics_semantic(self._envelope(items), verbose=True)
        rendered = " ".join(" ".join(line.split()) for line in tc.output_lines)
        assert "…" not in rendered
        for term in formula.split(" + "):
            assert term in rendered
        assert "window of area_score" in rendered


@pytest.mark.ci
class TestBuildListMetricsText:
    """list_metrics now answers with text; the envelope tests above are the
    records written before it did."""

    def _page(self, text):
        return _make(
            input_data={"function_name": "list_metrics"},
            output_data={"raw_output": json.dumps({"success": 1, "result": text})},
        )

    def test_compact_counts_the_metric_lines(self):
        from datus.tools.func_tool.semantic_tools import render_metric_list

        page = render_metric_list(
            [
                {"name": "orders", "display_name": "Purchases", "description": "Order count", "path": ["Sales"]},
                {"name": "revenue", "description": "Net revenue", "path": ["Sales"]},
                {"name": "margin", "display_name": "Profit (net)", "path": ["Finance"]},
            ],
            total=3,
            has_more=False,
            next_offset=None,
        )
        assert _metric_page_from_text(page)["items"] == [{"name": "orders"}, {"name": "revenue"}, {"name": "margin"}]
        rendered = "\n".join(_build_list_metrics_semantic(self._page(page), verbose=True).output_lines)
        assert "- orders (Purchases) -- Order count" in rendered
        assert "- margin (Profit (net))" in rendered
        assert _build_list_metrics_semantic(self._page(page), verbose=False).compact_result == "3 metrics"

    def test_compact_reports_the_next_page(self):
        page = "Sales:\n" + "\n".join(f"- m{i}" for i in range(20))
        page += "\nmore: 20 of 78 metrics shown; call again with offset=60"
        tc = _build_list_metrics_semantic(self._page(page), verbose=False)
        assert tc.compact_result == "20/78 metrics · more from 60"

    def test_compact_distinguishes_an_empty_page(self):
        assert _build_list_metrics_semantic(self._page("no metrics"), verbose=False).compact_result == "no metrics"

    def test_verbose_shows_the_page_as_returned(self):
        page = "Sales:\n- orders (Purchases) -- Order count"
        rendered = "\n".join(_build_list_metrics_semantic(self._page(page), verbose=True).output_lines)
        assert "Sales:" in rendered
        assert "- orders (Purchases) -- Order count" in rendered


@pytest.mark.ci
class TestBuildGetMetric:
    def test_compact_reads_the_metric_detail_shape(self):
        """get_metric returns one metric's detail dict, never a bare list.

        Reading ``result`` as the list of dimensions leaves the compact line
        empty for every real response, which is what a caller actually sees.
        """
        a = _make(
            input_data={"function_name": "get_metric"},
            output_data={
                "raw_output": '{"success": 1, "result": {"name": "revenue", "kind": "aggregate", '
                '"dimensions": [{"name": "region"}, {"name": "channel"}]}}'
            },
        )
        tc = _build_get_metric(a, verbose=False)
        # The header already carries the metric name, and dimension names do not
        # fit a one-line result — the counts are what differ between the parallel
        # get_metric calls an agent fires.
        assert tc.compact_result == "2 dims"

    def test_compact_counts_the_required_dimensions(self):
        """The one field that changes a query's meaning without failing it, so
        it earns room on the compact line even when dimension names do not."""
        a = _make(
            input_data={"function_name": "get_metric"},
            output_data={
                "raw_output": json.dumps(
                    {
                        "success": 1,
                        "result": {
                            "name": "area_score",
                            "dimensions": [{"name": f"d{i}"} for i in range(6)],
                            "required_dimensions": ["cell.brand", "cell.area"],
                        },
                    }
                )
            },
        )
        tc = _build_get_metric(a, verbose=False)
        assert tc.compact_result == "6 dims · 2 required"

    def test_verbose_marks_a_required_dimension_over_its_recommendation(self):
        """The two signals disagree on a scorecard: the adapter infers a market
        code is a poor grouping choice while the metric cannot be computed
        without it. Showing "not advised" would name the one dimension the
        query is refused without."""
        a = _make(
            input_data={"function_name": "get_metric"},
            output_data={
                "raw_output": json.dumps(
                    {
                        "success": 1,
                        "result": {
                            "name": "area_score",
                            "required_dimensions": ["cell.brand"],
                            "dimensions": [
                                {"name": "cell.brand", "recommended": False},
                                {"name": "cell.month", "recommended": True, "recommendation_source": "inferred:time"},
                            ],
                        },
                    }
                )
            },
        )
        tc = _build_get_metric(a, verbose=True)
        rendered = [" ".join(line.split()) for line in tc.output_lines]
        assert any(line.startswith("cell.brand required") for line in rendered)
        assert not any("not advised" in line for line in rendered)

    def test_compact_reports_unresolved_dimensions(self):
        a = _make(
            input_data={"function_name": "get_metric"},
            output_data={
                "raw_output": '{"success": 1, "result": {"name": "revenue", "dimensions_error": "planner down"}}'
            },
        )
        tc = _build_get_metric(a, verbose=False)
        assert tc.compact_result == "no dims"

    def test_compact_stays_empty_without_a_result(self):
        a = _make(
            input_data={"function_name": "get_metric"},
            output_data={"raw_output": '{"success": 0, "error": "Unknown metric"}'},
        )
        tc = _build_get_metric(a, verbose=False)
        assert not tc.compact_result


@pytest.mark.ci
class TestBuildQueryMetrics:
    @staticmethod
    def _action(text, verbose_args=None):
        input_data = {"function_name": "query_metrics"}
        if verbose_args is not None:
            input_data["arguments"] = verbose_args
        return _make(input_data=input_data, output_data={"raw_output": json.dumps({"success": 1, "result": text})})

    def test_compact_reports_rows_and_columns(self):
        tc = _build_query_metrics(self._action("result_id: query_metrics:1\nrows: 2\n\na\n1\n2"), verbose=False)
        assert tc.compact_result == "2 rows × 1 col"

    def test_compact_discloses_a_truncated_preview(self):
        """The row count is what the query produced, not what came back.

        A result trimmed from 32 rows to 21 read as a complete 32, so a caller
        could total a column and be wrong with nothing having failed.
        """
        text = "\n".join(
            ["result_id: query_metrics:1", "rows: 32", "", "m,d,v"]
            + ["1,2,3"] * 10
            + ["... 12 rows omitted"]
            + ["1,2,3"] * 10
        )
        tc = _build_query_metrics(self._action(text), verbose=False)
        assert tc.compact_result == "32 rows × 3 cols · preview 20"

    def test_compact_of_a_dry_run_says_the_query_completed(self):
        a = _make(
            input_data={"function_name": "query_metrics"},
            output_data={
                "raw_output": '{"success": 1, "result": {"columns": ["sql"], "metadata": {"sql": "SELECT 1"}}}'
            },
        )
        tc = _build_query_metrics(a, verbose=False)
        assert tc.compact_result == "query completed"

    def test_verbose_shows_the_report_lines_and_rows(self):
        text = (
            "result_id: query_metrics:1\nrows: 30\nwarning where_unread: where was not read; hint: move it\n\n"
            "a,b\n1,2\n... 28 rows omitted\n3,4"
        )
        tc = _build_query_metrics(self._action(text, verbose_args={"metrics": ["revenue"]}), verbose=True)
        rendered = "\n".join(tc.output_lines)
        assert "30 rows × 2 cols · preview 2" in rendered
        assert "warning where_unread: where was not read; hint: move it" in rendered
        assert "result_id" not in rendered
        assert "omitted" not in rendered
        assert any("data" in line for line in tc.output_lines)


@pytest.mark.ci
class TestBuildValidateSemantic:
    def test_compact_valid(self):
        a = _make(
            input_data={"function_name": "validate_semantic"},
            output_data={"raw_output": '{"success": 1, "result": {"valid": true, "issues": []}}'},
        )
        tc = _build_validate_semantic(a, verbose=False)
        assert tc.compact_result == "valid"

    def test_compact_keeps_warnings_on_a_valid_model(self):
        """A valid model still reports what it warned about.

        A relationship whose target is not unique silently fans a join out, and
        a bare "valid" drops exactly the finding a caller would have acted on.
        """
        a = _make(
            input_data={"function_name": "validate_semantic"},
            output_data={
                "raw_output": '{"success": 1, "result": {"valid": true, "issues": '
                '[{"severity": "warning", "message": "a"}, {"severity": "warning", "message": "b"}]}}'
            },
        )
        tc = _build_validate_semantic(a, verbose=False)
        assert tc.compact_result == "valid · 2 warnings"

    def test_compact_invalid_counts_errors_not_every_issue(self):
        """Warnings are not errors. Counting the whole issue list called a
        model with one error and one warning "2 validation errors"."""
        a = _make(
            input_data={"function_name": "validate_semantic"},
            output_data={
                "raw_output": '{"success": 1, "result": {"valid": false, "issues": '
                '[{"severity": "error", "message": "bad"}, {"severity": "warning", "message": "meh"}]}}'
            },
        )
        tc = _build_validate_semantic(a, verbose=False)
        assert tc.compact_result == "1 error"

    def test_verbose_shows_each_issue_message(self):
        a = _make(
            input_data={"function_name": "validate_semantic"},
            output_data={
                "raw_output": '{"success": 1, "result": {"valid": true, "issues": '
                '[{"severity": "warning", "message": "relationship_target_not_unique on kpi_cell"}]}}'
            },
        )
        tc = _build_validate_semantic(a, verbose=True)
        rendered = " ".join(" ".join(line.split()) for line in tc.output_lines)
        assert "valid · 1 warning" in rendered
        assert "relationship_target_not_unique on kpi_cell" in rendered


def _attribution_action(name: str, result: dict) -> ActionHistory:
    return _make(input_data={"function_name": name}, output_data={"raw_output": json.dumps(result)})


_FORMULA_TREE = (
    "status complete\n\nm = a / b | 2 \u2192 3 | +1 (100.0%)\n"
    "  a | 2 \u2192 4 | +1.5 (150.0%)\n  b | 1 \u2192 1.3333 | -0.5 (-50.0%)"
)
_GROUP_TREE = (
    "status complete\n\nm by region | 2 \u2192 3 | change +1\n"
    "- east | 1 \u2192 1.8 | +0.8 (80.0%)\n- west | 1 \u2192 1.2 | +0.2 (20.0%)"
)


@pytest.mark.ci
class TestBuildAttribution:
    @pytest.mark.parametrize(
        "name, text, compact",
        [
            ("attribute_metrics", _FORMULA_TREE, "complete · Δ +1 · a +1.5 (150.0%)"),
            ("attribute_dimensions", _GROUP_TREE, "complete · Δ +1 · east +0.8 (80.0%)"),
        ],
    )
    def test_compact_through_the_builder(self, name, text, compact):
        tc = ToolCallContentBuilder().build(_attribution_action(name, {"success": 1, "result": text}), verbose=False)
        assert tc.compact_result == compact
        assert tc.status_mark == "\u2713"

    def test_unsupported_is_an_answer(self):
        text = "status unsupported\nissue error insufficient_state: counts distinct values"
        a = _attribution_action("attribute_dimensions", {"success": 1, "result": text})
        tc = ToolCallContentBuilder().build(a, verbose=False)
        assert tc.status_mark == "\u2713"
        assert tc.compact_result == "unsupported · insufficient_state"

    @pytest.mark.parametrize("verbose", [False, True])
    def test_a_refused_request_is_marked_failed(self, verbose):
        a = _attribution_action(
            "attribute_dimensions", {"success": 0, "error": "dimensions_required: name the fields to split by"}
        )
        assert a.status == ActionStatus.SUCCESS
        assert _build_attribution(a, verbose=verbose).status_mark == "\u2717"


# ── Filesystem tools ──────────────────────────────────────────────


@pytest.mark.ci
class TestBuildReadFile:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "read_file"},
            output_data={"raw_output": '{"success": 1, "result": "line1\\nline2\\nline3"}'},
        )
        tc = _build_read_file(a, verbose=False)
        assert "3 lines" in tc.compact_result

    def test_verbose_truncates(self):
        content = "\\n".join([f"line {i}" for i in range(30)])
        a = _make(
            input_data={"function_name": "read_file", "arguments": {"path": "/tmp/f.txt"}},
            output_data={"raw_output": f'{{"success": 1, "result": "{content}"}}'},
        )
        tc = _build_read_file(a, verbose=True)
        assert any("content" in line for line in tc.output_lines)


@pytest.mark.ci
class TestBuildGlob:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "glob"},
            output_data={"raw_output": '{"success": 1, "result": {"files": ["/a.py", "/b.py"], "truncated": false}}'},
        )
        tc = _build_glob(a, verbose=False)
        assert "2 files found" in tc.compact_result


@pytest.mark.ci
class TestBuildGrep:
    @pytest.mark.parametrize(
        "count, skipped, expected",
        [(0, 1, "0 matches · 1 large file skipped"), (12, 2, "12 matches in 4 files · 2 large files skipped")],
    )
    def test_skipped_files(self, count, skipped, expected):
        result = {
            "matches": [{"file": f"{i % 4}.md", "line": i + 1, "content": "hit"} for i in range(count)],
            "skipped_large_files_count": skipped,
            "skipped_large_files": ["[large].md", "other.md"][:skipped],
        }
        action = _make(
            input_data={"function_name": "grep"},
            output_data={"raw_output": json.dumps({"success": 1, "result": result})},
        )
        assert _build_grep(action, verbose=False).compact_result == expected
        verbose = "\n".join(_build_grep(action, verbose=True).output_lines)
        assert expected.split(" · ")[1] in verbose
        assert r"\[large].md" in verbose
        assert ("other.md" in verbose) == (skipped == 2)
        assert verbose.count("hit") == count

    def test_compact(self):
        a = _make(
            input_data={"function_name": "grep"},
            output_data={
                "raw_output": '{"success": 1, "result": {"matches": ['
                '{"file": "/a.py", "line": 1, "content": "hello"}], "truncated": false}}'
            },
        )
        tc = _build_grep(a, verbose=False)
        assert "1 matches" in tc.compact_result

    def test_verbose_shows_matches(self):
        a = _make(
            input_data={"function_name": "grep", "arguments": {"pattern": "hello"}},
            output_data={
                "raw_output": '{"success": 1, "result": {"matches": ['
                '{"file": "/a.py", "line": 1, "content": "hello world"}], "truncated": false}}'
            },
        )
        tc = _build_grep(a, verbose=True)
        assert any("/a.py" in line for line in tc.output_lines)


# ── Platform document tools ───────────────────────────────────────


@pytest.mark.ci
class TestBuildListDocumentNav:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "list_document_nav"},
            output_data={
                "raw_output": '{"success": 1, "result": '
                '{"platform": "spark", "version": "3.5", "nav_tree": {}, "total_docs": 42}}'
            },
        )
        tc = _build_list_document_nav(a, verbose=False)
        assert "spark" in tc.compact_result
        assert "42 docs" in tc.compact_result


@pytest.mark.ci
class TestBuildGetDocument:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "get_document"},
            output_data={
                "raw_output": '{"success": 1, "result": '
                '{"platform": "spark", "title": "Overview", "chunk_count": 3, "chunks": []}}'
            },
        )
        tc = _build_get_document(a, verbose=False)
        assert "Overview" in tc.compact_result
        assert "3 chunks" in tc.compact_result


# ── Web tools ─────────────────────────────────────────────────────


@pytest.mark.ci
class TestBuildWebSearch:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "web_search"},
            output_data={
                "raw_output": {
                    "success": True,
                    "result": {
                        "query": "duckdb release",
                        "result_count": 2,
                        "results": [
                            {"title": "DuckDB", "url": "https://duckdb.org", "snippet": "db", "age": None},
                            {"title": "Notes", "url": "https://x.io", "snippet": "", "age": "2d"},
                        ],
                    },
                }
            },
        )
        tc = _build_web_search(a, verbose=False)
        assert "2 web results" in tc.compact_result
        assert "DuckDB" in tc.compact_result

    def test_verbose_lists_results(self):
        a = _make(
            input_data={"function_name": "web_search"},
            output_data={
                "raw_output": {
                    "success": True,
                    "result": {
                        "query": "duckdb release",
                        "result_count": 1,
                        "results": [
                            "not-a-dict-row",  # skipped by the builder
                            {"title": "DuckDB", "url": "https://duckdb.org", "snippet": "fast db", "age": "2d"},
                        ],
                    },
                }
            },
        )
        tc = _build_web_search(a, verbose=True)
        blob = "\n".join(tc.output_lines)
        assert "query" in blob and "duckdb release" in blob
        assert "DuckDB" in blob
        assert "https://duckdb.org" in blob
        assert "fast db" in blob
        assert "2d" in blob

    def test_error_when_result_missing(self):
        a = _make(
            status=ActionStatus.FAILED,
            input_data={"function_name": "web_search"},
            output_data={"raw_output": {"success": False, "error": "boom"}, "error": "boom"},
        )
        tc = _build_web_search(a, verbose=False)
        # No canonical result dict -> error path surfaces the error message.
        assert "boom" in tc.compact_result


@pytest.mark.ci
class TestBuildWebFetch:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "web_fetch"},
            output_data={
                "raw_output": {
                    "success": True,
                    "result": {
                        "url": "https://duckdb.org",
                        "title": "DuckDB",
                        "content": "hello world",
                        "truncated": False,
                        "char_count": 11,
                    },
                }
            },
        )
        tc = _build_web_fetch(a, verbose=False)
        assert "DuckDB" in tc.compact_result
        assert "11" in tc.compact_result

    def test_verbose_shows_title_url_and_content(self):
        a = _make(
            input_data={"function_name": "web_fetch"},
            output_data={
                "raw_output": {
                    "success": True,
                    "result": {
                        "url": "https://duckdb.org",
                        "title": "DuckDB",
                        "content": "line one\nline two",
                        "truncated": True,
                        "char_count": 17,
                    },
                }
            },
        )
        tc = _build_web_fetch(a, verbose=True)
        blob = "\n".join(tc.output_lines)
        assert "DuckDB" in blob
        assert "https://duckdb.org" in blob
        assert "truncated" in blob
        assert "line one" in blob and "line two" in blob

    def test_error_when_result_missing(self):
        a = _make(
            status=ActionStatus.FAILED,
            input_data={"function_name": "web_fetch"},
            output_data={"raw_output": {"success": False, "error": "nope"}, "error": "nope"},
        )
        tc = _build_web_fetch(a, verbose=False)
        assert "nope" in tc.compact_result


# ── Plan tools ────────────────────────────────────────────────────


@pytest.mark.ci
class TestBuildTodoList:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "todo_list"},
            output_data={"raw_output": '{"success": 1, "result": {"items": [], "total": 3, "completed": 1}}'},
        )
        tc = _build_todo_list(a, verbose=False)
        assert tc.compact_result == "1/3 todos"


@pytest.mark.ci
class TestBuildTodoRead:
    def test_compact_single_item(self):
        a = _make(
            input_data={"function_name": "todo_read"},
            output_data={
                "raw_output": '{"success": 1, "result": '
                '{"id": 2, "title": "Step two", "status": "in_progress", "content": "body"}}'
            },
        )
        tc = _build_todo_read(a, verbose=False)
        assert tc.compact_result == "Step two: in_progress"


@pytest.mark.ci
class TestBuildTodoWrite:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "todo_write"},
            output_data={"raw_output": '{"success": 1, "result": {"message": "saved"}}'},
        )
        tc = _build_todo_write(a, verbose=False)
        assert "Todo list updated" in tc.compact_result


@pytest.mark.ci
class TestBuildTodoUpdate:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "todo_update"},
            output_data={
                "raw_output": '{"success": 1, "result": '
                '{"message": "ok", "updated_item": {"id": 1, "title": "task", "status": "completed"}}}'
            },
        )
        tc = _build_todo_update(a, verbose=False)
        assert "completed" in tc.compact_result

    def test_compact_no_status(self):
        a = _make(
            input_data={"function_name": "todo_update"},
            output_data={"raw_output": '{"success": 1, "result": {"message": "ok", "updated_item": {}}}'},
        )
        tc = _build_todo_update(a, verbose=False)
        assert "Updated" in tc.compact_result


# ── Generation tools ──────────────────────────────────────────────


@pytest.mark.ci
class TestBuildCheckExists:
    def test_compact_exists(self):
        a = _make(
            input_data={"function_name": "check_semantic_object_exists"},
            output_data={"raw_output": '{"success": 1, "result": {"exists": true, "name": "t1"}}'},
        )
        tc = _build_check_exists(a, verbose=False)
        assert "Exists" in tc.compact_result

    def test_compact_not_found(self):
        a = _make(
            input_data={"function_name": "check_semantic_object_exists"},
            output_data={"raw_output": '{"success": 1, "result": {"exists": false, "name": "t1"}}'},
        )
        tc = _build_check_exists(a, verbose=False)
        assert "Not found" in tc.compact_result


@pytest.mark.ci
class TestBuildPublishSemanticModel:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "publish_semantic_model"},
            output_data={
                "raw_output": '{"success": 1, "result": '
                '{"message": "done", "semantic_model_files": ["a.yml", "b.yml"]}}'
            },
        )
        tc = _build_publish_semantic_model(a, verbose=False)
        assert "2 semantic models generated" in tc.compact_result


@pytest.mark.ci
class TestBuildPublishMetrics:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "publish_metrics"},
            output_data={"raw_output": '{"success": 1, "result": {"message": "done"}}'},
        )
        tc = _build_publish_metrics(a, verbose=False)
        assert "Metrics published" in tc.compact_result


@pytest.mark.ci
class TestBuildGenerateSqlSummaryId:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "generate_sql_summary_id"},
            output_data={"raw_output": '{"success": 1, "result": "abc123"}'},
        )
        tc = _build_generate_sql_summary_id(a, verbose=False)
        assert "ID generated" in tc.compact_result


# ── Date parsing tools ────────────────────────────────────────────


@pytest.mark.ci
class TestBuildParseDates:
    def test_compact_single_date(self):
        """Single extracted date with only a start → show the date itself."""
        a = _make(
            input_data={"function_name": "parse_temporal_expressions"},
            output_data={
                "raw_output": '{"success": 1, "result": {"extracted_dates": '
                '[{"field_name": "order_date", "start_date": "2024-01-01"}], "date_context": "monthly"}}'
            },
        )
        tc = _build_parse_dates(a, verbose=False)
        assert tc.compact_result == "2024-01-01"

    def test_compact_date_range(self):
        """Single extracted date with start + end → show ``start → end``."""
        a = _make(
            input_data={"function_name": "parse_temporal_expressions"},
            output_data={
                "raw_output": '{"success": 1, "result": {"extracted_dates": '
                '[{"start_date": "2024-01-01", "end_date": "2024-12-31"}]}}'
            },
        )
        tc = _build_parse_dates(a, verbose=False)
        assert tc.compact_result == "2024-01-01 \u2192 2024-12-31"

    def test_compact_multiple(self):
        """Multiple extracted dates → fall back to the count summary."""
        a = _make(
            input_data={"function_name": "parse_temporal_expressions"},
            output_data={
                "raw_output": '{"success": 1, "result": {"extracted_dates": '
                '[{"start_date": "2024-01-01"}, {"start_date": "2024-02-01"}]}}'
            },
        )
        tc = _build_parse_dates(a, verbose=False)
        assert tc.compact_result == "2 date expressions"


# ── Semantic model generation tools ───────────────────────────────


class TestBuildProfileSemanticModelEvidence:
    def test_compact(self):
        payload = {
            "success": 1,
            "result": {
                "data_profiled": True,
                "tables": {"orders": {}, "customers": {}},
                "summary": "ok",
            },
        }
        a = _make(
            input_data={"function_name": "profile_semantic_model_evidence"},
            output_data={"raw_output": json.dumps(payload)},
        )
        tc = _build_profile_semantic_model_evidence(a, verbose=False)
        assert tc.compact_result == TOOL_SUMMARY_REGISTRY.summarize_dict(payload, "profile_semantic_model_evidence")


# ── Skill tools ───────────────────────────────────────────────────


@pytest.mark.ci
class TestBuildExecuteCommand:
    def test_compact_success_shows_first_lines(self):
        """Successful command surfaces the real output, first lines first (claude-style)."""
        a = _make(
            input_data={"function_name": "bash"},
            output_data={"raw_output": '{"success": 1, "result": "line one\\nline two"}'},
        )
        tc = _build_bash(a, verbose=False)
        assert tc.compact_result_lines == ["line one", "line two"]
        assert tc.compact_result_overflow == 0
        assert tc.compact_result == "line one"  # single-line degrade
        assert tc.status_mark == "✓"

    def test_compact_folds_beyond_three_lines(self):
        """More than COMPACT_MAX_LINES output lines fold into an overflow count."""
        out = "\\n".join(f"line{i}" for i in range(10))
        a = _make(
            input_data={"function_name": "bash"},
            output_data={"raw_output": f'{{"success": 1, "result": "{out}"}}'},
        )
        tc = _build_bash(a, verbose=False)
        assert tc.compact_result_lines == ["line0", "line1", "line2"]
        assert tc.compact_result_overflow == 7

    def test_compact_archived_output_shows_preview_not_marker(self):
        """Oversized (archived) output shows the marker preview, never the raw marker."""
        from datus.utils.tool_archive import build_archived_marker

        marker = build_archived_marker("/tmp/000001_bash_ab.txt", "hello world preview")
        a = _make(
            input_data={"function_name": "bash"},
            output_data={"raw_output": json.dumps({"success": 1, "result": marker})},
        )
        tc = _build_bash(a, verbose=False)
        assert any("hello world preview" in line for line in tc.compact_result_lines)
        assert all("[DATUS_ARCHIVED]" not in line for line in tc.compact_result_lines)
        assert any("read_file" in line for line in tc.compact_result_lines)

    def test_compact_success_no_output_falls_back_to_label(self):
        a = _make(
            input_data={"function_name": "bash"},
            output_data={"raw_output": '{"success": 1, "result": ""}'},
        )
        tc = _build_bash(a, verbose=False)
        assert tc.compact_result == "Command executed"
        assert tc.compact_result_lines == []

    def test_compact_failure_shows_stderr_reason(self):
        """Non-zero exit: the stderr reason is visible (no 'exited with code' prefix)."""
        a = _make(
            input_data={"function_name": "bash"},
            output_data={
                "raw_output": (
                    '{"success": 0, "error": "Command exited with code 1", '
                    '"result": "run\\n[stderr]\\nfoo: command not found"}'
                )
            },
        )
        tc = _build_bash(a, verbose=False)
        assert tc.compact_result_lines == ["run", "foo: command not found"]
        assert all("exited with code" not in line for line in tc.compact_result_lines)
        assert tc.status_mark == "✗"

    def test_compact_failure_strips_exception_prefix(self):
        """Exception path with no captured output: strip 'Command execution failed: '."""
        a = _make(
            input_data={"function_name": "bash"},
            output_data={"raw_output": '{"success": 0, "error": "Command execution failed: [Errno 2] boom"}'},
        )
        tc = _build_bash(a, verbose=False)
        assert tc.compact_result == "[Errno 2] boom"
        assert tc.status_mark == "✗"


@pytest.mark.ci
class TestBuildLoadSkill:
    def test_compact(self):
        a = _make(
            input_data={"function_name": "load_skill"},
            output_data={"raw_output": '{"success": 1, "result": "skill content"}'},
        )
        tc = _build_load_skill(a, verbose=False)
        assert "Skill loaded" in tc.compact_result

    def test_compact_tool_level_failure_flips_icon_and_shows_error(self):
        """Tool returned FuncToolResult(success=0, error=...) while action.status is
        SUCCESS (no exception). The builder must surface the error, not "Skill loaded"."""
        a = _make(
            input_data={"function_name": "load_skill"},
            output_data={
                "raw_output": '{"success": 0, "error": "Skill \'missing-skill\' not found"}',
            },
        )
        tc = _build_load_skill(a, verbose=False)
        assert "Skill loaded" not in tc.compact_result
        assert "not found" in tc.compact_result
        assert tc.status_mark == "✗"

    def test_compact_scope_rejection_surfaced(self):
        """Scope hard-reject (``allowed_agents``) is a success=0 payload; must show ✗."""
        a = _make(
            input_data={"function_name": "load_skill"},
            output_data={
                "raw_output": (
                    '{"success": 0, "error": "Skill \'private-skill\' is not available for agent \'chat\'"}'
                ),
            },
        )
        tc = _build_load_skill(a, verbose=False)
        assert "not available" in tc.compact_result
        assert tc.status_mark == "✗"


class TestBuildAskUser:
    def test_compact_success(self):
        result_json = json.dumps([{"question": "Which DB?", "answer": "MySQL"}])
        a = _make(
            input_data={
                "function_name": "ask_user",
                "arguments": {"questions": [{"question": "Which DB?", "options": ["MySQL", "PostgreSQL"]}]},
            },
            output_data={"raw_output": json.dumps({"success": 1, "result": result_json})},
        )
        tc = _build_ask_user(a, verbose=False)
        assert "1 answer" in tc.compact_result

    def test_compact_error(self):
        a = _make(
            input_data={"function_name": "ask_user", "arguments": {"questions": []}},
            output_data={"raw_output": json.dumps({"success": 0, "error": "questions must be a non-empty list"})},
        )
        tc = _build_ask_user(a, verbose=False)
        assert "non-empty" in tc.compact_result

    def test_verbose_shows_formatted_questions(self):
        result_json = json.dumps(
            [
                {"question": "Which DB?", "answer": "MySQL"},
                {"question": "Time range?", "answer": "Last 7 days"},
            ]
        )
        a = _make(
            input_data={
                "function_name": "ask_user",
                "arguments": {
                    "questions": [
                        {"question": "Which DB?", "options": ["MySQL", "PostgreSQL"]},
                        {"question": "Time range?"},
                    ]
                },
            },
            output_data={"raw_output": json.dumps({"success": 1, "result": result_json})},
        )
        tc = _build_ask_user(a, verbose=True)
        # Args: formatted Q1/Q2 with options
        assert any("Q1" in line for line in tc.args_lines)
        assert any("Which DB?" in line for line in tc.args_lines)
        assert any("options" in line for line in tc.args_lines)
        # Output: Q→A pairs
        assert any("MySQL" in line for line in tc.output_lines)
        assert any("\u2192" in line for line in tc.output_lines)

    def test_verbose_fallback_on_bad_args(self):
        """When arguments can't be parsed, fallback to standard extract_args_markup."""
        a = _make(
            input_data={"function_name": "ask_user", "arguments": "not valid json {{{"},
            output_data={"raw_output": json.dumps({"success": 0, "error": "parse error"})},
        )
        tc = _build_ask_user(a, verbose=True)
        # Should fallback to standard args display, not be empty
        assert len(tc.args_lines) >= 1
        assert len(tc.output_lines) >= 1


# ── Registry completeness ─────────────────────────────────────────


@pytest.mark.ci
class TestAllToolsRegistered:
    """Verify all new tools are registered in the builder."""

    EXPECTED_TOOLS = [
        # Database
        "list_tables",
        "table_overview",
        "describe_table",
        "read_query",
        "query",
        "search_table",
        "list_databases",
        "list_schemas",
        # Context search
        "search_metrics",
        "search_reference_sql",
        "search_documents",
        "search_document",
        "list_subject_tree",
        "get_metrics",
        "get_reference_sql",
        "search_semantic_objects",
        # Semantic
        "list_metrics",
        "get_metric",
        "query_metrics",
        "validate_semantic",
        "attribute_metrics",
        "attribute_dimensions",
        # Filesystem
        "edit_file",
        "write_file",
        "read_file",
        "glob",
        "grep",
        # Platform doc
        "list_document_nav",
        "get_document",
        "web_search",
        "web_fetch",
        # Plan
        "todo_read",
        "todo_write",
        "todo_update",
        # Generation
        "check_semantic_object_exists",
        "check_semantic_model_exists",
        "publish_semantic_model",
        "publish_metrics",
        "generate_sql_summary_id",
        # Date
        "parse_temporal_expressions",
        # Semantic discovery
        "profile_semantic_model_evidence",
        # Skill
        "bash",
        "load_skill",
        # Interaction
        "ask_user",
    ]

    def test_all_expected_tools_registered(self):
        builder = ToolCallContentBuilder()
        for tool in self.EXPECTED_TOOLS:
            assert tool in builder._registry, f"{tool} not registered"

    def test_registry_count(self):
        builder = ToolCallContentBuilder()
        assert len(builder._registry) >= len(self.EXPECTED_TOOLS)


# ═══════════════════════════════════════════════════════════════════════════
# Compact-layout helpers and per-tool formatters
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.ci
class TestCompactHelpers:
    """Coverage for the helpers that back the header + └─ compact layout."""

    def test_collapse_whitespace_flattens_newlines_and_tabs(self):
        from datus.cli.action_display.tool_content import _collapse_whitespace

        assert _collapse_whitespace("a\n b\tc\r\nd") == "a b c d"
        assert _collapse_whitespace("   ") == ""

    def test_truncate_middle_short_stays_unchanged(self):
        from datus.cli.action_display.tool_content import _truncate_middle

        assert _truncate_middle("short", max_len=60) == "short"

    def test_truncate_middle_long_gets_ellipsis(self):
        from datus.cli.action_display.tool_content import _truncate_middle

        result = _truncate_middle("x" * 100, max_len=20)
        assert "..." in result
        assert len(result) <= 20

    def test_truncate_middle_flattens_embedded_newlines(self):
        from datus.cli.action_display.tool_content import _truncate_middle

        result = _truncate_middle("SELECT\n a,\n b\n FROM t", max_len=60)
        assert "\n" not in result

    def test_format_positional_picks_first_nonempty_key(self):
        from datus.cli.action_display.tool_content import _format_positional

        assert _format_positional({"x": "", "y": "val"}, "x", "y") == '"val"'
        assert _format_positional({}, "x") == ""
        # None / empty list / empty dict are all treated as missing.
        assert _format_positional({"x": None, "y": [], "z": "v"}, "x", "y", "z") == '"v"'

    def test_format_kw_joins_nonempty_pairs(self):
        from datus.cli.action_display.tool_content import _format_kw

        assert _format_kw({"pattern": "*.py", "path": "src"}, "pattern", "path") == ('pattern: "*.py", path: "src"')
        assert _format_kw({"pattern": "*.py"}, "pattern", "path") == 'pattern: "*.py"'

    def test_fallback_args_summary_limits_pairs(self):
        from datus.cli.action_display.tool_content import _fallback_args_summary

        args = {"a": "1", "b": "2", "c": "3"}
        result = _fallback_args_summary(args, max_kv=2)
        # Order follows dict iteration; only two pairs shown.
        assert result.count(":") == 2

    def test_extract_error_message_reads_error_field(self):
        from datus.cli.action_display.tool_content import _extract_error_message

        assert _extract_error_message({"raw_output": '{"error": "boom"}'}) == "boom"
        assert _extract_error_message({"raw_output": "{}"}) == ""
        assert _extract_error_message(None) == ""

    def test_set_default_args_summary_uses_fallback(self):
        from datus.cli.action_display.tool_content import (
            ToolCallContent,
            set_default_args_summary,
        )

        tc = ToolCallContent(label="x", status_mark="\u2713", duration_str="")
        action = _make(input_data={"function_name": "custom", "arguments": {"pattern": "*.py"}})
        set_default_args_summary(tc, action)
        assert tc.args_summary == 'pattern: "*.py"'

    def test_set_default_args_summary_noop_when_prefilled(self):
        from datus.cli.action_display.tool_content import (
            ToolCallContent,
            set_default_args_summary,
        )

        tc = ToolCallContent(label="x", status_mark="\u2713", duration_str="", args_summary='"preset"')
        action = _make(input_data={"function_name": "custom", "arguments": {"q": "v"}})
        set_default_args_summary(tc, action)
        assert tc.args_summary == '"preset"'

    def test_set_error_as_result_populates_on_failure(self):
        from datus.cli.action_display.tool_content import (
            ToolCallContent,
            set_error_as_result,
        )

        tc = ToolCallContent(label="x", status_mark="\u2717", duration_str="")
        action = _make(output_data={"raw_output": '{"error": "file not found"}'})
        action.status = ActionStatus.FAILED
        set_error_as_result(tc, action)
        assert "file not found" in tc.compact_result

    def test_set_error_as_result_noop_on_success(self):
        from datus.cli.action_display.tool_content import (
            ToolCallContent,
            set_error_as_result,
        )

        tc = ToolCallContent(label="x", status_mark="\u2713", duration_str="")
        action = _make(output_data={"raw_output": '{"error": null}'})
        set_error_as_result(tc, action)
        assert tc.compact_result == ""

    def test_strip_legacy_preview_removes_known_prefixes(self):
        from datus.cli.action_display.tool_content import _strip_legacy_preview

        assert _strip_legacy_preview("\u2713 3 tables") == "3 tables"
        assert _strip_legacy_preview("\u2717 failed") == "failed"
        assert _strip_legacy_preview("") == ""
        assert _strip_legacy_preview("plain text") == "plain text"

    def test_item_name_extracts_from_dict_or_str(self):
        from datus.cli.action_display.tool_content import _item_name

        assert _item_name("orders") == "orders"
        assert _item_name({"name": "n1"}) == "n1"
        assert _item_name({"table_name": "t1"}) == "t1"
        assert _item_name({"other": "x"}) == ""

    def test_fmt_count_with_preview_lists_first_items(self):
        from datus.cli.action_display.tool_content import _fmt_count_with_preview

        result = _fmt_count_with_preview(3, "table", "tables", ["orders", "customers", "products"])
        assert result == "3 tables: orders, customers, products"

    def test_fmt_count_with_preview_adds_ellipsis_when_truncated(self):
        from datus.cli.action_display.tool_content import _fmt_count_with_preview

        result = _fmt_count_with_preview(5, "table", "tables", ["a", "b", "c", "d", "e"], max_show=3)
        assert result == "5 tables: a, b, c, ..."

    def test_fmt_count_with_preview_singular_noun(self):
        from datus.cli.action_display.tool_content import _fmt_count_with_preview

        assert _fmt_count_with_preview(1, "table", "tables", ["solo"]) == "1 table: solo"

    def test_fmt_count_with_preview_without_items(self):
        from datus.cli.action_display.tool_content import _fmt_count_with_preview

        assert _fmt_count_with_preview(7, "file", "files") == "7 files"


@pytest.mark.ci
class TestExtractFileContent:
    """Coverage for the robust file-body extraction used by _build_read_file."""

    def test_none_returns_none(self):
        from datus.cli.action_display.tool_content import _extract_file_content

        assert _extract_file_content(None) is None

    def test_plain_string_is_body(self):
        from datus.cli.action_display.tool_content import _extract_file_content

        assert _extract_file_content("hello\nworld") == "hello\nworld"

    def test_raw_output_dict_result_key(self):
        from datus.cli.action_display.tool_content import _extract_file_content

        out = {"raw_output": {"success": 1, "result": "abc\n"}}
        assert _extract_file_content(out) == "abc\n"

    def test_raw_output_json_string(self):
        from datus.cli.action_display.tool_content import _extract_file_content

        out = {"raw_output": '{"success": 1, "result": "line1\\nline2"}'}
        assert _extract_file_content(out) == "line1\nline2"

    def test_raw_output_plain_string(self):
        from datus.cli.action_display.tool_content import _extract_file_content

        out = {"raw_output": "not json, just content"}
        assert _extract_file_content(out) == "not json, just content"

    def test_top_level_content_key(self):
        from datus.cli.action_display.tool_content import _extract_file_content

        out = {"content": "body"}
        assert _extract_file_content(out) == "body"

    def test_top_level_generic_key_is_ignored(self):
        """Top-level ``text`` / ``data`` / ``output`` often hold wrappers, not bodies."""
        from datus.cli.action_display.tool_content import _extract_file_content

        # ``text`` at the top level must not be mistaken for the file body.
        assert _extract_file_content({"text": '{"success": 1}'}) is None
        assert _extract_file_content({"data": "wrapper"}) is None
        assert _extract_file_content({"output": "wrapper"}) is None

    def test_raw_output_wins_over_top_level_text(self):
        """When both a wrapper ``text`` field and ``raw_output`` are present,
        the real body inside ``raw_output`` takes precedence."""
        from datus.cli.action_display.tool_content import _extract_file_content

        out = {
            "text": '{"success": 1, "result": "envelope-only"}',
            "raw_output": {"success": 1, "result": "real body"},
        }
        assert _extract_file_content(out) == "real body"

    def test_non_dict_non_string_returns_none(self):
        from datus.cli.action_display.tool_content import _extract_file_content

        assert _extract_file_content(42) is None


@pytest.mark.ci
class TestToolArgsFormatters:
    """Spot-check per-tool arg summary formatters registered in the table."""

    def _args(self, **kwargs) -> dict:
        return kwargs

    def test_list_tables_kw_args(self):
        from datus.cli.action_display.tool_content import _TOOL_ARGS_FORMATTERS

        fmt = _TOOL_ARGS_FORMATTERS["list_tables"]
        assert fmt(self._args(catalog="sales")) == 'catalog: "sales"'
        assert fmt(self._args()) == ""

    def test_describe_table_positional(self):
        from datus.cli.action_display.tool_content import _TOOL_ARGS_FORMATTERS

        fmt = _TOOL_ARGS_FORMATTERS["describe_table"]
        assert fmt(self._args(table_name="orders")) == '"orders"'

    def test_bash_positional_no_key_prefix(self):
        """bash shows the bare command value, not a ``command:`` prefix."""
        from datus.cli.action_display.tool_content import _TOOL_ARGS_FORMATTERS

        fmt = _TOOL_ARGS_FORMATTERS["bash"]
        assert fmt(self._args(command="sleep 5")) == '"sleep 5"'
        assert "command:" not in fmt(self._args(command="ls -la"))

    def test_grep_kw_args(self):
        from datus.cli.action_display.tool_content import _TOOL_ARGS_FORMATTERS

        fmt = _TOOL_ARGS_FORMATTERS["grep"]
        assert fmt(self._args(pattern="TODO", path="src")) == 'pattern: "TODO", path: "src"'

    def test_list_databases_is_empty(self):
        from datus.cli.action_display.tool_content import _TOOL_ARGS_FORMATTERS

        fmt = _TOOL_ARGS_FORMATTERS["list_databases"]
        assert fmt({}) == ""


@pytest.mark.ci
class TestBuilderPostProcessing:
    """End-to-end check that the registry populates args_summary / compact_result."""

    def test_registered_tool_gets_custom_args_summary(self):
        builder = ToolCallContentBuilder()
        action = _make(
            input_data={"function_name": "describe_table", "arguments": {"table_name": "orders"}},
            output_data={"result": ["c1", "c2"]},
        )
        tc = builder.build(action, verbose=False)
        assert tc.args_summary == '"orders"'
        assert "2 columns" in tc.compact_result

    def test_unknown_tool_falls_back_to_kv_pairs(self):
        builder = ToolCallContentBuilder()
        action = _make(
            input_data={"function_name": "custom_tool", "arguments": {"x": "1", "y": "2"}},
            output_data={"success": True},
        )
        tc = builder.build(action, verbose=False)
        # Fallback: first two k:v pairs joined by ", "
        assert 'x: "1"' in tc.args_summary
        assert 'y: "2"' in tc.args_summary

    def test_failed_action_sets_error_as_compact_result(self):
        builder = ToolCallContentBuilder()
        action = _make(
            input_data={"function_name": "unknown_tool", "arguments": {}},
            output_data={"raw_output": '{"error": "bad thing"}'},
            status=ActionStatus.FAILED,
        )
        tc = builder.build(action, verbose=False)
        assert "bad thing" in tc.compact_result


@pytest.mark.ci
class TestReviewLine:
    """One-line AI permission-review summary drawn above the result row."""

    @staticmethod
    def _review(**overrides):
        payload = {
            "outcome": "auto_allowed",
            "decision": "allow",
            "risk_level": "low",
            "user_authorization": "medium",
            "confidence": 0.92,
            "rationale": "dependency install, scoped to the workspace, reversible",
        }
        payload.update(overrides)
        return payload

    def test_passed_verdict(self):
        line = format_review_line(self._review())
        assert line == (
            "AI review ✓ passed · low risk · conf 0.92 · dependency install, scoped to the workspace, reversible"
        )

    def test_flagged_verdict_names_the_human_override(self):
        """An approved-despite-flagged run must not read as a clean pass."""
        line = format_review_line(self._review(decision="ask", risk_level="high", outcome="user_approved"))
        assert "✗ flagged" in line
        assert "high risk" in line
        assert "user approved" in line

    def test_auto_allowed_does_not_claim_a_human_approved(self):
        assert "user approved" not in format_review_line(self._review())

    def test_unavailable_verdict_says_so_once(self):
        line = format_review_line({"outcome": "user_approved", "decision": "unavailable"})
        assert line == "AI review ? unavailable · user approved"

    def test_long_rationale_truncated_in_compact_but_not_verbose(self):
        rationale = "x" * 400
        compact = format_review_line(self._review(rationale=rationale))
        verbose = format_review_line(self._review(rationale=rationale), verbose=True)
        assert "..." in compact and len(compact) < 200
        assert rationale in verbose

    def test_rationale_within_the_prompted_budget_is_not_truncated(self):
        """The display budget must not be tighter than what the reviewer is
        asked for, or every compliant verdict would still show "..."."""
        from datus.cli.action_display.tool_content import _REVIEW_RATIONALE_MAX

        rationale = "deletes build/ in the workspace, artifacts regenerable"
        assert len(rationale) <= _REVIEW_RATIONALE_MAX
        assert rationale in format_review_line(self._review(rationale=rationale))

    def test_common_row_fits_a_120_column_terminal(self):
        """Budget rationale: the row the user sees most must not wrap.

        The overwhelming majority of rendered reviews are auto-allowed
        low/medium verdicts, so that shape is the one held to 120 columns
        (the renderer prepends a 5-column gutter). A flagged/critical verdict,
        or one carrying "user approved", is longer and may wrap — those are the
        rare, high-attention rows where wrapping costs little.
        """
        from datus.cli.action_display.tool_content import _REVIEW_RATIONALE_MAX

        common_prefix = format_review_line(
            {"decision": "allow", "risk_level": "low", "confidence": 0.97, "rationale": ""}
        )
        assert 5 + len(common_prefix) + len(" \u00b7 ") + _REVIEW_RATIONALE_MAX <= 120

    def test_display_budget_matches_what_the_prompt_asks_for(self):
        """Guard against the two drifting apart on a later edit."""
        from datus.cli.action_display.tool_content import _REVIEW_RATIONALE_MAX
        from datus.tools.permission.auto_reviewer import _REVIEW_SYSTEM_PROMPT

        assert f"about {_REVIEW_RATIONALE_MAX} characters" in _REVIEW_SYSTEM_PROMPT

    def test_multiline_rationale_collapses_to_one_line(self):
        line = format_review_line(self._review(rationale="first\nsecond   third"))
        assert "\n" not in line
        assert "first second third" in line

    @pytest.mark.parametrize("review", [None, {}, "not a dict", 42])
    def test_missing_or_malformed_review_yields_empty(self, review):
        assert format_review_line(review) == ""

    def test_partial_payload_omits_absent_fields(self):
        """A verdict without risk/confidence still renders a usable line."""
        line = format_review_line({"outcome": "auto_allowed", "decision": "allow", "rationale": "fine"})
        assert line == "AI review ✓ passed · fine"


@pytest.mark.ci
class TestBuilderReviewLine:
    def test_reviewed_action_populates_review_line(self):
        builder = ToolCallContentBuilder()
        action = _make(
            input_data={"function_name": "bash", "arguments": {"command": "npm ci"}},
            output_data={
                "success": True,
                "permission_review": {"decision": "allow", "risk_level": "low", "rationale": "safe"},
            },
        )
        assert "AI review ✓ passed" in builder.build(action, verbose=False).review_line

    def test_unreviewed_action_leaves_review_line_empty(self):
        builder = ToolCallContentBuilder()
        action = _make(
            input_data={"function_name": "bash", "arguments": {"command": "npm ci"}},
            output_data={"success": True},
        )
        assert builder.build(action, verbose=False).review_line == ""

    def test_review_line_does_not_disturb_the_result_rows(self):
        """The review row is a separate field, so bash's line/overflow accounting
        for its own output is unaffected."""
        builder = ToolCallContentBuilder()
        raw = json.dumps({"success": 1, "result": "\n".join(f"line {i}" for i in range(10))})
        args = {"function_name": "bash", "arguments": {"command": "ls"}}
        plain = builder.build(_make(input_data=args, output_data={"raw_output": raw}), verbose=False)
        reviewed = builder.build(
            _make(
                input_data=args,
                output_data={
                    "raw_output": raw,
                    "permission_review": {"decision": "allow", "rationale": "safe"},
                },
            ),
            verbose=False,
        )
        assert plain.compact_result_overflow == 7
        assert reviewed.compact_result_lines == plain.compact_result_lines
        assert reviewed.compact_result_overflow == plain.compact_result_overflow


@pytest.mark.ci
class TestSemanticToolHeaders:
    """The ``tool(...)`` header for the five semantic tools.

    Without a registered formatter these fell to the generic fallback, which
    takes the first two non-empty args — for ``list_metrics`` that is the paging
    pair, the least informative thing the call carries — and quotes every value,
    so a list of metrics rendered as its Python repr.
    """

    def _header(self, function_name, arguments):
        a = _make(input_data={"function_name": function_name, "arguments": json.dumps(arguments)})
        tc = ToolCallContentBuilder().build(a, verbose=False)
        return tc.args_summary

    def test_list_metrics_hides_the_default_page(self):
        assert self._header("list_metrics", {"limit": 200, "offset": 0}) == ""

    def test_list_metrics_shows_the_path_and_a_real_offset(self):
        assert self._header("list_metrics", {"path": ["Finance", "Revenue"]}) == '"Finance/Revenue"'
        assert self._header("list_metrics", {"limit": 20, "offset": 40}) == "offset: 40"

    def test_get_metric_names_the_metric_positionally(self):
        assert self._header("get_metric", {"name": "area_score"}) == '"area_score"'

    def test_query_metrics_shows_what_was_measured_and_how_it_was_cut(self):
        header = self._header(
            "query_metrics",
            {
                "metrics": ["area_score"],
                "dimensions": ["metric_time", "kpi_cell.merge_area_name", "kpi_cell.merge_brand_name"],
                "time_granularity": "month",
                "time_start": "2026-08-01",
                "time_end": "2026-09-01",
            },
        )
        # ``metric_time`` renders as the grain it was asked at, the dataset
        # prefixes drop, and a whole calendar month collapses to the month.
        assert header == '"area_score" by month × merge_area_name, merge_brand_name · 2026-08'

    def test_query_metrics_keeps_a_window_that_is_not_a_whole_month(self):
        header = self._header(
            "query_metrics",
            {"metrics": ["revenue"], "time_start": "2026-08-01", "time_end": "2026-08-15"},
        )
        assert header == '"revenue" · 2026-08-01→2026-08-15'

    def test_query_metrics_counts_the_other_metrics(self):
        header = self._header("query_metrics", {"metrics": ["a", "b", "c"], "dimensions": ["region"]})
        assert header == '"a" +2 by region'

    def test_validate_semantic_hides_the_default_scope(self):
        assert self._header("validate_semantic", {"scope": "all"}) == ""
        assert self._header("validate_semantic", {"scope": "semantic_model"}) == '"semantic_model"'

    def test_a_formatter_showing_nothing_is_not_a_fallback(self):
        """An empty header is a decision, not a failure to find one.

        Treating "" as "no formatter matched" handed the line straight back to
        the generic fallback the formatter exists to replace — which is how
        ``list_metrics(limit: "200", offset: "0")`` survived having a formatter.
        """
        assert (
            tool_specific_args_summary(
                _make(input_data={"function_name": "list_metrics", "arguments": json.dumps({"limit": 200})})
            )
            == ""
        )
        assert (
            tool_specific_args_summary(
                _make(input_data={"function_name": "no_such_tool", "arguments": json.dumps({"a": 1})})
            )
            is None
        )
