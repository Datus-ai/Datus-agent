# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Unit tests for report artifact tools.

Covers:
* Create and explicitly target existing report artifacts.
* ``save_query`` — column inference, SQL persistence, schema validation,
  datasource resolution failures, slug overwrite.
* ``validate_render`` — entry point check, sqlId cross-check, allowed bare
  specifiers, relative import resolution, escape detection, unreferenced-
  file warnings.
* ``ReportFilesystemFuncTool`` — deny rules for ``queries/*``, .jsx/.js/.css
  extension allowlist under ``render/``.

No mocks; we use a real SQLite database wired through ``DBFuncTool`` so
``save_query`` exercises the same code path it will in production.
"""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pytest

from datus.tools.func_tool import DBFuncTool, ReportArtifactTools, ReportFilesystemFuncTool
from datus.tools.func_tool.report_artifact_tools import (
    _atomic_write_text,
    _infer_column_type,
    _query_rows_and_columns,
    _resolve_relative_import,
)


@pytest.mark.parametrize("overwrite", [True, False])
def test_atomic_write_preserves_existing_file_unless_overwrite_is_enabled(tmp_path, overwrite):
    target = tmp_path / "model.yml"
    _atomic_write_text(target, "original\r\n", overwrite=False)
    if overwrite:
        _atomic_write_text(target, "replacement\r\n")
        assert target.read_bytes() == b"replacement\r\n"
    else:
        with pytest.raises(FileExistsError):
            _atomic_write_text(target, "replacement\r\n", overwrite=False)
        assert target.read_bytes() == b"original\r\n"
    assert list(tmp_path.iterdir()) == [target]


def test_concurrent_exclusive_writes_publish_one_complete_file(tmp_path):
    target = tmp_path / "model.yml"

    def write(index):
        content = f"model {index}\r\n" * 1000
        try:
            _atomic_write_text(target, content, overwrite=False)
            return content.encode()
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(write, range(24)))
    winners = [content for content in results if content is not None]
    assert winners == [target.read_bytes()]
    assert list(tmp_path.iterdir()) == [target]


# ----------------------------------------------------------------------------- #
# Fixtures                                                                      #
# ----------------------------------------------------------------------------- #


@pytest.fixture
def sqlite_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "demo.sqlite"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE sales (store_name TEXT, month INTEGER, sales REAL, growth REAL, asof TEXT)")
        conn.executemany(
            "INSERT INTO sales VALUES (?,?,?,?,?)",
            [
                ("Manhattan #1", 1, 1000.98, 0.18, "2026-01-01"),
                ("Brooklyn #3", 1, 3000.24, -0.05, "2026-01-01"),
                ("Manhattan #1", 2, 1200.50, 0.10, "2026-02-01"),
            ],
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    root.mkdir()
    return root


@pytest.fixture
def db_func_tool(sqlite_db: Path) -> DBFuncTool:
    from datus.tools.db_tools.config import SQLiteConfig
    from datus.tools.db_tools.sqlite_connector import SQLiteConnector

    connector = SQLiteConnector(SQLiteConfig(db_path=str(sqlite_db)))
    return DBFuncTool(connector_or_manager=connector)


@pytest.fixture
def unbound_tools(db_func_tool: DBFuncTool, project_root: Path) -> ReportArtifactTools:
    agent_config = SimpleNamespace(project_root=str(project_root))
    return ReportArtifactTools(agent_config=agent_config, db_func_tool=db_func_tool)


@pytest.fixture
def report_tools(unbound_tools: ReportArtifactTools) -> ReportArtifactTools:
    result = unbound_tools.start_new_report(
        slug="demo_test",
        name="demo test",
        description="Smoke-test report used by the report-artifact-tools unit tests.",
    )
    assert result.success == 1, result.error
    return unbound_tools


def test_sql_save_prepares_metadata_for_repeated_large_report_previews(report_tools, project_root, monkeypatch):
    import hashlib

    from datus.utils import artifact_preview

    paths = []
    for index in range(129):
        result = report_tools.save_query(
            name=f"q{index}",
            sql=f"SELECT {index} AS value",
            goal="Read a saved value",
            hypothesis="The saved result matches the SQL value.",
        )
        assert result.success == 1, result.error
        path = project_root / result.result["json_path"]
        paths.append(path)
        cached = json.loads((path.parent.parent / ".datus" / "preview" / path.name).read_text())
        metadata = json.loads(cached["metadata"])
        assert metadata["result_revision"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert metadata["row_count"] == 1
        assert "rows" not in metadata

    def fallback(*_args):
        pytest.fail("Newly saved SQL queries must not parse full results during preview")

    monkeypatch.setattr(artifact_preview, "_cached_metadata", fallback)
    for _ in range(2):
        for path in paths:
            metadata = json.loads(artifact_preview.read_preview_file(path, f"queries/{path.name}"))
            assert metadata["columns"] == [{"name": "value", "type": "integer"}]


# ----------------------------------------------------------------------------- #
# helpers                                                                       #
# ----------------------------------------------------------------------------- #


class TestResolveRelativeImport:
    """Static path resolution must agree with the iframe runtime's resolver."""

    @pytest.mark.parametrize(
        "caller, spec, keys, expected",
        [
            ("app", "./kpi-banner", {"app", "kpi-banner"}, "kpi-banner"),
            ("app", "./kpi-banner.jsx", {"app", "kpi-banner"}, "kpi-banner"),
            ("app", "./charts/trend", {"app", "charts/trend"}, "charts/trend"),
            ("charts/trend", "./line", {"charts/trend", "charts/line"}, "charts/line"),
            ("charts/trend", "../shared/colors", {"charts/trend", "shared/colors"}, "shared/colors"),
            ("app", "./shared", {"app", "shared/index"}, "shared/index"),
        ],
    )
    def test_resolves(self, caller, spec, keys, expected):
        assert _resolve_relative_import(caller, spec, keys) == expected

    @pytest.mark.parametrize(
        "caller, spec, keys",
        [
            ("app", "./missing", {"app"}),
            ("app", "../escape", {"app"}),
            ("charts/trend", "../../escape", {"charts/trend"}),
        ],
    )
    def test_unresolvable(self, caller, spec, keys):
        assert _resolve_relative_import(caller, spec, keys) is None


# ----------------------------------------------------------------------------- #
# start_new_report / report_slug                                       #
# ----------------------------------------------------------------------------- #


class TestStartNewReport:
    def test_uses_supplied_slug_and_writes_manifest(self, unbound_tools: ReportArtifactTools, project_root: Path):
        result = unbound_tools.start_new_report(
            slug="east_sales_q1",
            name="east sales",
            description="Quarterly review of east-region direct sales.",
        )
        assert result.success == 1
        payload = result.result
        assert payload["report_slug"] == "east_sales_q1"
        assert payload["mode"] == "new"
        assert payload["report_dir"] == "reports/east_sales_q1"
        assert payload["render_dir"] == "reports/east_sales_q1/render"
        assert payload["queries_dir"] == "reports/east_sales_q1/queries"
        assert payload["manifest_path"] == "reports/east_sales_q1/manifest.json"

        assert unbound_tools.report_slug == "east_sales_q1"
        assert unbound_tools.mode == "new"
        assert (project_root / "reports" / "east_sales_q1" / "queries").is_dir()
        assert (project_root / "reports" / "east_sales_q1" / "render").is_dir()

        manifest_path = project_root / "reports" / "east_sales_q1" / "manifest.json"
        assert manifest_path.is_file()
        import json as _json

        manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["slug"] == "east_sales_q1"
        assert manifest["name"] == "east sales"
        assert manifest["description"] == "Quarterly review of east-region direct sales."
        assert manifest["kind"] == "report"
        assert manifest["created_at"].endswith("Z")

    def test_chinese_name_is_preserved_in_manifest(self, unbound_tools: ReportArtifactTools, project_root: Path):
        # The slug is always pure ASCII; the manifest's display name preserves
        # the original (potentially Chinese) text verbatim.
        result = unbound_tools.start_new_report(
            slug="sales_q1_review",
            name="销售季度复盘",
            description="第一季度区域销售业绩复盘。",
        )
        assert result.success == 1, result.error
        import json as _json

        manifest = _json.loads(
            (project_root / "reports" / "sales_q1_review" / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["slug"] == "sales_q1_review"
        assert manifest["name"] == "销售季度复盘"

    def test_empty_name_rejected(self, unbound_tools: ReportArtifactTools):
        result = unbound_tools.start_new_report(slug="ok", name="", description="x")
        assert result.success == 0
        assert "name" in (result.error or "").lower()

    def test_empty_description_rejected(self, unbound_tools: ReportArtifactTools):
        result = unbound_tools.start_new_report(slug="ok", name="ok name", description="   ")
        assert result.success == 0
        assert "description" in (result.error or "").lower()

    @pytest.mark.parametrize(
        "bad_slug",
        [
            "",  # empty
            "Has-Hyphen",  # uppercase + dash
            "has space",  # whitespace
            "中文",  # non-ASCII
            "a" * 81,  # length cap
        ],
    )
    def test_invalid_slug_rejected(self, unbound_tools: ReportArtifactTools, bad_slug: str):
        result = unbound_tools.start_new_report(slug=bad_slug, name="ok", description="ok")
        assert result.success == 0
        assert "slug" in (result.error or "").lower()

    def test_existing_directory_rejected(self, unbound_tools: ReportArtifactTools, project_root: Path):
        (project_root / "reports" / "preexisting").mkdir(parents=True)
        result = unbound_tools.start_new_report(slug="preexisting", name="x", description="y")
        assert result.success == 0
        assert "already exists" in (result.error or "").lower()


class TestExistingReportTarget:
    def test_rejects_missing_directory(self, unbound_tools: ReportArtifactTools):
        result = unbound_tools.validate_render("nope")
        assert result.success == 0
        assert "not found" in (result.error or "").lower()
        assert unbound_tools.report_slug is None

    def test_rejects_incomplete_directory_without_manifest(
        self, unbound_tools: ReportArtifactTools, project_root: Path
    ):
        incomplete = project_root / "reports" / "partial"
        (incomplete / "queries").mkdir(parents=True)
        (incomplete / "render").mkdir()
        result = unbound_tools.validate_render("partial")
        assert result.success == 0
        assert "manifest" in (result.error or "")
        assert unbound_tools.report_slug is None

    def test_rejects_invalid_slug_format(self, unbound_tools: ReportArtifactTools):
        result = unbound_tools.validate_render("Not-A-Valid-Slug!")
        assert result.success == 0
        assert "match" in (result.error or "").lower()


class TestRequireActive:
    def test_save_query_rejects_when_unbound(self, unbound_tools: ReportArtifactTools):
        # Required brief args (goal/hypothesis) are present to prove the
        # binding check runs BEFORE the arg validation — even a fully-valid
        # call must be rejected when no report is bound.
        result = unbound_tools.save_query(
            name="q",
            sql="SELECT 1 AS a",
            goal="trivial sanity query",
            hypothesis="trivial single-row sanity result",
        )
        assert result.success == 0
        error = (result.error or "").lower()
        assert "report_slug" in error

    def test_validate_render_rejects_when_unbound(self, unbound_tools: ReportArtifactTools):
        result = unbound_tools.validate_render()
        assert result.success == 0
        assert "report_slug" in (result.error or "").lower()


# ----------------------------------------------------------------------------- #
# _infer_column_type                                                            #
# ----------------------------------------------------------------------------- #


class TestInferColumnType:
    def test_all_none_is_string(self):
        assert _infer_column_type([None, None]) == "string"

    def test_all_booleans(self):
        assert _infer_column_type([True, False, True]) == "boolean"

    def test_all_integers(self):
        assert _infer_column_type([1, 2, 3]) == "integer"

    def test_mixed_int_float_is_number(self):
        assert _infer_column_type([1, 2.5, 3]) == "number"

    def test_iso_date_strings(self):
        assert _infer_column_type(["2026-01-01", "2026-02-01"]) == "date"

    def test_iso_datetime_strings(self):
        assert _infer_column_type(["2026-01-01T10:00:00Z", "2026-02-01T11:00:00Z"]) == "date"

    def test_falls_back_to_string(self):
        assert _infer_column_type(["alpha", "beta"]) == "string"


# ----------------------------------------------------------------------------- #
# save_query                                                                    #
# ----------------------------------------------------------------------------- #


class TestSaveQuery:
    @pytest.mark.parametrize(
        ("unit", "repeats", "fits"),
        [("a", 1024 * 1024, False), ("\0", 256 * 1024, False), ('名\n"\\', 40000, True)],
        ids=["plain-too-large", "escaped-too-large", "fits"],
    )
    def test_large_text_cell_is_encoded_in_bounded_pieces(self, tmp_path, monkeypatch, unit, repeats, fits):
        import hashlib

        from datus.tools.func_tool import report_artifact_tools as tools

        payload = {"rows": [{"text": unit * repeats}]}
        expected = json.dumps(payload, ensure_ascii=False, indent=2).encode() if fits else None
        monkeypatch.setattr(tools, "_MAX_QUERY_BYTES", 512 * 1024)
        escape = json.encoder.encode_basestring

        def bounded_escape(part):
            assert len(part) <= 64 * 1024, "escaped a full large scalar"
            return escape(part)

        monkeypatch.setattr(json.encoder, "encode_basestring", bounded_escape)
        path = tmp_path / "result.json"
        if expected is None:
            with pytest.raises(tools._QueryResultTooLarge):
                tools._write_staged_query_json(path, payload)
        else:
            assert tools._write_staged_query_json(path, payload) == hashlib.sha256(expected).hexdigest()
            assert path.read_bytes() == expected

    def test_utf8_byte_limit_preserves_previous_bundle(self, report_tools, monkeypatch):
        from datus.tools.func_tool import report_artifact_tools

        monkeypatch.setattr(report_artifact_tools, "utc_now_iso", lambda: "2026-12-08T11:00:00Z")
        args = dict(name="labels", goal="Read label", hypothesis="Label has multiple UTF-8 bytes")
        # U+2603 occupies three UTF-8 bytes but only one character.
        sql = "SELECT '\u2603' AS label"
        result = report_tools.save_query(sql=sql, **args)
        assert result.success == 1, result.error
        paths = sorted(report_tools.queries_dir.glob("labels.*"))
        original = {p: p.read_bytes() for p in paths}
        data_path = report_tools.queries_dir / "labels.json"
        expected = json.dumps(json.loads(original[data_path]), ensure_ascii=False, indent=2).encode("utf-8")
        assert original[data_path] == expected
        monkeypatch.setattr(report_artifact_tools, "_MAX_QUERY_BYTES", len(expected))
        result = report_tools.save_query(sql=sql, **args)
        assert result.success == 1, result.error
        monkeypatch.setattr(report_artifact_tools, "_MAX_QUERY_BYTES", len(expected) - 1)
        result = report_tools.save_query(sql=sql, **{**args, "goal": "Changed SQL header"})
        assert result.success == 0
        assert "Aggregate or LIMIT" in result.error
        assert {p: p.read_bytes() for p in paths} == original

    def test_invalid_brief_preserves_existing_query(self, report_tools):
        save = report_tools.save_query
        args = dict(name="sales", goal="Compare sales", hypothesis="Sales increased")
        assert save(sql="SELECT 1 AS total", **args).success == 1
        queries = report_tools.queries_dir
        before = {p.name: p.read_bytes() for p in queries.iterdir()}
        failed = save(sql="SELECT 2 AS total", caveats="x" * 501, **args)
        assert failed.success == 0 and "brief" in failed.error
        assert {p.name: p.read_bytes() for p in queries.iterdir()} == before

    def test_preserves_mixed_sqlite_values(self, report_tools: ReportArtifactTools, project_root: Path):
        result = report_tools.save_query(
            name="mixed_values",
            sql="SELECT 7 AS value, X'6f6b' AS detail UNION ALL SELECT 'unknown', X'ff'",
            goal="Inspect mixed data values",
            hypothesis="The query returns a number and a status in the same column.",
        )

        assert result.success == 1, result.error
        saved = json.loads((project_root / result.result["json_path"]).read_text(encoding="utf-8"))
        assert saved["rows"] == [{"value": 7, "detail": "ok"}, {"value": "unknown", "detail": "ff"}]

    def test_saves_projection_when_no_rows_match(self, report_tools: ReportArtifactTools, project_root: Path):
        result = report_tools.save_query(
            name="unmatched_sales",
            sql="SELECT store_name, sales FROM sales WHERE month = 99",
            goal="Sales in the selected month",
            hypothesis="No sales were recorded in that month.",
        )

        assert result.success == 1, result.error
        saved = json.loads((project_root / result.result["json_path"]).read_text(encoding="utf-8"))
        assert saved["row_count"] == 0
        assert saved["rows"] == []
        assert [column["name"] for column in saved["columns"]] == ["store_name", "sales"]

    @pytest.mark.parametrize(
        "predicate, expected_rows",
        [("TRUE", [{"qty": 7, "order_date": "2026-01-01"}]), ("FALSE", [])],
    )
    def test_preserves_duckdb_projection(self, project_root: Path, predicate: str, expected_rows: list):
        from datus.tools.db_tools.config import DuckDBConfig
        from datus.tools.db_tools.duckdb_connector import DuckdbConnector

        connector = DuckdbConnector(DuckDBConfig(db_path=str(project_root / "orders.duckdb")))
        db = DBFuncTool(connector_or_manager=connector)
        try:
            tools = ReportArtifactTools(agent_config=SimpleNamespace(project_root=str(project_root)), db_func_tool=db)
            started = tools.start_new_report("orders", "Orders", "Orders in the selected period")
            assert started.success == 1, started.error
            result = tools.save_query(
                name="orders",
                sql=f"SELECT 1 AS qty, 7 AS qty, DATE '2026-01-01' AS order_date WHERE {predicate}",
                goal="Orders in the selected period",
                hypothesis="The projection includes quantity and order date.",
            )

            assert result.success == 1, result.error
            saved = json.loads((project_root / result.result["json_path"]).read_text(encoding="utf-8"))
            assert saved["row_count"] == len(expected_rows)
            assert saved["rows"] == expected_rows
            assert saved["columns"] == [{"name": "qty", "type": "integer"}, {"name": "order_date", "type": "date"}]
        finally:
            db.close()

    def test_persists_sql_and_json(self, report_tools: ReportArtifactTools, project_root: Path):
        result = report_tools.save_query(
            name="sales_by_store",
            sql="SELECT store_name, month, sales, growth FROM sales ORDER BY store_name, month",
            goal="Monthly sales by store",
            hypothesis="Sales vary materially by store within the same month.",
        )
        assert result.success == 1
        payload = result.result
        assert payload["name"] == "sales_by_store"
        assert payload["data_ref"] == "queries/sales_by_store"
        assert payload["row_count"] == 3
        # The brief sidecar lands alongside the .sql / .json files.
        assert payload["brief_path"].endswith("sales_by_store.brief.json")

        report_slug = report_tools.report_slug or ""
        assert report_slug == "demo_test"
        sql_file = project_root / "reports" / report_slug / "queries" / "sales_by_store.sql"
        json_file = project_root / "reports" / report_slug / "queries" / "sales_by_store.json"
        brief_file = project_root / "reports" / report_slug / "queries" / "sales_by_store.brief.json"
        assert sql_file.exists()
        assert json_file.exists()
        assert brief_file.exists()
        # ``goal`` becomes the first SQL header comment (same slot the
        # legacy ``description`` populated) but is no longer persisted
        # separately in the brief file.
        first_line = sql_file.read_text(encoding="utf-8").splitlines()[0]
        assert first_line == "-- Monthly sales by store"
        import json as _json

        brief_payload = _json.loads(brief_file.read_text(encoding="utf-8"))
        # Legacy fields were trimmed from the brief schema — see schema tests.
        assert "goal" not in brief_payload
        assert "datasource" not in brief_payload
        assert "created_at" not in brief_payload

    def test_invalid_slug_rejected(self, report_tools: ReportArtifactTools):
        result = report_tools.save_query(
            name="Bad Name!",
            sql="SELECT 1 AS a",
            goal="trivial sanity query",
            hypothesis="trivial single-row sanity result",
        )
        assert result.success == 0
        assert "match" in (result.error or "")

    def test_empty_sql_rejected(self, report_tools: ReportArtifactTools):
        # SQL validation runs before goal/hypothesis checks — omit them on
        # purpose to prove the empty-SQL branch is the trigger.
        result = report_tools.save_query(name="empty", sql="   ", goal="", hypothesis="")
        assert result.success == 0
        assert "sql" in (result.error or "").lower()

    def test_empty_goal_rejected(self, report_tools: ReportArtifactTools):
        result = report_tools.save_query(
            name="no_goal",
            sql="SELECT 1 AS a",
            goal="   ",
            hypothesis="trivial single-row sanity result",
        )
        assert result.success == 0
        assert "goal" in (result.error or "").lower()

    def test_empty_hypothesis_rejected(self, report_tools: ReportArtifactTools):
        result = report_tools.save_query(
            name="no_hypothesis",
            sql="SELECT 1 AS a",
            goal="trivial sanity query",
            hypothesis="   ",
        )
        assert result.success == 0
        assert "hypothesis" in (result.error or "").lower()

    def test_uses_recorded_in_brief_file(self, report_tools: ReportArtifactTools, project_root: Path):
        """``uses`` dict round-trips through coerce_uses_arg into the brief sidecar."""
        result = report_tools.save_query(
            name="sales_by_store2",
            sql="SELECT store_name FROM sales",
            goal="store list",
            hypothesis="store names are unique within the dataset",
            uses={
                "metrics": [{"path": ["Sales"], "name": "total_sales"}],
                "reference_sql": [{"path": ["Templates"], "name": "sales_query"}],
            },
        )
        assert result.success == 1, result.error
        brief_file = (
            project_root / "reports" / (report_tools.report_slug or "") / "queries" / "sales_by_store2.brief.json"
        )
        import json as _json

        data = _json.loads(brief_file.read_text(encoding="utf-8"))
        assert data["uses"]["metrics"] == [{"path": ["Sales"], "name": "total_sales"}]
        assert data["uses"]["reference_sql"] == [{"path": ["Templates"], "name": "sales_query"}]

    def test_write_operations_rejected(self, report_tools: ReportArtifactTools):
        result = report_tools.save_query(
            name="delete_attempt",
            sql="DELETE FROM sales WHERE 1=1",
            goal="attempt a write",
            hypothesis="connector should refuse the mutation",
        )
        assert result.success == 0
        assert "read-only" in (result.error or "").lower()


# ----------------------------------------------------------------------------- #
# validate_render                                                               #
# ----------------------------------------------------------------------------- #


def _write_render(project_root: Path, report_slug: str, files: dict[str, str]) -> Path:
    render = project_root / "reports" / report_slug / "render"
    render.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = render / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return render


_VALID_APP_JSX = """\
import React from 'react';
import KpiBanner from './kpi-banner';
import { useDatusArtifact } from '@datus/web-artifact';

export default function App() {
  const { useQuerySql } = useDatusArtifact();
  const { data } = useQuerySql('queries/sales_by_store');
  return React.createElement(KpiBanner, { rows: data?.rows ?? [] });
}
"""

_VALID_KPI_BANNER_JSX = """\
import React from 'react';
import { TrendingUp } from 'lucide-react';

export default function KpiBanner({ rows }) {
  return React.createElement('div', null, rows.length, ' rows');
}
"""


class TestValidateRender:
    @pytest.mark.parametrize("extra,success", [("sales_by_store", 1), ("missing", 0)])
    def test_validates_additional_declared_sources(
        self, report_tools: ReportArtifactTools, project_root: Path, extra, success
    ):
        saved = report_tools.save_query(
            name="sales_by_store", sql="SELECT store_name FROM sales", goal="Stores", hypothesis="Saved stores"
        )
        assert saved.success == 1, saved.error
        source = (
            "import { ChartCard } from '@datus/web-artifact';\n"
            "export default function App() { return ("
            '<ChartCard chartId="combined" chartType="line" sqlId="queries/sales_by_store" '
            f'queryIds={{["queries/{extra}"]}}><div /></ChartCard>); }}'
        )
        _write_render(project_root, report_tools.report_slug, {"app.jsx": source})
        result = report_tools.validate_render()
        assert result.success == success, result.error
        assert ("queryIds" in (result.error or "")) == (not success)

    def test_happy_path(self, report_tools: ReportArtifactTools, project_root: Path):
        report_tools.save_query(
            name="sales_by_store",
            sql="SELECT store_name FROM sales",
            goal="list store names",
            hypothesis="store names are stable identifiers within the dataset",
        )
        _write_render(
            project_root,
            report_tools.report_slug,
            {
                "app.jsx": _VALID_APP_JSX,
                "kpi-banner.jsx": _VALID_KPI_BANNER_JSX,
            },
        )

        result = report_tools.validate_render()
        assert result.success == 1, result.error
        assert result.result["app_jsx_path"].endswith("render/app.jsx")
        assert "queries/sales_by_store" in result.result["query_refs"]
        # All files reachable from app.jsx → no warnings.
        assert result.result["warnings"] == []
        # Kind + slug let the frontend refresh the preview immediately.
        assert result.result["artifact_kind"] == "report"
        assert result.result["artifact_slug"] == report_tools.report_slug

    def test_rejects_missing_app_jsx(self, report_tools: ReportArtifactTools, project_root: Path):
        _write_render(project_root, report_tools.report_slug, {"kpi-banner.jsx": _VALID_KPI_BANNER_JSX})
        result = report_tools.validate_render()
        assert result.success == 0
        assert "render/app.jsx" in (result.error or "")

    def test_rejects_empty_render_dir(self, report_tools: ReportArtifactTools):
        result = report_tools.validate_render()
        assert result.success == 0
        assert "no .jsx" in (result.error or "")

    def test_rejects_missing_default_export(self, report_tools: ReportArtifactTools, project_root: Path):
        report_tools.save_query(
            name="sales_by_store",
            sql="SELECT store_name FROM sales",
            goal="list store names",
            hypothesis="store names are stable identifiers within the dataset",
        )
        no_default = "import React from 'react';\nfunction App() { return null; }\n"
        _write_render(project_root, report_tools.report_slug, {"app.jsx": no_default})
        result = report_tools.validate_render()
        assert result.success == 0
        assert "export default" in (result.error or "")

    def test_rejects_hook_below_an_early_return(self, report_tools: ReportArtifactTools, project_root: Path):
        report_tools.save_query(
            name="sales_by_store",
            sql="SELECT store_name FROM sales",
            goal="list store names",
            hypothesis="store names are stable identifiers within the dataset",
        )
        early_return = """\
import React from 'react';
import { useDatusArtifact } from '@datus/web-artifact';

export default function App() {
  const { useQuerySql } = useDatusArtifact();
  const { data, loading } = useQuerySql('queries/sales_by_store');
  if (loading) return null;
  const rows = React.useMemo(() => data?.rows ?? [], [data]);
  return React.createElement('div', null, rows.length);
}
"""
        _write_render(project_root, report_tools.report_slug, {"app.jsx": early_return})
        result = report_tools.validate_render()
        assert result.success == 0
        assert "useMemo() on line 8" in (result.error or "")
        assert "line 7" in (result.error or "")

    def test_accepts_a_guard_that_sits_below_every_hook(self, report_tools: ReportArtifactTools, project_root: Path):
        report_tools.save_query(
            name="sales_by_store",
            sql="SELECT store_name FROM sales",
            goal="list store names",
            hypothesis="store names are stable identifiers within the dataset",
        )
        correct = """\
import React from 'react';
import { useDatusArtifact } from '@datus/web-artifact';

export default function App() {
  const { useQuerySql } = useDatusArtifact();
  const { data, loading } = useQuerySql('queries/sales_by_store');
  const rows = React.useMemo(() => data?.rows ?? [], [data]);
  const fmt = (v) => { if (v == null) return '-'; return String(v); };
  if (loading) return null;
  return React.createElement('div', null, fmt(rows.length));
}
"""
        _write_render(project_root, report_tools.report_slug, {"app.jsx": correct})
        result = report_tools.validate_render()
        assert result.success == 1, result.error

    def test_rejects_dangling_sqlid(self, report_tools: ReportArtifactTools, project_root: Path):
        _write_render(
            project_root,
            report_tools.report_slug,
            {"app.jsx": _VALID_APP_JSX, "kpi-banner.jsx": _VALID_KPI_BANNER_JSX},
        )
        # No save_query → queries/sales_by_store.json does NOT exist.
        result = report_tools.validate_render()
        assert result.success == 0
        assert "queries/sales_by_store" in (result.error or "")

    def test_rejects_disallowed_bare_import(self, report_tools: ReportArtifactTools, project_root: Path):
        report_tools.save_query(
            name="sales_by_store",
            sql="SELECT store_name FROM sales",
            goal="list store names",
            hypothesis="store names are stable identifiers within the dataset",
        )
        bad_app = (
            "import React from 'react';\n"
            "import _ from 'lodash';\n"  # not allowed
            "import { useDatusArtifact } from '@datus/web-artifact';\n"
            "export default function App() {\n"
            "  const { useQuerySql } = useDatusArtifact();\n"
            "  useQuerySql('queries/sales_by_store');\n"
            "  return null;\n"
            "}\n"
        )
        _write_render(project_root, report_tools.report_slug, {"app.jsx": bad_app})
        result = report_tools.validate_render()
        assert result.success == 0
        assert "lodash" in (result.error or "")

    def test_rejects_unresolved_relative_import(self, report_tools: ReportArtifactTools, project_root: Path):
        report_tools.save_query(
            name="sales_by_store",
            sql="SELECT store_name FROM sales",
            goal="list store names",
            hypothesis="store names are stable identifiers within the dataset",
        )
        bad_app = _VALID_APP_JSX  # imports ./kpi-banner but we don't write it
        _write_render(project_root, report_tools.report_slug, {"app.jsx": bad_app})
        result = report_tools.validate_render()
        assert result.success == 0
        assert "./kpi-banner" in (result.error or "")
        assert "does not resolve" in (result.error or "")

    def test_rejects_escape_relative_import(self, report_tools: ReportArtifactTools, project_root: Path):
        report_tools.save_query(
            name="sales_by_store",
            sql="SELECT store_name FROM sales",
            goal="list store names",
            hypothesis="store names are stable identifiers within the dataset",
        )
        escape = (
            "import React from 'react';\n"
            "import x from '../../../etc/passwd';\n"
            "import { useDatusArtifact } from '@datus/web-artifact';\n"
            "export default function App() {\n"
            "  const { useQuerySql } = useDatusArtifact();\n"
            "  useQuerySql('queries/sales_by_store');\n"
            "  return null;\n"
            "}\n"
        )
        _write_render(project_root, report_tools.report_slug, {"app.jsx": escape})
        result = report_tools.validate_render()
        assert result.success == 0
        # Either rejected as unresolved or as escape — both end in "does not resolve".
        assert "does not resolve" in (result.error or "")

    def test_reports_unreferenced_files_as_warnings(self, report_tools: ReportArtifactTools, project_root: Path):
        """Files not reachable from app.jsx should surface as warnings, not block validation."""
        report_tools.save_query(
            name="sales_by_store",
            sql="SELECT store_name FROM sales",
            goal="list store names",
            hypothesis="store names are stable identifiers within the dataset",
        )
        minimal_app = (
            "import React from 'react';\n"
            "import { useDatusArtifact } from '@datus/web-artifact';\n"
            "export default function App() {\n"
            "  const { useQuerySql } = useDatusArtifact();\n"
            "  useQuerySql('queries/sales_by_store');\n"
            "  return null;\n"
            "}\n"
        )
        _write_render(
            project_root,
            report_tools.report_slug,
            {
                "app.jsx": minimal_app,
                "legacy.jsx": "import React from 'react';\nexport default function L() { return null; }\n",
            },
        )
        result = report_tools.validate_render()
        assert result.success == 1, result.error
        assert any("legacy.jsx" in w for w in result.result["warnings"])

    def test_subdirectory_imports_resolve(self, report_tools: ReportArtifactTools, project_root: Path):
        report_tools.save_query(
            name="sales_by_store",
            sql="SELECT store_name FROM sales",
            goal="list store names",
            hypothesis="store names are stable identifiers within the dataset",
        )
        app = (
            "import React from 'react';\n"
            "import Trend from './charts/trend';\n"
            "import { useDatusArtifact } from '@datus/web-artifact';\n"
            "export default function App() {\n"
            "  const { useQuerySql } = useDatusArtifact();\n"
            "  useQuerySql('queries/sales_by_store');\n"
            "  return React.createElement(Trend, null);\n"
            "}\n"
        )
        trend = (
            "import React from 'react';\n"
            "import { COLORS } from '../shared/colors';\n"
            "export default function Trend() { return React.createElement('div', { style: { color: COLORS.primary } }); }\n"
        )
        colors = "export const COLORS = { primary: '#1A56DB' };\n"
        _write_render(
            project_root,
            report_tools.report_slug,
            {
                "app.jsx": app,
                "charts/trend.jsx": trend,
                "shared/colors.js": colors,
            },
        )
        result = report_tools.validate_render()
        assert result.success == 1, result.error
        assert result.result["warnings"] == []
        names = result.result["render_files"]
        assert "render/app.jsx" in names
        assert "render/charts/trend.jsx" in names
        assert "render/shared/colors.js" in names

    def test_template_string_sqlid_skipped(self, report_tools: ReportArtifactTools, project_root: Path):
        """Template-string sqlIds are runtime-resolved and must not block validation."""
        report_tools.save_query(
            name="sales_by_store",
            sql="SELECT store_name FROM sales",
            goal="list store names",
            hypothesis="store names are stable identifiers within the dataset",
        )
        app_with_template = (
            "import React, { useState } from 'react';\n"
            "import { useDatusArtifact } from '@datus/web-artifact';\n"
            "const MONTHS = ['jan', 'feb'];\n"
            "export default function App() {\n"
            "  const { useQuerySql } = useDatusArtifact();\n"
            "  const [m] = useState('jan');\n"
            "  useQuerySql('queries/sales_by_store');\n"
            "  useQuerySql(`queries/sales_by_month_${m}`);\n"
            "  return null;\n"
            "}\n"
        )
        _write_render(project_root, report_tools.report_slug, {"app.jsx": app_with_template})
        result = report_tools.validate_render()
        assert result.success == 1, result.error
        # Only the literal slug appears in query_refs.
        assert result.result["query_refs"] == ["queries/sales_by_store"]


# ----------------------------------------------------------------------------- #
# Card primitives (<ChartCard> / <BlockHandle>) inside a report render tree      #
# ----------------------------------------------------------------------------- #


def _cards_app_jsx(body: str) -> str:
    """An ``app.jsx`` whose single query is ``queries/sales_by_store``."""
    return f"""\
import React from 'react';
import {{ ChartCard, BlockHandle, useDatusArtifact }} from '@datus/web-artifact';

export default function App() {{
  const {{ useQuerySql }} = useDatusArtifact();
  const {{ data }} = useQuerySql('queries/sales_by_store');
  return (
    <div>
{body}
    </div>
  );
}}
"""


class TestValidateRenderCards:
    """Reports get the same card audit dashboards have.

    Before this, ``validate_render`` for a report checked imports, hooks
    and query refs but never looked at the card primitives — so a
    duplicated or malformed id shipped, and only misbehaved once a reader
    clicked the block in the published viewer.
    """

    @pytest.fixture(autouse=True)
    def _saved_query(self, report_tools: ReportArtifactTools):
        report_tools.save_query(
            name="sales_by_store",
            sql="SELECT store_name FROM sales",
            goal="list store names",
            hypothesis="store names are stable identifiers within the dataset",
        )

    def test_valid_cards_land_in_the_registry(self, report_tools: ReportArtifactTools, project_root: Path):
        body = """\
      <ChartCard chartId="store_sales" sqlId="queries/sales_by_store" chartType="bar" data={data}>
        <div />
      </ChartCard>
      <BlockHandle handleId="total_revenue" name="Total revenue" kind="kpi" sqlId="queries/sales_by_store">
        <div />
      </BlockHandle>"""
        _write_render(project_root, report_tools.report_slug, {"app.jsx": _cards_app_jsx(body)})

        result = report_tools.validate_render()
        assert result.success == 1, result.error
        assert result.result["cards"] == [
            {"chart_id": "store_sales", "jsx_path": "render/app.jsx", "kind": "chart"},
            {"chart_id": "total_revenue", "jsx_path": "render/app.jsx", "kind": "kpi"},
        ]

    def test_duplicate_ids_across_primitives_rejected(self, report_tools: ReportArtifactTools, project_root: Path):
        # The failure this whole audit exists for: two blocks minting the
        # same chip, the second of which de-dupes away in the chat input.
        body = """\
      <ChartCard chartId="store_sales" sqlId="queries/sales_by_store" chartType="bar" data={data}>
        <div />
      </ChartCard>
      <BlockHandle handleId="store_sales" name="Total revenue" kind="kpi">
        <div />
      </BlockHandle>"""
        _write_render(project_root, report_tools.report_slug, {"app.jsx": _cards_app_jsx(body)})

        result = report_tools.validate_render()
        assert result.success == 0
        assert "duplicates" in (result.error or "")

    def test_malformed_handle_id_rejected(self, report_tools: ReportArtifactTools, project_root: Path):
        body = """\
      <BlockHandle handleId="Total Revenue" name="Total revenue" kind="kpi">
        <div />
      </BlockHandle>"""
        _write_render(project_root, report_tools.report_slug, {"app.jsx": _cards_app_jsx(body)})

        result = report_tools.validate_render()
        assert result.success == 0
        assert "handleId" in (result.error or "")

    def test_chart_card_missing_props_rejected(self, report_tools: ReportArtifactTools, project_root: Path):
        body = """\
      <ChartCard sqlId="queries/sales_by_store" data={data}>
        <div />
      </ChartCard>"""
        _write_render(project_root, report_tools.report_slug, {"app.jsx": _cards_app_jsx(body)})

        result = report_tools.validate_render()
        assert result.success == 0
        assert "chartId" in (result.error or "")

    def test_dangling_card_sql_id_names_the_report_saver(self, report_tools: ReportArtifactTools, project_root: Path):
        # Wording is kind-specific: a report saves results via save_query,
        # not templates via save_query_template.
        body = """\
      <ChartCard chartId="store_sales" sqlId="queries/nope" chartType="bar" data={data}>
        <div />
      </ChartCard>"""
        _write_render(project_root, report_tools.report_slug, {"app.jsx": _cards_app_jsx(body)})

        result = report_tools.validate_render()
        assert result.success == 0
        assert "save_query" in (result.error or "")
        assert "save_query_template" not in (result.error or "")

    def test_forwarded_handle_id_requires_static_declaration(
        self, report_tools: ReportArtifactTools, project_root: Path
    ):
        # A forwarded handle cannot contribute a content node to static insight.
        # Finalization must ask the model to declare it at the call site.
        shared = """\
import React from 'react';
import { BlockHandle } from '@datus/web-artifact';

export default function KpiCard({ handleId, label, children }) {
  return (
    <BlockHandle handleId={handleId} name={label} kind="kpi">
      {children}
    </BlockHandle>
  );
}
"""
        app = """\
import React from 'react';
import KpiCard from './kpi-card';
import { useDatusArtifact } from '@datus/web-artifact';

export default function App() {
  const { useQuerySql } = useDatusArtifact();
  const { data } = useQuerySql('queries/sales_by_store');
  return <KpiCard handleId="total_revenue" label="Total revenue">{data?.rows?.length}</KpiCard>;
}
"""
        _write_render(
            project_root,
            report_tools.report_slug,
            {"app.jsx": app, "kpi-card.jsx": shared},
        )

        result = report_tools.validate_render()
        assert result.success == 0
        assert "string-literal handleId" in result.error
        assert "call site" in result.error

    def test_nested_jsx_in_a_prop_value_does_not_truncate_the_tag(
        self, report_tools: ReportArtifactTools, project_root: Path
    ):
        # The attribute matcher is atom-based precisely so a ``>`` inside a
        # JSX expression can't end the tag early. If it did, the props after
        # it would go unseen and this valid card would be reported as
        # missing chartType.
        body = """\
      <ChartCard
        title={<span>revenue &gt; target</span>}
        titleRight={<Badge label={a > b ? 'up' : 'down'} />}
        chartId="store_sales"
        sqlId="queries/sales_by_store"
        chartType="bar"
        data={data}
      >
        <div />
      </ChartCard>"""
        _write_render(project_root, report_tools.report_slug, {"app.jsx": _cards_app_jsx(body)})

        result = report_tools.validate_render()
        assert result.success == 1, result.error
        assert result.result["cards"] == [{"chart_id": "store_sales", "jsx_path": "render/app.jsx", "kind": "chart"}]

    def test_traversal_sql_id_rejected_on_grammar_not_on_disk(
        self, report_tools: ReportArtifactTools, project_root: Path
    ):
        # ``queries/<slug>`` is matched against ^[a-z0-9_]+$, so a traversal
        # attempt fails the grammar and never reaches a filesystem lookup.
        # Asserting on WHICH message comes back is the point: the
        # "not produced via save_query" wording would mean we had already
        # gone to disk with attacker-shaped input.
        body = """\
      <ChartCard chartId="store_sales" sqlId="queries/../../etc/passwd" chartType="bar" data={data}>
        <div />
      </ChartCard>"""
        _write_render(project_root, report_tools.report_slug, {"app.jsx": _cards_app_jsx(body)})

        result = report_tools.validate_render()
        assert result.success == 0
        assert "not a valid queries/<slug> reference" in (result.error or "")
        assert "save_query" not in (result.error or "")

    def test_spread_props_require_static_declarations(self, report_tools: ReportArtifactTools, project_root: Path):
        body = """\
      <ChartCard {...cardProps} data={data}>
        <div />
      </ChartCard>"""
        _write_render(project_root, report_tools.report_slug, {"app.jsx": _cards_app_jsx(body)})

        result = report_tools.validate_render()
        assert result.success == 0
        assert "spread props" in result.error
        assert "call site" in result.error


# ----------------------------------------------------------------------------- #
# ReportFilesystemFuncTool deny / allow rules                                   #
# ----------------------------------------------------------------------------- #


class TestReportFilesystemFuncTool:
    def test_write_queries_rejected(self, project_root: Path):
        (project_root / "reports" / "x" / "queries").mkdir(parents=True)
        fs = ReportFilesystemFuncTool(root_path=str(project_root))
        result = fs.write_file("reports/x/queries/q.sql", "SELECT 1")
        assert result.success == 0
        assert "save_query" in (result.error or "")

    def test_write_render_jsx_allowed(self, project_root: Path):
        (project_root / "reports" / "x" / "render").mkdir(parents=True)
        fs = ReportFilesystemFuncTool(root_path=str(project_root))
        result = fs.write_file("reports/x/render/app.jsx", "export default () => null;\n")
        assert result.success == 1
        assert (project_root / "reports" / "x" / "render" / "app.jsx").is_file()

    def test_write_render_nested_subdir_allowed(self, project_root: Path):
        (project_root / "reports" / "x" / "render").mkdir(parents=True)
        fs = ReportFilesystemFuncTool(root_path=str(project_root))
        result = fs.write_file(
            "reports/x/render/charts/trend.jsx",
            "export default () => null;\n",
        )
        assert result.success == 1
        assert (project_root / "reports" / "x" / "render" / "charts" / "trend.jsx").is_file()

    def test_write_render_json_rejected(self, project_root: Path):
        (project_root / "reports" / "x" / "render").mkdir(parents=True)
        fs = ReportFilesystemFuncTool(root_path=str(project_root))
        result = fs.write_file("reports/x/render/data.json", '{"x": 1}')
        assert result.success == 0
        assert ".jsx" in (result.error or "")

    def test_edit_queries_rejected(self, project_root: Path):
        (project_root / "reports" / "x" / "queries").mkdir(parents=True)
        existing = project_root / "reports" / "x" / "queries" / "q.sql"
        existing.write_text("SELECT 1")
        fs = ReportFilesystemFuncTool(root_path=str(project_root))
        result = fs.edit_file("reports/x/queries/q.sql", "1", "2")
        assert result.success == 0
        assert "save_query" in (result.error or "")

    def test_delete_render_jsx_allowed(self, project_root: Path):
        (project_root / "reports" / "x" / "render").mkdir(parents=True)
        target = project_root / "reports" / "x" / "render" / "old.jsx"
        target.write_text("export default () => null;\n")
        fs = ReportFilesystemFuncTool(root_path=str(project_root))
        result = fs.delete_file("reports/x/render/old.jsx")
        assert result.success == 1
        assert not target.exists()

    def test_delete_queries_rejected(self, project_root: Path):
        (project_root / "reports" / "x" / "queries").mkdir(parents=True)
        target = project_root / "reports" / "x" / "queries" / "q.sql"
        target.write_text("SELECT 1")
        fs = ReportFilesystemFuncTool(root_path=str(project_root))
        result = fs.delete_file("reports/x/queries/q.sql")
        assert result.success == 0
        # Either rejected by the deny rule (preferred message) or by the parent
        # tool — accept any error response so the test stays robust to future
        # changes in error wording.
        assert target.exists()
        assert (result.error or "") != ""

    def test_write_outside_reports_allowed(self, project_root: Path):
        fs = ReportFilesystemFuncTool(root_path=str(project_root))
        result = fs.write_file("notes.md", "# scratch")
        assert result.success == 1
        assert (project_root / "notes.md").exists()

    def test_read_render_jsx_allowed(self, project_root: Path):
        (project_root / "reports" / "x" / "render").mkdir(parents=True)
        target = project_root / "reports" / "x" / "render" / "app.jsx"
        target.write_text("export default function App() { return null; }\n")
        fs = ReportFilesystemFuncTool(root_path=str(project_root))
        result = fs.read_file("reports/x/render/app.jsx")
        assert result.success == 1
        assert "export default" in (result.result or "")


@pytest.mark.ci
def test_save_keeps_query_source_authoritative_until_finalize(report_tools, project_root):
    """Preserve query datasource provenance and touch only manifest recency during save."""
    import json

    result = report_tools.save_query(
        name="source_owner", sql="SELECT store_name FROM sales", goal="Store names", hypothesis="Stores are named"
    )
    assert result.success == 1, result.error
    root = project_root / "reports" / report_tools.report_slug
    query = json.loads((root / "queries/source_owner.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    assert query["datasource_id"] == "default"
    assert manifest.get("datasources", []) == []
    assert manifest["updated_at"] == query["executed_at"]


@pytest.mark.ci
@pytest.mark.parametrize("selection", ["single", "default", "explicit"])
@pytest.mark.parametrize("stable_id", ["", "stable-warehouse"])
def test_single_connector_save_resolves_configured_identity(report_tools, selection, stable_id):
    """A saved query uses the fixed connector identity even when the caller supplies an override."""
    import json

    from datus.configuration.agent_config import DbConfig, ServicesConfig

    entries = {"warehouse": DbConfig(type="sqlite", datasource_id=stable_id, default=selection != "single")}
    if selection != "single":
        entries["secondary"] = DbConfig(type="sqlite", datasource_id="stable-secondary")
    tool = report_tools._db_func_tool
    tool.agent_config = SimpleNamespace(services=ServicesConfig(datasources=entries))
    assert tool._default_datasource == ""
    source = "secondary" if selection == "explicit" else ""
    result = report_tools.save_query(
        name="configured",
        sql="SELECT 42 AS answer",
        datasource=source,
        goal="Read the answer",
        hypothesis="The answer is 42",
    )
    assert result.success == 1, result.error
    payload = json.loads((report_tools.queries_dir / "configured.json").read_text())
    expected = stable_id or "warehouse"
    assert payload["datasource_id"] == expected
    assert payload["execution_context"]["datasource_id"] == expected
    assert "datasource" not in payload


def test_arrow_query_projection_preserves_types_for_null_samples():
    table = pa.table(
        {
            "total": pa.array([None], type=pa.float64()),
            "active": pa.array([None], type=pa.bool_()),
            "day": pa.array(["2026-11-26"], type=pa.string()),
        }
    )
    rows, columns = _query_rows_and_columns(SimpleNamespace(sql_return=table))
    assert rows == [{"total": None, "active": None, "day": "2026-11-26"}]
    assert columns == [
        {"name": "total", "type": "number"},
        {"name": "active", "type": "boolean"},
        {"name": "day", "type": "date"},
    ]


def test_list_query_without_column_types_keeps_inference():
    rows, columns = _query_rows_and_columns(SimpleNamespace(sql_return=[{"total": None, "count": 2}]))
    assert rows == [{"total": None, "count": 2}]
    assert columns == [{"name": "total", "type": "string"}, {"name": "count", "type": "integer"}]
