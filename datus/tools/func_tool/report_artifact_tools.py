# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Tools for producing report artifacts (render/*.jsx + queries/*).

Three complementary tools live here:

* ``ReportArtifactTools.save_query`` — runs a read-only SQL through the
  existing ``DBFuncTool`` connector, infers column semantic types, and
  atomically persists ``<slug>.sql`` and ``<slug>.json`` under the
  report's ``queries/`` directory.
* ``ReportArtifactTools.validate_render`` — the terminal action of this
  subagent. Walks ``reports/<id>/render/`` and verifies the entry point,
  import graph, and ``useQuerySql`` references resolve cleanly.
* ``ReportFilesystemFuncTool`` wraps the standard ``FilesystemFuncTool`` to
  reject writes/edits targeting ``queries/*`` (use ``save_query``) and
  keep ``render/*`` writes limited to JSX/JS/CSS files.

The author writes the actual report by calling ``write_file`` (and
``edit_file`` / ``delete_file``) against ``reports/<id>/render/*.jsx`` —
plain tool calls the LLM already knows. This avoids the per-tool-call
output-token truncation that bit a single-shot ``save_main_jsx`` for
real-world (~25 KB) reports.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set

import pyarrow as pa
from agents import Tool
from datus_db_core import BaseSqlConnector

from datus.schemas.analysis_artifacts import SubjectAssetRef
from datus.schemas.artifact_manifest import ArtifactManifest
from datus.schemas.gen_visual_report_models import (
    QUERY_SLUG_RE,
    ColumnSemanticType,
    QueryResultFile,
    extract_query_slug,
)
from datus.schemas.node_models import ExecuteSQLResult
from datus.tools.db_tools.connection_scope import connection_scope
from datus.tools.db_tools.sqlite_connector import SQLiteConnector
from datus.tools.func_tool._artifact_filesystem_base import ArtifactFilesystemFuncTool
from datus.tools.func_tool._jsx_hooks_lint import format_hook_order_issues
from datus.tools.func_tool._visual_artifact_cards import scan_render_cards
from datus.tools.func_tool._visual_artifact_helpers import (
    coerce_uses_arg,
    raw_sql_save_tool,
    staged_query_files,
    touch_manifest_after_save,
    utc_now_iso,
    write_query_brief,
)
from datus.tools.func_tool._visual_artifact_target import VisualArtifactTarget
from datus.tools.func_tool.base import FuncToolResult, trans_to_function_tool
from datus.tools.func_tool.metric_artifact_tools import MetricArtifactToolsMixin, _arrow_column_type
from datus.tools.registry.contracts import tool_contract
from datus.utils.artifact_output import artifact_output_root, current_artifact_slug_factory
from datus.utils.artifact_preview import cache_verified_result_metadata
from datus.utils.loggings import get_logger

logger = get_logger(__name__)


_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}(:\d{2})?(\.\d+)?(Z|[+\-]\d{2}:?\d{2})?)?$")
_MAX_QUERY_BYTES = 5 * 1024 * 1024  # 5 MB hard cap per query result file

# Catches every literal-string argument to useQuerySql(...). Template strings
# and dynamic expressions are intentionally skipped (the system prompt allows
# them for enumerable filter selectors that resolve at runtime).
_USE_QUERY_SQL_LITERAL_RE = re.compile(r"useQuery(?:Sql)?\s*\(\s*['\"]([^'\"\\\n]+)['\"]\s*\)")

# Catches both `import ... from '<path>'` and `export ... from '<path>'`
# variants. Side-effect imports `import './foo'` are matched via the
# alternate branch.
_IMPORT_PATH_RE = re.compile(
    r"""
    (?:^|\W)                                   # not inside a word
    (?:import|export)\s+                       # the keyword
    (?:                                        # binding clause is optional
        (?:[^'"\n;]+?\s+from\s+)               # ... from
        |                                      # OR
        (?=['"])                               # side-effect form (just a path)
    )?
    ['"]([^'"]+)['"]                           # the captured path
    """,
    re.VERBOSE | re.MULTILINE,
)

# `export default` at the top of a line — used to confirm the entry module
# exposes a renderable component. Matches `export default function ...`,
# `export default class ...`, `export default foo`, `export default ({...})
# => ...`, etc.
_DEFAULT_EXPORT_RE = re.compile(r"(?m)^\s*export\s+default\b")

# Bare specifiers an authored render module is allowed to import. Keep in
# lockstep with the module map inside the iframe runtime
ALLOWED_BARE_MODULES: frozenset[str] = frozenset(
    {
        "react",
        "recharts",
        "lucide-react",
        "d3-format",
        "dayjs",
        "@datus/web-artifact",
    }
)


def _atomic_write_text(path: Path, content: str, *, overwrite: bool = True) -> None:
    """Publish complete text atomically; optionally refuse to replace an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(content)
        if overwrite:
            os.replace(tmp_path, path)
        else:
            os.link(tmp_path, path)
            os.unlink(tmp_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _infer_column_type(values: List[Any], *, arrow_type: pa.DataType | None = None) -> ColumnSemanticType:
    """Infer from observed values, using the projection type for an all-null sample."""
    saw_bool = False
    saw_int = False
    saw_float = False
    saw_other = False
    saw_str_iso_date = 0
    saw_str_total = 0

    for value in values:
        if value is None:
            continue
        if isinstance(value, bool):
            saw_bool = True
        elif isinstance(value, int):
            saw_int = True
        elif isinstance(value, float):
            saw_float = True
        elif isinstance(value, str):
            saw_str_total += 1
            if _ISO_DATE_RE.match(value):
                saw_str_iso_date += 1
        else:
            type_name = type(value).__name__
            if type_name in {"datetime", "date"}:
                saw_str_total += 1
                saw_str_iso_date += 1
            else:
                saw_other = True

    if arrow_type is not None and not (saw_bool or saw_int or saw_float or saw_other or saw_str_total):
        return _arrow_column_type(arrow_type)
    if saw_bool and not (saw_int or saw_float or saw_other or saw_str_total):
        return "boolean"
    if saw_int and not (saw_bool or saw_float or saw_other or saw_str_total):
        return "integer"
    if (saw_int or saw_float) and not (saw_bool or saw_other or saw_str_total):
        return "number"
    if saw_str_total and saw_str_iso_date == saw_str_total and saw_str_total > 0:
        return "date"
    return "string"


def _normalize_value(value: Any) -> Any:
    """Coerce DB-driver scalar values into JSON-safe types."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    type_name = type(value).__name__
    if type_name in {"datetime", "date"}:
        return value.isoformat()
    if type_name == "Decimal":
        try:
            as_int = int(value)
            if as_int == value:
                return as_int
        except (TypeError, ValueError):
            pass
        return float(value)
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return value.hex()
    return str(value)


class _QueryResultTooLarge(ValueError):
    pass


def _query_json_fragments(value: Any, encoder: json.JSONEncoder, depth: int = 0) -> Iterator[str]:
    """Match indent=2 JSON while bounding the allocation for escaping a single cell."""
    if isinstance(value, str):
        if len(value) > _MAX_QUERY_BYTES:
            raise _QueryResultTooLarge
        chunk_chars = 16 * 1024
        if len(value) <= chunk_chars:
            yield encoder.encode(value)
        else:
            yield '"'
            for start in range(0, len(value), chunk_chars):
                yield encoder.encode(value[start : start + chunk_chars])[1:-1]
            yield '"'
    elif isinstance(value, (dict, list, tuple)):
        mapping = isinstance(value, dict)
        yield "{" if mapping else "["
        if value:
            indent = "\n" + "  " * (depth + 1)
            for index, item in enumerate(value):
                yield "," + indent if index else indent
                if mapping:
                    yield from _query_json_fragments(item, encoder, depth + 1)
                    yield ": "
                    item = value[item]
                yield from _query_json_fragments(item, encoder, depth + 1)
            yield "\n" + "  " * depth
        yield "}" if mapping else "]"
    else:
        yield encoder.encode(value)


def _write_staged_query_json(path: Path, payload: dict[str, Any]) -> str:
    """Write the existing wire format incrementally in the private staging directory."""
    encoder = json.JSONEncoder(ensure_ascii=False, default=_normalize_value)
    digest = hashlib.sha256()
    remaining = _MAX_QUERY_BYTES
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb", buffering=64 * 1024) as stream:
        for fragment in _query_json_fragments(payload, encoder):
            if len(fragment) > remaining:
                raise _QueryResultTooLarge
            data = fragment.encode("utf-8")
            remaining -= len(data)
            if remaining < 0:
                raise _QueryResultTooLarge
            stream.write(data)
            digest.update(data)
    return digest.hexdigest()


def _normalized_query_row(row: dict[str, Any]) -> dict[str, Any]:
    normalized = row
    for key, value in row.items():
        converted = _normalize_value(value)
        if converted is not value:
            if normalized is row:
                normalized = row.copy()
            normalized[key] = converted
    return normalized


def _query_result_format(connector: BaseSqlConnector) -> Literal["list", "arrow"]:
    # SQLite permits values of different types in the same column.
    return "list" if isinstance(connector, SQLiteConnector) else "arrow"


def _query_rows_and_columns(execute_result: ExecuteSQLResult) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Preserve projected columns from a zero-row query or trial."""
    result = execute_result.sql_return
    arrow_types: dict[str, pa.DataType] = {}
    if isinstance(result, pa.Table):
        # Match the row-list result's last-value behavior for repeated labels.
        names = result.column_names
        indices = dict(zip(names, range(result.num_columns)))
        if len(indices) != result.num_columns:
            result = result.select(list(indices.values()))
        if result.num_rows == 0:
            return [], [{"name": field.name, "type": _arrow_column_type(field.type)} for field in result.schema]
        arrow_types = {field.name: field.type for field in result.schema}
        result = result.to_pylist()
    if not isinstance(result, list):
        raise ValueError("Unexpected query result format; expected an Arrow table or a list of dictionaries")
    if any(not isinstance(row, dict) for row in result):
        raise ValueError("Unexpected query row format; expected one dictionary per row")

    if not result:
        # SQLite's cursor descriptions provide names, but no column types.
        names = dict.fromkeys(getattr(execute_result, "column_names", None) or [])
        return [], [{"name": name, "type": "string"} for name in names]

    rows = [_normalized_query_row(row) for row in result]
    names = dict.fromkeys(key for row in rows for key in row)
    sample = rows[:200]
    columns = [
        {"name": name, "type": _infer_column_type([row.get(name) for row in sample], arrow_type=arrow_types.get(name))}
        for name in names
    ]
    return rows, columns


def _looks_like_select(sql: str) -> bool:
    head = sql.lstrip()
    while head.startswith("--") or head.startswith("/*"):
        if head.startswith("--"):
            nl = head.find("\n")
            head = head[nl + 1 :] if nl >= 0 else ""
        else:
            end = head.find("*/")
            head = head[end + 2 :] if end >= 0 else ""
        head = head.lstrip()
    return head[:6].upper().startswith(("SELECT", "WITH", "SHOW", "DESCRI", "EXPLAI", "PRAGMA"))


# --------------------------------------------------------------------------- #
# Render module resolution                                                    #
# --------------------------------------------------------------------------- #


def _module_key(rel_path: str) -> str:
    """Strip a .jsx/.js extension to get the canonical module key.

    `rel_path` is relative to the `render/` directory, e.g.
    ``"app.jsx"`` → ``"app"`` or ``"charts/trend.jsx"`` → ``"charts/trend"``.
    """
    return re.sub(r"\.(jsx|js)$", "", rel_path)


def _resolve_relative_import(caller_key: str, spec: str, module_keys: Set[str]) -> Optional[str]:
    """Resolve a relative import spec to a module key (or None when it doesn't).

    Mirrors the iframe runtime's resolution so static validation can refuse
    references the renderer would also reject. ``caller_key`` is the
    importing module (e.g. ``"app"`` or ``"charts/trend"``); ``spec`` is the
    relative path (``"./kpi-banner"``, ``"../shared/util"``). Returns the
    resolved module key on success.
    """
    parts: List[str] = caller_key.split("/")[:-1] if "/" in caller_key else []
    spec_segments = spec.split("/")
    # The renderer accepts both extension-less and extension-full imports.
    if spec_segments:
        spec_segments[-1] = re.sub(r"\.(jsx|js)$", "", spec_segments[-1])

    for seg in spec_segments:
        if seg in ("", "."):
            continue
        if seg == "..":
            if not parts:
                return None  # escape attempt outside render/
            parts.pop()
        else:
            parts.append(seg)

    candidate = "/".join(parts)
    if not candidate:
        return None  # someone wrote `import './'` — meaningless

    if candidate in module_keys:
        return candidate
    indexed = f"{candidate}/index"
    if indexed in module_keys:
        return indexed
    return None


# --------------------------------------------------------------------------- #
# Filesystem wrapper                                                          #
# --------------------------------------------------------------------------- #


class ReportFilesystemFuncTool(ArtifactFilesystemFuncTool):
    """Filesystem tool that protects the report artifact tree.

    * ``reports/<id>/queries/*`` — read-only via the filesystem layer.
      Writes must go through ``save_query`` so the SQL is actually executed
      and the result JSON is well-formed.
    * ``reports/<id>/render/*`` — writable, but only ``.jsx`` / ``.js`` /
      ``.css`` files. JSON or other data formats are denied here so the
      LLM can't smuggle query payloads into the rendered tree.
    * Anything else under the project root inherits the parent's policy.
    """

    ARTIFACT_ROOT_DIR_NAME = "reports"
    SAVE_QUERY_TOOL_NAME = "save_query"
    ARTIFACT_KIND = "report"


# --------------------------------------------------------------------------- #
# Artifact tools                                                              #
# --------------------------------------------------------------------------- #


class ReportArtifactTools(MetricArtifactToolsMixin):
    """Create reports and save or validate an explicitly targeted artifact."""

    permission_category: str = "artifact_tools"

    def __init__(
        self,
        *,
        agent_config,
        db_func_tool,
        user_message: str = "",
        requested_slug: str | None = None,
        intent_timestamp: str | None = None,
        semantic_tools=None,
    ) -> None:
        self.agent_config = agent_config
        self._db_func_tool = db_func_tool
        self._semantic_tools = semantic_tools
        self._project_root = artifact_output_root(agent_config)
        self.target = VisualArtifactTarget(self._project_root, "report", user_message, requested_slug, intent_timestamp)

    @property
    def report_slug(self):
        return self.target.slug

    @property
    def mode(self):
        return self.target.mode

    @property
    def report_dir(self):
        return self.target.directory

    @property
    def queries_dir(self):
        return self.target.directory / "queries" if self.target.slug else None

    @property
    def render_dir(self):
        return self.target.directory / "render" if self.target.slug else None

    @property
    def analysis_dir(self):
        return self.target.directory / "analysis" if self.target.slug else None

    # -- public --------------------------------------------------------------

    def available_tools(self) -> List[Tool]:
        """Return tools registered with the agent framework."""
        tools = [
            trans_to_function_tool(self.start_new_report),
            raw_sql_save_tool(self.save_query, require_fallback_reason=self._semantic_tools is not None),
            trans_to_function_tool(self.save_metric_query, strict_mode=False),
            trans_to_function_tool(self.validate_render),
        ]
        return self.target.configure_tools(tools)

    # -- intent declaration --------------------------------------------------

    @tool_contract(access="restricted", direct_call=False)
    def start_new_report(self, slug: str, name: str, description: str) -> FuncToolResult:
        """
        Create a fresh report directory at ``reports/<slug>/``, write its manifest, and bind it.

        The LLM picks the ``slug`` — it doubles as the on-disk directory
        name and as the stable identifier surfaced everywhere downstream
        (SaaS list pages, IDE explorer, backend routes).

        Before calling this tool, run ``glob('reports/*/manifest.json')``
        and use the parent directory names as occupied slugs. Glob only
        returns files. If the slug is taken and the user wants a new report,
        choose an unused variant (e.g. append ``_v2`` if available) within the
        slug length limit. To edit an existing report, use its slug with the
        edit tools. This tool refuses to overwrite an existing directory.

        Args:
            slug: Lowercase ASCII identifier matching ``^[a-z0-9_]{1,80}$``.
                Becomes the directory name (``reports/<slug>/``). Pick
                something semantic and stable (e.g.
                ``account_activity_q1_2026``); do NOT include personal
                information or timestamps unless they're load-bearing
                for disambiguation.
            name: Human-readable display name (any language is fine —
                Chinese / mixed scripts welcome). Required, max 200 chars.
            description: One-paragraph description of what the report
                argues / covers. Surfaced in list pages and IDE
                explorers next to the name. Required, max 1000 chars.

        Returns:
            FuncToolResult.result is a dict like::

                {
                    "report_slug": "<slug>",
                    "report_dir": "reports/<slug>",
                    "render_dir": "reports/<slug>/render",
                    "queries_dir": "reports/<slug>/queries",
                    "analysis_dir": "reports/<slug>/analysis",
                    "manifest_path": "reports/<slug>/manifest.json",
                    "mode": "new",
                }

            The activation also seeds ``analysis/intent.md`` with the
            user's original prompt (append-only fenced-code-block section)
            so the follow-up subagent has the raw question to anchor on.
        """
        return self.target.create(slug, name, description, current_artifact_slug_factory(self.agent_config))

    @connection_scope(owner_attr="_db_func_tool")
    @tool_contract(access="restricted", direct_call=False)
    def save_query(
        self,
        name: str,
        sql: str,
        goal: str,
        hypothesis: str,
        uses: Optional[Dict[str, Any]] = None,
        caveats: str = "",
        datasource: str = "",
        fallback_reason: str = "",
        candidate_metrics: Optional[List[SubjectAssetRef]] = None,
        report_slug: str = "",
    ) -> FuncToolResult:
        """
        Run a read-only SQL, persist the SQL text, the result, AND the per-query brief sidecar.

        Args:
            name: Semantic slug for the query (e.g. "sales_by_store"). Matches
                ``^[a-z0-9_]{1,64}$``. Reused names overwrite the previous files
                (all three sidecars: ``.sql`` / ``.json`` / ``.brief.json``).
            sql: SELECT / WITH / SHOW / DESCRIBE / EXPLAIN. Multi-statement
                input is rejected. Comments inside the SQL are kept.
            goal: One-line research question this query answers, e.g.
                "distribution of high-risk signups across months". Becomes the
                first SQL comment line so a human reading ``.sql`` can recover
                intent. Required. Not persisted separately — the SQL header
                comment is the canonical store; the brief file holds only
                the fields a follow-up consultant would otherwise have to
                infer (hypothesis / uses / caveats).
            hypothesis: One-sentence concrete prediction the LLM expects this
                query to validate or refute (e.g. "high-risk signups cluster
                around promotional campaigns"). Required and non-empty. If
                you don't have a hypothesis, skip the query — placeholder
                hypotheses pollute the analysis layer.
            uses: Optional ``{"metrics": [{"path": [...], "name": "..."}],
                "reference_sql": [...]}``. Each
                bucket lists subject-library assets this query draws on,
                identified by their ``path`` + ``name`` pair (the same two
                fields ``list_metrics`` / ``search_metrics`` /
                ``list_subject_tree`` return). Empty / omitted is fine
                for pure ad-hoc queries. Surfaced verbatim in
                ``analysis/subject_refs.json`` for the follow-up
                subagent, deduped on ``(path, name)``. Malformed entries
                (missing ``path`` or ``name``, legacy string-id form)
                are rejected immediately.
            caveats: Before deciding this field is empty, check the SQL
                against these five gotchas a follow-up reader would otherwise
                miss: (1) JOIN type changing the denominator (LEFT vs INNER);
                (2) hardcoded value lists that won't auto-include new source
                values; (3) implicit time-window / scope filters not obvious
                from the query name; (4) NULL handling (COUNT(col) vs *, SUM
                over nullables, dimensions dropping NULL groups); (5)
                sampling, dedup, or non-standard aggregation (DISTINCT,
                weighted vs simple avg, top-K cutoffs). Write one concise
                sentence per applicable point. Truly routine aggregates with
                no implicit assumptions get an empty string — filler like
                "no caveats" is NOT acceptable.
            datasource: Logical datasource name. Empty string uses the default.
            fallback_reason: Required when metric tools are available. Explain
                what the inspected metrics cannot express. Permission and
                connection failures are not semantic gaps.
            candidate_metrics: Metrics inspected before choosing raw SQL.
                Copy each metric's path (list of strings) and name from
                discovery. Omit or pass [] if no relevant metric was found.

        Returns:
            FuncToolResult.result is a dict like::

                {
                    "name": "sales_by_store",
                    "sql_path": "reports/<id>/queries/sales_by_store.sql",
                    "json_path": "reports/<id>/queries/sales_by_store.json",
                    "brief_path": "reports/<id>/queries/sales_by_store.brief.json",
                    "data_ref": "queries/sales_by_store",
                    "row_count": 42,
                    "columns": [{"name": "...", "type": "..."}, ...],
                }

            The ``columns`` block is the authoritative source for axis-type
            decisions in subsequent render/*.jsx files.
        """
        error = self.target.select(report_slug)
        if error is not None:
            return error
        if not name or not QUERY_SLUG_RE.fullmatch(name):
            return FuncToolResult(
                success=0,
                error=f"name must match {QUERY_SLUG_RE.pattern}; got {name!r}",
            )
        if not sql or not sql.strip():
            return FuncToolResult(success=0, error="sql must not be empty")
        if not _looks_like_select(sql):
            return FuncToolResult(
                success=0,
                error="save_query only accepts read-only SQL (SELECT / WITH / SHOW / DESCRIBE / EXPLAIN).",
            )
        if not goal or not goal.strip():
            return FuncToolResult(
                success=0,
                error="goal must be a non-empty one-line research question (the question this query answers).",
            )
        if not hypothesis or not hypothesis.strip():
            return FuncToolResult(
                success=0,
                error=(
                    "hypothesis must be a non-empty one-sentence concrete prediction this query validates. "
                    "If you don't have a hypothesis, skip the query."
                ),
            )
        if self._semantic_tools is not None and not fallback_reason.strip():
            return FuncToolResult(
                success=0,
                error=(
                    "SQL fallback requires a non-empty fallback_reason explaining the semantic gap. "
                    "Pass the inspected metrics as candidate_metrics entries with path and name, or [] if none were found."
                ),
            )
        source_selection = (
            {"reason": fallback_reason.strip(), "candidate_metrics": candidate_metrics or []}
            if fallback_reason.strip()
            else None
        )
        if source_selection is not None:
            from datus.schemas.analysis_artifacts import SqlSourceSelection

            try:
                SqlSourceSelection.model_validate(source_selection)
            except ValueError as exc:
                return FuncToolResult(success=0, error=f"Invalid SQL source selection: {exc}")
        try:
            uses_obj = coerce_uses_arg(uses)
        except ValueError as exc:
            return FuncToolResult(success=0, error=f"uses argument invalid: {exc}")

        connector = None
        try:
            connector = self._db_func_tool._get_connector(datasource or None)
        except Exception as exc:
            return FuncToolResult(success=0, error=f"Failed to resolve datasource {datasource!r}: {exc}")

        ds_label = self._db_func_tool._resolve_effective_datasource(datasource)
        from datus.utils.artifact_datasource import artifact_identity, saved_artifact_context

        identity = artifact_identity(self._db_func_tool.agent_config, ds_label)

        # Pre-flight EXPLAIN row-count guard: reject a runaway query (e.g. a
        # cross-join cartesian product) from its optimizer estimate before it
        # executes and OOMs the DB backend. Fail-open when unmeasurable.
        oversize = self._db_func_tool.guard_estimated_rows(sql, connector)
        if oversize is not None:
            return oversize

        try:
            # Route through the shared enforced-read path so SQL policy
            # (row caps / rewrites / denials) and multi-statement rejection
            # apply here too — a bare connector.execute_query would let an
            # unbounded statement reach the engine and OOM the DB backend.
            execute_result = self._db_func_tool.execute_read_enforced(
                sql, connector, datasource=datasource, result_format=_query_result_format(connector)
            )
        except Exception as exc:
            logger.exception("save_query execute_query crashed", extra={"name": name})
            return FuncToolResult(success=0, error=f"Query execution failed: {exc}")

        if not execute_result.success:
            return FuncToolResult(
                success=0,
                error=f"Query failed: {execute_result.error}",
            )

        try:
            rows, columns_meta = _query_rows_and_columns(execute_result)
            del execute_result
        except ValueError as exc:
            return FuncToolResult(success=0, error=str(exc))

        if not columns_meta:
            return FuncToolResult(
                success=0,
                error="Query returned no columns. Refine the SQL so at least one column is selected.",
            )

        payload = {
            "execution_context": saved_artifact_context(
                self._db_func_tool.agent_config, ds_label, self._db_func_tool.execution_context(connector, ds_label)
            ),
            "executed_at": utc_now_iso(),
            **identity,
            "row_count": len(rows),
            "columns": columns_meta,
            "rows": rows,
        }

        try:
            QueryResultFile.model_validate(payload)
        except Exception as exc:
            return FuncToolResult(
                success=0,
                error=f"Query result failed schema validation: {exc}",
            )

        sql_path = self.queries_dir / f"{name}.sql"
        json_path = self.queries_dir / f"{name}.json"
        brief_path = self.queries_dir / f"{name}.brief.json"

        header_parts: List[str] = [f"-- {goal.strip()}"]
        header_parts.append(f"-- generated at {payload['executed_at']} for report {self.report_slug}")
        sql_text = "\n".join(header_parts) + "\n" + sql.rstrip() + "\n"

        try:
            with staged_query_files(self.queries_dir, name, remove_suffixes=(".metric.json",)) as staging:
                revision = _write_staged_query_json(staging / json_path.name, payload)
                brief_err = write_query_brief(
                    staging,
                    name=name,
                    hypothesis=hypothesis.strip(),
                    uses=uses_obj,
                    caveats=caveats.strip() if caveats else "",
                    source_selection=source_selection,
                )
                if brief_err:
                    raise ValueError(brief_err)
                _atomic_write_text(staging / sql_path.name, sql_text)
        except _QueryResultTooLarge:
            return FuncToolResult(
                success=0,
                error=(
                    f"Query result exceeds the {_MAX_QUERY_BYTES // (1024 * 1024)} MB limit. "
                    "Aggregate or LIMIT the SQL before saving."
                ),
            )
        except (OSError, ValueError) as exc:
            return FuncToolResult(success=0, error=f"Failed to persist query files: {exc}")

        metadata = {key: value for key, value in payload.items() if key != "rows"}
        metadata["result_revision"] = revision
        cache_verified_result_metadata(
            json_path,
            json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), default=_normalize_value),
            revision,
        )

        # Refresh recency; finalize derives sources from the saved query files.
        # Failure is a warning: log it without failing the
        # whole tool call: the artifact's primary contract (SQL+data+
        # brief) is already on disk.
        manifest_warning = touch_manifest_after_save(
            self.report_dir / "manifest.json",
            timestamp=payload["executed_at"],
        )

        rel_sql = sql_path.relative_to(self._project_root).as_posix()
        rel_json = json_path.relative_to(self._project_root).as_posix()
        rel_brief = brief_path.relative_to(self._project_root).as_posix()

        result: Dict[str, Any] = {
            "name": name,
            "sql_path": rel_sql,
            "json_path": rel_json,
            "brief_path": rel_brief,
            "data_ref": f"queries/{name}",
            "row_count": len(rows),
            "columns": columns_meta,
            "preview_rows": rows[:3],
        }
        if manifest_warning:
            result["manifest_warning"] = manifest_warning
        return self.target.record_mutation(FuncToolResult(result=result))

    @tool_contract(access="restricted", direct_call=False)
    def validate_render(self, report_slug: str = "") -> FuncToolResult:
        """
        Validate the assembled render/ tree. Terminal action of this subagent.

        Walks ``reports/<id>/render/`` and verifies:

        * ``render/app.jsx`` exists and contains an ``export default``.
        * Every ``useQuerySql('queries/<slug>')`` literal across all files
          resolves to a query whose ``.json`` is on disk.
        * Every ``import`` / ``export ... from`` path is either:
          - a bare specifier in the allowed list (``react``, ``recharts``,
            ``lucide-react``, ``d3-format``, ``dayjs``,
            ``@datus/web-artifact``), OR
          - a relative path that resolves to a file under ``render/``.
        * No file escapes ``render/`` via ``../`` import.
        * Card ids and query sources must be statically declared at the call
          site. Dynamic ids/sources and spread card props block finalization;
          shared KPI components should contain only the visual body.
        * No ``use*()`` hook call sits below a ``return`` in the same function
          — the Rules-of-Hooks violation that renders as a blank artifact.
        * Every ``<ChartCard>`` / ``<BlockHandle>`` declares its required
          props, and their ids share one globally-unique namespace (see
          ``_visual_artifact_cards``).

        Returns:
            FuncToolResult.result on success::

                {
                    "artifact_kind": "report",
                    "artifact_slug": "<id>",
                    "app_jsx_path": "reports/<id>/render/app.jsx",
                    "render_files": ["render/app.jsx", "render/kpi-banner.jsx", ...],
                    "query_refs": ["queries/foo", "queries/bar"],
                    "cards": [
                        {"chart_id": "revenue_trend", "jsx_path": "render/trend.jsx", "kind": "chart"},
                    ],
                    "warnings": ["render/legacy.jsx is unreachable from app.jsx"],
                }

            ``artifact_kind`` / ``artifact_slug`` let the frontend refresh the
            live preview as soon as the validator passes, without waiting for
            the (multi-second) post-validate finalize LLM calls.

            On failure, ``success=0`` and ``error`` lists every issue found.
            Warnings (e.g. unreferenced files) are non-fatal — fix or ignore.
        """
        error = self.target.select(report_slug)
        if error is not None:
            return error

        metric_error = self._validate_metric_queries("report")
        if metric_error:
            return FuncToolResult(success=0, error=metric_error)

        # Manifest must exist before render-tree validation — it's part of
        # the artifact contract that the list pages / IDE rely on. For
        # ``mode="new"`` runs ``start_new_report`` already wrote it; for
        # ``mode="edit"`` we expect it on disk from a previous create run.
        manifest_path = self.report_dir / "manifest.json"
        if not manifest_path.is_file():
            return FuncToolResult(
                success=0,
                error=(
                    f"reports/{self.report_slug}/manifest.json is missing. A report must always "
                    "have a manifest with name + description. Re-run start_new_report or "
                    "restore the manifest from a previous version."
                ),
            )
        try:
            ArtifactManifest.model_validate(json.loads(manifest_path.read_text(encoding="utf-8")))
        except Exception as exc:
            return FuncToolResult(
                success=0,
                error=f"reports/{self.report_slug}/manifest.json is corrupt or off-spec: {exc}",
            )

        if not self.render_dir.is_dir():
            return FuncToolResult(
                success=0,
                error=(
                    f"render/ directory missing under reports/{self.report_slug}. "
                    "Write at least an app.jsx with write_file before calling validate_render."
                ),
            )

        # Walk the render tree.
        all_files: List[Path] = sorted(
            [p for p in self.render_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".jsx", ".js"}]
        )
        if not all_files:
            return FuncToolResult(
                success=0,
                error=(
                    "render/ has no .jsx / .js files. Write at least an app.jsx with "
                    "write_file before calling validate_render."
                ),
            )

        app_jsx_path = self.render_dir / "app.jsx"
        if not app_jsx_path.is_file():
            return FuncToolResult(
                success=0,
                error="render/app.jsx is required as the entry module but is missing.",
            )

        modules: Dict[str, Dict[str, Any]] = {}
        for path in all_files:
            rel = path.relative_to(self.render_dir).as_posix()
            try:
                source = path.read_text(encoding="utf-8")
            except OSError as exc:
                return FuncToolResult(
                    success=0,
                    error=f"Failed to read render file {rel}: {exc}",
                )
            modules[_module_key(rel)] = {
                "rel": rel,
                "source": source,
                "imports": [],
                "query_refs": [],
            }

        module_keys: Set[str] = set(modules.keys())

        # <ChartCard> / <BlockHandle> audit — shared with the dashboard
        # validator so the two kinds can't drift on id shape, uniqueness
        # or the kind enum. Reports carry the same card primitives, and a
        # duplicated id breaks the same way: two blocks pin an identical
        # chip and the second silently de-dupes away.
        cards = scan_render_cards(
            modules,
            query_exists=lambda slug: (self.queries_dir / f"{slug}.json").is_file(),
            missing_query_hint="a query not produced via save_query",
            require_static_sources=True,
        )
        issues: List[str] = list(cards.issues)
        card_warnings: List[str] = list(cards.warnings)
        query_refs: Set[str] = set(cards.query_refs)

        for key, mod in modules.items():
            source = mod["source"]

            # ---- useQuerySql literal slugs
            for match in _USE_QUERY_SQL_LITERAL_RE.finditer(source):
                literal = match.group(1)
                slug = extract_query_slug(literal)
                if slug is None:
                    issues.append(
                        f"render/{mod['rel']}: useQuerySql received an invalid literal sqlId "
                        f"{literal!r}. Use 'queries/<slug>' where <slug> matches ^[a-z0-9_]+$."
                    )
                    continue
                query_refs.add(f"queries/{slug}")
                json_path = self.queries_dir / f"{slug}.json"
                if not json_path.is_file():
                    issues.append(
                        f"render/{mod['rel']}: useQuerySql('queries/{slug}') points to a query "
                        "not produced via save_query."
                    )

            # ---- import / export … from paths
            for match in _IMPORT_PATH_RE.finditer(source):
                spec = match.group(1)
                if spec in ALLOWED_BARE_MODULES:
                    continue
                if spec.startswith("./") or spec.startswith("../"):
                    resolved = _resolve_relative_import(key, spec, module_keys)
                    if resolved is None:
                        issues.append(
                            f"render/{mod['rel']}: relative import {spec!r} does not resolve to a file under render/."
                        )
                    else:
                        mod["imports"].append(resolved)
                    continue
                # Bare specifier outside the allowed list.
                issues.append(
                    f"render/{mod['rel']}: import {spec!r} is not allowed. Only bare specifiers "
                    f"{sorted(ALLOWED_BARE_MODULES)} or relative paths under render/ are allowed."
                )

            # ---- Rules of Hooks: no hook call below an early return
            issues.extend(format_hook_order_issues(mod["rel"], source))

        if not _DEFAULT_EXPORT_RE.search(modules["app"]["source"]):
            issues.append(
                "render/app.jsx must include an `export default` (the renderer mounts the "
                "default export as the report's root component)."
            )

        if issues:
            return FuncToolResult(
                success=0,
                error="validate_render found "
                + ("1 issue:\n  - " if len(issues) == 1 else f"{len(issues)} issues:\n  - ")
                + "\n  - ".join(issues),
            )

        # Reachability from app.jsx via static imports — anything not visited
        # is a warning (the LLM can choose to delete_file or leave it).
        reachable: Set[str] = set()
        stack: List[str] = ["app"]
        while stack:
            k = stack.pop()
            if k in reachable:
                continue
            reachable.add(k)
            stack.extend(modules[k]["imports"])
        unreferenced = sorted(modules.keys() - reachable)
        warnings = card_warnings + [
            f"render/{modules[k]['rel']} is not imported by render/app.jsx (directly or transitively)"
            for k in unreferenced
        ]

        return FuncToolResult(
            result={
                "artifact_kind": "report",
                "artifact_slug": self.report_slug,
                "app_jsx_path": app_jsx_path.relative_to(self._project_root).as_posix(),
                "manifest_path": manifest_path.relative_to(self._project_root).as_posix(),
                "render_files": [f"render/{modules[k]['rel']}" for k in sorted(modules.keys())],
                "query_refs": sorted(query_refs),
                "cards": cards.registry(),
                "warnings": warnings,
            }
        )
