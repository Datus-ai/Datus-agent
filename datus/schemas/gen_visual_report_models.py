# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""GenVisualReport Agentic Node Models.

Schemas for the ``gen_visual_report`` subagent, which produces a React-JSX
report artifact (``render/app.jsx`` + ``queries/*.sql`` + ``queries/*.json``).
See ``docs/subagent/gen_visual_report.md`` for the artifact format.
"""

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from datus.schemas.artifact_datasource import ArtifactDatasource
from datus.schemas.at_context import AtContextInput
from datus.schemas.base import BaseResult

# LLM-supplied slug doubles as the on-disk directory name; constrained
# to a filesystem-friendly subset so we never need to URL-escape it.
REPORT_SLUG_RE = re.compile(r"^[a-z0-9_]{1,80}$")
QUERY_SLUG_RE = re.compile(r"^[a-z0-9_]{1,64}$")
# Permissive sqlId form accepted by ``useQuerySql`` inside main.jsx — the
# runtime normalizes any of ``queries/foo``, ``queries/foo.json``, ``foo`` to
# the bare slug ``foo``. Save-time validation uses :func:`extract_query_slug`.
DATA_REF_RE = re.compile(r"^(?:queries/)?([a-z0-9_]{1,64})(?:\.(?:json|sql))?$")


ColumnSemanticType = Literal["string", "integer", "number", "date", "boolean"]


def extract_query_slug(data_ref: str) -> Optional[str]:
    """Return the bare slug for a ``useQuerySql`` argument, or None if invalid.

    Mirrors the iframe runtime's ``normalizeSqlId`` so static validation in
    :class:`ReportArtifactTools.save_main_jsx` agrees with what the renderer
    will look up at runtime.
    """
    if not isinstance(data_ref, str):
        return None
    match = DATA_REF_RE.fullmatch(data_ref.strip())
    if not match:
        return None
    return match.group(1)


class QueryColumnMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    type: ColumnSemanticType


class QueryResultMetadata(ArtifactDatasource):
    """Schema for ``queries/<slug>.json`` files."""

    model_config = ConfigDict(extra="forbid")

    executed_at: str = Field(..., description="ISO 8601 UTC")
    execution_context: Optional[Dict[str, str]] = None
    row_count: int = Field(..., ge=0)
    columns: List[QueryColumnMeta] = Field(..., min_length=1)
    sql: Optional[str] = None
    source: Optional[Dict[str, Any]] = None


class QueryResultSummary(QueryResultMetadata):
    """Metadata returned online, with an identity for the saved result bytes."""

    result_revision: str | None = None


class QueryResultFile(QueryResultMetadata):
    """Saved complete result; online detail returns QueryResultMetadata instead."""

    rows: List[Dict[str, Any]] = Field(...)

    @model_validator(mode="after")
    def _row_count_matches(self) -> "QueryResultFile":
        if len(self.rows) != self.row_count:
            raise ValueError(f"row_count={self.row_count} does not match len(rows)={len(self.rows)}")
        column_names = {c.name for c in self.columns}
        for idx, row in enumerate(self.rows):
            row_keys = set(row.keys())
            extra = row_keys - column_names
            if extra:
                raise ValueError(f"row {idx} contains keys not declared in columns: {sorted(extra)}")
            missing = column_names - row_keys
            if missing:
                raise ValueError(f"row {idx} is missing keys declared in columns: {sorted(missing)}")
        return self


class GenVisualReportNodeInput(AtContextInput):
    """Input model for GenVisualReportAgenticNode."""

    report_slug: Optional[str] = Field(None, pattern=REPORT_SLUG_RE.pattern, description="Caller-selected edit target")
    intent_message: Optional[str] = Field(
        None, description="Original user request when the generator is delegated a task"
    )
    intent_timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        pattern=r"^[0-9T:.+Z-]{19,35}$",
        description="Stable timestamp for this logical turn, preserved when retrying its input.",
    )
    user_message: str = Field(..., description="User's analysis question (required)")
    catalog: Optional[str] = Field(None, description="Database catalog")
    database: Optional[str] = Field(None, description="Database name")
    db_schema: Optional[str] = Field(None, description="Database schema")
    prompt_version: Optional[str] = Field(None, description="Prompt template version override")


class GenVisualReportNodeResult(BaseResult):
    """Result model for GenVisualReportAgenticNode."""

    response: str = Field(default="", description="Natural language summary shown after the artifact is produced")
    report_slug: Optional[str] = Field(None, description="LLM-chosen slug; doubles as the report's directory name.")
    app_jsx_path: Optional[str] = Field(None, description="Relative path to render/app.jsx under project_root")
    render_file_count: int = Field(default=0, description="Number of files persisted under reports/<slug>/render/")
    html_path: Optional[str] = Field(None, description="Path to compiled index.html (CLI mode only)")
    query_count: int = Field(default=0, description="Number of queries persisted under queries/")
    tokens_used: int = Field(default=0, description="Total tokens used during this run")
    artifact_kind: Literal["report"] = Field(
        default="report",
        description="Artifact kind, fixed for this node. Carried into the SSE artifact payload so the frontend can pick the right viewer without reading the action_type.",
    )
    artifact_mode: Optional[Literal["new", "edit"]] = Field(
        default=None,
        description="Whether the turn created or edited the artifact.",
    )
    name: Optional[str] = Field(
        default=None,
        description="Display name copied from manifest.json so the frontend can render the artifact card without a second round-trip.",
    )
    description: Optional[str] = Field(
        default=None,
        description="Short description copied from manifest.json.",
    )
    created_at: Optional[str] = Field(
        default=None,
        description="ISO-8601 UTC timestamp copied from manifest.json; reflects creation time even for 'edit' mode.",
    )
    finalize_warnings: List[str] = Field(
        default_factory=list,
        description=(
            "Best-effort warnings from the analysis-finalize stage (e.g. "
            "dangling reference from insight.evidence_queries to a missing "
            "query slug). Non-fatal; the artifact bundle still landed on "
            "disk. Surfaced so SaaS / CI can monitor LLM reference quality."
        ),
    )
    finalize_error: Optional[str] = Field(
        default=None,
        description=(
            "Set when the finalize LLM call or schema validation failed; "
            "the analysis/ trio is then absent (or stale from the previous "
            "edit). The render artifact is still valid — finalize is "
            "supplementary."
        ),
    )
