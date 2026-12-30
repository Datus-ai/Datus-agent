# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Semantic Function Tools

Provides unified interface to semantic layer services through runtimes.
All public semantic tools require a successfully initialized semantic runtime.
"""

import csv
import hashlib
import io
import itertools
import json
import re
import secrets
import weakref
from collections import OrderedDict
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Tuple

from agents import Tool
from pydantic import BaseModel

from datus.configuration.agent_config import (
    AgentConfig,
    _apply_runtime_db_context_to_dosi_profile,
    _db_config_to_dosi_profile,
)
from datus.storage.metric.store import MetricRAG, normalize_metric_name
from datus.storage.rag_scope import validate_subject_datasource
from datus.tools.db_impersonation import (
    configured_datasource,
    current_db_impersonation,
    resolve_datasource_impersonation,
)
from datus.tools.func_tool.base import (
    FuncToolResult,
    QueryToolResult,
    normalize_null,
    tool_schema,
    trans_to_function_tool,
)
from datus.tools.func_tool.generation_evidence import GenerationEvidence
from datus.tools.registry.contracts import tool_contract
from datus.tools.semantic_tools.dosi import DosiConfig, DosiRuntime
from datus.tools.semantic_tools.dosi.attribution_text import render_attribution
from datus.tools.semantic_tools.dosi.engine import (
    CatalogSignature,
    EngineRegistry,
    PathAllowed,
    confirm_no_model_files,
    has_model_files,
)
from datus.tools.semantic_tools.dosi.runtime import native_filters
from datus.tools.semantic_tools.exceptions import AmbiguousSemanticCatalogError, NoSemanticModelFilesError
from datus.tools.semantic_tools.models import MetricDefinition, ValidationIssue
from datus.tools.semantic_tools.osi_document import normalize_display_name
from datus.tools.semantic_tools.paging import (
    METRIC_CATALOG_MAX_PAGES,
    METRIC_CATALOG_PAGE_SIZE,
    metric_catalog_paging,
)
from datus.tools.semantic_tools.public_paths import SemanticPaths
from datus.utils.compress_utils import DataCompressor
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.loggings import get_logger
from datus.utils.mcp_decorators import mcp_tool, mcp_tool_class
from datus.utils.query_result_text import omitted_rows_line
from datus.utils.result_pagination import native_pagination, validate_page
from datus.utils.sql_utils import table_name_field_order
from datus.utils.token_estimate import estimate_tokens

logger = get_logger(__name__)


_IN_LIST = re.compile(r"(?<![\w.])([A-Za-z_]\w*\.[A-Za-z_]\w*)\s+IN\s*\(([^()]*)\)", re.IGNORECASE)
_IN_ITEM = re.compile(r"\s*(?:'((?:[^']|'')*)'|(-?\d+(?:\.\d+)?))\s*(?:,|$)")


def _in_list_conditions(sql: Optional[str]) -> List[Tuple[str, List[str]]]:
    """``dataset.field IN (literal, ...)`` conditions of a condition string.

    ``NOT IN`` and lists holding anything but string or number literals are
    left out: only a plain list of values can be checked value by value.
    """
    found: List[Tuple[str, List[str]]] = []
    for match in _IN_LIST.finditer(sql or ""):
        if sql[: match.start()].rstrip().upper().endswith("NOT"):
            continue
        body = match.group(2)
        values: List[str] = []
        position = 0
        while position < len(body):
            item = _IN_ITEM.match(body, position)
            if not item or item.end() == position:
                values = []
                break
            values.append(item.group(1).replace("''", "'") if item.group(1) is not None else item.group(2))
            position = item.end()
        if values:
            found.append((match.group(1), values))
    return found


def _value_key(value: Any) -> str:
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else text


def _result_column_for(field: str, columns: List[str]) -> Optional[str]:
    """The result column of ``field``: its qualified name, else its bare name when only one column has it."""
    if field in columns:
        return field
    short = field.split(".")[-1]
    matches = [column for column in columns if column == short]
    return matches[0] if len(matches) == 1 else None


def _filters_on_metric(where: Optional[str], metrics: List[str]) -> bool:
    """Whether ``where`` names a selected metric, which filters the result rows after aggregation."""
    return any(
        re.search(rf"(?<![\w.]){re.escape(metric)}(?![\w.])", where or "")
        for metric in metrics
        if isinstance(metric, str)
    )


NO_METRICS_PRESENT_MESSAGE = "No metrics present in the model."


def _normalize_metric_metadata(raw) -> dict:
    """Keep runtime-provided metric metadata only when it is tool-safe."""
    if not isinstance(raw, dict):
        return {}

    safe_metadata = {}
    for key, value in raw.items():
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            continue
        safe_metadata[str(key)] = value
    return safe_metadata


def _metric_list_row(metric: Any, subject_path: Optional[List[str]] = None) -> dict:
    """One ``list_metrics`` row: what a caller needs to pick the metric.

    How the metric is computed (kind, derivation, time axis, datasets) is left
    to ``get_metric``, which the caller reads for every metric it queries: on a
    real model those keys were a third of a listing that is mostly never
    followed up.

    ``subject_path`` is the knowledge-base navigation path, which the caller owns
    because the KB — not the runtime — is the source of truth for it. An runtime
    may publish a ``path`` of its own; it is deliberately ignored so that the
    navigation path a caller reads here is the one the subject tree shows.
    ``unit``/``format`` stay when set: nothing else shows them.
    """
    row = {"name": getattr(metric, "name", None), "description": getattr(metric, "description", None)}
    if display_name := normalize_display_name(getattr(metric, "display_name", None)):
        row["display_name"] = display_name
    for key in ("unit", "format"):
        value = getattr(metric, key, None)
        if value is not None:
            row[key] = value
    if subject_path:
        row["path"] = subject_path
    return row


def metric_list_item_name(line: str) -> str:
    """Read the logical name before the optional label, description and unit marks."""
    return line.removeprefix("- ").partition(" -- ")[0].partition(" (")[0].partition(" [")[0]


def render_metric_list(
    rows: List[Mapping[str, Any]], *, total: Optional[int], has_more: Optional[bool], next_offset: Optional[int]
) -> str:
    """A list_metrics page as text: metrics grouped under their subject path,
    with distinct business labels and a continuation offset when available."""
    if not rows:
        return "no metrics"
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(" / ".join(row.get("path") or []), []).append(row)
    lines: List[str] = []
    for path, members in groups.items():
        if path:
            lines.append(f"{path}:")
        for row in members:
            name = row.get("name")
            text = f"- {name}"
            display_name = normalize_display_name(row.get("display_name"))
            description = _one_line(row.get("description") or "")
            if display_name and display_name != name and display_name not in description:
                text += f" ({display_name})"
            if description:
                text += f" -- {description}"
            marks = [f"{key} {row[key]}" for key in ("unit", "format") if row.get(key) is not None]
            if marks:
                text += f" [{'; '.join(marks)}]"
            lines.append(text)
    if has_more and next_offset is not None:
        shown = f"{len(rows)} of {total}" if total is not None else f"{len(rows)}"
        lines.append(f"more: {shown} metrics shown; call again with offset={next_offset}")
    return "\n".join(lines)


def _normalize_dataset_names(raw: Any) -> List[str]:
    """Dataset names a runtime reports for a metric, as a list of non-empty strings.

    A lone string names one dataset; iterating it would yield characters. Only
    string entries are kept — coercing anything else would invent names like
    "None" that a policy could match on.
    """
    if isinstance(raw, str):
        name = raw.strip()
        return [name] if name else []
    if isinstance(raw, (list, tuple, set)):
        return [item.strip() for item in raw if isinstance(item, str) and item.strip()]
    return []


# An expression longer than this is not written out in get_dataset: the field
# shows the columns it reads instead (``[from ...]``). The longest computed
# fields of a real model run to thousands of characters; the median is 45.
_DATASET_EXPR_FOLD = 120


def _one_line(text: Any) -> str:
    """``text`` on one line: an authored expression keeps its tokens, not its
    line breaks and indentation."""
    return " ".join(str(text).split())


def _render_param(param: Mapping[str, Any]) -> str:
    """``name type = default [domain] -- description [declared_on metric]``."""
    line = f"{param.get('name')} {param.get('type')} = {param.get('default')}"
    if param.get("allowed"):
        line += f" [one of: {', '.join(str(v) for v in param['allowed'])}]"
    elif param.get("min") is not None or param.get("max") is not None:
        lo = param.get("min") if param.get("min") is not None else ""
        hi = param.get("max") if param.get("max") is not None else ""
        line += f" [{lo}..{hi}]"
    if param.get("description"):
        line += f" -- {_one_line(param['description'])}"
    if param.get("declared_on"):
        line += f" [declared_on {param['declared_on']}]"
    return line


def _render_window(window: Mapping[str, Any]) -> str:
    """The engine's window description on one line: family and function, then
    the keys that say what it compares."""
    parts = [str(window.get("family") or ""), str(window.get("function") or "")]
    for key in ("count", "grain", "direction", "n", "buckets", "preceding", "reset", "scope"):
        value = window.get(key)
        if value is not None and value is not False:
            parts.append(f"{key} {value}")
    order = window.get("order")
    if isinstance(order, Mapping) and order.get("by"):
        parts.append(f"order by {order.get('by')} {order.get('direction') or ''}".rstrip())
    partition = window.get("partition")
    if isinstance(partition, Mapping) and partition.get("mode"):
        text = f"partition {partition['mode']}"
        if partition.get("exclude"):
            text += f" excluding {', '.join(partition['exclude'])}"
        parts.append(text)
    return ", ".join(part for part in parts if part)


def _render_ai_context(context: Any) -> str:
    if isinstance(context, str):
        return _one_line(context)
    if not isinstance(context, Mapping):
        return ""
    parts = []
    for key in ("instructions", "synonyms", "examples"):
        value = context.get(key)
        if isinstance(value, list):
            items = (_one_line(item) for item in value if item is not None)
            text = ", ".join(item for item in items if item)
        else:
            text = _one_line(value) if value is not None else ""
        if text:
            if key == "examples" and len(text) > 120:
                text = text[:119].rstrip() + "…"
            parts.append(f"{key}: {text}")
    return " | ".join(parts)


def _detail_labels(detail: Mapping[str, Any]) -> List[str]:
    labels = []
    for key in ("display_name", "desired_direction"):
        value = _one_line(detail.get(key) or "")
        if value:
            labels.append(f"{key}: {value}")
    context = _render_ai_context(detail.get("ai_context"))
    if context:
        labels.append(f"ai_context: {context}")
    return labels


def _metric_definitions(runtime: DosiRuntime, metrics: list[str]) -> dict[str, dict[str, Any]]:
    """Capture a bounded subset of the queried metrics from the same runtime, never generated policy SQL."""
    definitions = {}
    for name in metrics[:8]:
        try:
            detail = _run_async(runtime.describe_metric(name))
            definition = {
                key: detail[key][:1024] for key in ("description", "expr") if isinstance(detail.get(key), str)
            }
            datasets = detail.get("datasets")
            if isinstance(datasets, list):
                definition["datasets"] = [item[:160] for item in datasets[:16] if isinstance(item, str)]
            if definition:
                definitions[name] = definition
        except Exception:
            logger.debug("Metric definition unavailable for query history", exc_info=True)
    return definitions


def render_metric_detail(detail: Mapping[str, Any], subject_path: Optional[List[str]] = None) -> str:
    """One metric as get_metric shows it: one ``key: value`` line per fact, a
    fact the metric does not have left out. ``expr`` names other metrics and
    fields; get_metric and get_dataset describe those.
    """
    lines: List[str] = []

    def line(key: str, value: Any) -> None:
        if value not in (None, "", [], {}):
            lines.append(f"{key}: {value}")

    line("description", _one_line(detail["description"]) if detail.get("description") else None)
    lines.extend(_detail_labels(detail))
    line("path", " / ".join(subject_path) if subject_path else None)
    if detail.get("kind") and detail.get("kind") != "aggregate":
        line("kind", detail["kind"])
    line("expr", _one_line(detail["expr"]) if detail.get("expr") else None)
    line("datasets", ", ".join(detail.get("datasets") or []))
    dimension_datasets = []
    for dataset in detail.get("dimension_datasets") or []:
        fields = dataset.get("fields")
        dimension_datasets.append(f"{dataset['name']}({', '.join(fields)})" if fields else str(dataset["name"]))
    line("dimension_datasets", ", ".join(dimension_datasets))
    window = detail.get("window")
    window = window if isinstance(window, Mapping) else {}
    if window:
        line("window", _render_window(window))
    across = detail.get("compares_across")
    line("compares_across", ", ".join(across) if isinstance(across, list) else across)
    params = [p for p in detail.get("params") or [] if isinstance(p, Mapping)]
    if params:
        lines.append("params:")
        lines.extend(f"- {_render_param(p)}" for p in params)
    line("required", ", ".join(detail.get("required_dimensions") or []))
    if detail.get("requires_time_axis"):
        line("requires_time_axis", "true")
    grains = detail.get("time_granularities") or []
    line("time", f"metric_time ({', '.join(grains)})" if grains else "none")
    for lod in detail.get("lods") or []:
        line("lod", f"{lod['alias']}: {lod['expr']}")
    line("attribution", _render_attribution_capability(detail.get("attribution")))

    hints = []
    order = window.get("order")
    if window.get("family") == "offset" or detail.get("period_over_period"):
        hints.append("Pass the requested current period and group by metric_time with explicit time_granularity.")
    elif detail.get("requires_time_axis"):
        hints.append("Group by metric_time with time_granularity from the supported grains.")
    if isinstance(order, Mapping) and order.get("by") == "value":
        hints.append("Group value-ordered windows by required and requested business dimensions.")
    if window.get("reset"):
        hints.append("Choose the query grain independently of the window reset boundary.")
    if params:
        hints.append("Bind declared values in params, not in where.")
    if across:
        hints.append("Use context_filter to narrow the comparison population and where to filter its output.")
    line("query_hint", " ".join(hints))
    return "\n".join(lines)


# Dosi's catalog ``attribution`` keys, by the tool each one is about.
_ATTRIBUTION_TOOLS = (("metrics", "attribute_metrics"), ("dimensions", "attribute_dimensions"))


def _render_attribution_capability(capability: Any) -> Optional[str]:
    """``attribute_metrics yes; attribute_dimensions no (<code>)``: whether
    each tool can explain the metric, with the code a call would be refused
    with. Both are always written, so a metric one tool cannot explain does
    not read as the only one with a limit. ``attribute_dimensions only by
    orders(region), stores(city)`` when it splits the metric by those fields
    alone (a distinct count, by what its field determines), every field
    written out. None when the catalog says nothing."""
    if not isinstance(capability, Mapping):
        return None
    parts = []
    for key, tool in _ATTRIBUTION_TOOLS:
        support = capability.get(key)
        if not isinstance(support, Mapping) or not isinstance(support.get("supported"), bool):
            continue
        only_by = _render_only_by(support.get("only_by"))
        if support["supported"] and only_by:
            parts.append(f"{tool} only by {only_by}")
        elif support["supported"]:
            parts.append(f"{tool} yes")
        else:
            parts.append(f"{tool} no ({support.get('code') or 'unsupported'})")
    return "; ".join(parts) or None


def _render_only_by(only_by: Any) -> str:
    """``orders(region, city), stores(store_name)``: the fields of Dosi's
    ``only_by``, by dataset; empty when there are none."""
    if not isinstance(only_by, list):
        return ""
    datasets = []
    for dataset in only_by:
        if not isinstance(dataset, Mapping) or not dataset.get("name"):
            continue
        fields = [str(field) for field in dataset.get("fields") or [] if field]
        if fields:
            datasets.append(f"{dataset['name']}({', '.join(fields)})")
    return ", ".join(datasets)


def _render_query_warning(warning: Any) -> str:
    """One engine warning on one line: ``<level> <code>: <message>``, then the
    part and condition when the message does not name them, then the hint."""
    if not isinstance(warning, Mapping):
        return f"warning: {_one_line(warning)}"
    message = _one_line(warning.get("message") or "")
    label = " ".join(str(value) for value in (warning.get("level") or "warning", warning.get("code")) if value)
    text = f"{label}: {message}"
    for key in ("part", "condition"):
        value = warning.get(key)
        if value and str(value) not in message:
            text += f" ({key}: {_one_line(value)})"
    if warning.get("hint"):
        text += f"; hint: {_one_line(warning['hint'])}"
    return text


def _render_query_output(output: Mapping[str, Any]) -> str:
    """A result column named after a parameter binding: which metric, bound how."""
    bound = ", ".join(
        f"{name}={value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}"
        for name, value in (output.get("params") or {}).items()
    )
    text = f"column {output.get('column')}: {output.get('metric')}"
    return f"{text} with {bound}" if bound else text


def render_dataset_detail(detail: Mapping[str, Any]) -> str:
    """One dataset as get_dataset shows it: a header line, one line per field —
    ``- name`` for a column, ``- expr AS name`` for a computed or fixed field —
    and the relationships seen from this dataset.
    """
    lines: List[str] = []
    header = []
    if detail.get("description"):
        header.append(_one_line(detail["description"]))
    header.extend(_detail_labels(detail))
    if detail.get("source") and detail.get("source") != detail.get("name"):
        header.append(f"source: {detail['source']}")
    if detail.get("primary_time_dimension"):
        header.append(f"time: {detail['primary_time_dimension']}")
    if detail.get("primary_key"):
        header.append(f"pk: {', '.join(detail['primary_key'])}")
    if header:
        lines.append(" | ".join(header))
    for field in detail.get("fields") or []:
        name = field.get("name")
        expr = _one_line(field["expr"]) if field.get("expr") else None
        fixed = bool(expr) and expr.startswith("fixed(")
        marks = []
        if expr and not fixed and len(expr) > _DATASET_EXPR_FOLD:
            text = f"- {name}"
            marks.append(f"from {', '.join(field.get('reads') or [])}")
        elif expr:
            text = f"- {expr} AS {name}"
        else:
            text = f"- {name}"
        if field.get("is_time"):
            marks.append(f"time {field['time_format']}" if field.get("time_format") else "time")
        elif field.get("time_format"):
            marks.append(f"format {field['time_format']}")
        if field.get("is_dimension") is False:
            marks.append("not a dimension")
        if field.get("datasets"):
            marks.append(f"reads {', '.join(field['datasets'])}")
        if field.get("time_axis"):
            marks.append(f"time_axis {field['time_axis']}")
        if marks:
            text += f" [{'; '.join(marks)}]"
        if field.get("description"):
            text += f" -- {_one_line(field['description'])}"
        lines.append(" | ".join([text, *_detail_labels(field)]))
    relationships = detail.get("relationships") or []
    if relationships:
        lines.append("relationships:")
        for rel in relationships:
            on = ", ".join(f"{mine}={theirs}" for mine, theirs in rel.get("columns") or [])
            prefix = f"{rel['name']}: " if rel.get("name") else ""
            text = f"- {prefix}{rel.get('cardinality')} {rel.get('to')} on {on}"
            lines.append(" | ".join([text, *_detail_labels(rel)]))
    return "\n".join(lines)


def _normalize_pagination_bound(value: Any, *, default: int, minimum: int) -> int:
    """Coerce an LLM-supplied paging bound to an int.

    A tool schema declaring ``int`` does not stop a model from sending ``"200"``,
    and runtimes use these values in arithmetic and slicing — a string reaches
    them as ``TypeError: slice indices must be integers``, which surfaces as a
    failed call the caller cannot act on. Anything unusable falls back to the
    default rather than failing the listing.
    """
    value = normalize_null(value)
    if isinstance(value, bool) or value is None:
        return default
    try:
        bound = int(value)
    except (TypeError, ValueError):
        logger.warning("Ignoring non-numeric paging bound %r; using %d.", value, default)
        return default
    return max(minimum, bound)


def _normalize_name_list(value) -> List[str]:
    """Normalize LLM-provided string/list arguments into a clean list of names."""
    value = normalize_null(value)
    if value is None:
        return []
    if isinstance(value, str):
        candidates = [value]
    elif isinstance(value, (list, tuple, set)):
        candidates = list(value)
    else:
        candidates = [value]

    names = []
    for candidate in candidates:
        candidate = normalize_null(candidate)
        if candidate is None:
            continue
        text = str(candidate).strip()
        if text:
            names.append(text)
    return names


def _period_days(window: Mapping[str, Any]) -> Optional[float]:
    """A period's length in days, when both ends are ISO dates or timestamps."""
    try:
        start = datetime.fromisoformat(str(window.get("start")))
        end = datetime.fromisoformat(str(window.get("end")))
    except (TypeError, ValueError):
        return None
    return (end - start).total_seconds() / 86400


def _period_length_notes(baseline: Mapping[str, Any], current: Mapping[str, Any]) -> List[str]:
    """A note when the two periods differ in length: Dosi compares the values
    as they are, a total over 31 days with one over 30."""
    before, after = _period_days(baseline), _period_days(current)
    if before is None or after is None or before == after:
        return []

    def days(value: float) -> str:
        return f"{value:g} day" + ("" if value == 1 else "s")

    return [f"the periods differ in length ({days(before)} and {days(after)}); values are not scaled to one length"]


def _normalize_optional_path(value) -> Optional[List[str]]:
    """Normalize optional subject paths and drop null placeholders."""
    names = _normalize_name_list(value)
    return names or None


# Defaults for `metric_datasets` paging. The page is large because Dosi may rebuild
# its whole catalog per request, making each extra page cost a full pass.
_METRIC_DATASETS_PAGE_SIZE = METRIC_CATALOG_PAGE_SIZE
_METRIC_DATASETS_MAX_PAGES = METRIC_CATALOG_MAX_PAGES

_TIME_GRANULARITY_ORDER = ("day", "week", "month", "quarter", "year")
_TIME_GRANULARITIES = set(_TIME_GRANULARITY_ORDER)

# Token budget for a ``query_metrics`` payload, well above the ``DataCompressor``
# default. A metric query returns aggregated rows whose width the caller
# chose explicitly through ``metrics``/``dimensions``: 16 metrics over 32 grouped
# rows is ~2.4k tokens, which the old budget cut down by dropping metric columns —
# losing the requested metric to save a few hundred tokens. Row compression still
# applies above this budget, where result size is driven by dimension cardinality
# rather than by the caller's column choice. Estimated tokens, about 8000 real ones.
METRIC_RESULT_TOKEN_BUDGET = 14000

# Default page for ``list_metrics``. One line per metric makes a whole catalog
# cheap — 338 metrics with Chinese descriptions is ~12.6k tokens — so the default
# page covers most models in one call.
_LIST_METRICS_DEFAULT_LIMIT = 200


def extract_time_query_capabilities(raw_dimensions) -> Dict[str, Any]:
    """Extract the metric-level time contract carried by the runtime's dimensions."""
    candidates = []
    for dimension in raw_dimensions or []:
        if isinstance(dimension, dict):
            name = dimension.get("name")
            is_primary_time = dimension.get("is_primary_time")
            raw_granularities = dimension.get("time_granularities")
        else:
            name = getattr(dimension, "name", None)
            is_primary_time = getattr(dimension, "is_primary_time", None)
            raw_granularities = getattr(dimension, "time_granularities", None)

        granularities = {
            str(granularity).strip().lower()
            for granularity in _normalize_name_list(raw_granularities)
            if str(granularity).strip().lower() in _TIME_GRANULARITIES
        }
        ordered_granularities = [granularity for granularity in _TIME_GRANULARITY_ORDER if granularity in granularities]
        if name and (is_primary_time or ordered_granularities):
            candidates.append(
                (
                    bool(is_primary_time),
                    str(name),
                    ordered_granularities,
                )
            )

    if not candidates:
        return {"time_dimension": None, "time_granularities": []}

    _, time_dimension, time_granularities = next(
        (candidate for candidate in candidates if candidate[0]),
        candidates[0],
    )
    return {
        "time_dimension": time_dimension,
        "time_granularities": time_granularities,
    }


def _serialize_validation_issue(issue) -> dict:
    if hasattr(issue, "model_dump"):
        issue_data = issue.model_dump(mode="json")
        if isinstance(issue, ValidationIssue) and issue.repair_hint:
            issue_data["message"] = issue.message.removesuffix(f" | {issue.repair_hint}")
            issue_data["hint"] = issue.repair_hint
    else:
        issue_data = {"severity": "error", "message": str(issue)}

    severity = issue_data.get("severity")
    if severity is not None:
        issue_data["severity"] = str(severity).lower()
    return issue_data


def _is_no_metrics_present_issue(issue: dict) -> bool:
    # MetricFlow exposed this uncoded error both as plain text and as a serialized validation issue.
    if issue.get("severity") != "error" or issue.get("code"):
        return False
    return issue.get("message") in (
        NO_METRICS_PRESENT_MESSAGE,
        f"message='{NO_METRICS_PRESENT_MESSAGE}' context=None",
    )


def _validation_has_errors(issues: List[dict]) -> bool:
    return any(str(issue.get("severity") or "").lower() == "error" for issue in issues)


class _CompactValidationIssue(BaseModel):
    """Bounded validation issue returned by the semantic tool."""

    severity: str
    message: str
    location: Any | None = None


def _compact_validation_issues(
    issues: List[dict],
    *,
    limit: int = 8,
    message_limit: int = 600,
) -> List[_CompactValidationIssue]:
    """Keep validation tool output bounded while full details remain in logs."""
    compact: List[_CompactValidationIssue] = []
    for issue in issues[:limit]:
        message = str(issue.get("message") or "").strip()
        hint = issue.get("hint")
        suffix = f" | {hint}" if hint else ""
        # Reserve up to half for the cause. Either part can use any space the other doesn't need.
        hint_limit = message_limit - min(len(message), message_limit // 2)
        if len(suffix) > hint_limit:
            suffix = suffix[: max(0, hint_limit - 3)] + "..."[:hint_limit]
        detail_limit = message_limit - len(suffix)
        if len(message) > detail_limit:
            message = f"{message[:detail_limit]}... [truncated]"
        compact.append(
            _CompactValidationIssue(
                severity=str(issue.get("severity") or "error").lower(),
                message=message + suffix,
                location=issue.get("location"),
            )
        )
    if len(issues) > limit:
        compact.append(
            _CompactValidationIssue(
                severity="warning",
                message=f"{len(issues) - limit} additional validation issue(s) omitted; see logs for details.",
            )
        )
    return compact


def _format_validation_error(issues: List[dict]) -> str:
    errors = [issue for issue in issues if issue.get("severity") == "error"]
    if not errors:
        return "Semantic validation failed"
    first = _one_line(errors[0].get("message") or "")
    if len(first) > 120:
        first = first[:120].rstrip() + "..."
    summary = f"{len(errors)} validation errors"
    return f"{summary}: {first}" if first else summary


def _run_async(coro):
    """
    Run async coroutine safely, handling both sync and async contexts.

    Delegates to the centralized run_async utility which handles:
    - Deadlock prevention for nested calls
    - Proper event loop management
    - Timeout support
    - Improved error handling

    Args:
        coro: Coroutine to run

    Returns:
        Result of the coroutine
    """
    from datus.utils.async_utils import run_async

    return run_async(coro)


@mcp_tool_class(
    name="semantic_tool",
    availability_property="has_semantic_tools",
)
class SemanticTools:
    """Function tool wrapper for semantic layer operations."""

    permission_category: str = "semantic_tools"

    MAX_QUERY_METRICS_RESULT_CACHE_SIZE = 100

    @classmethod
    def all_tools_name(cls) -> List[str]:
        """Return list of all tool method names for wizard display."""
        return [
            "list_metrics",
            "get_metric",
            "get_dataset",
            "query_metrics",
            "validate_semantic",
            "attribute_metrics",
            "attribute_dimensions",
            *cls.ONTOLOGY_TOOL_NAMES,
        ]

    @classmethod
    def create_dynamic(cls, agent_config: AgentConfig, sub_agent_name: Optional[str] = None) -> "SemanticTools":
        """Create a Dosi-backed SemanticTools instance for dynamic MCP mode."""
        return cls(agent_config, sub_agent_name=sub_agent_name)

    @classmethod
    def create_static(
        cls,
        agent_config: AgentConfig,
        sub_agent_name: Optional[str] = None,
        database_name: Optional[str] = None,
    ) -> "SemanticTools":
        """Create a SemanticTools instance for static MCP mode (``database_name`` is unused)."""
        return cls.create_dynamic(agent_config, sub_agent_name=sub_agent_name)

    def __init__(
        self,
        agent_config: AgentConfig,
        sub_agent_name: Optional[str] = None,
        generation_evidence: Optional[GenerationEvidence] = None,
        runtime_db_context_provider: Optional[Callable[[], Mapping[str, Any]]] = None,
        warehouse_dry_run_provider: Optional[Callable[[str], Mapping[str, Any]]] = None,
        semantic_model_path_provider: Optional[Callable[[], Optional[str]]] = None,
        semantic_metric_names_provider: Optional[Callable[[], Optional[List[str]]]] = None,
        ontology_enabled: bool = False,
        policy_context_provider: Optional[Callable[[], Mapping[str, Any]]] = None,
        initialize_runtime: bool = True,
        enforce_metric_scope: bool = False,
        path_allowed: PathAllowed | None = None,
        artifact_live_path: Callable[[Path], Path] | None = None,
        live_project_root: str | None = None,
        target_revision_provider: Callable[[], tuple[str, str] | None] | None = None,
        authoring_precondition: Callable[..., FuncToolResult | None] | None = None,
    ):
        """
        Initialize semantic function tool.

        Args:
            agent_config: Agent configuration
            sub_agent_name: Optional sub-agent name for scoped storage
            generation_evidence: Optional shared tracker for validate_semantic and query_metrics(dry_run=True)
                publish-gate evidence.
            runtime_db_context_provider: Optional callback that returns the per-turn datasource/catalog/database/schema
                context used to initialize the semantic runtime.
            warehouse_dry_run_provider: Optional host callback that validates
                runtime-compiled SQL against the active warehouse.
            semantic_model_path_provider: Optional callback that returns the exact
                request-local semantic model selected for authoring or validation.
            semantic_metric_names_provider: Optional callback returning the
                present touched metrics that require compiled publish evidence.
            policy_context_provider: Trusted request-local policy context for
                native compilation; defaults to the context on agent_config.
            ontology_enabled: Load the project's Apache Ossie ontologies
                (``subject/ontology/``) through the mapping documents that
                bind them to this datasource's models and expose the ontology tools. Off for every agent that
                does not ask for it. Mapping documents there say which model
                each ontology binds.
            initialize_runtime: Initialize native engines during construction. Authoring nodes
                retain this default; chat can defer initialization until its first metric call.
            enforce_metric_scope: Restrict executable metric names to the configured
                metric subject scope, independently of native database policies.
        """
        self.agent_config = agent_config
        self.sub_agent_name = sub_agent_name
        self._enforce_metric_scope = enforce_metric_scope
        self.generation_evidence = generation_evidence
        self._runtime_db_context_provider = runtime_db_context_provider
        self._path_allowed = path_allowed
        self._artifact_live_path = artifact_live_path
        self._live_project_root = live_project_root
        self._paths = SemanticPaths(getattr(agent_config, "project_root", None), live_project_root)
        self._target_revision_provider = target_revision_provider
        self._authoring_precondition = authoring_precondition
        self._warehouse_dry_run_provider = warehouse_dry_run_provider
        self._semantic_model_path_provider = semantic_model_path_provider
        self._semantic_metric_names_provider = semantic_metric_names_provider
        self._policy_context_provider = policy_context_provider
        self._policy_metadata_managers = {}
        self.ontology_enabled = bool(ontology_enabled)
        self._runtime_db_context_static: Dict[str, str] = {}
        self._runtime_db_context_static_set = False

        # The semantic runtime remains the source of executable metric definitions.
        # list_metrics reads the KB only for navigation paths shared with
        # ContextSearchTools.list_subject_tree; ContextSearchTools owns RAG discovery.
        self.metric_rag = MetricRAG(agent_config, sub_agent_name)
        self._metric_scope_key = None
        # The token budget of an executed result's preview, and of a dry run's data.
        self.compressor = DataCompressor(token_threshold=METRIC_RESULT_TOKEN_BUDGET)
        self._query_metrics_result_cache: OrderedDict[str, dict] = OrderedDict()
        self._evicted_query_metrics_scopes: OrderedDict[str, dict] = OrderedDict()

        # Lazy load runtime and attribution tool
        self._runtime: Optional[DosiRuntime] = None
        self._runtime_load_error: Optional[str] = None
        self._runtime_context_key: Optional[Tuple[str, ...]] = None
        # Authoring nodes need engines initialized before model file tools run.
        # Chat only reads metrics and can wait until a metric tool needs them.
        if initialize_runtime:
            _ = self.runtime

    MODEL_FREE_READS_VERSION = 1

    def _subagent_scope_config(self):
        from datus.schemas.agent_models import SubAgentConfig

        if not getattr(self, "sub_agent_name", None):
            return None
        raw = self.agent_config.sub_agent_config(self.sub_agent_name)
        return SubAgentConfig.model_validate(raw) if raw else None

    def _grouped_subjects(self):
        config = self._subagent_scope_config()
        return config.scoped_context.subjects_by_datasource if config and config.scoped_context else None

    def _query_datasource(self):
        return self._runtime_db_context().get("datasource") or self.agent_config.current_datasource

    def _check_authoring_target(
        self, tool: str, datasource: str | None = None, *, semantic_model_file: str = ""
    ) -> FuncToolResult | None:
        check = getattr(self, "_authoring_precondition", None)
        if check is not None:
            return check(tool, datasource or self._query_datasource(), semantic_model_file=semantic_model_file)
        if semantic_model_file:
            return FuncToolResult(success=0, error="semantic_model_file requires a semantic authoring session")
        return None

    def _for_datasource(self, datasource: str):
        """Keep the per-call runtime and storage routers isolated from sibling tool calls."""
        from copy import copy

        current = self._query_datasource()
        if (
            datasource != current
            and getattr(self, "_authoring_precondition", None)
            and self._selected_semantic_model_path()
        ):
            raise ValueError("Use the selected semantic model's active datasource.")
        validate_subject_datasource(
            self.agent_config, getattr(self, "sub_agent_name", None), datasource=datasource, current_datasource=current
        )
        if datasource == current:
            return self
        routed = copy(self)
        routed._runtime_db_context_provider = None
        routed._semantic_model_path_provider = None
        routed._semantic_metric_names_provider = None
        routed._warehouse_dry_run_provider = None
        routed._metric_scope_key = None
        routed.set_runtime_db_context({"datasource": datasource})
        return routed

    def _has_metric_scope(self) -> bool:
        config = self._subagent_scope_config()
        scope = config.scoped_context if config else None
        grouped = scope.subjects_by_datasource if scope else None
        if grouped is None and not getattr(self, "_enforce_metric_scope", False):
            return False
        metrics = scope.metrics if scope else None
        datasource = self._runtime_db_context().get("datasource") or self.agent_config.current_datasource
        if grouped is not None:
            if datasource not in grouped or datasource not in self.agent_config.services.datasources:
                raise ValueError(f"Datasource '{datasource}' is outside the subject scope.")
            metrics = (
                tuple(item.model_dump_json() for item in grouped[datasource]),
                (scope.legacy_subjects_by_datasource or {}).get(datasource),
            )
        key = (datasource, metrics, config.scoped_kb_path if config else None)
        if getattr(self, "_metric_scope_key", None) != key:
            # RAG filters are constructed once; do not reuse a formerly unscoped
            # projection after a host narrows the agent's scope.
            self.metric_rag = MetricRAG(self.agent_config, self.sub_agent_name, datasource_id=datasource)
            self._metric_scope_key = key
        if grouped is not None and (scope.legacy_subjects_by_datasource or {}).get(datasource) == "":
            return False
        return bool(metrics)

    def metric_scope_signature(self, datasource: str | None) -> tuple[str, ...] | None:
        """Identify authorized metric names for repeat tracking when the KB scope changes."""
        try:
            routed = self._for_datasource(datasource) if datasource else self
            return (
                tuple(sorted(routed._metric_subject_paths(None, include_hidden=True)))
                if routed._has_metric_scope()
                else ()
            )
        except Exception:
            # The tool call reports scope verification failures through its normal error path.
            return None

    def _check_metric_scope(self, names: List[str]) -> Optional[FuncToolResult]:
        try:
            if not self._has_metric_scope():
                return None
            allowed = set(self._metric_subject_paths(None, include_hidden=True))
            if all(normalize_metric_name(name) in allowed for name in names):
                return None
            return FuncToolResult(
                success=0,
                error="Requested metric is outside this agent's configured metric scope.",
                result={"code": "metric_outside_scope"},
            )
        except Exception as exc:
            logger.warning("Could not verify configured metric scope: %s", exc)
            runtime = self.runtime if isinstance(exc, NoSemanticModelFilesError) else None
            return FuncToolResult(
                success=0,
                error="Configured metric scope could not be verified.",
                result=self._catalog_error(exc, runtime),
            )

    @staticmethod
    def _query_data_row_count(data: Any) -> int:
        if data is None:
            return 0
        if hasattr(data, "num_rows"):
            try:
                return int(data.num_rows)
            except (TypeError, ValueError):
                return 0
        if hasattr(data, "shape"):
            try:
                return int(data.shape[0])
            except (TypeError, ValueError, IndexError):
                return 0
        try:
            return len(data)
        except TypeError:
            return 0

    @staticmethod
    def _query_data_to_csv(columns: List[str], data: Any) -> str:
        if data is None:
            return ""

        if hasattr(data, "to_pandas"):
            data = data.to_pandas()

        if hasattr(data, "to_csv"):
            return data.to_csv(index=False)

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(columns)
        for row in data or []:
            if isinstance(row, dict):
                writer.writerow([row.get(column, "") for column in columns])
            elif isinstance(row, (list, tuple)):
                writer.writerow(row)
            else:
                writer.writerow([row])
        return buf.getvalue()

    def _policy_cache_scope(self) -> str:
        if getattr(self, "agent_config", None) is None:
            return "unprotected"
        bound = self._bind_dosi_read()
        if bound is None:
            return "unprotected"
        return hashlib.sha256((bound.snapshot_json + bound.context_json).encode()).hexdigest()

    def _query_cache_scope(self, native_scope: Optional[str], *, metric_result: bool = True) -> Optional[str]:
        """Bind chat's cached rows to the current policy, routing and metric scope."""
        # Paging and workflow selection can return rows without entering Dosi again.
        datasource = self._query_datasource()
        config = configured_datasource(self.agent_config, datasource)
        warehouse = resolve_datasource_impersonation(config, datasource, current_db_impersonation())
        grouped = self._grouped_subjects()
        metric_scope = metric_result and (getattr(self, "_enforce_metric_scope", False) or grouped is not None)
        revision_provider = getattr(self, "_target_revision_provider", None)
        revision = revision_provider() if revision_provider is not None else None
        if warehouse is None and grouped is None and not metric_scope and revision_provider is None:
            return native_scope
        if grouped is not None and (
            datasource not in grouped or datasource not in self.agent_config.services.datasources
        ):
            raise ValueError(f"Datasource '{datasource}' is outside the subject scope.")
        identity = [
            native_scope,
            datasource if grouped is not None or warehouse is not None else None,
            self._runtime_db_context(),
            revision,
        ]
        if warehouse is not None:
            identity.extend((config.datasource_id, warehouse.mode, warehouse.target))
        if metric_scope:
            from datus_storage_base.conditions import build_where

            self._has_metric_scope()
            condition = self.metric_rag._sub_agent_filter
            identity.extend((self._metric_scope_key, build_where(condition) if condition is not None else ""))
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def _cache_query_metrics_result(
        self,
        columns: List[str],
        data: Any,
        metadata: Optional[Mapping[str, Any]] = None,
        *,
        authorized_scope: Optional[str] = None,
        metric_names: Optional[List[str]] = None,
        execution_datasource: Optional[str] = None,
    ) -> Optional[str]:
        if data is None:
            return None
        full_csv = self._query_data_to_csv(columns, data)
        if not full_csv:
            return None

        scope = self._query_cache_scope(
            metadata["_policy_scope"] if metadata and "_policy_scope" in metadata else self._policy_cache_scope(),
            metric_result=metric_names is not None,
        )
        if authorized_scope is not None and scope != authorized_scope:
            raise ValueError("Configured metric scope changed while the query was running; retry in the current scope.")

        # Random, not a counter: ``get_query_metrics_result`` hands a cached result
        # to whoever names its key, and on the agent's dynamic MCP server one
        # instance serves every client of a datasource.
        cache_key = f"query_metrics:{secrets.token_urlsafe(12)}"
        self._query_metrics_result_cache[cache_key] = {
            "policy_scope": authorized_scope if authorized_scope is not None else scope,
            "metric_names": tuple(metric_names) if metric_names is not None else None,
            "datasource": execution_datasource or self._query_datasource(),
            "columns": list(columns),
            "csv": full_csv,
            "row_count": self._query_data_row_count(data),
            # The rows themselves, for ``get_query_metrics_result`` to slice a page
            # out of: re-parsing ``csv`` would cost every row before the offset and
            # trip ``csv.field_size_limit`` on a large cell. The compressor copies
            # before it changes anything, so this is still the full result.
            "data": data,
            # What the result text summarizes, kept whole for code that checks the
            # result: parameter bindings (``outputs``), time columns, warnings.
            "metadata": dict(metadata or {}),
        }
        while len(self._query_metrics_result_cache) > self.MAX_QUERY_METRICS_RESULT_CACHE_SIZE:
            evicted_id, evicted = self._query_metrics_result_cache.popitem(last=False)
            self._evicted_query_metrics_scopes[evicted_id] = {
                "policy_scope": evicted["policy_scope"],
                "metric_names": evicted["metric_names"],
                "datasource": evicted["datasource"],
            }
        while len(self._evicted_query_metrics_scopes) > self.MAX_QUERY_METRICS_RESULT_CACHE_SIZE:
            self._evicted_query_metrics_scopes.popitem(last=False)
        return cache_key

    def _cached_query_scope_is_current(self, cached: Mapping[str, Any], *, use_query_datasource: bool = False) -> bool:
        try:
            datasource = cached.get("datasource")
            if use_query_datasource and datasource:
                return self._for_datasource(datasource)._cached_query_scope_is_current(cached)
            if datasource != self._query_datasource():
                return False
            metric_names = cached.get("metric_names")
            if cached.get("policy_scope", "unprotected") != self._query_cache_scope(
                self._policy_cache_scope(), metric_result=metric_names is not None
            ):
                return False
            if metric_names is not None and self._has_metric_scope():
                names = list(metric_names)
                return bool(names) and self._check_metric_scope(names) is None
            return True
        except (DatusException, ValueError):
            return False

    def can_use_query_metrics_preview(self, cache_key: str, *, use_query_datasource: bool = False) -> bool:
        """Permit an evicted preview only while its original scope remains valid."""
        scope = self._evicted_query_metrics_scopes.get(cache_key)
        return scope is not None and self._cached_query_scope_is_current(
            scope, use_query_datasource=use_query_datasource
        )

    def get_cached_query_metrics_result(self, cache_key: str, *, use_query_datasource: bool = False) -> Optional[dict]:
        cached = self._query_metrics_result_cache.get(cache_key)
        if cached is None:
            return None
        if not self._cached_query_scope_is_current(cached, use_query_datasource=use_query_datasource):
            return None
        return cached

    # One page has to fit an MCP response; the cached result is bounded only by the query.
    MAX_QUERY_METRICS_RESULT_PAGE = 1000
    # ...and a row cap alone does not bound it: a few wide cells can make 1000 rows
    # any size. A page over this many characters is cut down to fewer rows.
    MAX_QUERY_METRICS_RESULT_PAGE_CHARS = 1_000_000

    # MCP and chat expose this bounded reader. Other nodes consume full cached
    # rows through their structured output path instead of mounting another tool.
    @mcp_tool()
    @tool_contract(access="read", direct_call=True, companion_of="semantic_tools.query_metrics")
    def get_query_metrics_result(
        self, result_id: str, offset: int = 0, limit: int = 500, datasource: Optional[str] = None
    ) -> FuncToolResult:
        """
        Read the full rows behind a ``query_metrics`` or ``select_records`` result, one page at a time.

        An executed (not dry-run) query returns a preview of its rows and a
        ``result_id`` line naming the complete result it kept. Use this when the
        preview is not enough. It runs no query, and only knows results returned
        to this caller.

        Args:
            result_id: The ``result_id`` an earlier ``query_metrics`` or ``select_records`` call returned.
            offset: Index of the first row to return, 0-based.
            datasource: The data source used for the original metric query.
            limit: Maximum number of rows to return, at most 1000. A page is also
                cut to fewer rows when its CSV would pass about 1,000,000
                characters; ``returned`` says how many came back, so continue
                from ``offset + returned``.

        Returns:
            result = {"result_id", "columns", "csv" (header plus this page's rows),
            "row_count" (rows in the whole result), "offset", "returned", "has_more"},
            with "execution_info" when the warehouse provides diagnostics.
        """
        if datasource:
            try:
                return self._for_datasource(datasource).get_query_metrics_result(result_id, offset, limit)
            except ValueError as exc:
                return FuncToolResult(success=0, error=str(exc))
        result_id = str(result_id or "").strip()
        cached = self.get_cached_query_metrics_result(result_id)
        if cached is None:
            return FuncToolResult(success=0, error=f"Unknown or expired query_metrics result_id: {result_id}")
        offset = max(int(offset or 0), 0)
        limit = min(max(int(limit or 0), 1), self.MAX_QUERY_METRICS_RESULT_PAGE)

        # Serialized with the same writer as the full ``csv``, so a page reads
        # exactly like the matching rows of it. Halved until it fits the character
        # budget, but never below one row: paging has to advance past a row that
        # is on its own wider than the budget.
        columns = list(cached["columns"])
        page_rows = limit
        while True:
            page = self._slice_query_data(cached["data"], offset, page_rows)
            page_csv = self._query_data_to_csv(columns, page)
            if len(page_csv) <= self.MAX_QUERY_METRICS_RESULT_PAGE_CHARS or page_rows == 1:
                break
            page_rows = max(1, page_rows // 2)
        returned = self._query_data_row_count(page)
        return FuncToolResult(
            result={
                "result_id": result_id,
                "columns": columns,
                "csv": page_csv,
                "row_count": cached["row_count"],
                "offset": offset,
                "returned": returned,
                "has_more": offset + returned < cached["row_count"],
                **(
                    {"execution_info": cached["metadata"]["execution_info"]}
                    if cached["metadata"].get("execution_info")
                    else {}
                ),
            }
        )

    def _query_result_page(self, result_id: str, offset: int, page_size: int) -> FuncToolResult:
        validate_page(page_size, offset)
        cached = self.get_cached_query_metrics_result(result_id)
        if cached is None:
            return FuncToolResult(success=0, error=f"Unknown or expired query_metrics result_id: {result_id}")
        total = cached["row_count"]
        if offset > total:
            raise ValueError("offset is beyond this query result")
        rows = self._slice_query_data(cached["data"], offset, page_size)
        returned = self._query_data_row_count(rows)
        more = offset + returned < total
        page = {
            "offset": offset,
            "returned": returned,
            "has_more": more,
            "next_offset": offset + returned if more else None,
        }
        metadata = cached.get("metadata") or {}
        csv = self._query_data_to_csv(cached["columns"], rows)
        text = self._render_query_result(
            result_id,
            cached["columns"],
            cached["data"],
            warnings=metadata.get("warnings"),
            notes=metadata.get("page_notes"),
            outputs=metadata.get("outputs"),
            execution_info=metadata.get("execution_info"),
            row_cap=metadata.get("row_cap"),
            page=page,
            page_csv=csv,
        )
        return FuncToolResult(result=text, execution_context=metadata.get("execution_context"))

    @staticmethod
    def _slice_query_data(data: Any, offset: int, limit: int) -> Any:
        """Rows ``[offset, offset + limit)`` of a query result, in its own shape."""
        if hasattr(data, "num_rows") and callable(getattr(data, "slice", None)):  # pyarrow.Table
            return data.slice(offset, limit)
        if hasattr(data, "iloc"):  # pandas.DataFrame
            return data.iloc[offset : offset + limit]
        if isinstance(data, (list, tuple)):
            return data[offset : offset + limit]
        return list(itertools.islice(data, offset, offset + limit))

    #: Rows kept at each end of a long result, most first: a preview over the
    #: budget falls back to the next.
    _PREVIEW_EDGE_ROWS = (10, 5, 2, 1)
    #: Longest text value tried in turn once one row at each end is still over.
    _PREVIEW_CELL_CHARS = (200, 50)

    def _render_query_result(
        self,
        result_id: Optional[str],
        columns: List[str],
        data: Any,
        *,
        warnings: Optional[List[Any]] = None,
        notes: Optional[List[str]] = None,
        outputs: Optional[List[Any]] = None,
        execution_info: Optional[List[Dict[str, Any]]] = None,
        row_cap: Optional[int] = None,
        page: Optional[dict] = None,
        page_csv: Optional[str] = None,
    ) -> str:
        """An executed result as the agent reads it (``datus.utils.query_result_text``
        has the layout). Only what there is to report gets a line: the compiled
        SQL runs to tens of thousands of characters beside rows that are already
        here, and a column named after its metric needs no ``column`` line."""
        total = self._query_data_row_count(data)
        if page is None:
            preview, cut = self._preview_csv(columns, data, total)
        else:
            preview, cut = page_csv or "", None
        rows = f"rows: {total}"
        if row_cap is not None and total >= row_cap:
            rows += f" (reached the {row_cap}-row cap; there may be more)"
        if cut:
            rows += f"; text values longer than {cut} characters are cut and end in …"
        lines = [f"result_id: {result_id}"] if result_id else []
        lines.append(rows)
        if page is not None:
            lines.append("page: " + json.dumps(page))
        if execution_info:
            lines.append(f"execution_info: {json.dumps(execution_info, ensure_ascii=False)}")
        lines.extend(_render_query_warning(warning) for warning in warnings or [])
        lines.extend(f"note: {_one_line(note)}" for note in notes or [])
        lines.extend(
            _render_query_output(output)
            for output in outputs or []
            if isinstance(output, Mapping) and (output.get("column") != output.get("metric") or output.get("params"))
        )
        return "\n".join(lines) + "\n\n" + preview

    def _preview_csv(self, columns: List[str], data: Any, total: int) -> Tuple[str, Optional[int]]:
        """The rows under a CSV header, fitted to the token budget: fewer rows
        at each end of a long result, then long text values cut; never fewer
        columns, as each was asked for by name. Returns the CSV and the length
        values were cut to, None when none was. Past the last step the preview
        goes out over the budget."""
        budget = self.compressor.max_tolerable_tokens
        shown = None
        for edge in self._PREVIEW_EDGE_ROWS:
            if shown is not None and total <= 2 * edge:
                continue  # every row again: the same text
            shown = edge
            text = self._edge_rows_csv(columns, data, total, edge)
            if estimate_tokens(text) <= budget:
                return text, None
        for max_chars in self._PREVIEW_CELL_CHARS:
            text = self._edge_rows_csv(columns, data, total, shown, max_chars)
            if estimate_tokens(text) <= budget:
                break
        return text, max_chars

    def _edge_rows_csv(
        self, columns: List[str], data: Any, total: int, edge: int, max_chars: Optional[int] = None
    ) -> str:
        """Every row when there are at most ``2 * edge``; else the first and last
        ``edge`` around the omitted-rows line."""
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(columns)
        if total <= 2 * edge:
            writer.writerows(self._row_values(columns, data, max_chars))
        else:
            writer.writerows(self._row_values(columns, self._slice_query_data(data, 0, edge), max_chars))
            buf.write(omitted_rows_line(total - 2 * edge) + "\n")
            writer.writerows(self._row_values(columns, self._slice_query_data(data, total - edge, edge), max_chars))
        return buf.getvalue().rstrip("\n")

    @staticmethod
    def _row_values(columns: List[str], data: Any, max_chars: Optional[int] = None) -> List[List[Any]]:
        """Rows of a query result as value lists in ``columns`` order, each text
        value longer than ``max_chars`` cut to it."""
        if data is None:
            return []
        if hasattr(data, "to_pylist"):  # pyarrow.Table
            data = data.to_pylist()
        elif hasattr(data, "to_dict"):  # pandas.DataFrame
            data = data.to_dict(orient="records")
        rows = []
        for row in data:
            if isinstance(row, Mapping):
                values = [row.get(column) for column in columns]
            elif isinstance(row, (list, tuple)):
                values = list(row)
            else:
                values = [row]
            if max_chars:
                values = [
                    value[:max_chars] + "…" if isinstance(value, str) and len(value) > max_chars else value
                    for value in values
                ]
            rows.append(values)
        return rows

    def metric_datasets(self) -> Optional[Dict[str, List[str]]]:
        """Metric name -> datasets it reads, for the tool-transformer context.

        ``None`` when no runtime is configured; ``{}`` when the catalog is empty.
        Consumers treat a name missing from the map as "no such metric", so every
        page is read. Result is fresh on each call, making a metric added after a
        model reload visible.
        """
        runtime = self.runtime
        if runtime is None:
            return None

        lightweight = getattr(runtime, "metric_datasets", None)
        if callable(lightweight):
            reported = _run_async(lightweight())
            if not isinstance(reported, Mapping):
                logger.warning(
                    "Runtime metric_datasets returned %s; reporting the mapping as unavailable.",
                    type(reported).__name__,
                )
                return None
            mapping = {}
            for name, datasets in reported.items():
                metric_name = str(name or "").strip()
                if metric_name:
                    mapping[metric_name] = _normalize_dataset_names(datasets)
            return mapping

        page_size, max_pages = self._metric_catalog_paging()

        def read_page(offset: int) -> List[MetricDefinition]:
            try:
                page = _run_async(runtime.list_metrics(limit=page_size, offset=offset, include_hidden=True))
            except TypeError as exc:
                if "unexpected keyword argument 'include_hidden'" not in str(exc):
                    raise
                page = _run_async(runtime.list_metrics(limit=page_size, offset=offset))
            return list(page)

        mapping: Dict[str, List[str]] = {}
        offset = 0
        for _ in range(max_pages):
            page = read_page(offset)
            if not page:
                return mapping
            for metric in page:
                name = str(getattr(metric, "name", "") or "")
                if not name:
                    continue
                metadata = _normalize_metric_metadata(getattr(metric, "metadata", None))
                mapping[name] = _normalize_dataset_names(metadata.get("datasets"))
            offset += len(page)

        # A catalog that fills the bound exactly is complete; one more request tells them apart.
        if not read_page(offset):
            return mapping

        logger.warning(
            "Metric catalog still returning rows after %d pages; reporting the mapping as unavailable.",
            max_pages,
        )
        return None

    def _metric_catalog_paging(self) -> Tuple[int, int]:
        """Page size and page cap for Dosi catalog scans."""
        return metric_catalog_paging()

    def _semantic_model_artifact_evidence(self, semantic_model_name: str) -> Dict[str, str]:
        """Return exact Ossie artifact identity for target-bound validation evidence."""
        if not semantic_model_name:
            return {}
        try:
            from datus.agent.node.semantic_authoring import discover_osi_semantic_models

            matches = [
                model
                for model in discover_osi_semantic_models(self.agent_config)
                if str(model.get("semantic_model_name") or "") == semantic_model_name
            ]
            if len(matches) != 1:
                return {}
            path = Path(str(matches[0]["absolute_path"])).expanduser().resolve(strict=True)
            return {
                "semantic_model_name": semantic_model_name,
                "semantic_model_file": str(path),
                "semantic_model_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        except (KeyError, OSError, RuntimeError):
            return {}

    @staticmethod
    def _normalize_runtime_db_context(runtime_db_context: Optional[Mapping[str, Any]]) -> Dict[str, str]:
        if not runtime_db_context:
            return {}

        normalized: Dict[str, str] = {}
        for key in (
            "datasource",
            "catalog",
            "catalog_name",
            "database",
            "database_name",
            "schema",
            "db_schema",
            "schema_name",
        ):
            value = runtime_db_context.get(key)
            if value is None:
                continue
            text = value.strip() if isinstance(value, str) else str(value).strip()
            normalized[key] = text

        if "catalog" not in normalized and "catalog_name" in normalized:
            normalized["catalog"] = normalized["catalog_name"]
        if "database" not in normalized and "database_name" in normalized:
            normalized["database"] = normalized["database_name"]
        if "schema" not in normalized:
            if "db_schema" in normalized:
                normalized["schema"] = normalized["db_schema"]
            elif "schema_name" in normalized:
                normalized["schema"] = normalized["schema_name"]
        return normalized

    def set_runtime_db_context(self, runtime_db_context: Optional[Mapping[str, Any]]) -> None:
        """Set a static runtime DB context and invalidate any runtime built for the old context."""
        normalized = self._normalize_runtime_db_context(runtime_db_context)
        if normalized == self._runtime_db_context_static and self._runtime_db_context_static_set:
            return
        self._runtime_db_context_static = normalized
        self._runtime_db_context_static_set = True
        self._runtime = None
        self._runtime_context_key = None

    def _runtime_db_context(self) -> Dict[str, str]:
        if callable(self._runtime_db_context_provider):
            try:
                return self._normalize_runtime_db_context(self._runtime_db_context_provider())
            except Exception as e:
                logger.debug("Failed to resolve runtime DB context for semantic runtime: %s", e)
                return {}
        if self._runtime_db_context_static_set:
            return dict(self._runtime_db_context_static)
        runtime_context_getter = getattr(self.agent_config, "runtime_db_context", None)
        if callable(runtime_context_getter):
            try:
                return self._normalize_runtime_db_context(runtime_context_getter())
            except Exception as e:
                logger.debug("Failed to resolve AgentConfig runtime DB context for semantic runtime: %s", e)
        return {}

    def _selected_semantic_model_path(self) -> str:
        if not callable(self._semantic_model_path_provider):
            return ""
        try:
            return str(self._semantic_model_path_provider() or "").strip()
        except Exception as e:
            logger.debug("Failed to resolve the selected semantic model path: %s", e)
            return ""

    def _extract_db_config(self, datasource: str) -> Optional[dict]:
        """Extract db_config dict from the selected database config."""
        try:
            db_config_obj = self.agent_config.current_db_config(datasource)
        except Exception:
            return None
        return _db_config_to_dosi_profile(db_config_obj)

    def _query_execution_context(self, runtime) -> Dict[str, str]:
        """Capture the configuration of the runtime executing this query."""
        from datus.schemas.database_context import DatabaseExecutionContext

        config = getattr(runtime, "config", None)
        profile = getattr(config, "db_config", None)
        if isinstance(profile, Mapping):
            datasource = getattr(config, "datasource", None) or getattr(config, "connection", None)
            if not isinstance(datasource, str) or not datasource:
                datasource = self._runtime_db_context().get("datasource") or self.agent_config.current_datasource
            return DatabaseExecutionContext.from_mapping({**profile, "datasource": datasource}).to_dict(
                include_empty=True
            )
        return self._runtime_db_context()

    def runtime_connection_config(self, runtime_db_context: Optional[Dict[str, str]] = None) -> DosiConfig:
        """Build the request's connection profile without discovering project models."""
        if runtime_db_context is None:
            runtime_db_context = self._runtime_db_context()
        datasource = runtime_db_context.get("datasource") or self.agent_config.current_datasource
        db_config = _apply_runtime_db_context_to_dosi_profile(self._extract_db_config(datasource), runtime_db_context)
        return DosiConfig(
            datasource=datasource,
            db_config=db_config,
            timeout_seconds=float((db_config or {}).get("timeout_seconds", 30)),
        )

    def _dosi_config(self, runtime_db_context: dict[str, str]) -> DosiConfig:
        datasource = runtime_db_context.get("datasource") or self.agent_config.current_datasource
        model_path = self._selected_semantic_model_path()
        config = self.runtime_connection_config(runtime_db_context).model_copy(
            update={
                "semantic_models_path": str(self.agent_config.path_manager.semantic_model_path(datasource)),
                "semantic_model_path": model_path or None,
            }
        )
        if self.ontology_enabled or (not model_path and not has_model_files(config, path_allowed=self._path_allowed)):
            config = config.model_copy(update={"ontology_dir": str(self.agent_config.path_manager.ontology_dir)})
        return config

    def visible_catalog_version(self, datasource: str | None) -> tuple[str, CatalogSignature]:
        """Return a catalog version without compiling metrics or connecting to the warehouse."""
        routed = self._for_datasource(datasource) if datasource else self
        context = routed._runtime_db_context()
        config = routed._dosi_config(context)
        return json.dumps(context, sort_keys=True), EngineRegistry(
            config, path_allowed=routed._path_allowed
        ).catalog_signature()

    @property
    def runtime(self) -> Optional[DosiRuntime]:
        """Load the embedded Dosi runtime for the current datasource/model."""
        try:
            runtime_db_context = self._runtime_db_context()
            datasource = runtime_db_context.get("datasource") or self.agent_config.current_datasource
            semantic_model_path = self._selected_semantic_model_path()
            context_key = (
                datasource or "",
                runtime_db_context.get("catalog", ""),
                runtime_db_context.get("database", ""),
                runtime_db_context.get("schema", ""),
                semantic_model_path,
            )
            if self._runtime is not None:
                if self._runtime_context_key is None or self._runtime_context_key == context_key:
                    return self._runtime
                self._runtime = None
                self._runtime_context_key = None

            self._runtime = DosiRuntime(
                self._dosi_config(runtime_db_context),
                read_policy_provider=self._bind_dosi_read,
                path_allowed=self._path_allowed,
            )
            self._runtime.initialize()
            self._runtime_context_key = context_key
            self._runtime_load_error = None
            logger.info("Loaded Dosi runtime for datasource %s", datasource)
        except Exception as e:
            logger.warning("Failed to load Dosi runtime: %s", e)
            self._runtime_load_error = self._paths.diagnostic(str(e))
            self._runtime = None
            self._runtime_context_key = None
        return self._runtime

    def _bind_dosi_read(self):
        from datus.tools.db_tools.connection_scope import ImpersonatedMetadataConnector
        from datus.tools.db_tools.db_manager import DBManager, db_manager_instance
        from datus.tools.policy_runtime import PolicyRuntime

        runtime = PolicyRuntime(self.agent_config)
        context = (
            self._policy_context_provider()
            if self._policy_context_provider is not None
            else getattr(self.agent_config, "policy_context", None)
        )
        if context is None:
            context = {}
        elif not isinstance(context, Mapping):
            raise DatusException(ErrorCode.POLICY_DENIED, message="Policy context must be a mapping")
        context = dict(context)
        current = self._runtime_db_context()
        datasource = current.get("datasource") or self.agent_config.current_datasource
        if not runtime.requires_bound_read(context, datasource=datasource):
            return None
        config = self.agent_config.datasource_configs.get(datasource)
        identity = resolve_datasource_impersonation(config, datasource, current_db_impersonation())
        if getattr(config, "type", "") == "databricks" and any(k in current for k in ("catalog", "schema")):
            scope = config.schema_execution_context(datasource, current.get("catalog"), current.get("schema"))
            if scope not in self._policy_metadata_managers:
                scoped_manager = DBManager({datasource: config})
                scoped = scoped_manager.get_conn(datasource, context=scope)
                self._policy_metadata_managers[scope] = (scoped_manager, scoped)
                weakref.finalize(self, scoped_manager.close)
            connector = self._policy_metadata_managers[scope][1]
        else:
            manager = db_manager_instance(self.agent_config.datasource_configs)
            connector = manager.get_conn(datasource, current.get("database", ""))
            # File-backed connections must retain the live session's attachments
            # and temporary objects. Server metadata uses an isolated connector
            # when the request selects a catalog/schema, including ask_metrics
            # turns which do not mount a database tool to switch the shared one.
            if connector.dialect not in {"sqlite", "duckdb"} and any(current.get(k) for k in ("catalog", "schema")):
                key = (datasource, current.get("catalog", ""), current.get("database", ""), current.get("schema", ""))
                if key not in self._policy_metadata_managers:
                    config = self.agent_config.datasource_configs[datasource]
                    overrides = {k: current[k] for k in ("catalog", "schema") if current.get(k)}
                    extra = dict(config.extra or {})
                    for name in overrides:
                        extra.pop(name, None)
                        extra.pop(name + "_name", None)
                    scoped_manager = DBManager({datasource: replace(config, **overrides, extra=extra)})
                    scoped = scoped_manager.get_conn(datasource, current.get("database", ""))
                    self._policy_metadata_managers[key] = (scoped_manager, scoped)
                    weakref.finalize(self, scoped_manager.close)
                connector = self._policy_metadata_managers[key][1]
        if identity is not None:
            connector = ImpersonatedMetadataConnector(connector, identity)
        bound = runtime.bind_read(connector=connector, datasource=datasource, policy_context=context)
        if bound is None:
            raise DatusException(ErrorCode.POLICY_DENIED, message="Required metric policy could not be bound for Dosi")
        actual = json.loads(bound.context_json)
        dialect = connector.dialect
        namespaces = (field.removesuffix("_name") for field in table_name_field_order(dialect)[:-1])
        coordinates = {name: current.get(name) for name in namespaces}
        if dialect == "sqlite":
            # The selected file stem and SQLite's SQL namespace (main) differ.
            coordinates.pop("database", None)
        elif dialect == "oracle":
            # The bound service is a connection target even for schema-only adapters.
            profile = self._extract_db_config(datasource) or {}
            coordinates["database"] = profile.get("service_name") or current.get("database")
        elif dialect == "hana":
            coordinates["database"] = current.get("database")  # Connection tenant.

        names = None
        for namespace, expected in coordinates.items():
            value = actual.get(namespace)
            if not expected or value == expected:
                continue
            if dialect in {"duckdb", "hive", "trino", "mysql", "tidb", "spark"} and isinstance(value, str):
                from datus.tools.sql_read_context import SqlReadContext

                if names is None:
                    names = SqlReadContext(
                        connector, datasource, capture_metadata=dialect in {"mysql", "tidb", "spark"}
                    )
                if names.canonical_name(value) == names.canonical_name(expected):
                    continue
            raise DatusException(
                ErrorCode.POLICY_DENIED,
                message=f"Dosi {namespace} does not match the policy metadata connection; switch the live connection and rebind",
            )
        return bound

    def _runtime_unavailable_message(self) -> str:
        """Return a consistent message for Dosi runtime failures."""
        if self._runtime_load_error:
            return f"Dosi runtime unavailable: {self._runtime_load_error}"
        return "Dosi runtime unavailable."

    def _require_runtime(self, tool_name: str) -> tuple[Optional[DosiRuntime], Optional[FuncToolResult]]:
        """Load the semantic runtime or return a tool failure result."""
        runtime = self.runtime
        if runtime is not None:
            return runtime, None
        return None, FuncToolResult(
            success=0,
            error=f"{tool_name} requires a successfully initialized Dosi runtime. "
            f"{self._runtime_unavailable_message()}",
        )

    def _reload_runtime(self) -> bool:
        """
        Reload the semantic runtime to pick up new configuration changes.

        This is useful after writing new metric/semantic model YAML files so
        subsequent calls discover the updated Dosi model catalog.

        Returns:
            True if reload succeeded, False otherwise
        """
        try:
            # Clear cached runtime and attribution tool
            self._runtime = None
            self._runtime_context_key = None

            # Force reload by accessing the property
            if self.runtime is not None:
                logger.info("Successfully reloaded Dosi runtime")
                return True
            else:
                logger.error("Failed to reload semantic runtime")
                return False

        except Exception as e:
            logger.error(f"Error reloading semantic runtime: {e}", exc_info=True)
            return False

    def available_tools(self, *, tool_factory: Callable = trans_to_function_tool) -> List[Tool]:
        """
        Get list of available tools.

        Returns:
            List of Tool objects for LLM function calling
        """
        tools = [
            tool_factory(self.list_metrics),
            tool_factory(self.get_metric),
            tool_factory(self.get_dataset),
            tool_factory(self.query_metrics),
            tool_factory(self.validate_semantic),
            tool_factory(self.attribute_metrics),
            tool_factory(self.attribute_dimensions),
        ]
        if self.ontology_enabled:
            tools.extend(tool_factory(getattr(self, name)) for name in self.ONTOLOGY_TOOL_NAMES)
        return tools

    # ==================== Ontology tools ====================

    #: Exposed only when ``ontology_enabled``; without a loaded ontology they
    #: could only fail.
    ONTOLOGY_TOOL_NAMES = ("describe_concept", "find_concept_paths", "select_records")

    def _confirm_empty_catalog(self, runtime: DosiRuntime) -> bool:
        return confirm_no_model_files(
            runtime.config.semantic_models_path,
            runtime.config.ontology_dir or str(self.agent_config.path_manager.ontology_dir),
            path_allowed=self._path_allowed,
        )

    def _catalog_error(self, exc: Exception, runtime: DosiRuntime | None = None) -> dict[str, str] | None:
        if isinstance(exc, NoSemanticModelFilesError) and runtime is not None and self._confirm_empty_catalog(runtime):
            return {"code": "no_semantic_model_files"}
        if isinstance(exc, AmbiguousSemanticCatalogError):
            return {"code": "ambiguous_semantic_catalog"}
        return None

    def _semantic_failure(self, tool_name: str, exc: Exception) -> FuncToolResult:
        """A failed tool call that keeps the engine's structured retry payload."""
        payload = getattr(exc, "payload", None)
        if payload is not None and getattr(payload, "error_type", None) == "semantic_validation_error":
            data = self._paths.diagnostics(payload.model_dump() if hasattr(payload, "model_dump") else dict(payload))
            return FuncToolResult(
                success=0,
                error=data.get("message") or f"{tool_name} validation failed",
                result=data,
            )
        logger.warning(f"{tool_name} failed: {exc}")
        info = getattr(exc, "execution_info", None)
        return FuncToolResult(
            success=0,
            error=f"{tool_name} failed: {self._paths.diagnostic(str(exc))}",
            result={"execution_info": info} if info else None,
        )

    @tool_contract(access="read", direct_call=True)
    def describe_concept(self, name: Optional[str] = None) -> FuncToolResult:
        """
        Describe the ontology: the concept catalog, or one concept in full.

        Omit ``name`` for the catalog: every concept with its identity, links
        out/in, property count and whether it can root a query. Pass a concept
        name for everything needed to query it: properties as concept paths with
        their type, CLOSED value domain (a filter literal must be one of these
        values) and whether they are time axes; links out with their role and
        target; which concepts link in; the metrics it can group, with the exact
        group-by path to use; and the time dimensions reachable from it. Every
        path it returns can be passed as a field, dimension or filter column to
        query_metrics and select_records.

        Args:
            name: Concept name, e.g. ``FlightAlert``. Omit for the catalog.

        Returns:
            FuncToolResult whose result is the engine's describe payload.
        """
        runtime, error = self._require_runtime("describe_concept")
        if error:
            return error
        try:
            return FuncToolResult(result=_run_async(runtime.describe(normalize_null(name))))
        except Exception as exc:  # noqa: BLE001 - surfaced as a failed tool call
            return self._semantic_failure("describe_concept", exc)

    @tool_contract(access="read", direct_call=True)
    def find_concept_paths(self, source: str, target: str) -> FuncToolResult:
        """
        List every named path from one concept to another (up to 3 hops).

        Call it when a concept is reachable more than one way, e.g. a flight
        reaches an airport as ``arrives_at`` (role destination) and as
        ``departs_from`` (role origin). Each path carries the roles it walks;
        ``equivalences`` names paths the ontology declares to mean the same
        thing, so several paths may be only one or two distinct meanings. Pick
        the path whose role matches the question and use it as a concept path.

        Args:
            source: Concept to start from, e.g. ``Flight``.
            target: Concept to reach, e.g. ``Airport``.

        Returns:
            FuncToolResult with ``paths`` (path, roles, hops, multiplicity),
            ``equivalences`` and ``max_hops``.
        """
        source = str(source or "").strip()
        target = str(target or "").strip()
        if not source or not target:
            return FuncToolResult(success=0, error="find_concept_paths requires both source and target concepts")
        runtime, error = self._require_runtime("find_concept_paths")
        if error:
            return error
        try:
            return FuncToolResult(result=_run_async(runtime.concept_paths(source, target)))
        except Exception as exc:  # noqa: BLE001 - surfaced as a failed tool call
            return self._semantic_failure("find_concept_paths", exc)

    #: Rows returned when the caller sets no limit; the full result is cached.
    SELECT_RECORDS_DEFAULT_LIMIT = 200

    @tool_schema(strict_mode=False)
    @tool_contract(access="read", direct_call=True)
    @native_pagination()
    def select_records(
        self,
        from_concept: Optional[str] = None,
        fields: Optional[List[str]] = None,
        where: Optional[str] = None,
        order_by: Optional[List[str]] = None,
        limit: Optional[int] = None,
        page_size: Optional[int] = None,
        offset: int = 0,
        result_id: Optional[str] = None,
    ) -> FuncToolResult:
        """
        Read individual records (not aggregates) of one concept.

        Use it to list ids, names, statuses or other properties of matching
        records: "which alerts are open on flights into JFK". For counts, sums,
        averages or rates use query_metrics instead; never aggregate records by
        hand.

        Args:
            from_concept: The concept each returned row is one record of, e.g.
                ``FlightAlert``. Must be a concept that can root a query.
            fields: Concept paths to return. Follow links by name to reach related
                concepts, e.g. ``FlightAlert.flight.number`` or
                ``FlightAlert.flight.arrives_at.name``.
            where: Optional SQL boolean expression over concept paths, e.g.
                ``FlightAlert.status = 'OPEN' AND FlightAlert.flight.arrives_at.code = 'JFK'``.
                A literal compared to a property with a closed domain must be one
                of the domain's values.
            order_by: Optional sort keys: a requested field path (``FlightAlert.id``) or a
                result column name; prefix with '-' for descending.
            limit: Optional maximum number of rows (default 200).

        Pagination:
            Agent calls show 200 continuous rows by default. Continue with result_id,
            offset and page_size; no SQL is repeated and page_size has no hard cap.
            The existing query limit defaults to 200 independently of the page size.

        Returns:
            FuncToolResult with text laid out like query_metrics': a ``result_id``
            line, a ``rows`` line, then the rows as CSV with columns named by the
            requested field paths (the full result is cached and used for the
            final output).
        """
        try:
            if result_id:
                if any((from_concept, fields, where, order_by, limit is not None)):
                    raise ValueError("Use only result_id, offset and page_size when continuing a result")
                return self._query_result_page(result_id, offset, 200 if page_size is None else page_size)
            if offset:
                raise ValueError("Read the first page before supplying offset; continue with result_id")
            if page_size is not None:
                validate_page(page_size, offset)
        except (ValueError, TypeError) as exc:
            return FuncToolResult(success=0, error=str(exc))
        from_concept = str(from_concept or "").strip()
        fields = _normalize_name_list(fields)
        order_by = _normalize_name_list(order_by)
        where = normalize_null(where)
        limit = normalize_null(limit)
        if not from_concept or not fields:
            return FuncToolResult(success=0, error="select_records requires from_concept and at least one field")
        runtime, error = self._require_runtime("select_records")
        if error:
            return error
        try:
            datasource = self._query_execution_context(runtime).get("datasource") or self._query_datasource()
            result = _run_async(
                runtime.select(
                    from_concept=from_concept,
                    fields=fields,
                    where=where,
                    order_by=order_by or None,
                    limit=int(limit) if limit is not None else self.SELECT_RECORDS_DEFAULT_LIMIT,
                )
            )
        except Exception as exc:  # noqa: BLE001 - surfaced as a failed tool call
            return self._semantic_failure("select_records", exc)

        metadata = dict(result.metadata or {})
        if page_size is not None and limit is None:
            metadata["row_cap"] = self.SELECT_RECORDS_DEFAULT_LIMIT
        cached_id = self._cache_query_metrics_result(
            result.columns, result.data, metadata, execution_datasource=datasource
        )
        if page_size is not None:
            return self._query_result_page(cached_id, 0, page_size)
        return FuncToolResult(
            result=self._render_query_result(
                cached_id,
                list(result.columns),
                result.data,
                execution_info=metadata.get("execution_info"),
                # Only the default page, not a limit the caller asked for.
                row_cap=self.SELECT_RECORDS_DEFAULT_LIMIT if limit is None else None,
            )
        )

    @mcp_tool()
    @tool_contract(access="read", direct_call=True)
    def list_metrics(
        self,
        path: Optional[List[str]] = None,
        limit: int = _LIST_METRICS_DEFAULT_LIMIT,
        offset: int = 0,
        datasource: Optional[str] = None,
    ) -> FuncToolResult:
        """
        List executable metrics, using the knowledge base for subject paths.

        The reply is text: metrics grouped under their subject path, one line
        each, ``- name (display_name) -- description``. The label is omitted
        when absent, identical to the name or already in the description.
        Use logical names in tool calls and prefer ``display_name`` for users.
        Read get_metric for each metric you query to learn how it is computed,
        which datasets it reads and its time axis. For partial pages, the final ``more:`` line
        gives the offset to call again with.

        Args:
            path: Optional subject tree path filter (e.g., ["Finance", "Revenue"])
            limit: Maximum number of metrics to return
            datasource: Selected data source. Omit to use the current data source.
            offset: Number of metrics to skip
        """
        if error := self._check_authoring_target("list_metrics", datasource):
            return error
        if datasource:
            try:
                return self._for_datasource(datasource).list_metrics(path=path, limit=limit, offset=offset)
            except ValueError as exc:
                return FuncToolResult(success=0, error=str(exc))
        # Normalize null values and stringified numbers from LLM
        path = _normalize_optional_path(path)
        limit = _normalize_pagination_bound(limit, default=_LIST_METRICS_DEFAULT_LIMIT, minimum=1)
        offset = _normalize_pagination_bound(offset, default=0, minimum=0)
        logger.debug(f"list_metrics called: path={path}, limit={limit}, offset={offset}")
        runtime, error = self._require_runtime("list_metrics")
        if error:
            return error

        try:
            scoped = self._has_metric_scope()
            try:
                kb_paths = self._metric_subject_paths(path)
            except Exception as exc:
                if path or scoped or isinstance(exc, (NoSemanticModelFilesError, AmbiguousSemanticCatalogError)):
                    raise
                logger.warning(
                    "Could not load KB metric subject paths; returning the runtime catalog without paths: %s",
                    exc,
                )
                kb_paths = {}
            if path or scoped:
                if not kb_paths:
                    return self._metric_list_result([], total=0, offset=offset, limit=limit)

                async_result = self._runtime_metrics_for_names(runtime, set(kb_paths))
                runtime_metrics = [
                    _metric_list_row(metric, kb_paths[normalize_metric_name(metric.name)])
                    for metric in async_result
                    if normalize_metric_name(metric.name) in kb_paths
                ]
                total = len(runtime_metrics)
                paginated_metrics = runtime_metrics[offset : offset + limit]
                return self._metric_list_result(
                    paginated_metrics,
                    total=total,
                    offset=offset,
                    limit=limit,
                )

            async_result = _run_async(runtime.list_metrics(path=None, limit=limit, offset=offset))
            runtime_metrics = [
                _metric_list_row(metric, kb_paths.get(normalize_metric_name(metric.name))) for metric in async_result
            ]
            # Runtime path has no guaranteed upstream total — leave it None; has_more
            # falls back to a full page.
            return self._metric_list_result(runtime_metrics, total=None, offset=offset, limit=limit)

        except Exception as e:
            if isinstance(e, NoSemanticModelFilesError) and self._confirm_empty_catalog(runtime):
                return self._metric_list_result([], total=0, offset=offset, limit=limit)
            logger.error(f"Error listing metrics: {e}")
            return FuncToolResult(
                success=0,
                error=f"Failed to list metrics: {self._paths.diagnostic(str(e))}",
                result=self._catalog_error(e),
            )

    def _metric_subject_paths(self, path: Optional[List[str]], *, include_hidden: bool = False) -> Dict[str, List[str]]:
        """Return datasource-scoped KB subject paths keyed by normalized metric name."""
        datasource = self._query_datasource()
        reader = self.metric_rag
        if reader.datasource_id != datasource:
            reader = MetricRAG(self.agent_config, self.sub_agent_name, datasource_id=datasource)
        verify_owner = getattr(self, "_path_allowed", None) is not None or bool(self._selected_semantic_model_path())
        # Hidden affects discovery only. Named requests still need their authorized KB paths.
        rows = reader.search_all_metrics(
            select_fields=["name", "yaml_path"] if verify_owner else ["name"], include_hidden=include_hidden
        )
        owners: dict[str, Path] = {}
        if verify_owner and rows:
            runtime = self.runtime
            if runtime is None:
                return {}
            # The runtime may load a draft copy of a model. KB paths name the live project.
            for name, file in runtime.metric_artifact_paths().items():
                owner = Path(file).resolve()
                if self._artifact_live_path is not None:
                    owner = self._artifact_live_path(owner).resolve()
                owners[normalize_metric_name(name)] = owner
        paths: Dict[str, List[str]] = {}
        for row in rows:
            name = normalize_metric_name(row.get("name"))
            raw_path = row.get("subject_path")
            if not name or not isinstance(raw_path, list):
                continue
            if verify_owner:
                yaml_path = row.get("yaml_path")
                if not yaml_path or name not in owners:
                    continue
                artifact = Path(yaml_path)
                if not artifact.is_absolute():
                    artifact = Path(self._live_project_root or self.agent_config.project_root) / artifact
                if artifact.resolve() != owners[name]:
                    continue
            subject_path = _normalize_name_list(raw_path)
            if subject_path and (not path or subject_path[: len(path)] == path):
                paths[name] = subject_path
        return paths

    def _runtime_metrics_for_names(self, runtime: DosiRuntime, names: set[str]) -> List[Any]:
        """Read unfiltered runtime pages until every KB candidate is found or the catalog ends."""
        page_size, max_pages = self._metric_catalog_paging()
        matched: List[Any] = []
        found: set[str] = set()
        offset = 0

        for _ in range(max_pages):
            page = list(_run_async(runtime.list_metrics(path=None, limit=page_size, offset=offset)))
            if not page:
                return matched

            for metric in page:
                name = normalize_metric_name(getattr(metric, "name", None))
                if name in names and name not in found:
                    matched.append(metric)
                    found.add(name)

            if found == names:
                return matched
            offset += len(page)

        if not list(_run_async(runtime.list_metrics(path=None, limit=page_size, offset=offset))):
            return matched

        raise DatusException(
            ErrorCode.TOOL_EXECUTION_FAILED,
            message=(
                f"Metric catalog still returning rows after {max_pages} pages; "
                "cannot apply the knowledge-base subject path safely."
            ),
        )

    def _runtime_metric_by_name(self, runtime: DosiRuntime, name: str) -> Optional[Any]:
        """The catalog entry for one metric, over the whole catalog.

        Paged the same way ``list_metrics`` pages it rather than read once with a
        bound, so a name ``list_metrics`` handed out from a later page is still
        describable. Running out of pages means the name is not in the catalog —
        the caller reports an unknown metric, which is a different answer from
        the integrity failure ``_runtime_metrics_for_names`` raises when a name
        the knowledge base knows cannot be located.
        """
        page_size, max_pages = self._metric_catalog_paging()
        wanted = normalize_metric_name(name)
        offset = 0

        for _ in range(max_pages):
            page = list(_run_async(runtime.list_metrics(path=None, limit=page_size, offset=offset)))
            if not page:
                return None
            for metric in page:
                if normalize_metric_name(getattr(metric, "name", None)) == wanted:
                    return metric
            offset += len(page)

        logger.warning(
            "Metric catalog still returning rows after %d pages; stopped looking for %s.",
            max_pages,
            name,
        )
        return None

    @mcp_tool()
    @tool_contract(access="read", direct_call=True)
    def get_metric(
        self,
        name: str,
        path: Optional[List[str]] = None,
        datasource: Optional[str] = None,
    ) -> FuncToolResult:
        """
        Get one metric's definition and what a query of it can use. One metric
        per call; issue several calls in parallel to describe several.

        The reply is text, one ``key: value`` per line, and leaves out what the
        metric does not have:
        - ``display_name`` is the preferred label for users. Use the logical name in tool calls.
          ``desired_direction`` helps interpret whether a change is favorable
          and never changes the query or sort order.
          ``ai_context`` gives usage guidance, aliases and examples.
        - ``expr``: how the metric is computed from other metrics or fields —
          an aggregate (``COUNT(DISTINCT t.customer_id)``), a filter
          (``base FILTER (WHERE condition)``: ``base`` counted only on rows
          meeting the condition), a compose's arithmetic, a level-of-detail
          declaration, or a window's base. Names in it are other metrics
          (get_metric) or ``dataset.field`` (get_dataset shows the field's
          definition: one written ``fixed(...) AS name`` is a per-key value
          computed over rows of its own).
        - ``datasets``: what it reads; read each with get_dataset before the
          first query — the dataset and field descriptions hold conventions
          every query on it follows (a snapshot's version day, what a code
          value means). ``dimension_datasets``: the datasets whose fields
          it can be grouped and filtered by (``name(f1, f2)`` when only
          those fields).
        - ``window`` / ``compares_across``: a window metric's rule, and the
          dimensions a ranking or share compares across.
        - ``params``: ``name type = default [domain] -- meaning
          [declared_on metric]``; bind them in query_metrics ``params``. One
          ``declared_on`` a fixed field's base is that value's own window.
        - ``required``: dimensions every query of it must group by.
          ``requires_time_axis``: the query must also group by ``metric_time``
          at a grain.
        - ``time``: ``metric_time`` and its grains, finest first (the first is
          the default); ``none`` for a metric
          whose table has no time field (a snapshot): query it without
          time_start/time_end and pick the day it reads in ``where``.
        - ``attribution``: whether attribute_metrics and attribute_dimensions
          can each explain this metric's change: ``yes``; ``only by
          dataset(field, ...)``, every field its change can be split by; or
          ``no (<code>)`` with the code a call would be refused with.

        Args:
            name: Exact metric name from the selected model or metric catalog.
            datasource: Selected data source. Omit to use the current data source.
            path: Optional subject tree path (e.g., ["Finance", "Revenue"])
        """
        if error := self._check_authoring_target("get_metric", datasource):
            return error
        if datasource:
            try:
                return self._for_datasource(datasource).get_metric(name=name, path=path)
            except ValueError as exc:
                return FuncToolResult(success=0, error=str(exc))
        name = str(normalize_null(name) or "").strip()
        path = _normalize_optional_path(path)
        logger.debug(f"get_metric called: name={name}, path={path}")
        scope_error = self._check_metric_scope([name])
        if scope_error is not None:
            return scope_error
        runtime, error = self._require_runtime("get_metric")
        if error:
            return error

        if not name:
            return FuncToolResult(
                success=0,
                error="get_metric requires a metric name. Use an exact name from the selected model or metric catalog.",
            )

        try:
            detail = _run_async(runtime.describe_metric(name))
        except Exception as e:
            payload = getattr(e, "payload", None)
            if getattr(payload, "code", None) == "unknown_metric":
                return FuncToolResult(
                    success=0,
                    error=f"Unknown metric {name!r}. Check the exact names in the selected model or metric catalog.",
                    result={"code": "unknown_metric"},
                )
            logger.error(f"Error describing metric {name}: {e}")
            return FuncToolResult(
                success=0,
                error=f"Failed to get metric detail: {self._paths.diagnostic(str(e))}",
                result=self._catalog_error(e, runtime),
            )

        try:
            # The KB, not the runtime, owns the navigation path — same rule
            # list_metrics follows, so both tools name a metric the same way.
            subject_path = self._metric_subject_paths(None, include_hidden=True).get(normalize_metric_name(name))
        except Exception as exc:
            logger.warning("get_metric could not read the KB subject path for %s: %s", name, exc)
            subject_path = None

        return FuncToolResult(success=1, result=render_metric_detail(detail, subject_path))

    def metric_record(self, name: str, path: Optional[List[str]] = None) -> FuncToolResult:
        """One metric as a structured record, for callers that store or check it
        (metric artifacts, insight snapshots) rather than an agent reading it:
        the engine's description, the knowledge-base ``path`` when there is
        one, and the ``dimensions`` a query may group and filter it by.
        Not an agent tool — ``get_metric`` is.
        """
        name = str(normalize_null(name) or "").strip()
        scope_error = self._check_metric_scope([name])
        if scope_error is not None:
            return scope_error
        runtime, error = self._require_runtime("get_metric")
        if error:
            return error
        try:
            detail = _run_async(runtime.describe_metric(name))
            dimensions = _run_async(runtime.get_dimensions(metric_name=name, path=path))
        except Exception as e:
            return FuncToolResult(success=0, error=f"Failed to get metric detail: {self._paths.diagnostic(str(e))}")
        record = {key: value for key, value in detail.items() if key not in ("measures", "explicit_measure")}
        try:
            subject_path = self._metric_subject_paths(None, include_hidden=True).get(normalize_metric_name(name))
        except Exception as exc:
            logger.warning("metric_record could not read the KB subject path for %s: %s", name, exc)
            subject_path = None
        record.pop("path", None)
        if subject_path:
            record["path"] = subject_path
        rows = []
        for dimension in dimensions or []:
            row = dimension.model_dump() if hasattr(dimension, "model_dump") else dict(dimension)
            rows.append({key: value for key, value in row.items() if value is not None})
        record["dimensions"] = rows
        return FuncToolResult(success=1, result=record)

    @mcp_tool()
    @tool_contract(access="read", direct_call=True)
    def get_dataset(self, name: str, datasource: Optional[str] = None) -> FuncToolResult:
        """
        Get one dataset's fields and their definitions. Pass a semantic dataset
        name verified for the selected datasource. Use get_metric (``datasets``
        or the name before ``(...)`` in ``dimension_datasets``),
        search_semantic_objects (``dataset_name`` for field hits), or the dataset
        part of a ``dataset.field`` reference. Do not infer a dataset name from
        list_tables alone: physical table names often differ from semantic
        dataset names. If a dataset name is not yet known, wait for get_metric
        (when available) or search_semantic_objects to return it first. Then
        issue the calls in parallel for the datasets the query needs, reading
        each once before the first query_metrics. Read descriptions and
        ``ai_context`` on datasets, fields and relationships for query conventions
        (a snapshot's version day, code values or join direction), aliases and
        examples. Prefer dataset and field ``display_name`` labels for users.
        Use logical names in tool calls.

        The reply is text. The first line, when there is one, has the
        dataset's description, ``source``, ``time`` (the field ``metric_time``
        and the period land on) and ``pk``. Then one line per field:
        - ``- name -- description``: a column.
        - ``- expression AS name``: a computed field. Write ``name`` in
          conditions and group-bys, never the expression.
        - ``- fixed(base, keys) AS name``: a value computed per key over rows
          of its own (``base`` is a metric, see get_metric). Filter its input
          rows using the ``_src`` alias shown by get_metric.
        - ``- name [from columns]``: a computed field whose expression is too
          long to show, with the columns it reads.
        Bracketed marks: ``time <format>`` a time field, ``format <format>``
        a stored date format, ``not a dimension``, ``reads <dataset>`` a fixed
        field computed over another dataset, ``time_axis <column>`` where the
        period lands for it when not this dataset's ``time``.
        ``relationships:`` lists ``cardinality dataset on column=column``;
        ``many_to_many`` pairs two facts on those columns only.

        Args:
            name: Semantic dataset name from get_metric (a metric's ``datasets``
                or the name before ``(...)`` in ``dimension_datasets``),
                search_semantic_objects (``dataset_name``), or the dataset part of
                a ``dataset.field`` reference. Do not infer a dataset name from
                the physical table names in list_tables.
            datasource: The selected source, as used for get_metric. Defaults to the current source.
        """
        try:
            routed = self._for_datasource(datasource or self._query_datasource())
        except ValueError as exc:
            return FuncToolResult(success=0, error=str(exc))
        name = str(normalize_null(name) or "").strip()
        runtime, error = routed._require_runtime("get_dataset")
        if error:
            return error
        if not name:
            return FuncToolResult(success=0, error="get_dataset requires a dataset name.")
        try:
            detail = _run_async(runtime.describe_dataset(name))
        except Exception as e:
            payload = getattr(e, "payload", None)
            message = getattr(payload, "message", None) or str(e)
            if getattr(payload, "code", None) != "unknown_dataset":
                logger.error(f"Error describing dataset {name}: {e}")
            return FuncToolResult(success=0, error=self._paths.diagnostic(message))
        return FuncToolResult(success=1, result=render_dataset_detail(detail))

    @staticmethod
    def _metric_list_result(
        rows: List[dict],
        *,
        total: Optional[int],
        offset: int,
        limit: Optional[int] = None,
    ) -> FuncToolResult:
        """One list_metrics page, rendered.

        When ``total`` is known (storage path) ``has_more`` is exact. When
        ``total`` is None (runtime path) ``has_more`` falls back to
        ``len(rows) == limit`` — a heuristic, but good enough for the LLM
        to decide whether to fetch another page.
        """
        if total is not None:
            has_more: Optional[bool] = offset + len(rows) < total
        elif limit is not None:
            has_more = len(rows) == limit
        else:
            has_more = None
        next_offset = offset + len(rows) if has_more else None
        return FuncToolResult(
            success=1,
            result=render_metric_list(rows, total=total, has_more=has_more, next_offset=next_offset),
        )

    # Dosi binding names come from metric declarations and require an open schema.
    @tool_schema(strict_mode=False)
    @mcp_tool()
    @tool_contract(access="read", direct_call=True)
    @native_pagination()
    def query_metrics(
        self,
        metrics: Optional[List[str]] = None,
        dimensions: Optional[List[str]] = None,
        time_start: Optional[str] = None,
        time_end: Optional[str] = None,
        time_granularity: Optional[str] = None,
        where: Optional[str] = None,
        limit: Optional[int] = None,
        order_by: Optional[List[str]] = None,
        params: Optional[Dict[str, Any]] = None,
        dry_run: bool = False,
        context_filter: Optional[str] = None,
        page_size: Optional[int] = None,
        offset: int = 0,
        result_id: Optional[str] = None,
        datasource: Optional[str] = None,
    ) -> FuncToolResult:
        """
        Query metrics data (requires runtime).

        Batch compatible metrics in one query_metrics(metrics=[...]) call
        when they share the requested dimensions, periods and filters. Omit
        unused optional arguments instead of passing empty values. To group
        on the metric time axis, pass metric_time in dimensions and specify
        time_granularity separately. A suffixed output name like
        metric_time__day is not a dimension input.

        Return complete metric results by default. Do not pass limit just to
        preview data, reduce output size, or be conservative. Full rows are
        cached under result_id for structured output consumers or the available
        get_query_metrics_result reader. Use that reader for omitted rows instead
        of rerunning the query; do not invent values missing from the preview.
        Report blank metric values as returned without substituting zero.
        Use limit only when the user explicitly asks for
        Top N, first N, maximum N rows, a preview, or another row-count
        restriction. When using limit for Top N/Bottom N, also pass order_by so
        the truncation has stable business meaning.

        The result is text: a `result_id` line, a `rows` line with the row
        count, then one line for each thing to report — a `warning` or `info`
        from the engine, a `note` on values of an `IN (...)` list that matched
        no row, a `column` line mapping a column named after a parameter
        binding to its metric and binding — then a blank line and the rows as
        CSV. A long result shows its first and last rows around a
        `... N rows omitted` line.

        Where conditions go. One call is one query and returns one table. Write
        columns as `dataset.field` with the field name get_dataset shows after
        `AS`, never the expression. Dates in time_start/time_end are YYYY-MM-DD
        with time_end exclusive: one day is `2026-06-30` to `2026-07-01`, never
        the same start and end. Inside a condition, write a date in the column's
        stored format (the `time`/`format` mark in get_dataset).
        1. Read the metrics' `expr` and `lod` lines first. A fixed value has
           its own rows. To filter those rows, use its `_src` alias in a
           separate AND condition, e.g. `orders.buyer_total_src.region = 'EU'`.
           To narrow both populations, also filter `orders.region`.
        2. The main period goes in time_start/time_end, never repeated in `where`
           on the main input. It does not narrow fixed values. To limit a
           fixed value to a period, use its declared params or filter its
           own dates using its `_src` alias.
           Previous-period and running windows take their dates only from
           time_start/time_end.
        3. `where` picks the rows the metrics count, like SQL WHERE. A
           condition on a fixed value itself or on a selected metric is
           applied after it is computed. A snapshot or
           mapping table's version day (get_metric `time: none`) goes here; for
           each day's state over a range, select every version day and group by
           that field.
        4. On a dimension get_metric lists under `compares_across`: "rank or
           share among all values" → where; "only among these" → context_filter.
        5. Act on every `warning` line of a result as its `hint` says; an
           `info` line only records where a condition landed. When the
           engine refuses a combination, follow its `suggested_retry`. If that
           means two queries, run both and say so.

        Args:
            datasource: Connection name or null for the current source. Repeat the original datasource on each page.
            metrics: List of metric names to query
            dimensions: Dimensions to group by. Use metric_time for the metric's own time axis, or dataset.field
                from a dataset listed under dimension_datasets by get_metric. Use get_dataset to see its fields.
            time_start: Inclusive start of the half-open date range filter (YYYY-MM-DD). Adds no time grouping.
            time_end: Exclusive end of the half-open date range filter (YYYY-MM-DD). Adds no time grouping.
            time_granularity: Grain for each selected temporal dimension. A grain requires a temporal dimension in
                dimensions. When requires_time_axis is true, group by the effective metric time axis at a supported
                grain.
            where: SQL boolean expression without WHERE. Each top-level AND condition is placed separately. Ordinary
                source-column conditions filter input rows before aggregation. Conditions on selected metrics filter
                results after aggregation. In window queries, conditions on grouping fields alone filter results
                after the window calculation, preserving ranks and partition counts.
            context_filter: SQL boolean expression applied to input rows before aggregation, including window
                populations. Use a fixed value's _src alias to filter its own rows.
            limit: Optional maximum number of rows
            order_by: Optional list of result columns to sort by. Use column name for ascending,
                      prefix with '-' for descending. A Dosi input dimension `metric_time` may
                      produce a result/order key such as `metric_time__day`. Examples:
                      ['metric_time__day'] for ascending, ['-message_count'] for descending.
                      Do NOT use 'asc'/'desc' keywords.
            params: Optional bindings for the parameters get_metric lists under
                `params` — the metric's own, its members', and those of the fixed
                values it reads (`declared_on`) — by name. A scalar binds one value; a
                non-default one names the column `<metric>__k_7`. A list returns one
                column per value in the same query: `{"k": [1, 7]}` returns
                `<metric>__k_1` and `<metric>__k_7`, so several values of one
                parameter side by side never need separate queries. Omitted
                parameters take their default, and the column keeps the plain
                metric name. A value that does not spell a readable suffix
                (non-ASCII text, punctuation) gets an opaque token instead, so map
                such columns to bindings through the result's `column` lines,
                never by parsing column names.
            dry_run: If True, return the compiled SQL without executing the query,
                with the warnings an execution would carry. A configured warehouse
                dry-run provider also validates that SQL. Use it only when you need
                the SQL itself: an executed result carries the same warnings, just
                not its SQL, so a dry run before executing only repeats the query.

        Pagination:
            Agent calls default to 200 continuous rows. page_size has no hard cap.
            Continue with result_id, offset and page_size. Omit all other query arguments. This reads the cached result
            without rerunning the query. limit still means business Top N.
            Direct calls without page_size keep the existing compressed preview.

        Returns:
            FuncToolResult with the result text, or the compiled SQL of a dry run
        """
        if error := self._check_authoring_target("query_metrics", datasource):
            return error
        if datasource:
            try:
                return self._for_datasource(datasource).query_metrics(
                    metrics=metrics,
                    dimensions=dimensions,
                    time_start=time_start,
                    time_end=time_end,
                    time_granularity=time_granularity,
                    where=where,
                    limit=limit,
                    order_by=order_by,
                    params=params,
                    dry_run=dry_run,
                    context_filter=context_filter,
                    page_size=page_size,
                    offset=offset,
                    result_id=result_id,
                )
            except ValueError as exc:
                return FuncToolResult(success=0, error=str(exc))
        try:
            if result_id:
                if any(
                    (
                        metrics,
                        dimensions,
                        time_start,
                        time_end,
                        time_granularity,
                        where,
                        limit is not None,
                        order_by,
                        params,
                        dry_run,
                        context_filter,
                    )
                ):
                    raise ValueError(
                        "Use only result_id, offset, page_size and the original datasource when continuing a result"
                    )
                return self._query_result_page(result_id, offset, 200 if page_size is None else page_size)
            if offset:
                raise ValueError("Read the first page before supplying offset; continue with result_id")
            if page_size is not None:
                validate_page(page_size, offset)
        except (ValueError, TypeError) as exc:
            return FuncToolResult(success=0, error=str(exc))
        authorized_scope = None
        try:
            if (
                self._enforce_metric_scope
                or self._grouped_subjects() is not None
                or getattr(self, "_target_revision_provider", None) is not None
            ):
                authorized_scope = self._query_cache_scope(self._policy_cache_scope())
        except Exception as exc:
            logger.warning("Could not capture configured metric scope: %s", exc)
            return FuncToolResult(success=0, error="Configured metric scope could not be verified.")
        scope_error = self._check_metric_scope(_normalize_name_list(metrics))
        if scope_error is not None:
            return scope_error
        return self._query_metrics(
            metrics=metrics,
            dimensions=dimensions,
            time_start=time_start,
            time_end=time_end,
            time_granularity=time_granularity,
            where=where,
            limit=limit,
            order_by=order_by,
            params=params,
            dry_run=dry_run,
            result_page_size=page_size,
            authorized_scope=authorized_scope,
            context_filter=context_filter,
        )

    def compile_metric_for_sql_execution(self, **arguments: Any) -> FuncToolResult:
        """Host-only handoff: compile business SQL for the enforced SQL boundary."""
        if arguments.get("dry_run") is not True:
            raise ValueError("external SQL execution requires compile-only dry_run")
        config = self._subagent_scope_config()
        if config and config.scoped_context and config.scoped_context.subjects_by_datasource is not None:
            scope_error = self._check_metric_scope(_normalize_name_list(arguments.get("metrics")))
            if scope_error is not None:
                return scope_error
        return self._query_metrics(**arguments, external_sql_execution=True)

    def _query_metrics(
        self,
        metrics: List[str],
        dimensions: Optional[List[str]] = None,
        time_start: Optional[str] = None,
        time_end: Optional[str] = None,
        time_granularity: Optional[str] = None,
        where: Optional[str] = None,
        limit: Optional[int] = None,
        order_by: Optional[List[str]] = None,
        params: Optional[Dict[str, Any]] = None,
        dry_run: bool = False,
        context_filter: Optional[str] = None,
        *,
        external_sql_execution: bool = False,
        result_page_size: Optional[int] = None,
        authorized_scope: Optional[str] = None,
    ) -> FuncToolResult:
        metrics = _normalize_name_list(metrics)
        dimensions = _normalize_name_list(dimensions)
        order_by = _normalize_name_list(order_by)
        params = normalize_null(params)

        runtime, error = self._require_runtime("query_metrics")
        if error:
            return error

        if not metrics:
            return FuncToolResult(
                success=0,
                error=(
                    "query_metrics requires at least one metric name. "
                    "Pass exact names from the selected model or metric catalog."
                ),
            )
        if params is not None and not isinstance(params, dict):
            return FuncToolResult(
                success=0,
                error="query_metrics params must be an object of parameter bindings",
            )
        # Sanitize optional parameters: LLMs may pass string null placeholders
        # instead of omitting them. In particular, an empty-string limit must not
        # reach runtimes that convert a present limit with ``int(limit)``.
        time_start = normalize_null(time_start)
        time_end = normalize_null(time_end)
        time_granularity = normalize_null(time_granularity)
        where = normalize_null(where)
        context_filter = normalize_null(context_filter)
        limit = normalize_null(limit)
        logger.debug(
            f"query_metrics called: metrics={metrics}, dimensions={dimensions}, "
            f"time=[{time_start},{time_end}], granularity={time_granularity}, where={where}, "
            f"context_filter={context_filter}, limit={limit}, dry_run={dry_run}"
        )

        try:
            # Execute query via runtime
            runtime_query_kwargs = {
                "metrics": metrics,
                "dimensions": dimensions,
                "time_start": time_start,
                "time_end": time_end,
                "time_granularity": time_granularity,
                "where": where,
                "limit": limit,
                "order_by": order_by or None,
                "dry_run": dry_run,
            }
            if params:
                runtime_query_kwargs["params"] = params
            if context_filter:
                runtime_query_kwargs["context_filter"] = context_filter
            execution_context = self._query_execution_context(runtime)
            datasource = execution_context.get("datasource") or self._query_datasource()
            compile_or_query = runtime.compile_for_sql_execution if external_sql_execution else runtime.query_metrics
            result = _run_async(compile_or_query(**runtime_query_kwargs))
            scope_error = self._query_scope_error(metrics, authorized_scope)
            if scope_error is not None:
                return scope_error
            if not dry_run:
                metadata = dict(result.metadata or {})
                notes = self._query_hints(runtime, runtime_query_kwargs, result)
                scope_error = self._query_scope_error(metrics, authorized_scope)
                if scope_error is not None:
                    return scope_error
                if result_page_size is not None:
                    metadata["page_notes"] = notes
                    metadata["execution_context"] = execution_context
                cached_id = self._cache_query_metrics_result(
                    result.columns,
                    result.data,
                    metadata,
                    authorized_scope=authorized_scope,
                    metric_names=metrics,
                    execution_datasource=datasource,
                )
                if result_page_size is not None:
                    page = self._query_result_page(cached_id, 0, result_page_size)
                    if not page.success:
                        return page
                    text = page.result
                else:
                    text = self._render_query_result(
                        cached_id,
                        list(result.columns),
                        result.data,
                        warnings=metadata.get("warnings"),
                        notes=notes,
                        outputs=metadata.get("outputs"),
                        execution_info=metadata.get("execution_info"),
                    )
                return QueryToolResult(
                    result=text,
                    execution_context=execution_context,
                    row_count=self._query_data_row_count(result.data),
                    metric_definitions=_metric_definitions(runtime, metrics),
                )

            # A dry run keeps its structure: the compiled SQL and the warehouse
            # check are read by code (publish evidence, the Hub preview) as well.
            # Drop non-JSON-serializable metadata entries. ``str(v)`` on
            # objects yields ``<... object at 0x...>``, which is useless to
            # both LLM callers and humans.
            safe_metadata = {}
            for k, v in (result.metadata or {}).items():
                try:
                    json.dumps(v)
                    safe_metadata[k] = v
                except (TypeError, ValueError):
                    continue
            warehouse_error = None
            if callable(self._warehouse_dry_run_provider) and not (
                isinstance(safe_metadata.get("warehouse_dry_run"), dict)
                and safe_metadata["warehouse_dry_run"].get("status") == "success"
            ):
                sql = str(safe_metadata.get("sql") or "").strip()
                if not sql:
                    warehouse_evidence: Mapping[str, Any] = {
                        "status": "failed",
                        "error": "Semantic runtime dry-run did not return compiled SQL.",
                    }
                else:
                    try:
                        warehouse_evidence = self._warehouse_dry_run_provider(sql)
                    except Exception as exc:
                        warehouse_evidence = {"status": "failed", "error": str(exc)}
                safe_metadata["warehouse_dry_run"] = dict(warehouse_evidence)
                if warehouse_evidence.get("status") != "success":
                    warehouse_error = str(warehouse_evidence.get("error") or "Warehouse EXPLAIN failed.")
            result_dict = {
                "columns": list(result.columns),
                "data": self.compressor.compress(result.data),
            }
            if safe_metadata:
                result_dict["metadata"] = safe_metadata

            tool_result = FuncToolResult(
                execution_context=execution_context,
                success=0 if warehouse_error else 1,
                error=f"Warehouse dry-run failed: {warehouse_error}" if warehouse_error else None,
                result=result_dict,
            )
            if self.generation_evidence:
                self.generation_evidence.record_metric_dry_run(
                    metrics,
                    tool_result,
                )
            return tool_result

        except Exception as e:
            # Surface backend validation rejections as structured planner guidance.
            # Duck-typed so the tool layer stays decoupled from any specific runtime.
            payload = getattr(e, "payload", None)
            if payload is not None and getattr(payload, "error_type", None) == "semantic_validation_error":
                data = self._paths.diagnostics(
                    payload.model_dump() if hasattr(payload, "model_dump") else dict(payload)
                )
                # Only where_needs_context says which condition and where it can go.
                for key in ("condition", "parts"):
                    if not data.get(key):
                        data.pop(key, None)
                logger.debug(f"query_metrics validation rejection: code={data.get('code')}")
                message = data.get("message") or "query_metrics validation failed"
                if data.get("code") == "no_primary_time_dimension":
                    message = self._no_time_axis_message(runtime, metrics, data.get("metrics") or [])
                    data["message"] = message
                    # Every time field of the model, unrelated to the metric: the
                    # agent read them as places to move the period to.
                    data["required_dimensions"] = []
                return FuncToolResult(success=0, error=message, result=data)
            logger.error(f"Error querying metrics: {e}")
            return FuncToolResult(
                success=0,
                error=f"Failed to query metrics: {self._paths.diagnostic(str(e))}",
                result={"execution_info": e.execution_info}
                if getattr(e, "execution_info", None)
                else self._catalog_error(e, runtime),
            )

    def _query_scope_error(self, metrics: List[str], authorized_scope: Optional[str]) -> Optional[FuncToolResult]:
        if authorized_scope is not None and self._query_cache_scope(self._policy_cache_scope()) != authorized_scope:
            scope = (
                "Semantic model target or metric scope"
                if getattr(self, "_target_revision_provider", None) is not None
                else "Configured metric scope"
            )
            return FuncToolResult(
                success=0,
                error=f"{scope} changed while the query was running; retry in the current scope.",
            )
        return self._check_metric_scope(metrics)

    def _query_hints(
        self,
        runtime: DosiRuntime,
        query_kwargs: Dict[str, Any],
        result: Any,
    ) -> List[str]:
        """Values of an ``IN (...)`` list that matched no row.

        A list of names checked against a name table that lacks some of them
        drops those names silently, and the agent read the shorter result as
        "no data for them". The result answers that itself only when it groups
        by the field and holds every row (no ``limit``); otherwise the same
        conditions are run grouped by that field alone, which returns at most
        one row per listed value. A ``where`` naming a selected metric filters
        rows after aggregation, so its outcome depends on the grouping and no
        check is made.
        """
        if _filters_on_metric(query_kwargs.get("where"), list(query_kwargs.get("metrics") or [])):
            return []
        columns = list(getattr(result, "columns", None) or [])
        rows = [row for row in (getattr(result, "data", None) or []) if isinstance(row, Mapping)]
        hints: List[str] = []
        checked = set()
        conditions = _in_list_conditions(query_kwargs.get("where")) + _in_list_conditions(
            query_kwargs.get("context_filter")
        )
        for field, values in conditions:
            if field in checked:
                continue
            checked.add(field)
            present = self._values_present(runtime, query_kwargs, field, columns, rows)
            if present is None:
                continue
            missing = [value for value in values if _value_key(value) not in present]
            if missing:
                hints.append(
                    f"{field} IN (...): {len(missing)} of {len(values)} values matched no row in this query: "
                    f"{', '.join(missing)}. Check whether {field} holds these values at all before reading "
                    f"their absence as no data."
                )
        return hints

    def _values_present(
        self,
        runtime: DosiRuntime,
        query_kwargs: Dict[str, Any],
        field: str,
        columns: List[str],
        rows: List[Mapping[str, Any]],
    ) -> Optional[set]:
        column = _result_column_for(field, columns)
        if column is not None and query_kwargs.get("limit") is None:
            return {_value_key(row.get(column)) for row in rows if row.get(column) is not None}
        probe_kwargs = dict(query_kwargs)
        probe_kwargs["dimensions"] = [field]
        probe_kwargs["time_granularity"] = None
        probe_kwargs["limit"] = None
        probe_kwargs["order_by"] = None
        try:
            probe = _run_async(runtime.query_metrics(**probe_kwargs))
        except Exception as exc:  # the result stands without the check
            logger.debug("IN-list check on %s skipped: %s", field, exc)
            return None
        probe_columns = list(getattr(probe, "columns", None) or [])
        column = _result_column_for(field, probe_columns)
        if column is None:
            return None
        return {
            _value_key(row.get(column))
            for row in (getattr(probe, "data", None) or [])
            if isinstance(row, Mapping) and row.get(column) is not None
        }

    def _no_time_axis_message(
        self,
        runtime: DosiRuntime,
        metrics: List[str],
        rejected: List[str],
    ) -> str:
        """How to query a metric the period cannot land on.

        The engine names the metric (a parameter binding's column, such as
        ``m__k_7``, for a parameterized one) and lists every time field of the
        model, which reads as a list of places to move the period to. What the
        agent needs instead: no period for this metric, its day in ``where``.
        """
        names: List[str] = []
        for name in rejected or metrics:
            requested = next((m for m in metrics if name == m or name.startswith(f"{m}__")), name)
            if requested not in names:
                names.append(requested)
        datasets: List[str] = []
        for name in names:
            try:
                metric = self._runtime_metric_by_name(runtime, name)
            except Exception as exc:  # the advice stands without the dataset names
                logger.debug("no dataset names for %s: %s", name, exc)
                continue
            metadata = _normalize_metric_metadata(getattr(metric, "metadata", None)) if metric is not None else {}
            for dataset in _normalize_dataset_names(metadata.get("datasets")):
                if dataset not in datasets:
                    datasets.append(dataset)
        one = len(names) == 1
        tables = f" ({', '.join(datasets)})" if datasets else ""
        return (
            f"{', '.join(names)} {'has' if one else 'have'} no time axis: the table{tables} "
            f"{'it reads has' if one else 'they read have'} no time field the period or `metric_time` could "
            "land on (a snapshot or mapping table, say). Query "
            f"{'it' if one else 'them'} without time_start/time_end, time_granularity and `metric_time`, and pick "
            "the day it reads with a condition on its table's date column in `where`."
        )

    @mcp_tool()
    @tool_contract(access="read", direct_call=False)
    def validate_semantic(
        self,
        scope: Literal["all", "semantic_model"] = "all",
        semantic_model_name: str = "",
        semantic_model_file: str = "",
    ) -> FuncToolResult:
        """
        Check model structure, references and metric compilation (requires runtime).

        This does not execute business queries or compare values against a baseline.
        Use query_metrics for execution, or verify_semantic_outputs when available
        for execution and numerical comparison against an explicit reference SELECT.

        After successful validation, the runtime is reloaded to pick up any new
        metrics or semantic model changes. This ensures that subsequent calls to
        query_metrics can find newly created metrics.

        Args:
            scope: Validation scope. Use "all" for full semantic-layer validation,
                including metrics. Use "semantic_model" when generating semantic
                models before metric definitions exist; this still fails on real
                semantic model errors but ignores the expected no-metrics issue.
            semantic_model_name: Optional OSI model to validate. Required with
                scope="semantic_model" when a datasource contains multiple models.
            semantic_model_file: Exact existing YAML path in a semantic authoring session.
                Omit to use the active target when authoring.

        Returns:
            FuncToolResult with validation status and issues
        """
        if error := self._check_authoring_target("validate_semantic", semantic_model_file=semantic_model_file):
            return error
        scope = normalize_null(scope) or "all"
        semantic_model_name = str(normalize_null(semantic_model_name) or "").strip()
        if scope not in ("all", "semantic_model"):
            return FuncToolResult(
                success=0,
                error="scope must be one of: all, semantic_model",
                result=None,
            )

        logger.debug(f"validate_semantic called scope={scope} semantic_model_name={semantic_model_name}")
        runtime, error = self._require_runtime("validate_semantic")
        if error:
            error.result = None
            return error

        try:
            validation_metric_names: Optional[List[str]] = None
            if callable(self._semantic_metric_names_provider):
                validation_metric_names = _normalize_name_list(self._semantic_metric_names_provider())
            validation_kwargs: Dict[str, Any] = {"scope": scope}
            if semantic_model_name:
                validation_kwargs["semantic_model_name"] = semantic_model_name
            if validation_metric_names is not None:
                validation_kwargs["metric_names"] = validation_metric_names
            validation_result = _run_async(runtime.validate_semantic(**validation_kwargs))
            validation_metadata = getattr(validation_result, "metadata", None)

            # Serialize ValidationIssue objects to dicts
            issues_data = [
                self._paths.diagnostics(_serialize_validation_issue(issue)) for issue in validation_result.issues
            ]

            ignored_issues = []
            effective_issues = issues_data
            if scope == "semantic_model":
                ignored_issues = [issue for issue in issues_data if _is_no_metrics_present_issue(issue)]
                effective_issues = [issue for issue in issues_data if not _is_no_metrics_present_issue(issue)]

            effective_valid = validation_result.valid or (
                _validation_has_errors(ignored_issues) and not _validation_has_errors(effective_issues)
            )

            if issues_data:
                logger.warning(
                    "Semantic validation issues scope=%s valid=%s effective_valid=%s issues=%d ignored=%d",
                    scope,
                    validation_result.valid,
                    effective_valid,
                    len(effective_issues),
                    len(ignored_issues),
                )
                logger.debug(
                    "Full semantic validation issues=%s ignored=%s",
                    json.dumps(effective_issues, ensure_ascii=False),
                    json.dumps(ignored_issues, ensure_ascii=False),
                )

            # If validation succeeded, reload the runtime to pick up new metrics
            if effective_valid:
                logger.debug("Validation succeeded, reloading runtime to pick up new metrics...")
                self._reload_runtime()

            compact_issues = [
                issue.model_dump(exclude_none=True) for issue in _compact_validation_issues(effective_issues)
            ]
            compact_ignored_issues = [
                issue.model_dump(exclude_none=True) for issue in _compact_validation_issues(ignored_issues)
            ]
            result_payload = {
                "valid": effective_valid,
                "issues": compact_issues,
                "scope": scope,
                "ignored_issues": compact_ignored_issues,
                "issue_count": len(effective_issues),
                "ignored_issue_count": len(ignored_issues),
            }
            if effective_valid and isinstance(validation_metadata, dict):
                contract_digest = str(validation_metadata.get("contract_digest") or "").strip()
                metric_digests = validation_metadata.get("compiled_metric_digests")
                if contract_digest:
                    result_payload["contract_digest"] = contract_digest
                if isinstance(metric_digests, dict):
                    result_payload["compiled_metric_digests"] = dict(metric_digests)
                    result_payload["compiled_metric_count"] = len(metric_digests)
            if effective_valid and semantic_model_name:
                result_payload.update(self._semantic_model_artifact_evidence(semantic_model_name))

            tool_result = FuncToolResult(
                success=1 if effective_valid else 0,
                result=result_payload,
                error=None if effective_valid else _format_validation_error(effective_issues),
            )
            if self.generation_evidence:
                self.generation_evidence.record_validation_result(tool_result)
                if effective_valid:
                    self.generation_evidence.record_compiled_validation(
                        validation_metadata,
                        metric_names=validation_metric_names,
                    )
            # Evidence above reads and hashes the actual artifact. Only the public
            # result uses a path the caller can submit again through the live scope.
            if path := result_payload.get("semantic_model_file"):
                public = {**result_payload, "semantic_model_file": self._paths.public_path(path)}
                return tool_result.model_copy(update={"result": public})
            return tool_result

        except Exception as e:
            logger.error(f"Error validating semantic config: {e}", exc_info=True)
            return FuncToolResult(
                success=0,
                error=f"Failed to validate semantic config: {self._paths.diagnostic(str(e))}",
                result=None,
            )

    # Dosi parameter names come from metric declarations and require an open schema.
    @tool_schema(strict_mode=False)
    @mcp_tool()
    @tool_contract(access="read", direct_call=True)
    def attribute_metrics(
        self,
        metric: str,
        baseline_start: str,
        baseline_end: str,
        current_start: str,
        current_end: str,
        where: Optional[str] = None,
        context_filter: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        group_by: Optional[List[str]] = None,
        time_dimension: Optional[str] = None,
        datasource: Optional[str] = None,
    ) -> FuncToolResult:
        """
        Explain a metric's change between two periods through its formula: which
        inputs moved it and by how much. Use it first when the metric is built
        from other metrics (get_metric `expr`). A rank, a share of a total or a
        change on the period before is explained the same way: call it on that
        metric with group_by, and fix the row with where.

        The result is text: a `status` line, `issue` lines when something is
        missing or refused, then the formula tree, one node per line, indented
        by level:
          <metric> | <baseline> → <current> | <effect> (<share>)
        - effect is the node's contribution to the top line's change, in the
          metric's unit. A parent's effect is the sum of its children's; share
          is effect over the top line's change. A node's own change is not its
          effect: a growing denominator has a negative effect.
        - A node with nothing under it is an input: an aggregate read from
          data. One input can sit under several parents (a ratio's numerator
          and denominator); a last line `<input> in all, <n> places | <effect>`
          then gives its whole effect. Quote that, not one of its lines.
        - To say what drove the change, compare the inputs by their whole
          effects. A formula node in between (a numerator, a denominator, an
          average of channels) only groups inputs; it is not a cause itself.
        - A node is written by its metric's name (get_metric has its formula),
          or as `(<formula>)` when it has no name of its own. A node with a
          metric's name can be passed as `metric` to attribute_dimensions with
          the same other arguments; a formula in parentheses cannot.
        - `row` is the row the top line reads, for a metric with group_by;
          `@ field=value` is the row or period a node reads where it differs
          (the month before, the row being ranked).
        Numbers have 6 significant digits; sums can differ in the last one.

        Args:
            metric: The metric to explain.
            datasource: Use the same data source as the metric lookup and query. Defaults to the current source.
            baseline_start: Start of the earlier period, YYYY-MM-DD, inclusive.
            baseline_end: End of the earlier period, exclusive.
            current_start: Start of the later period, inclusive. Make the two periods the same length.
            current_end: End of the later period, exclusive.
            where: As in query_metrics; it cannot name a metric.
            context_filter: As in query_metrics.
            params: As in query_metrics, but one value per parameter: an attribution explains one
                binding, and a list of values is refused (`param_out_of_domain`).
            group_by: Only for a metric computed per row of a grouping (a rank, a share of a total,
                a previous-period or running value, or get_metric `required`): its fields,
                `dataset.field[:grain]`. where must then fix each with `field = value`, so the
                target is one row.
            time_dimension: The time field to cut the periods on, if not the metric's own.
        """
        return self._run_attribution(
            "attribute_metrics",
            self._attribution_request(
                metric,
                baseline_start,
                baseline_end,
                current_start,
                current_end,
                where=where,
                context_filter=context_filter,
                params=params,
                group_by=group_by,
                time_dimension=time_dimension,
            ),
            datasource=datasource,
        )

    # Dosi parameter names come from metric declarations and require an open schema.
    @tool_schema(strict_mode=False)
    @mcp_tool()
    @tool_contract(access="read", direct_call=True)
    def attribute_dimensions(
        self,
        metric: str,
        dimensions: List[str],
        baseline_start: str,
        baseline_end: str,
        current_start: str,
        current_end: str,
        where: Optional[str] = None,
        context_filter: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        group_by: Optional[List[str]] = None,
        time_dimension: Optional[str] = None,
        top_groups: Optional[int] = None,
        datasource: Optional[str] = None,
    ) -> FuncToolResult:
        """
        Explain a metric's change between two periods by the groups of its
        dimensions: which groups moved it and by how much.

        The result is text: a `status` line, `issue` lines, a line for the
        metric, then its groups:
          - <value> | <baseline> → <current> | <effect> (<share>) | <n> below
        - baseline → current is the metric computed on that group alone; `no own
          value` for a metric that compares rows, such as a rank.
        - effect is the group's contribution to the metric's change. The groups
          under a parent, with its `others` line, add up to the parent's effect.
        - The tree lists the top_groups largest effects across all levels, with
          the groups above them; the rest are summed in `others` lines.
        Several dimensions are one drill-down in the order given: the first
        dimension, then the second within each of its groups. They are not
        separate views. The first level's effects are those of a call by its
        dimension alone; each group's effect is then split among its groups by
        the next dimension, and the largest effects at any level are listed.
        Drill down when a group with a large effect, of either sign, has finer
        categories under it. A filter on that group instead explains the group's
        own change, not its part of the total. To compare unrelated dimensions,
        call once per dimension; the calls can run in parallel. Shares from
        different calls do not add up.

        Args:
            metric: The metric to explain.
            datasource: Use the same data source as the metric lookup and query. Defaults to the current source.
            dimensions: What to split by, fields as `dataset.field[:grain]` of the datasets
                get_metric lists under `dimension_datasets`; a field that does not exist is
                answered with the candidates. Business categories, not ids and not the time field
                the periods are cut on. When get_metric's attribution says `only by`, only those.
            baseline_start: Start of the earlier period, YYYY-MM-DD, inclusive.
            baseline_end: End of the earlier period, exclusive.
            current_start: Start of the later period, inclusive. Make the two periods the same length.
            current_end: End of the later period, exclusive.
            where: As in attribute_metrics.
            context_filter: As in attribute_metrics.
            params: As in attribute_metrics.
            group_by: As in attribute_metrics.
            time_dimension: As in attribute_metrics.
            top_groups: How many groups to list in all (default 20, at most 200).
        """
        request = self._attribution_request(
            metric,
            baseline_start,
            baseline_end,
            current_start,
            current_end,
            where=where,
            context_filter=context_filter,
            params=params,
            group_by=group_by,
            time_dimension=time_dimension,
        )
        request["dimensions"] = list(dict.fromkeys(_normalize_name_list(dimensions)))
        if top_groups is not None:
            request["top_groups"] = top_groups
        return self._run_attribution("attribute_dimensions", request, datasource=datasource)

    @staticmethod
    def _attribution_request(
        metric: str,
        baseline_start: str,
        baseline_end: str,
        current_start: str,
        current_end: str,
        *,
        where: Optional[str],
        context_filter: Optional[str],
        params: Optional[Dict[str, Any]],
        group_by: Optional[List[str]],
        time_dimension: Optional[str],
    ) -> Dict[str, Any]:
        """The tool's flat arguments as Dosi's request: two periods on one time
        field, ``group_by`` fields as ``{field, grain}``."""
        dimension = str(normalize_null(time_dimension) or "").strip() or None

        def period(start: str, end: str) -> Dict[str, Any]:
            window: Dict[str, Any] = {"start": str(start).strip(), "end": str(end).strip()}
            if dimension:
                window["dimension"] = dimension
            return window

        request: Dict[str, Any] = {
            "metric": str(normalize_null(metric) or "").strip(),
            "baseline": period(baseline_start, baseline_end),
            "current": period(current_start, current_end),
        }
        params = normalize_null(params)
        if params:
            request["params"] = params
        fields = []
        for text in _normalize_name_list(group_by):
            field, _, grain = text.partition(":")
            fields.append({"field": field, "grain": grain} if grain else {"field": field})
        if fields:
            request["group_by"] = fields
        request.update(
            native_filters(
                normalize_null(where),
                normalize_null(context_filter),
                metric_names=set(),
                result_dimensions=[field["field"] for field in fields],
            )
        )
        return request

    async def _attribute(self, runtime: DosiRuntime, tool_name: str, request: Dict[str, Any]) -> Dict[str, Any]:
        return await getattr(runtime, tool_name)(request)

    def _run_attribution(
        self, tool_name: str, request: Dict[str, Any], *, datasource: Optional[str] = None
    ) -> FuncToolResult:
        """Run one attribution tool and answer with its text. A result is a
        success whatever its status: an unsupported metric is an answer, said by
        the status and issue lines. Only a refused request or a failed call is a
        failure."""
        if datasource:
            try:
                return self._for_datasource(datasource)._run_attribution(tool_name, request)
            except ValueError as exc:
                return FuncToolResult(success=0, error=str(exc))
        authorized_scope = None
        if self._enforce_metric_scope or self._grouped_subjects() is not None:
            try:
                authorized_scope = self._query_cache_scope(self._policy_cache_scope())
            except Exception as exc:
                logger.warning("Could not capture configured metric scope: %s", exc)
                return FuncToolResult(success=0, error="Configured metric scope could not be verified.")
        scope_error = self._check_metric_scope([request["metric"]])
        if scope_error is not None:
            return scope_error
        runtime, error = self._require_runtime(tool_name)
        if error:
            return error
        assert runtime is not None
        try:
            result = _run_async(self._attribute(runtime, tool_name, request))
        except Exception as e:  # noqa: BLE001 - reported to the model below
            payload = getattr(e, "payload", None)
            if payload is not None and getattr(payload, "error_type", None) == "semantic_validation_error":
                data = self._paths.diagnostics(
                    payload.model_dump() if hasattr(payload, "model_dump") else dict(payload)
                )
                logger.debug("%s rejected the request: code=%s", tool_name, data.get("code"))
                return FuncToolResult(
                    success=0,
                    error=f"{data.get('code')}: {data.get('message') or 'invalid request'}",
                    result=data,
                )
            logger.error(f"{tool_name} failed: {e}")
            info = getattr(e, "execution_info", None)
            return FuncToolResult(
                success=0,
                error=f"{tool_name} failed: {self._paths.diagnostic(str(e))}",
                result={"execution_info": info} if info else None,
            )
        # As query_metrics: a scope the host narrowed while the call ran wins,
        # and one that cannot be read again is not assumed unchanged.
        if authorized_scope is not None:
            try:
                current_scope = self._query_cache_scope(self._policy_cache_scope())
            except Exception as exc:
                logger.warning("Could not verify configured metric scope after %s: %s", tool_name, exc)
                return FuncToolResult(success=0, error="Configured metric scope could not be verified.")
        if authorized_scope is not None and current_scope != authorized_scope:
            return FuncToolResult(
                success=0,
                error="Configured metric scope changed while the attribution was running; retry in the current scope.",
            )
        scope_error = self._check_metric_scope([request["metric"]])
        if scope_error is not None:
            return scope_error
        notes = _period_length_notes(request["baseline"], request["current"])
        return FuncToolResult(success=1, result=render_attribution(result, notes))
