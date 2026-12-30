# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Unified tool call content rendering — style-agnostic content building with registry support.

Architecture:
- ToolCallContent: style-agnostic data container
- ToolCallContentBuilder: unified build entry + registry
- Per-tool builder functions: each tool's custom visualization is a standalone function
  registered via builder.register(), fully decoupled from the generic logic.
"""

import json
import re
import textwrap
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Mapping, Optional

from datus.schemas.action_history import ActionHistory, ActionStatus
from datus.schemas.tool_summary import TOOL_SUMMARY_REGISTRY, grep_skip_summary, search_table_result_counts
from datus.tools.permission.review_registry import PERMISSION_REVIEW_OUTPUT_KEY
from datus.utils.loggings import get_logger
from datus.utils.query_result_text import QueryResultText, omitted_rows, parse_query_result_text
from datus.utils.tool_archive import is_archived_output, parse_archived_marker

logger = get_logger(__name__)

# Max output lines shown inline in a bash compact result before folding into a
# "… +N lines" row (claude-style).
COMPACT_MAX_LINES = 3


@dataclass
class ToolCallContent:
    """Style-agnostic content for a tool call display."""

    label: str  # tool identifier, e.g. "search_table"
    status_mark: str  # "✓" or "✗"
    duration_str: str  # " (1.2s)" or ""
    output_preview: str = ""  # legacy compact-mode summary; kept for back-compat
    args_lines: List[str] = field(default_factory=list)  # verbose: Rich markup formatted
    output_lines: List[str] = field(default_factory=list)  # verbose: Rich markup formatted
    # Compact-mode fields used by the new header + └─ line layout:
    args_summary: str = ""  # concise args for header, e.g. '"orders"' or 'pattern: "*.py"'
    compact_result: str = ""  # concise result for └─ line, e.g. '3 tables: a, b, c'
    # Optional multi-line compact result (e.g. bash showing the first few output
    # lines, claude-style). When non-empty the renderer draws one └─ row per
    # line plus a "… +N lines" overflow row; empty → single-line ``compact_result``
    # path (unchanged for every other tool).
    compact_result_lines: List[str] = field(default_factory=list)
    compact_result_overflow: int = 0  # extra lines beyond those shown
    # One-line AI permission-review summary drawn above the result row(s), e.g.
    # "AI review ✓ passed · low risk · conf 0.92 · <rationale>". Empty when the
    # call was never reviewed (review disabled, or statically allowed/denied).
    review_line: str = ""


# Type alias for custom content builder functions
ToolCallContentFn = Callable[[ActionHistory, bool], ToolCallContent]


# ── Shared helpers ─────────────────────────────────────────────────


def calc_duration(action: ActionHistory) -> str:
    """Calculate duration string from action timestamps.

    Sub-tenth-of-a-second durations are rendered as ``(<0.1s)`` so they stay
    visible without misleading rounding.
    """
    if action.end_time and action.start_time:
        duration_sec = (action.end_time - action.start_time).total_seconds()
        if duration_sec < 0.1:
            return " (<0.1s)"
        return f" ({duration_sec:.1f}s)"
    return ""


def format_running_duration(start_time: Optional[datetime]) -> str:
    """Elapsed time for a still-running action as a compact whole-second string.

    Used by the PROCESSING frame, which has no ``end_time`` yet. Integer-second
    granularity (``3s``, ``1m5s``) avoids sub-second flicker at the display's
    ~4 Hz repaint. Returns ``"0s"`` when ``start_time`` is missing or in the
    future.
    """
    if start_time is None:
        return "0s"
    elapsed = int((datetime.now() - start_time).total_seconds())
    if elapsed < 0:
        elapsed = 0
    if elapsed < 60:
        return f"{elapsed}s"
    minutes, seconds = divmod(elapsed, 60)
    return f"{minutes}m{seconds}s"


# ── Compact-layout helpers (header args + └─ result line) ──────────


def _parse_args_dict(action: ActionHistory) -> dict:
    """Return the tool's arguments as a dict, or an empty dict."""
    if not action.input:
        return {}
    args = action.input.get("arguments")
    if args is None:
        return {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return {}
    return args if isinstance(args, dict) else {}


def _collapse_whitespace(text: str) -> str:
    """Collapse any whitespace run (newlines, tabs, repeated spaces) into one space."""
    return " ".join(str(text).split())


def _truncate_middle(text: str, max_len: int = 60) -> str:
    """Flatten whitespace, then truncate the middle if the result exceeds max_len."""
    flat = _collapse_whitespace(text)
    if len(flat) <= max_len:
        return flat
    keep = max(1, (max_len - 5) // 2)
    return flat[:keep] + " ... " + flat[-keep:]


# Compact-mode budget for the rationale tail of the review line, matching the
# budget the reviewer's system prompt asks for. The verdict prefix costs 46
# columns ("  └─ AI review ✓ passed · low risk · conf 0.97"), so 70 keeps the
# whole row inside a 120-column terminal instead of wrapping. A compliant
# rationale therefore renders in full; only a model that ignored the budget gets
# the middle-truncation marker, which doubles as the signal that it did. The
# untruncated text stays available in verbose mode (ctrl+o).
_REVIEW_RATIONALE_MAX = 70


def format_review_line(review: Optional[dict], *, verbose: bool = False) -> str:
    """One-line summary of an AI permission review, or "" when there is none.

    Shape: ``AI review ✓ passed · low risk · conf 0.92 · <rationale>``.

    ``outcome`` distinguishes a review the model resolved on its own from one a
    person overrode, so an approved-despite-flagged run is not shown as if the
    reviewer had waved it through.
    """
    if not isinstance(review, dict) or not review:
        return ""
    outcome = review.get("outcome", "")
    decision = review.get("decision", "")
    if decision == "unavailable":
        head = "AI review ? unavailable"
    elif decision == "allow":
        head = "AI review ✓ passed"
    else:
        head = "AI review ✗ flagged"

    parts = [head]
    risk = review.get("risk_level")
    if risk:
        parts.append(f"{risk} risk")
    confidence = review.get("confidence")
    if isinstance(confidence, (int, float)):
        parts.append(f"conf {confidence:.2f}")
    if outcome == "user_approved":
        parts.append("user approved")
    rationale = _collapse_whitespace(str(review.get("rationale", "")))
    if rationale:
        parts.append(rationale if verbose else _truncate_middle(rationale, _REVIEW_RATIONALE_MAX))
    return " · ".join(parts)


def _format_positional(args: dict, *keys: str, max_len: int = 60) -> str:
    """Pick the first non-empty key and format as a quoted positional arg."""
    for key in keys:
        val = args.get(key)
        if val not in (None, "", [], {}):
            return f'"{_truncate_middle(val, max_len)}"'
    return ""


def _format_kw(args: dict, *keys: str, max_len: int = 60) -> str:
    """Format selected args as ``key: "value"`` pairs (only non-empty keys)."""
    parts: List[str] = []
    for key in keys:
        val = args.get(key)
        if val in (None, "", [], {}):
            continue
        parts.append(f'{key}: "{_truncate_middle(val, max_len)}"')
    return ", ".join(parts)


def _args_list_metrics(args: dict) -> str:
    """``list_metrics(...)``: the subject path, and the offset when paging.

    ``limit`` never appears. It is the caller's page size, identical on every
    call, and showing it crowds out the two things that differ between calls.
    """
    parts: List[str] = []
    path = _format_subject_path(args.get("path"))
    if path:
        parts.append(f'"{path}"')
    try:
        offset = int(args.get("offset") or 0)
    except (TypeError, ValueError):
        offset = 0
    if offset:
        parts.append(f"offset: {offset}")
    return ", ".join(parts)


def _args_query_metrics(args: dict) -> str:
    """``query_metrics(...)``: what was measured, cut how, over which window.

    Those three answer "is this the query I meant"; the rest of the signature
    (``where``, ``order_by``, ``limit``, ``params``) refines a query the reader
    can already recognize, and belongs in verbose.
    """
    metrics = args.get("metrics")
    if isinstance(metrics, str):
        metrics = [metrics]
    names = [str(m).strip() for m in (metrics or []) if str(m or "").strip()]
    if not names:
        return ""
    head = f'"{names[0]}"' if len(names) == 1 else f'"{names[0]}" +{len(names) - 1}'

    dimensions = args.get("dimensions")
    if isinstance(dimensions, str):
        dimensions = [dimensions]
    # ``metric_time`` is the reserved axis name, and the grain beside it is what
    # the reader actually wants to see — so it renders as the grain, not as a
    # dimension that looks like one of the business cuts.
    grain = str(args.get("time_granularity") or "").strip()
    axis = ""
    cuts: List[str] = []
    for dimension in dimensions or []:
        text = str(dimension or "").strip()
        if not text:
            continue
        if text == "metric_time":
            axis = grain or "metric_time"
        else:
            cuts.append(_short_dimension(text))
    # The time axis and the business cuts are different kinds of grouping, so
    # ``×`` separates the two groups and ``,`` separates peers inside one.
    grouping = " × ".join(part for part in (axis, ", ".join(cuts)) if part)
    if grouping:
        head = f"{head} by {grouping}"

    window = _format_time_window(args.get("time_start"), args.get("time_end"))
    if window:
        head = f"{head} · {window}"
    if args.get("dry_run"):
        head = f"{head} · dry run"
    return head


def _args_validate_semantic(args: dict) -> str:
    """``validate_semantic(...)``: only a non-default scope, and the model name."""
    parts: List[str] = []
    scope = str(args.get("scope") or "").strip()
    if scope and scope != "all":
        parts.append(f'"{scope}"')
    name = str(args.get("semantic_model_name") or "").strip()
    if name:
        parts.append(f'"{name}"')
    return ", ".join(parts)


def _fallback_args_summary(args: dict, max_kv: int = 2, max_len: int = 40) -> str:
    """Generic fallback: show the first few non-empty args as ``k: "v"``."""
    parts: List[str] = []
    for key, val in args.items():
        if val in (None, "", [], {}):
            continue
        parts.append(f'{key}: "{_truncate_middle(val, max_len)}"')
        if len(parts) >= max_kv:
            break
    return ", ".join(parts)


def _extract_error_message(output_data) -> str:
    """Return a concise error message from the tool output, or an empty string."""
    data = parse_output_data(output_data)
    if not data:
        return ""
    err = data.get("error")
    if err and str(err) not in ("None", "null", ""):
        return _truncate_middle(str(err), 80)
    return ""


def set_default_args_summary(tc: ToolCallContent, action: ActionHistory) -> None:
    """Populate ``tc.args_summary`` from ``action.input`` using the fallback."""
    if tc.args_summary:
        return
    args = _parse_args_dict(action)
    if args:
        tc.args_summary = _fallback_args_summary(args)


def set_error_as_result(tc: ToolCallContent, action: ActionHistory) -> None:
    """If the action failed, set ``compact_result`` to the error message."""
    if action.status == ActionStatus.FAILED or (
        isinstance(action.output, dict) and action.output.get("success") is False
    ):
        err = _extract_error_message(action.output)
        if err:
            tc.compact_result = err


def _item_name(item) -> str:
    """Best-effort extraction of a short name from a list item (str or dict)."""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for key in ("name", "qualified_name", "table_name", "database", "schema", "identifier", "title", "id"):
            val = item.get(key)
            if val:
                return str(val)
    return ""


def _fmt_count_with_preview(
    count: int,
    noun_singular: str,
    noun_plural: str,
    items: Optional[list] = None,
    max_show: int = 3,
) -> str:
    """Format ``N nouns: item1, item2, item3`` when item names are available."""
    noun = noun_singular if count == 1 else noun_plural
    header = f"{count} {noun}"
    if not items:
        return header
    names: List[str] = []
    for item in items[:max_show]:
        name = _item_name(item)
        if name:
            names.append(name)
        if len(names) >= max_show:
            break
    if not names:
        return header
    preview = ", ".join(names)
    if count > len(names):
        preview += ", ..."
    return f"{header}: {preview}"


# ── Semantic tool display helpers ──────────────────────────────────
#
# The five semantic tools share a vocabulary — a subject path, a list of
# dimension names, a half-open time window — so the header and the verbose
# block read them through these rather than each spelling its own.

# Verbose table column widths, in display columns. Fixed rather than fitted to
# the widest cell: a column sized by its longest entry lets one outlier — a
# scorecard's whole formula — squeeze every other column, and the totals here
# keep a four-column table inside a 100-column terminal.
_NAME_COL = 26
_KIND_COL = 10
_DERIVE_COL = 34
_DESCRIPTION_COL = 34
_DIMENSION_HINT_COL = 18
# ``label  value`` rows sit outside the tables and wrap under their own value
# column, so they get the rest of the same 100-column budget.
_LABEL_VALUE_WIDTH = 76


def _short_dimension(name: Any) -> str:
    """A dimension's last segment: ``kpi_cell.merge_area_name`` → ``merge_area_name``.

    The dataset prefix repeats on every dimension of a query, which is exactly
    the part a reader already knows and the part that pushes the interesting
    end of the name off the line.
    """
    text = str(name or "").strip()
    return text.rsplit(".", 1)[-1] if text else ""


def _format_subject_path(value: Any) -> str:
    """A subject path as ``Finance/Revenue``, or "" when absent."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        parts = [str(part).strip() for part in value if str(part or "").strip()]
        return "/".join(parts)
    return ""


def _format_time_window(start: Any, end: Any) -> str:
    """A half-open ``[start, end)`` window, collapsed when it is a whole month.

    ``[2026-08-01, 2026-09-01)`` is how a query names August, so it renders as
    ``2026-08``. Anything else keeps both bounds; the reader needs to see that
    the window is not the calendar period they might assume.
    """
    start_text = str(start or "").strip()
    end_text = str(end or "").strip()
    if not start_text and not end_text:
        return ""
    if not (start_text and end_text):
        return start_text or f"→{end_text}"

    match = re.fullmatch(r"(\d{4})-(\d{2})-01", start_text)
    if match:
        year, month = int(match.group(1)), int(match.group(2))
        next_month = f"{year + 1}-01-01" if month == 12 else f"{year}-{month + 1:02d}-01"
        if end_text == next_month:
            return f"{year}-{month:02d}"
    return f"{start_text}→{end_text}"


def _derivation_phrase(row: Mapping[str, Any]) -> str:
    """How a metric derives from others, as one column of a catalog listing.

    ``derive_family`` alone says a metric is derived without saying from what,
    which is the question the column exists to answer: a window names its base,
    a compose gives the authored formula whole.

    Whole, not clipped: the cell wraps, so the column costs the rows a formula
    actually needs and a reader sees the decomposition here instead of calling
    ``get_metric`` for each composite to find it. Clipping on top of wrapping
    also puts the ellipsis mid-wrap, where it reads as a broken line rather
    than an omission.
    """
    family = str(row.get("derive_family") or "").strip()
    if not family:
        return ""
    base = str(row.get("derive_base") or "").strip()
    expr = _collapse_whitespace(str(row.get("derive_expr") or ""))
    if family == "window" and base:
        return f"window of {base}"
    if expr:
        return f"{family}: {expr}"
    if base:
        return f"{family} of {base}"
    return family


def _wrapped_cell_lines(text: str, width: int) -> List[str]:
    """Wrap a description onto as many lines as it needs, never truncating.

    CJK descriptions carry the sentence that tells two similarly named metrics
    apart, so the listing gives them the room rather than cutting them short.
    """
    flat = _collapse_whitespace(text)
    if not flat:
        return []
    return textwrap.wrap(flat, width=width) or [flat]


def _wrapping_table_lines(
    rows: List[List[str]],
    headers: List[str],
    widths: List[int],
    indent: str = "  ",
) -> List[str]:
    """A fixed-width table whose cells wrap rather than truncate.

    ``tabulate``'s ``maxcolwidths`` measures display columns, not characters,
    so a CJK description wraps where it actually reaches the column edge — the
    difference between a table that lines up and one that does not, since every
    metric description in a Chinese model is twice as wide as its length.

    Wrapping beats a truncating column here because the cells carry the content
    a reader opened verbose for: the sentence distinguishing two similarly
    named metrics, and the formula a composite decomposes into.
    """
    if not rows:
        return []
    from tabulate import tabulate

    table = tabulate(
        [[_collapse_whitespace(cell) for cell in row] for row in rows],
        headers=headers,
        tablefmt="simple",
        maxcolwidths=widths,
    )
    return [f"{indent}{_escape_markup(line)}" for line in table.splitlines()]


def _strip_legacy_preview(preview: str) -> str:
    """Convert the legacy ``\u2713 xxx`` / ``\u2717 yyy`` preview into a bare result.

    The renderer now draws the status mark on the ``\u2514\u2500`` line itself,
    so per-builder previews must not prefix their own mark. When an older
    builder still emits one, strip it to keep the output clean.
    """
    if not preview:
        return ""
    text = preview.strip()
    for prefix in ("\u2713 ", "\u2717 ", "\u00d7 "):
        if text.startswith(prefix):
            return text[len(prefix) :].strip()
    return text


def _summary_from_registry(action: ActionHistory, function_name: str) -> str:
    """Return the canonical per-tool one-line summary, shared with SSE shortDesc.

    Empty result / unknown shapes return ``""`` so the caller can fall through
    to the legacy preview path. ``Empty result`` / ``OK`` are dropped because
    ``set_error_as_result`` and the empty-state branch handle those cases.
    """
    if action.status != ActionStatus.SUCCESS or not action.output:
        return ""
    output = action.output if isinstance(action.output, dict) else {}
    data = parse_output_data(output) or output
    summary = TOOL_SUMMARY_REGISTRY.summarize_dict(data, function_name)
    if not summary or summary in ("Empty result", "OK"):
        return ""
    return summary


# ── Per-tool argument summary formatters ───────────────────────────
#
# Maps a function_name to a callable(args_dict) -> str that produces the
# concise arg string rendered inside the ``tool(...)`` header. Only tools
# listed here get a hand-tuned summary; others fall back to the generic
# key:"value" pairs via ``set_default_args_summary``.
_TOOL_ARGS_FORMATTERS: Dict[str, Callable[[dict], str]] = {
    # DB tools
    "list_tables": lambda a: _format_kw(a, "catalog", "schema_name"),
    "describe_table": lambda a: _format_positional(a, "table_name", "name"),
    "search_table": lambda a: _format_positional(a, "query_text", "query"),
    "execute_sql": lambda a: _format_positional(a, "query", "sql"),
    "read_query": lambda a: _format_positional(a, "query", "sql"),
    "query": lambda a: _format_positional(a, "query", "sql"),
    "list_databases": lambda _a: "",
    "list_schemas": lambda a: _format_positional(a, "database", "catalog"),
    # Filesystem tools
    "read_file": lambda a: _format_positional(a, "file_path", "path"),
    "read_image": lambda a: _format_positional(a, "path"),
    "write_file": lambda a: _format_positional(a, "file_path", "path"),
    "edit_file": lambda a: _format_positional(a, "file_path", "path"),
    "delete_file": lambda a: _format_positional(a, "file_path", "path"),
    "glob": lambda a: _format_kw(a, "pattern", "path"),
    "grep": lambda a: _format_kw(a, "pattern", "path"),
    # Context search tools
    "list_subject_tree": lambda _a: "",
    "search_metrics": lambda a: _format_positional(a, "query", "query_text"),
    "get_metrics": lambda a: _format_positional(a, "metric_name", "metric_id", "name"),
    "search_reference_sql": lambda a: _format_positional(a, "query", "query_text"),
    "get_reference_sql": lambda a: _format_positional(a, "ref_id", "sql_id", "name"),
    "search_semantic_objects": lambda a: _format_positional(a, "query", "query_text"),
    # Date parsing tools
    "parse_temporal_expressions": lambda a: _format_positional(a, "expression", "text", "query"),
    # Reference template tools
    "search_reference_template": lambda a: _format_positional(a, "query", "query_text"),
    "get_reference_template": lambda a: _format_positional(a, "template_id", "name"),
    "render_reference_template": lambda a: _format_positional(a, "template_id", "name"),
    "execute_reference_template": lambda a: _format_positional(a, "template_id", "name"),
    # Semantic tools. The generic fallback takes the first two non-empty args,
    # which for these is the paging pair — the least informative thing a call
    # carries — and quotes every value, so a list renders as its repr.
    "list_metrics": lambda a: _args_list_metrics(a),
    "get_metric": lambda a: _format_positional(a, "name"),
    "query_metrics": lambda a: _args_query_metrics(a),
    "validate_semantic": lambda a: _args_validate_semantic(a),
    # Semantic discovery tools
    "profile_semantic_model_evidence": lambda a: _format_kw(a, "query_text", "tables", "profile_mode"),
    # Platform document tools
    "list_document_nav": lambda _a: "",
    "get_document": lambda a: _format_positional(a, "doc_id", "doc_name", "name"),
    "search_document": lambda a: _format_positional(a, "query", "query_text"),
    "web_search": lambda a: _format_positional(a, "keywords", "query", "query_text"),
    "web_fetch": lambda a: _format_positional(a, "url"),
    # Skill tools
    "load_skill": lambda a: _format_positional(a, "skill_name", "name"),
    # Positional (bare quoted value) — the command is the whole point, the
    # ``command:`` key prefix is just noise in the ``bash(...)`` header.
    "bash": lambda a: _format_positional(a, "command"),
}


def tool_specific_args_summary(action: ActionHistory) -> Optional[str]:
    """Return the per-tool concise args summary, or ``None`` when none applies.

    ``None`` and ``""`` differ: no formatter is registered for this tool, versus
    a formatter that decided this call's header carries nothing worth showing.
    Only the first should reach the generic fallback.

    Shared by the completed-tool header (via ``set_tool_specific_args_summary``)
    and the running (PROCESSING) frame so both render args the same way — e.g.
    ``bash("sleep 5")`` rather than ``command: "sleep 5"``.
    """
    function_name = action.input.get("function_name", "") if action.input else ""
    formatter = _TOOL_ARGS_FORMATTERS.get(function_name)
    if formatter is None:
        return None
    try:
        return formatter(_parse_args_dict(action)) or ""
    except Exception:  # pragma: no cover - defensive
        return None


def set_tool_specific_args_summary(tc: ToolCallContent, action: ActionHistory) -> bool:
    """Populate ``tc.args_summary`` using a per-tool formatter when available.

    Returns whether a formatter claimed the header, so the caller knows not to
    fall back. A registered formatter returning "" is deciding the header shows
    nothing — ``list_metrics()`` on its default page, ``validate_semantic()``
    on its default scope — and treating that as "found nothing" would hand the
    line straight back to the generic fallback the formatter exists to replace.
    """
    if tc.args_summary:
        return True
    summary = tool_specific_args_summary(action)
    if summary is None:
        return False
    tc.args_summary = summary
    return True


def extract_args(action: ActionHistory) -> List[str]:
    """Extract argument lines from action input as YAML-like key: value pairs."""
    lines: List[str] = []
    if not action.input or not action.input.get("arguments"):
        return lines
    args = action.input["arguments"]
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            lines.append(f"args: {args}")
            return lines
    if isinstance(args, dict):
        for k, v in args.items():
            lines.append(f"{k}: {v}")
    else:
        lines.append(f"args: {args}")
    return lines


def make_base_content(action: ActionHistory) -> ToolCallContent:
    """Create a ToolCallContent with label / status_mark / duration_str filled in."""
    function_name = action.input.get("function_name", "") if action.input else ""
    return ToolCallContent(
        label=function_name or action.messages or "",
        status_mark="\u2713" if action.status == ActionStatus.SUCCESS else "\u2717",
        duration_str=calc_duration(action),
    )


def parse_output_data(output_data) -> Optional[dict]:
    """Normalize output_data to a parsed dict. Returns None on failure."""
    if not output_data:
        return None
    if isinstance(output_data, str):
        try:
            output_data = json.loads(output_data)
        except Exception:
            return None
    if not isinstance(output_data, dict):
        return None
    data = output_data.get("raw_output", output_data)
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except Exception:
            return None
    if not isinstance(data, dict):
        return None
    return data


def format_output_verbose(output_data, indent: str = "") -> List[str]:
    """Format tool output fully for verbose mode (no truncation)."""
    lines: List[str] = []
    if not output_data:
        return lines

    if isinstance(output_data, str):
        try:
            output_data = json.loads(output_data)
        except Exception:
            lines.append(f"{indent}output: {output_data}")
            return lines

    if not isinstance(output_data, dict):
        lines.append(f"{indent}output: {output_data}")
        return lines

    data = output_data.get("raw_output", output_data)
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except Exception:
            lines.append(f"{indent}output: {data}")
            return lines

    if isinstance(data, dict):
        for k, v in data.items():
            v_str = str(v)
            if "\n" in v_str:
                lines.append(f"{indent}{k}:")
                for sub_line in v_str.split("\n"):
                    lines.append(f"{indent}  {sub_line}")
            else:
                lines.append(f"{indent}{k}: {v_str}")
    else:
        lines.append(f"{indent}output: {data}")

    return lines


def format_generic_preview(output_data, enable_truncation: bool = True) -> str:
    """Generic output preview: error detection -> list counting -> success/completed.

    This is the fallback for tools without a registered custom builder.
    """
    if not output_data:
        return ""

    data = parse_output_data(output_data)
    if data is None:
        return "\u2713 Completed (preview unavailable)"

    # Error detection
    if "success" in data and not data["success"]:
        if "error" in data:
            error = data["error"] if len(data["error"]) <= 50 else data["error"][:50] + "..."
            return f"\u2717 Failed:({error})"
        return "\u2717 Failed"

    # Try to extract a countable list from data.text or data.result
    items = _extract_items(data, enable_truncation)
    if isinstance(items, str):
        # _extract_items returned a text preview string
        return items
    if isinstance(items, list):
        return f"\u2713 {len(items)} items"

    # Generic fallback
    raw = output_data if isinstance(output_data, dict) else {}
    if "success" in raw:
        return "\u2713 Success" if raw["success"] else "\u2717 Failed"

    return "\u2713 Completed"


def _extract_items(data: dict, enable_truncation: bool):
    """Try to extract items list from data. Returns list, text preview str, or None."""
    if "text" in data and isinstance(data["text"], str):
        text_content = data["text"]
        try:
            cleaned_text = text_content.replace("'", '"').replace("None", "null")
            parsed = json.loads(cleaned_text)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            if enable_truncation and len(text_content) > 50:
                return f"{text_content[:50]}..."
            return text_content
    if "result" in data and isinstance(data["result"], list):
        return data["result"]
    return None


# ── Rich markup format helpers ─────────────────────────────────────

# Keys whose values should be highlighted as SQL
_SQL_KEYS = {"sql", "sql_query", "query", "definition", "sql_return"}


def _escape_markup(text: str) -> str:
    """Escape Rich markup characters in user-provided text."""
    return text.replace("[", "\\[")


def extract_args_markup(action: ActionHistory) -> List[str]:
    """Extract argument lines with Rich markup formatting."""
    lines: List[str] = []
    if not action.input or not action.input.get("arguments"):
        return lines
    args = action.input["arguments"]
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            lines.append(f"args: {_escape_markup(args)}")
            return lines
    if isinstance(args, dict):
        for k, v in args.items():
            v_str = str(v)
            v_esc = _escape_markup(v_str)
            if k.lower() in _SQL_KEYS:
                lines.append(f"[bold]{k}[/bold]:")
                for sql_line in v_str.split("\n"):
                    lines.append(f"  [bright_cyan]{_escape_markup(sql_line)}[/bright_cyan]")
            elif "\n" in v_str:
                lines.append(f"[bold]{k}[/bold]:")
                for sub_line in v_str.split("\n"):
                    lines.append(f"  [dim]{_escape_markup(sub_line)}[/dim]")
            else:
                lines.append(f"[bold]{k}[/bold]: {v_esc}")
    else:
        lines.append(f"args: {_escape_markup(str(args))}")
    return lines


def format_output_verbose_markup(output_data, indent: str = "") -> List[str]:
    """Format tool output with Rich markup for verbose mode."""
    lines: List[str] = []
    if not output_data:
        return lines

    if isinstance(output_data, str):
        try:
            output_data = json.loads(output_data)
        except Exception:
            lines.append(f"{indent}output: {_escape_markup(output_data)}")
            return lines

    if not isinstance(output_data, dict):
        lines.append(f"{indent}output: {_escape_markup(str(output_data))}")
        return lines

    data = output_data.get("raw_output", output_data)
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except Exception:
            lines.append(f"{indent}output: {_escape_markup(data)}")
            return lines

    if isinstance(data, dict):
        for k, v in data.items():
            v_str = str(v)
            v_esc = _escape_markup(v_str)
            if k.lower() == "error" and v_str:
                lines.append(f"{indent}[bold red]{k}: {v_esc}[/bold red]")
            elif k.lower() in _SQL_KEYS:
                lines.append(f"{indent}[bold]{k}[/bold]:")
                for sql_line in v_str.split("\n"):
                    lines.append(f"{indent}  [bright_cyan]{_escape_markup(sql_line)}[/bright_cyan]")
            elif "\n" in v_str:
                lines.append(f"{indent}[bold]{k}[/bold]:")
                for sub_line in v_str.split("\n"):
                    lines.append(f"{indent}  {_escape_markup(sub_line)}")
            else:
                lines.append(f"{indent}[bold]{k}[/bold]: {v_esc}")
    else:
        lines.append(f"{indent}output: {_escape_markup(str(data))}")

    return lines


_METADATA_KEYS = {"success", "error"}


def _format_result_only_markup(output_data, indent: str = "") -> List[str]:
    """Format tool output for verbose mode, skipping success/error metadata on success.

    When the tool succeeded (success is truthy or absent), only show the result data.
    When the tool failed, show the error.
    Falls back to format_output_verbose_markup for unparseable data.
    """
    data = parse_output_data(output_data)
    if data is None:
        return format_output_verbose_markup(output_data, indent)

    # If there's an error, show it — but keep going to also surface the
    # ``result`` payload when present. Tools like ``bash`` put the
    # actual stdout/stderr in ``result`` while ``error`` is only a terse
    # "Command exited with code N"; returning early here would hide the real
    # failure reason and leave the user with no info to act on.
    error = data.get("error")
    if error and str(error) not in ("None", "null", ""):
        err_lines = [f"{indent}[bold red]error: {_escape_markup(str(error))}[/bold red]"]
        result = data.get("result")
        if result not in (None, "", [], {}):
            err_lines.extend(_format_value_markup(result, indent))
        return err_lines

    # Extract result and format it
    result = data.get("result")
    if result is None:
        # No result key — show all non-metadata keys
        lines: List[str] = []
        for k, v in data.items():
            if k.lower() in _METADATA_KEYS:
                continue
            v_str = str(v)
            v_esc = _escape_markup(v_str)
            if k.lower() in _SQL_KEYS:
                lines.append(f"{indent}[bold]{k}[/bold]:")
                for sql_line in v_str.split("\n"):
                    lines.append(f"{indent}  [bright_cyan]{_escape_markup(sql_line)}[/bright_cyan]")
            elif "\n" in v_str:
                lines.append(f"{indent}[bold]{k}[/bold]:")
                for sub_line in v_str.split("\n"):
                    lines.append(f"{indent}  {_escape_markup(sub_line)}")
            else:
                lines.append(f"{indent}[bold]{k}[/bold]: {v_esc}")
        return lines if lines else format_output_verbose_markup(output_data, indent)

    return _format_value_markup(result, indent)


def _format_value_markup(value, indent: str = "") -> List[str]:
    """Format a single value (result field) with Rich markup."""
    if isinstance(value, list):
        lines: List[str] = []
        for idx, item in enumerate(value):
            if isinstance(item, dict):
                # Estimate total content length to decide layout
                total_len = sum(len(str(k)) + len(str(v)) + 4 for k, v in item.items())
                if total_len <= 120 and not any("\n" in str(v) for v in item.values()):
                    # Compact: single line
                    parts = []
                    for k, v in item.items():
                        parts.append(f"[bold]{k}[/bold]: {_escape_markup(str(v))}")
                    lines.append(f"{indent}{', '.join(parts)}")
                else:
                    # Multi-line: each key on its own line
                    if idx > 0:
                        lines.append(f"{indent}[dim]---[/dim]")
                    lines.extend(_format_dict_markup(item, indent))
            else:
                lines.append(f"{indent}{_escape_markup(str(item))}")
        return lines
    elif isinstance(value, dict):
        return _format_dict_markup(value, indent)
    elif isinstance(value, str):
        if "\n" in value:
            return [f"{indent}{_escape_markup(line)}" for line in value.split("\n")]
        return [f"{indent}{_escape_markup(value)}"]
    else:
        return [f"{indent}{_escape_markup(str(value))}"]


def _format_dict_markup(d: dict, indent: str = "") -> List[str]:
    """Format a single dict with Rich markup, one key per line."""
    lines: List[str] = []
    for k, v in d.items():
        v_str = str(v)
        v_esc = _escape_markup(v_str)
        if k.lower() in _SQL_KEYS:
            lines.append(f"{indent}[bold]{k}[/bold]:")
            for sql_line in v_str.split("\n"):
                lines.append(f"{indent}  [bright_cyan]{_escape_markup(sql_line)}[/bright_cyan]")
        elif "\n" in v_str:
            lines.append(f"{indent}[bold]{k}[/bold]:")
            for sub_line in v_str.split("\n"):
                lines.append(f"{indent}  {_escape_markup(sub_line)}")
        elif len(v_str) > 100:
            lines.append(f"{indent}[bold]{k}[/bold]:")
            lines.append(f"{indent}  {v_esc}")
        else:
            lines.append(f"{indent}[bold]{k}[/bold]: {v_esc}")
    return lines


def _metric_page_header(envelope: Mapping[str, Any]) -> str:
    """``78 metrics`` / ``20/1043 metrics · more from 60`` — this page, and what is left."""
    count = len(envelope.get("items") or [])
    total = envelope.get("total")
    noun = "metric" if count == 1 else "metrics"
    header = f"{count}/{total} {noun}" if isinstance(total, int) and total != count else f"{count} {noun}"
    if envelope.get("has_more"):
        extra = envelope.get("extra")
        next_offset = extra.get("next_offset") if isinstance(extra, Mapping) else None
        if isinstance(next_offset, int):
            header = f"{header} · more from {next_offset}"
    return header


def _format_list_metrics_markup(envelope: Mapping[str, Any]) -> List[str]:
    """The whole catalog page as a table: name, kind, derivation, description.

    Every row, not a preview — verbose is the mode a reader opens to see what
    came back, and a metric left out sends them to the raw JSON that mode
    exists to replace.
    """
    lines = [f"[bold]{_escape_markup(_metric_page_header(envelope))}[/bold]"]
    items = [row for row in envelope.get("items") or [] if isinstance(row, Mapping)]
    if not items:
        return lines
    lines.append("")
    lines.extend(
        _wrapping_table_lines(
            [
                [
                    str(row.get("name") or "?"),
                    str(row.get("kind") or ""),
                    _derivation_phrase(row),
                    str(row.get("description") or ""),
                ]
                for row in items
            ],
            headers=["metric", "kind", "derives from", "description"],
            widths=[_NAME_COL, _KIND_COL, _DERIVE_COL, _DESCRIPTION_COL],
        )
    )
    return lines


def _format_get_metric_markup(result: Mapping[str, Any], description_width: int = 46) -> List[str]:
    """One metric's query contract: what it is, what a query owes it, its dimensions.

    ``required_dimensions`` sits above the dimension table because the two are
    read for different reasons — the requirement is something the next query
    has to carry, the table is the menu it chooses from.
    """
    lines: List[str] = []
    kind = str(result.get("kind") or "").strip()
    family = str(result.get("derive_family") or "").strip()
    headline = " · ".join(part for part in (kind, family) if part)
    if headline:
        lines.append(f"[bold]{_escape_markup(headline)}[/bold]")
    for wrapped in _wrapped_cell_lines(str(result.get("description") or ""), 72):
        lines.append(f"  {_escape_markup(wrapped)}")
    expr = _collapse_whitespace(str(result.get("derive_expr") or ""))
    if expr:
        for index, wrapped in enumerate(textwrap.wrap(expr, width=70) or [expr]):
            lines.append(f"  [dim]{'=' if index == 0 else ' '} {_escape_markup(wrapped)}[/dim]")

    def _row(label: str, value: str) -> None:
        """One ``label  value`` row, wrapped under the value column.

        A metric reading eleven datasets writes a value far past the terminal,
        and a line the terminal folds on its own breaks the alignment of every
        row after it.
        """
        if not value:
            return
        wrapped = _wrapped_cell_lines(value, _LABEL_VALUE_WIDTH) or [value]
        lines.append(f"  [bold]{label.ljust(10)}[/bold]{_escape_markup(wrapped[0])}")
        for continuation in wrapped[1:]:
            lines.append(f"  {' ' * 10}{_escape_markup(continuation)}")

    if lines:
        lines.append("")
    required = result.get("required_dimensions")
    if isinstance(required, list) and required:
        _row("required", ", ".join(str(item) for item in required))
    _row("time", str(result.get("time_dimension") or ""))
    granularities = result.get("time_granularities")
    if isinstance(granularities, list) and granularities:
        _row("grains", ", ".join(str(item) for item in granularities))
    datasets = result.get("datasets")
    if isinstance(datasets, list) and datasets:
        _row("datasets", ", ".join(str(item) for item in datasets))
    error = result.get("dimensions_error")
    if error:
        lines.append(f"  [bold]{'dims'.ljust(10)}[/bold][red]unavailable: {_escape_markup(str(error))}[/red]")

    dimensions = [row for row in result.get("dimensions") or [] if isinstance(row, Mapping)]
    if not dimensions:
        return lines

    required_names = {str(name) for name in required} if isinstance(required, list) else set()

    def _grouping_hint(row: Mapping[str, Any]) -> str:
        """What the metric says about grouping by this dimension.

        ``required`` outranks the recommendation, and on a scorecard the two
        disagree outright: the adapter infers that a market code is a poor
        grouping choice while the metric cannot be computed without it. Showing
        ``not advised`` there would tell a reader to drop the one dimension the
        query is refused without.
        """
        if str(row.get("name") or "") in required_names:
            return "required"
        # Otherwise it is a hint, not a gate: a dimension advised against is
        # still queryable when a caller names it explicitly.
        return str(row.get("recommendation_source") or "") if row.get("recommended") else "not advised"

    lines.append("")
    lines.append(f"[bold]dimensions ({len(dimensions)})[/bold]")
    lines.extend(
        _wrapping_table_lines(
            [
                [
                    str(row.get("name") or "?"),
                    str(row.get("type") or ""),
                    _grouping_hint(row),
                    str(row.get("description") or ""),
                ]
                for row in dimensions
            ],
            headers=["dimension", "type", "grouping", "description"],
            widths=[_NAME_COL, _KIND_COL, _DIMENSION_HINT_COL, _DESCRIPTION_COL],
        )
    )
    return lines


def _format_validate_semantic_markup(result: Mapping[str, Any]) -> List[str]:
    """The verdict, then one wrapped entry per issue with its severity."""
    counts = _issue_counts(result.get("issues"))
    noted = [f"{n} {severity if n == 1 else severity + 's'}" for severity, n in sorted(counts.items())]
    verdict = "valid" if result.get("valid") else "invalid"
    lines = [f"[bold]{' · '.join([verdict, *noted])}[/bold]"]
    issues = [issue for issue in result.get("issues") or [] if isinstance(issue, Mapping)]
    if not issues:
        return lines

    lines.append("")
    width = min(max((len(str(issue.get("severity") or "error")) for issue in issues), default=5), 9)
    for issue in issues:
        severity = str(issue.get("severity") or "error").strip().lower()
        colour = "red" if severity == "error" else "yellow"
        wrapped = _wrapped_cell_lines(str(issue.get("message") or ""), 72) or ["(no message)"]
        lines.append(f"  [{colour}]{_escape_markup(severity.ljust(width))}[/{colour}]  {_escape_markup(wrapped[0])}")
        for continuation in wrapped[1:]:
            lines.append(f"  {' ' * width}  [dim]{_escape_markup(continuation)}[/dim]")
    return lines


def _format_describe_table_output_markup(output_data) -> List[str]:
    """Format describe_table output with Rich markup and aligned columns."""
    data = parse_output_data(output_data)
    if data is None:
        return format_output_verbose_markup(output_data)

    lines: List[str] = []

    if "success" in data:
        lines.append(f"[bold]success[/bold]: {data['success']}")
    if "error" in data and data["error"]:
        lines.append(f"[bold red]error: {_escape_markup(str(data['error']))}[/bold red]")

    result = data.get("result")
    if not isinstance(result, dict):
        return lines if lines else format_output_verbose_markup(output_data)

    columns = result.get("columns")
    if not isinstance(columns, list):
        for k, v in result.items():
            lines.append(f"[bold]{k}[/bold]: {_escape_markup(str(v))}")
        return lines

    lines.append(f"[bold]columns[/bold] ({len(columns)}):")

    max_name_len = max((len(col.get("name", "")) for col in columns if isinstance(col, dict)), default=0)
    max_type_len = max((len(col.get("type", "")) for col in columns if isinstance(col, dict)), default=0)
    max_name_len = min(max_name_len, 30)
    max_type_len = min(max_type_len, 20)

    for col in columns:
        if isinstance(col, dict):
            name = col.get("name", "?")
            col_type = col.get("type", "?")
            comment = col.get("comment", "")
            name_padded = _escape_markup(name.ljust(max_name_len))
            type_padded = _escape_markup(col_type.ljust(max_type_len))
            if comment:
                lines.append(f"  [cyan]{name_padded}[/cyan]  [dim]{type_padded}[/dim]  {_escape_markup(comment)}")
            else:
                lines.append(f"  [cyan]{name_padded}[/cyan]  [dim]{type_padded}[/dim]")
        else:
            lines.append(f"  {_escape_markup(str(col))}")

    return lines


def _format_read_query_output_markup(output_data) -> List[str]:
    """Format read_query output with Rich markup — show data preview."""
    data = parse_output_data(output_data)
    if data is None:
        return format_output_verbose_markup(output_data)

    if "error" in data and data["error"]:
        return [f"[bold red]error: {_escape_markup(str(data['error']))}[/bold red]"]

    result = data.get("result")
    if not isinstance(result, dict):
        if result is not None:
            return [f"[bold]result[/bold]: {_escape_markup(str(result))}"]
        return format_output_verbose_markup(output_data)

    compressed_data = result.get("compressed_data")
    if isinstance(compressed_data, str) and compressed_data:
        return _format_csv_preview_markup(compressed_data)

    return format_output_verbose_markup(output_data)


def _format_csv_preview_markup(csv_text: str, max_rows: int = 10, max_col_width: int = 35) -> List[str]:
    """Format CSV data as a readable table preview with Rich markup."""
    import csv
    import io

    from tabulate import tabulate

    stripped = csv_text.strip()
    if not stripped:
        return []

    reader = csv.reader(io.StringIO(stripped))
    all_rows = list(reader)
    if not all_rows:
        return []

    max_cols = 8
    header = all_rows[0][:max_cols]
    total_cols = len(all_rows[0])
    total_data_rows = len(all_rows) - 1

    data_rows: List[List[str]] = []
    for row in all_rows[1:]:
        if all(c.strip() == "..." for c in row) or (len(row) == 1 and omitted_rows(row[0]) is not None):
            if data_rows:
                data_rows.append(["..."] * len(header))
            continue
        truncated = []
        for val in row[:max_cols]:
            val = val.strip()
            if len(val) > max_col_width:
                val = val[: max_col_width - 3] + "..."
            truncated.append(val)
        data_rows.append(truncated)
        if len([r for r in data_rows if r[0] != "..."]) >= max_rows:
            break

    table_str = tabulate(data_rows, headers=header, tablefmt="simple")
    lines = ["[bold]data[/bold]:"]
    for table_line in table_str.splitlines():
        lines.append(f"  {_escape_markup(table_line)}")

    if total_data_rows > max_rows:
        lines.append(f"  [dim]... ({total_data_rows} rows total)[/dim]")
    if total_cols > max_cols:
        lines.append(f"  [dim]({total_cols - max_cols} more columns not shown)[/dim]")

    return lines


# ── Verbose format helpers for specific tools ─────────────────────


def _format_csv_preview(csv_text: str, max_rows: int = 10, max_col_width: int = 35) -> List[str]:
    """Format compressed CSV data as a readable table preview using csv + tabulate."""
    import csv
    import io

    from tabulate import tabulate

    stripped = csv_text.strip()
    if not stripped:
        return []

    reader = csv.reader(io.StringIO(stripped))
    all_rows = list(reader)
    if not all_rows:
        return []

    max_cols = 8
    header = all_rows[0][:max_cols]
    total_cols = len(all_rows[0])
    total_data_rows = len(all_rows) - 1

    # Collect data rows, skip "..." placeholder rows
    data_rows: List[List[str]] = []
    for row in all_rows[1:]:
        if all(c.strip() == "..." for c in row):
            if data_rows:
                data_rows.append(["..."] * len(header))
            continue
        # Truncate long cell values
        truncated = []
        for val in row[:max_cols]:
            val = val.strip()
            if len(val) > max_col_width:
                val = val[: max_col_width - 3] + "..."
            truncated.append(val)
        data_rows.append(truncated)
        if len([r for r in data_rows if r[0] != "..."]) >= max_rows:
            break

    table_str = tabulate(data_rows, headers=header, tablefmt="simple")
    lines = ["data:"]
    for table_line in table_str.splitlines():
        lines.append(f"  {table_line}")

    if total_data_rows > max_rows:
        lines.append(f"  ... ({total_data_rows} rows total)")
    if total_cols > max_cols:
        lines.append(f"  ({total_cols - max_cols} more columns not shown)")

    return lines


def _format_read_query_output_verbose(output_data) -> List[str]:
    """Format read_query output for verbose mode — only show data preview."""
    data = parse_output_data(output_data)
    if data is None:
        return format_output_verbose(output_data)

    # Show error if present
    if "error" in data and data["error"]:
        return [f"error: {data['error']}"]

    result = data.get("result")
    if not isinstance(result, dict):
        if result is not None:
            return [f"result: {result}"]
        return format_output_verbose(output_data)

    compressed_data = result.get("compressed_data")
    if isinstance(compressed_data, str) and compressed_data:
        return _format_csv_preview(compressed_data)

    return format_output_verbose(output_data)


def _format_describe_table_output_verbose(output_data) -> List[str]:
    """Format describe_table output for verbose mode with structured column display."""
    data = parse_output_data(output_data)
    if data is None:
        return format_output_verbose(output_data)

    lines: List[str] = []

    if "success" in data:
        lines.append(f"success: {data['success']}")
    if "error" in data and data["error"]:
        lines.append(f"error: {data['error']}")

    result = data.get("result")
    if not isinstance(result, dict):
        return lines if lines else format_output_verbose(output_data)

    columns = result.get("columns")
    if not isinstance(columns, list):
        for k, v in result.items():
            lines.append(f"{k}: {v}")
        return lines

    lines.append(f"columns ({len(columns)}):")

    max_name_len = max((len(col.get("name", "")) for col in columns if isinstance(col, dict)), default=0)
    max_type_len = max((len(col.get("type", "")) for col in columns if isinstance(col, dict)), default=0)
    max_name_len = min(max_name_len, 30)
    max_type_len = min(max_type_len, 20)

    for col in columns:
        if isinstance(col, dict):
            name = col.get("name", "?")
            col_type = col.get("type", "?")
            comment = col.get("comment", "")
            name_padded = name.ljust(max_name_len)
            type_padded = col_type.ljust(max_type_len)
            if comment:
                lines.append(f"  {name_padded}  {type_padded}  {comment}")
            else:
                lines.append(f"  {name_padded}  {type_padded}")
        else:
            lines.append(f"  {col}")

    return lines


# ── Per-tool builder functions ─────────────────────────────────────


def _build_list_tables(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """list_tables / table_overview: show table count and first few names."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data and isinstance(data.get("result"), dict) and "items" in data["result"]:
            tc.compact_result = _summary_from_registry(action, "list_tables")
            return tc
        items = _get_items_from_output(action.output)
        if isinstance(items, list):
            tc.compact_result = _fmt_count_with_preview(len(items), "table", "tables", items)
    return tc


def _build_describe_table(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """describe_table: show column count."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_describe_table_output_markup(action.output)
    else:
        data = parse_output_data(action.output)
        columns = None
        if isinstance(data, dict):
            result = data.get("result")
            if isinstance(result, dict) and isinstance(result.get("columns"), list):
                columns = result["columns"]
            elif isinstance(result, list):
                columns = result
        if columns is None:
            items = _get_items_from_output(action.output)
            if isinstance(items, list):
                columns = items
        if isinstance(columns, list):
            tc.compact_result = f"{len(columns)} columns"
    return tc


def _build_read_query(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """execute_sql / read_query / query: show row × column count for reads,
    or rows-affected / message for writes & DDL.

    Handles both raised-exception failures (``action.status == FAILED``) and
    tool-reported failures (``FuncToolResult(success=0)``). The latter leaves
    ``action.status`` at ``SUCCESS`` because no exception bubbled up, but the
    icon must still flip to ✗ and the user must see the underlying error
    rather than a phantom ``0 rows`` compact result.
    """
    tc = make_base_content(action)
    data = parse_output_data(action.output)
    tool_error: Optional[str] = None
    # Treat both the canonical ``success == 0`` shape AND an ``error``-only
    # payload as failure. Some tool paths populate ``error`` without the
    # ``success`` field (older adapters, nested results); without the second
    # clause the compact mode still renders a success-looking result on a
    # broken call.
    if data is not None and (data.get("success") == 0 or data.get("error")):
        tool_error = str(data.get("error") or "Failed")
        tc.status_mark = "✗"

    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_read_query_output_markup(action.output)
    else:
        if action.status == ActionStatus.FAILED:
            tc.compact_result = f"{action.output if isinstance(action.output, str) else 'Failed'}"
        elif tool_error is not None:
            tc.compact_result = tool_error
        elif data:
            # Check top-level and nested result for rows / columns
            rows = data.get("original_rows")
            cols = None
            if rows is None:
                result = data.get("result")
                if isinstance(result, dict):
                    rows = result.get("original_rows")
                    cols = result.get("column_count")
                    if cols is None:
                        compressed = result.get("compressed_data")
                        if isinstance(compressed, str) and compressed:
                            first_line = compressed.split("\n", 1)[0]
                            if first_line:
                                cols = len(first_line.split(","))
            if rows is not None:
                if cols:
                    tc.compact_result = f"{rows} \u00d7 {cols} result"
                else:
                    tc.compact_result = f"{rows} rows"
            else:
                result = data.get("result")
                # Write/DDL execute_sql payloads carry a message + optional
                # row_count instead of a row set.
                if isinstance(result, dict) and ("message" in result or "row_count" in result):
                    row_count = result.get("row_count")
                    if row_count is not None:
                        tc.compact_result = f"{row_count} rows affected"
                    else:
                        tc.compact_result = str(result.get("message") or "OK")
                else:
                    items = _get_items_from_output(action.output)
                    if isinstance(items, list):
                        tc.compact_result = f"{len(items)} items"
    return tc


def _build_search_table(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """search_table: show table and inline sample-row counts."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            result = data.get("result", data)
            metadata_count, sample_count = search_table_result_counts(result)
            tc.compact_result = (
                f"{metadata_count} {_plural_unit(metadata_count, 'table', 'tables')} "
                f"and {sample_count} {_plural_unit(sample_count, 'sample row', 'sample rows')}"
            )
    return tc


def _build_search_metrics(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """search_metrics: show metric count."""
    return _build_search_generic(action, verbose, "metric", "metrics")


def _build_search_reference_sql(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """search_reference_sql: show reference SQL count."""
    return _build_search_generic(action, verbose, "reference SQL", "reference SQLs")


def _build_search_documents(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """search_documents: show document count."""
    return _build_search_generic(action, verbose, "document", "documents")


def _plural_unit(count: int, singular: str, plural: str) -> str:
    """Pick ``singular`` for ``count == 1``, ``plural`` otherwise."""
    return singular if count == 1 else plural


def _build_search_generic(
    action: ActionHistory,
    verbose: bool,
    unit_singular: str,
    unit_plural: str,
) -> ToolCallContent:
    """Shared builder for search_* tools that count items from parsed output."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        items = _get_items_from_output(action.output)
        count = len(items) if isinstance(items, list) else 0
        tc.compact_result = f"{count} {_plural_unit(count, unit_singular, unit_plural)} matched"
    return tc


def _build_edit_file(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """edit_file: show GitHub-style diff for edits."""
    tc = make_base_content(action)
    if verbose:
        args_lines: List[str] = []
        edits = []
        if action.input and action.input.get("arguments"):
            args = action.input["arguments"]
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if isinstance(args, dict):
                for k, v in args.items():
                    if k == "edits" and isinstance(v, list):
                        edits = v
                    else:
                        args_lines.append(f"[bold]{k}[/bold]: {_escape_markup(str(v))}")

        # Render each edit as a diff block with colors
        for i, edit in enumerate(edits):
            if not isinstance(edit, dict):
                continue
            old_text = edit.get("oldText", "")
            new_text = edit.get("newText", "")
            if len(edits) > 1:
                args_lines.append(f"[bold]edit {i + 1}[/bold]:")
                prefix = "  "
            else:
                prefix = ""
            for line in old_text.split("\n"):
                args_lines.append(f"{prefix}[red]- {_escape_markup(line)}[/red]")
            for line in new_text.split("\n"):
                args_lines.append(f"{prefix}[green]+ {_escape_markup(line)}[/green]")

        tc.args_lines = args_lines
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        args = _parse_args_dict(action)
        edits_count = len(args.get("edits", [])) if isinstance(args.get("edits"), list) else 0
        if data:
            result = data.get("result")
            if edits_count:
                noun = "edit" if edits_count == 1 else "edits"
                tc.compact_result = f"{edits_count} {noun} applied"
            elif isinstance(result, str) and "edit" in result.lower():
                tc.compact_result = result.split("(")[-1].rstrip(")") if "(" in result else "Edited"
            elif data.get("success"):
                tc.compact_result = "Edited"
    return tc


def _build_write_file(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """write_file: show file path and write result.

    A rejected write returns ``FuncToolResult(success=0)`` without raising, so
    the compact line must surface the error and flip the icon to ✗ instead of
    fabricating a ``wrote N lines`` success from the input ``content`` alone.
    """
    tc = make_base_content(action)
    data = parse_output_data(action.output)
    tool_error: Optional[str] = None
    if data is not None and (data.get("success") == 0 or data.get("error")):
        tool_error = str(data.get("error") or "Failed")
        tc.status_mark = "✗"
    if verbose:
        # Custom args: show path/file_type, truncate long content
        args_lines: List[str] = []
        if action.input and action.input.get("arguments"):
            args = action.input["arguments"]
            if isinstance(args, dict):
                for k, v in args.items():
                    if k == "content" and isinstance(v, str):
                        content_lines = v.split("\n")
                        if len(content_lines) > 5:
                            args_lines.append(f"[bold]content[/bold]: [dim]({len(content_lines)} lines)[/dim]")
                            for line in content_lines[:5]:
                                args_lines.append(f"  [dim]{_escape_markup(line)}[/dim]")
                            args_lines.append(f"  [dim]... ({len(content_lines) - 5} more lines)[/dim]")
                        else:
                            args_lines.append("[bold]content[/bold]:")
                            for line in content_lines:
                                args_lines.append(f"  [dim]{_escape_markup(line)}[/dim]")
                    else:
                        args_lines.append(f"[bold]{k}[/bold]: {_escape_markup(str(v))}")
        tc.args_lines = args_lines
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        if action.status == ActionStatus.FAILED:
            tc.compact_result = action.output if isinstance(action.output, str) else (tool_error or "Failed")
        elif tool_error is not None:
            tc.compact_result = tool_error
        else:
            args = _parse_args_dict(action)
            content = args.get("content")
            if isinstance(content, str) and content:
                line_count = len(content.splitlines()) or 1
                tc.compact_result = f"wrote {line_count} lines"
            elif data:
                result = data.get("result")
                if isinstance(result, str) and "success" in result.lower():
                    tc.compact_result = "File written"
                elif data.get("success"):
                    tc.compact_result = "File written"
    return tc


# ── Shared builder patterns ────────────────────────────────────────


def _build_simple_list(action: ActionHistory, verbose: bool, unit: str) -> ToolCallContent:
    """Shared builder for tools that return a list of items in result."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        items = None
        if data:
            result = data.get("result")
            if isinstance(result, dict) and "items" in result:
                tc.compact_result = _summary_from_registry(action, tc.label)
                return tc
            if isinstance(result, list):
                items = result
        if items is None:
            items = _get_items_from_output(action.output)
        if isinstance(items, list):
            singular = unit[:-1] if unit.endswith("s") else unit
            tc.compact_result = _fmt_count_with_preview(len(items), singular, unit, items)
    return tc


def _build_get_detail(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """Shared builder for get_metrics / get_reference_sql — extract result['name']."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            result = data.get("result")
            if isinstance(result, dict):
                name = result.get("name", "")
                tc.compact_result = f"{name}" if name else "Retrieved"
            elif isinstance(result, str):
                tc.compact_result = _truncate_middle(result, 50) if result else "Retrieved"
    return tc


def _build_simple_action(action: ActionHistory, verbose: bool, success_label: str) -> ToolCallContent:
    """Shared builder for tools with simple success/fail output.

    Handles two kinds of failure:
    - ``action.status == FAILED``: the tool call raised (e.g. hook blocked it).
    - ``FuncToolResult(success=0, error=...)``: the tool returned normally but
      reports a tool-level failure. ``action.status`` is still ``SUCCESS`` here
      because no exception was raised, but the user-visible icon must be ✗
      and the error payload must be surfaced instead of the generic success
      label.
    """
    tc = make_base_content(action)
    data = parse_output_data(action.output)
    tool_error: Optional[str] = None
    if data is not None and data.get("success") == 0:
        err = data.get("error")
        if err:
            tool_error = str(err)
        else:
            tool_error = "Failed"
        tc.status_mark = "✗"
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        if action.status == ActionStatus.FAILED:
            tc.compact_result = f"{action.output if isinstance(action.output, str) else 'Failed'}"
        elif tool_error is not None:
            tc.compact_result = tool_error
        elif data:
            tc.compact_result = f"{success_label}"
    return tc


def _build_web_search(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """web_search: compact = canonical shortDesc; verbose = full results list.

    Renders the provider-agnostic ``web_search`` schema
    (``{query, result_count, results: [{title, url, snippet, age}]}``) the same
    way regardless of which backend (Tavily / Anthropic / OpenAI hosted) served
    the call.
    """
    from datus.schemas.web_result import web_search_short_summary

    tc = make_base_content(action)
    data = parse_output_data(action.output)
    result = data.get("result") if isinstance(data, dict) else None
    if not isinstance(result, dict):
        set_error_as_result(tc, action)
        return tc

    if verbose:
        tc.args_lines = extract_args_markup(action)
        lines: List[str] = []
        query = str(result.get("query") or "").strip()
        if query:
            lines.append(f"[bold]query[/bold]: {_escape_markup(query)}")
        results = result.get("results") if isinstance(result.get("results"), list) else []
        for idx, item in enumerate(results, 1):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            url = str(item.get("url") or "").strip()
            age = item.get("age")
            header = f"{idx}. {_escape_markup(title)}" if title else f"{idx}. {_escape_markup(url)}"
            if age:
                header += f"  [dim]· {_escape_markup(str(age))}[/dim]"
            lines.append(header)
            if title and url:
                lines.append(f"   [dim]{_escape_markup(url)}[/dim]")
            snippet = str(item.get("snippet") or "").strip()
            if snippet:
                lines.append(f"   {_escape_markup(snippet)}")
        tc.output_lines = lines or _format_result_only_markup(action.output)
    else:
        tc.compact_result = web_search_short_summary(result)
    return tc


def _build_web_fetch(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """web_fetch: compact = ``Title (N chars)``; verbose = title/url + full text."""
    from datus.schemas.web_result import web_fetch_short_summary

    tc = make_base_content(action)
    data = parse_output_data(action.output)
    result = data.get("result") if isinstance(data, dict) else None
    if not isinstance(result, dict):
        set_error_as_result(tc, action)
        return tc

    if verbose:
        tc.args_lines = extract_args_markup(action)
        lines = []
        title = str(result.get("title") or "").strip()
        url = str(result.get("url") or "").strip()
        if title:
            lines.append(f"[bold]{_escape_markup(title)}[/bold]")
        if url:
            suffix = " [dim](truncated)[/dim]" if result.get("truncated") else ""
            lines.append(f"[dim]{_escape_markup(url)}[/dim]{suffix}")
        content = result.get("content")
        if isinstance(content, str) and content:
            lines.append("")
            for line in content.split("\n"):
                lines.append(_escape_markup(line))
        tc.output_lines = lines or _format_result_only_markup(action.output)
    else:
        tc.compact_result = web_fetch_short_summary(result)
    return tc


def _build_doc_search_result(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """Shared builder for search_document / web_search — use result['doc_count']."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            result = data.get("result")
            if isinstance(result, dict):
                doc_count = result.get("doc_count", 0)
                tc.compact_result = f"{doc_count} docs found"
            else:
                items = _get_items_from_output(action.output)
                count = len(items) if isinstance(items, list) else 0
                tc.compact_result = f"{count} docs found"
    return tc


# ── Custom builder functions for specific tools ────────────────────


def _build_list_databases(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """list_databases: show database count."""
    return _build_simple_list(action, verbose, "databases")


def _build_list_schemas(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """list_schemas: show schema count."""
    return _build_simple_list(action, verbose, "schemas")


def _build_list_subject_tree(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """list_subject_tree: show domain count, verbose renders tree structure."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        data = parse_output_data(action.output)
        if data:
            result = data.get("result")
            if isinstance(result, dict):
                tc.output_lines = _format_subject_tree_markup(result)
            else:
                tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            result = data.get("result")
            if isinstance(result, dict):
                tc.compact_result = f"{len(result)} domains"
    return tc


_LEAF_KEYS = {"metrics", "reference_sql"}


def _format_subject_tree_markup(tree: dict, indent: str = "") -> List[str]:
    """Render a subject tree dict as a tree with Rich markup.

    Uses box-drawing characters (├──, └──, │) for structure.
    Leaf keys (metrics, reference_sql, knowledge) are rendered as counts.
    """
    lines: List[str] = []
    items = list(tree.items())
    for i, (key, value) in enumerate(items):
        is_last = i == len(items) - 1
        connector = "\u2514\u2500\u2500" if is_last else "\u251c\u2500\u2500"
        child_indent = indent + ("    " if is_last else "\u2502   ")

        if key in _LEAF_KEYS and isinstance(value, list):
            count = len(value)
            lines.append(f"{indent}{connector} [dim]{_escape_markup(key)}[/dim]: [cyan]{count}[/cyan]")
        elif isinstance(value, dict):
            lines.append(f"{indent}{connector} [bold]{_escape_markup(key)}[/bold]")
            lines.extend(_format_subject_tree_markup(value, child_indent))
        else:
            lines.append(f"{indent}{connector} [bold]{_escape_markup(key)}[/bold]: {_escape_markup(str(value))}")
    return lines


def _build_get_metrics(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """get_metrics: show metric name."""
    return _build_get_detail(action, verbose)


def _build_get_reference_sql(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """get_reference_sql: show reference SQL name."""
    return _build_get_detail(action, verbose)


def _build_search_reference_template(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """search_reference_template: show template count."""
    return _build_search_generic(action, verbose, "template", "templates")


def _build_get_reference_template(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """get_reference_template: show template name."""
    return _build_get_detail(action, verbose)


def _build_render_reference_template(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """render_reference_template: show rendered SQL preview."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            result = data.get("result")
            if isinstance(result, dict):
                name = result.get("template_name", "")
                tc.compact_result = f"{name}" if name else "Rendered"
    return tc


def _build_execute_reference_template(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """execute_reference_template: show rendered SQL and query results."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            result = data.get("result")
            if isinstance(result, dict):
                query_result = result.get("query_result")
                if isinstance(query_result, dict):
                    rows = query_result.get("original_rows")
                    if rows is not None:
                        tc.compact_result = f"{rows} rows"
                    else:
                        tc.compact_result = "Executed"
                else:
                    tc.compact_result = "Executed"
    return tc


def _build_search_semantic_objects(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """search_semantic_objects: show semantic object count."""
    return _build_search_generic(action, verbose, "semantic object", "semantic objects")


_METRIC_LIST_MORE = re.compile(r"^more: (\d+)(?: of (\d+))? metrics shown; call again with offset=(\d+)$")


def _metric_page_from_text(text: str) -> dict:
    """A ``list_metrics`` text page read back as the envelope older records hold:
    one item per ``- name`` line, and the ``more:`` line's total and next offset."""
    from datus.tools.func_tool.semantic_tools import metric_list_item_name

    items, total, next_offset = [], None, None
    for line in text.splitlines():
        if line.startswith("- "):
            items.append({"name": metric_list_item_name(line)})
        elif match := _METRIC_LIST_MORE.match(line):
            total = int(match.group(2)) if match.group(2) else None
            next_offset = int(match.group(3))
    return {
        "items": items,
        "total": total,
        "has_more": next_offset is not None,
        "extra": {"next_offset": next_offset} if next_offset is not None else None,
    }


def _metric_envelope(action: ActionHistory) -> Optional[dict]:
    """The page ``list_metrics`` returned: the text it answers with now, read
    back into the ``FuncToolListResult`` dict that older records hold."""
    data = parse_output_data(action.output)
    result = data.get("result") if data else None
    if isinstance(result, dict) and isinstance(result.get("items"), list):
        return result
    if isinstance(result, str):
        return _metric_page_from_text(result)
    return None


def _build_list_metrics_semantic(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """list_metrics (SemanticTools): the catalog page, and how much is left.

    Unlike every other tool sharing the search builder, this one answers with a
    page rather than a bare list — reading it as a list counts no items at all
    and reports every call, however many metrics it found, as zero.
    """
    tc = make_base_content(action)
    envelope = _metric_envelope(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            data = parse_output_data(action.output)
            # The table needs the rows older records carry; text already reads as one.
            older = data.get("result") if data else None
            tc.output_lines = (
                _format_list_metrics_markup(envelope)
                if isinstance(older, dict) and envelope
                else _format_result_only_markup(action.output)
            )
        return tc

    if envelope is None:
        return tc
    items = envelope["items"]
    count = len(items)
    if not count:
        tc.compact_result = "no metrics"
        return tc

    total = envelope.get("total")
    noun = "metric" if count == 1 else "metrics"
    summary = f"{count}/{total} {noun}" if isinstance(total, int) and total != count else f"{count} {noun}"
    extra = envelope.get("extra")
    next_offset = extra.get("next_offset") if isinstance(extra, dict) else None
    if envelope.get("has_more") and isinstance(next_offset, int):
        summary = f"{summary} · more from {next_offset}"
    tc.compact_result = summary
    return tc


def _build_get_metric(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """get_metric: how many dimensions the metric has, and how many it requires.

    The metric's name stays out — the header already carries it, and an agent
    describing several metrics in parallel needs the rows to differ by what
    they found, not to repeat what it asked.
    """
    tc = make_base_content(action)
    # ``get_metric`` describes one metric, so its result is the metric's detail
    # dict — the dimensions are one field of it, not the result itself.
    data = parse_output_data(action.output)
    result = data.get("result") if data else None

    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = (
                _format_get_metric_markup(result)
                if isinstance(result, dict)
                else _format_result_only_markup(action.output)
            )
        return tc

    if isinstance(result, str):
        # The text get_metric answers with: a ``required:`` line lists the
        # dimensions a query must group by.
        required = next(
            (line[len("required: ") :] for line in result.splitlines() if line.startswith("required: ")), ""
        )
        if required:
            count = len(required.split(", "))
            tc.compact_result = f"{count} required"
        return tc
    if not isinstance(result, dict):
        return tc
    dimensions = result.get("dimensions")
    if not isinstance(dimensions, list):
        if result.get("dimensions_error"):
            tc.compact_result = "no dims"
        return tc

    parts = [f"{len(dimensions)} {'dim' if len(dimensions) == 1 else 'dims'}"]
    required = result.get("required_dimensions")
    if isinstance(required, list) and required:
        # The one field that changes a query's meaning without failing it, so
        # it earns room on the compact line even when dimensions do not.
        parts.append(f"{len(required)} required")
    tc.compact_result = " · ".join(parts)
    return tc


def _query_metrics_shape(result: QueryResultText) -> str:
    """``N rows × M cols``, and how many of the rows the preview shows.

    The old summary reported the row count alone, which is the count the query
    produced — not the count that came back. A result trimmed from 32 rows to
    21 read as a complete 32, so a caller could total a column and be wrong
    without anything having failed.
    """
    rows, columns = result.row_count, len(result.columns)
    shape = f"{rows} {'row' if rows == 1 else 'rows'} × {columns} {'col' if columns == 1 else 'cols'}"
    shown = result.shown_rows
    return f"{shape} · preview {shown}" if shown < rows else shape


def _build_query_metrics(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """query_metrics / select_records: the result's shape; verbose adds what it
    reports and its rows as a table."""
    tc = make_base_content(action)
    data = parse_output_data(action.output)
    parsed = parse_query_result_text(data.get("result") if data else None)

    if verbose:
        tc.args_lines = extract_args_markup(action)
        if parsed is not None:
            tc.output_lines = [f"[bold]{_escape_markup(_query_metrics_shape(parsed))}[/bold]"]
            # The row count is in the shape already; a cap or cut values on that line are not.
            tc.output_lines.extend(
                _escape_markup(line)
                for line in parsed.lines
                if not line.startswith("result_id: ") and line != f"rows: {parsed.row_count}"
            )
            tc.output_lines.append("")
            tc.output_lines.extend(_format_csv_preview_markup(parsed.csv))
        elif action.output:
            tc.output_lines = _format_result_only_markup(action.output)
        return tc

    if parsed is not None:
        tc.compact_result = _query_metrics_shape(parsed)
    elif data:
        tc.compact_result = "query completed"
    return tc


def _issue_counts(issues: Any) -> Dict[str, int]:
    """Issues tallied by severity, lowercased; unlabelled ones count as errors."""
    counts: Dict[str, int] = {}
    for issue in issues if isinstance(issues, list) else []:
        severity = str((issue or {}).get("severity") if isinstance(issue, Mapping) else "").strip().lower()
        counts[severity or "error"] = counts.get(severity or "error", 0) + 1
    return counts


def _build_validate_semantic(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """validate_semantic: whether the model is valid, and what it warned about.

    A valid model can still carry warnings — a relationship whose target is not
    unique, say, which silently fans out a join. Reporting a bare "valid" drops
    exactly the finding the caller would have acted on.
    """
    tc = make_base_content(action)
    data = parse_output_data(action.output)
    result = data.get("result") if data else None

    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = (
                _format_validate_semantic_markup(result)
                if isinstance(result, dict)
                else _format_result_only_markup(action.output)
            )
        return tc

    if not isinstance(result, dict):
        return tc
    counts = _issue_counts(result.get("issues"))
    if result.get("valid"):
        noted = [f"{n} {severity if n == 1 else severity + 's'}" for severity, n in sorted(counts.items())]
        tc.compact_result = " · ".join(["valid", *noted])
        return tc
    errors = counts.get("error", 0)
    tc.compact_result = f"{errors} {'error' if errors == 1 else 'errors'}" if errors else "invalid"
    return tc


def _build_attribution(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """attribute_metrics / attribute_dimensions: share the canonical summary.

    A refused request (``success=0``, e.g. ``dimensions_required``) does not
    raise, so the action stays SUCCESS; the mark still flips to ✗. A result
    whose status is ``unsupported`` is an answer and keeps its ✓."""
    tc = make_base_content(action)
    data = parse_output_data(action.output)
    if data is not None and (data.get("success") == 0 or data.get("error")):
        tc.status_mark = "\u2717"
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        tc.compact_result = _summary_from_registry(action, "attribute_metrics")
    return tc


def _build_read_file(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """read_file: show line count."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            data = parse_output_data(action.output)
            if data:
                result = data.get("result")
                if isinstance(result, str):
                    content_lines = result.split("\n")
                    total = len(content_lines)
                    max_show = 20
                    lines: List[str] = [f"[bold]content[/bold]: [dim]({total} lines)[/dim]"]
                    for line in content_lines[:max_show]:
                        lines.append(f"  [dim]{_escape_markup(line)}[/dim]")
                    if total > max_show:
                        lines.append(f"  [dim]... ({total - max_show} more lines)[/dim]")
                    tc.output_lines = lines
                else:
                    tc.output_lines = _format_result_only_markup(action.output)
            else:
                tc.output_lines = _format_result_only_markup(action.output)
    else:
        content = _extract_file_content(action.output)
        if content is not None:
            tc.compact_result = f"{len(content.splitlines()) or 1} lines"
        else:
            # Content pulled from another channel (e.g. summary) — just mark
            # success so the user does not see an empty result line.
            tc.compact_result = "read"
    return tc


# Keys that typically hold the real file body inside a wrapper (FuncToolResult,
# parsed JSON envelope, etc.). Ordered most-to-least specific.
_FILE_BODY_KEYS = ("result", "content", "text", "body", "data", "output")

# When falling back to top-level probing of the action.output dict, we narrow
# the key set to avoid picking up JSON-encoded wrapper payloads that some SDKs
# expose under generic names like ``text`` / ``data`` / ``output``.
_FILE_BODY_STRICT_KEYS = ("result", "content", "body")


def _extract_file_content(output_data) -> Optional[str]:
    """Pull the raw file body out of a read_file action output.

    Looks in the following order so we never accidentally return a JSON
    envelope as the file body:

    1. ``output_data.raw_output`` when it is a dict — the FuncToolResult shape.
    2. ``output_data.raw_output`` when it is a string — parse JSON first, then
       fall back to treating the string itself as the body.
    3. ``output_data`` is a string — treat it as the body.
    4. ``output_data`` top-level strict keys (``result`` / ``content`` /
       ``body``) as a last resort. ``text`` / ``data`` / ``output`` are
       intentionally excluded at the top level because MCP-style tools often
       put a serialized wrapper under those names.
    """
    if output_data is None:
        return None
    if isinstance(output_data, str):
        return output_data
    if not isinstance(output_data, dict):
        return None

    raw = output_data.get("raw_output")
    if isinstance(raw, dict):
        for key in _FILE_BODY_KEYS:
            val = raw.get(key)
            if isinstance(val, str):
                return val
    elif isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                for key in _FILE_BODY_KEYS:
                    val = parsed.get(key)
                    if isinstance(val, str):
                        return val
        except Exception:
            pass
        # Raw string that is not JSON — assume it is the file body itself.
        return raw

    # Last-resort top-level probing using strict keys only.
    for key in _FILE_BODY_STRICT_KEYS:
        val = output_data.get(key)
        if isinstance(val, str) and val:
            return val
    return None


def _build_glob(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """glob: show file count."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            result = data.get("result")
            if isinstance(result, dict):
                files = result.get("files", [])
                tc.compact_result = f"{len(files)} files found"
            elif isinstance(result, list):
                tc.compact_result = f"{len(result)} files found"
    return tc


def _build_grep(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """grep: show match count."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            data = parse_output_data(action.output)
            if data:
                result = data.get("result")
                if isinstance(result, dict):
                    matches = result.get("matches", [])
                    lines: List[str] = []
                    for m in matches[:30]:
                        f = _escape_markup(str(m.get("file", "?")))
                        ln = m.get("line", "?")
                        content = _escape_markup(str(m.get("content", "")))
                        lines.append(f"  [bold]{f}:{ln}[/bold]: [dim]{content}[/dim]")
                    if len(matches) > 30:
                        lines.append(f"  [dim]... ({len(matches) - 30} more matches)[/dim]")
                    if skipped := grep_skip_summary(result):
                        lines.append(f"  [dim]{skipped}[/dim]")
                        lines.extend(
                            f"    {_escape_markup(str(path))}" for path in result.get("skipped_large_files", [])
                        )
                    tc.output_lines = lines
                else:
                    tc.output_lines = _format_result_only_markup(action.output)
            else:
                tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            result = data.get("result")
            if isinstance(result, dict):
                matches = result.get("matches", [])
                file_count = len({m.get("file") for m in matches if isinstance(m, dict) and m.get("file")})
                if file_count:
                    tc.compact_result = f"{len(matches)} matches in {file_count} files"
                else:
                    tc.compact_result = f"{len(matches)} matches"
                if skipped := grep_skip_summary(result):
                    tc.compact_result += f" · {skipped}"
    return tc


def _build_list_document_nav(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """list_document_nav: show platform and doc count."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            result = data.get("result")
            if isinstance(result, dict):
                platform = result.get("platform", "")
                total_docs = result.get("total_docs", 0)
                tc.compact_result = f"{platform} \u2014 {total_docs} docs"
    return tc


def _build_get_document(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """get_document: show title and chunk count."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            result = data.get("result")
            if isinstance(result, dict):
                title = result.get("title", "")
                chunk_count = result.get("chunk_count", 0)
                tc.compact_result = f"{title} ({chunk_count} chunks)"
    return tc


def _build_todo_list(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """todo_list: show completed/total counts."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            result = data.get("result")
            if isinstance(result, dict):
                total = result.get("total", 0)
                completed = result.get("completed", 0)
                tc.compact_result = f"{completed}/{total} todos"
    return tc


def _build_todo_read(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """todo_read: show single item title:status."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            result = data.get("result")
            if isinstance(result, dict):
                title = result.get("title", "")
                status = result.get("status", "")
                if title and status:
                    tc.compact_result = f"{title}: {status}"
                elif title:
                    tc.compact_result = title
    return tc


def _build_todo_write(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """todo_write: show success."""
    return _build_simple_action(action, verbose, "Todo list updated")


def _build_todo_update(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """todo_update: show updated status."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            result = data.get("result")
            if isinstance(result, dict):
                item = result.get("updated_item", {})
                status = item.get("status", "") if isinstance(item, dict) else ""
                tc.compact_result = f"{status}" if status else "Updated"
    return tc


def _build_check_exists(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """check_semantic_object_exists / check_semantic_model_exists: show exists/not found."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            result = data.get("result")
            if isinstance(result, dict):
                tc.compact_result = "Exists" if result.get("exists") else "Not found"
    return tc


def _build_publish_semantic_model(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """publish_semantic_model: show file count."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            result = data.get("result")
            if isinstance(result, dict):
                files = result.get("semantic_model_files", [])
                count = len(files) if isinstance(files, list) else 0
                tc.compact_result = f"{count} semantic models generated"
    return tc


def _build_publish_metrics(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """publish_metrics: show success."""
    return _build_simple_action(action, verbose, "Metrics published")


def _build_generate_sql_summary_id(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """generate_sql_summary_id: show success."""
    return _build_simple_action(action, verbose, "ID generated")


def _build_parse_dates(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """parse_temporal_expressions: show parsed date range when single, count otherwise."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            result = data.get("result")
            if isinstance(result, dict):
                dates = result.get("extracted_dates", [])
                if isinstance(dates, list) and len(dates) == 1 and isinstance(dates[0], dict):
                    first = dates[0]
                    start = first.get("start_date") or first.get("start") or first.get("date")
                    end = first.get("end_date") or first.get("end")
                    if start and end and start != end:
                        tc.compact_result = f"{start} \u2192 {end}"
                    elif start:
                        tc.compact_result = str(start)
                    else:
                        tc.compact_result = "1 date expression"
                else:
                    count = len(dates) if isinstance(dates, list) else 0
                    tc.compact_result = f"{count} date expressions"
    return tc


def _build_profile_semantic_model_evidence(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """profile_semantic_model_evidence: show profiled table count."""
    tc = make_base_content(action)
    if verbose:
        tc.args_lines = extract_args_markup(action)
        if action.output:
            tc.output_lines = _format_result_only_markup(action.output)
    else:
        tc.compact_result = _summary_from_registry(action, "profile_semantic_model_evidence")
    return tc


def _build_bash(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """bash: show the real command output, on success and failure.

    The compact line has little room, so surface the meaningful part — the first
    ``COMPACT_MAX_LINES`` non-empty output lines (the rest folded into a
    ``… +N lines`` overflow row), covering the stdout result on success and the
    stderr reason on failure — instead of the boilerplate ``Command executed``
    label or the ``Command exited with code N`` prefix. Archived (oversized)
    output shows the marker preview, never the raw marker. When nothing was
    captured, fall back to the label / error with its generic exception wrapper
    stripped.
    """
    tc = _build_simple_action(action, verbose, "Command executed")
    if verbose:
        return tc
    data = parse_output_data(action.output)
    output = data.get("result") if isinstance(data, dict) else None

    # Oversized output was offloaded to disk (see BashTool): show the inline
    # preview split across the first rows, never the raw marker. The full
    # content is recoverable via ``read_file(<path>)``.
    if is_archived_output(output):
        preview = (parse_archived_marker(output) or {}).get("preview", "").strip()
        tc.compact_result_lines = []
        if preview:
            tc.compact_result_lines.append(_truncate_middle(preview, 120))
        tc.compact_result_lines.append("(large output archived — read_file to view)")
        tc.compact_result = tc.compact_result_lines[0]
        return tc

    lines: List[str] = []
    if isinstance(output, str) and output.strip():
        lines = [ln for ln in output.splitlines() if ln.strip() and ln.strip() != "[stderr]"]
    if lines:
        # Show the first few lines (claude-style), fold the rest into "… +N lines".
        tc.compact_result_lines = [_truncate_middle(ln, 120) for ln in lines[:COMPACT_MAX_LINES]]
        tc.compact_result_overflow = max(0, len(lines) - COMPACT_MAX_LINES)
        tc.compact_result = tc.compact_result_lines[0]  # single-line degrade
    elif tc.status_mark == "✗":
        # No captured output: strip the verbose failure-prefix boilerplate.
        # (Keep "Command exited with code N" / "Command timed out ..." — those
        # ARE the message; only the generic exception wrapper is noise.)
        prefix = "Command execution failed: "
        if tc.compact_result.startswith(prefix):
            tc.compact_result = tc.compact_result[len(prefix) :]
    return tc


def _build_load_skill(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """load_skill: show success."""
    return _build_simple_action(action, verbose, "Skill loaded")


def _build_ask_user(action: ActionHistory, verbose: bool) -> ToolCallContent:
    """ask_user: show answer count or error in compact, formatted Q&A in verbose."""
    tc = make_base_content(action)
    if verbose:
        # Args: show each question with options
        args_lines: List[str] = []
        try:
            args = action.input.get("arguments", {}) if action.input else {}
            if isinstance(args, str):
                args = json.loads(args)
            if isinstance(args, dict):
                raw_qs = args.get("questions", [])
                if isinstance(raw_qs, str):
                    raw_qs = json.loads(raw_qs)
                if isinstance(raw_qs, list):
                    for i, q in enumerate(raw_qs):
                        if isinstance(q, dict):
                            q_text = q.get("question", "")
                            options = q.get("options")
                            args_lines.append(f"[bold]Q{i + 1}[/bold]: {_escape_markup(q_text)}")
                            if options and isinstance(options, list):
                                args_lines.append(
                                    f"  [dim]options: {', '.join(_escape_markup(str(o)) for o in options)}[/dim]"
                                )
        except Exception:
            args_lines = []
        tc.args_lines = args_lines if args_lines else extract_args_markup(action)

        # Output: show Q→A pairs or error
        output_lines: List[str] = []
        try:
            data = parse_output_data(action.output)
            if data:
                result = data.get("result")
                if isinstance(result, str):
                    result = json.loads(result)
                if isinstance(result, list):
                    for item in result:
                        if isinstance(item, dict):
                            q = item.get("question", "")
                            a = item.get("answer", "")
                            short_q = q[:40] + "..." if len(q) > 40 else q
                            output_lines.append(
                                f"{_escape_markup(short_q)} \u2192 [bold]{_escape_markup(str(a))}[/bold]"
                            )
        except Exception:
            output_lines = []
        if action.output:
            tc.output_lines = output_lines if output_lines else _format_result_only_markup(action.output)
    else:
        data = parse_output_data(action.output)
        if data:
            if data.get("success") and data.get("result"):
                result = data["result"]
                if isinstance(result, str):
                    try:
                        result = json.loads(result)
                    except Exception:
                        pass
                if isinstance(result, list):
                    tc.compact_result = f"{len(result)} answer(s)"
                else:
                    tc.compact_result = "Answered"
            elif not data.get("success") and data.get("error"):
                error = str(data["error"])
                error = error[:50] + "..." if len(error) > 50 else error
                tc.compact_result = f"{error}"
    return tc


# ── Output item extraction helper ──────────────────────────────────


def _get_items_from_output(output_data) -> Optional[list]:
    """Extract a list of items from output_data (text JSON array or result key)."""
    data = parse_output_data(output_data)
    if data is None:
        return None
    if "text" in data and isinstance(data["text"], str):
        try:
            cleaned = data["text"].replace("'", '"').replace("None", "null")
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
    if "result" in data and isinstance(data["result"], list):
        return data["result"]
    return None


# ── Builder class ──────────────────────────────────────────────────


class ToolCallContentBuilder:
    """Unified tool call content builder with registry for custom tool visualizations.

    Built-in tools are auto-registered on construction. External code can
    register additional tools via ``builder.register(name, fn)``.
    """

    def __init__(self, enable_truncation: bool = True):
        self.enable_truncation = enable_truncation
        self._registry: Dict[str, ToolCallContentFn] = {}
        self._register_builtins()

    def _register_builtins(self) -> None:
        """Register built-in per-tool builders."""
        # Database tools
        self._registry["list_tables"] = _build_list_tables
        self._registry["table_overview"] = _build_list_tables
        self._registry["describe_table"] = _build_describe_table
        self._registry["execute_sql"] = _build_read_query
        self._registry["read_query"] = _build_read_query
        self._registry["query"] = _build_read_query
        self._registry["search_table"] = _build_search_table
        self._registry["list_databases"] = _build_list_databases
        self._registry["list_schemas"] = _build_list_schemas

        # Context search tools
        self._registry["search_metrics"] = _build_search_metrics
        self._registry["search_reference_sql"] = _build_search_reference_sql
        self._registry["search_documents"] = _build_search_documents
        self._registry["search_document"] = _build_doc_search_result
        self._registry["list_subject_tree"] = _build_list_subject_tree
        self._registry["get_metrics"] = _build_get_metrics
        self._registry["get_reference_sql"] = _build_get_reference_sql
        self._registry["search_semantic_objects"] = _build_search_semantic_objects

        # Reference template tools
        self._registry["search_reference_template"] = _build_search_reference_template
        self._registry["get_reference_template"] = _build_get_reference_template
        self._registry["render_reference_template"] = _build_render_reference_template
        self._registry["execute_reference_template"] = _build_execute_reference_template

        # Semantic tools
        self._registry["list_metrics"] = _build_list_metrics_semantic
        self._registry["get_metric"] = _build_get_metric
        self._registry["query_metrics"] = _build_query_metrics
        # select_records answers with the same result text.
        self._registry["select_records"] = _build_query_metrics
        self._registry["validate_semantic"] = _build_validate_semantic
        self._registry["attribute_metrics"] = _build_attribution
        self._registry["attribute_dimensions"] = _build_attribution

        # Filesystem tools
        self._registry["edit_file"] = _build_edit_file
        self._registry["write_file"] = _build_write_file
        self._registry["read_file"] = _build_read_file
        self._registry["glob"] = _build_glob
        self._registry["grep"] = _build_grep

        # Platform document tools
        self._registry["list_document_nav"] = _build_list_document_nav
        self._registry["get_document"] = _build_get_document

        # Web tool group (provider-agnostic canonical schema)
        self._registry["web_search"] = _build_web_search
        self._registry["web_fetch"] = _build_web_fetch

        # Plan tools
        self._registry["todo_list"] = _build_todo_list
        self._registry["todo_read"] = _build_todo_read
        self._registry["todo_write"] = _build_todo_write
        self._registry["todo_update"] = _build_todo_update

        # Generation tools
        self._registry["check_semantic_object_exists"] = _build_check_exists
        self._registry["check_semantic_model_exists"] = _build_check_exists
        self._registry["publish_semantic_model"] = _build_publish_semantic_model
        self._registry["publish_metrics"] = _build_publish_metrics
        self._registry["generate_sql_summary_id"] = _build_generate_sql_summary_id

        # Date parsing tools
        self._registry["parse_temporal_expressions"] = _build_parse_dates

        # Semantic discovery tools
        self._registry["profile_semantic_model_evidence"] = _build_profile_semantic_model_evidence

        # Skill tools
        self._registry["bash"] = _build_bash
        self._registry["load_skill"] = _build_load_skill

        # Interaction tools
        self._registry["ask_user"] = _build_ask_user

    def register(self, function_name: str, fn: ToolCallContentFn) -> None:
        """Register a custom content builder for a specific tool function."""
        self._registry[function_name] = fn

    def build(self, action: ActionHistory, verbose: bool) -> ToolCallContent:
        """Build tool call content. Checks registry first, falls back to default.

        ``compact_result`` is filled from the shared
        :class:`~datus.schemas.tool_summary.ToolSummaryRegistry` so the CLI
        compact line and the SSE ``shortDesc`` payload always match. Per-tool
        builders may still set ``compact_result`` themselves; the registry
        only fills it when the builder left it empty, so a builder that wants
        a richer one-liner can still win.
        """
        function_name = action.input.get("function_name", "") if action.input else ""

        if function_name in self._registry:
            tc = self._registry[function_name](action, verbose)
        else:
            tc = self._build_default(action, verbose)

        # Filled centrally rather than per-tool: any gated call (bash,
        # execute_sql, and anything the gate reviews later) gets the same row.
        if isinstance(action.output, dict):
            tc.review_line = format_review_line(action.output.get(PERMISSION_REVIEW_OUTPUT_KEY), verbose=verbose)

        if not verbose:
            # Populate compact-layout fields if the per-tool builder skipped them.
            if not set_tool_specific_args_summary(tc, action):
                set_default_args_summary(tc, action)
            if not tc.compact_result:
                tc.compact_result = _summary_from_registry(action, function_name)
            if not tc.compact_result:
                tc.compact_result = _strip_legacy_preview(tc.output_preview)
            set_error_as_result(tc, action)

        return tc

    def _build_default(self, action: ActionHistory, verbose: bool) -> ToolCallContent:
        """Default content building logic — no tool-specific knowledge."""
        tc = make_base_content(action)

        if verbose:
            tc.args_lines = extract_args_markup(action)
            if action.output:
                tc.output_lines = _format_result_only_markup(action.output)
        else:
            if action.status == ActionStatus.SUCCESS and action.output:
                tc.output_preview = format_generic_preview(action.output, self.enable_truncation)

        return tc

    def _format_output_preview(self, output_data, function_name: str = "") -> str:
        """Legacy delegation: build a temporary action-like preview.

        Used by ActionContentGenerator._get_tool_output_preview for backward compat.
        """
        return format_generic_preview(output_data, self.enable_truncation)
