# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Mapping from the engine's structured exceptions to core error shapes.

The engine's ``QueryError`` already carries stable codes and candidates —
this module only reshapes them into ``SemanticValidationError`` (agent-facing,
retryable) or ``SemanticCoreException`` (infrastructure, not retryable).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from datus.tools.semantic_tools.exceptions import SemanticCoreException
from datus.tools.semantic_tools.models import SemanticValidationError

# A ``QueryError`` is by construction a planner rejection: the engine raises
# it when a *request* cannot be planned, and it carries the names, candidates
# and retry hint an agent needs to revise it. Model loading, execution and
# configuration failures are separate exception types. So the default is
# retryable, and this names the exceptions — a denylist, because an allowlist
# of codes goes stale silently as the engine grows, and did: seven codes added
# after it was written (``window_exclude_not_grouped``,
# ``unconformed_dimension``, ``unknown_metric_param``,
# ``param_expansion_too_large``, ``unknown_dataset``, ``detail_fanout``,
# ``metric_in_detail_query``) reached the caller as flat
# ``SemanticCoreException`` text, dropping the structured payload they exist
# to carry. Failing the other way — a structured payload for something the
# agent cannot actually fix — costs it nothing, since either shape arrives as
# a failed tool call.
_NON_RETRYABLE_QUERY_CODES = {
    # The engine failed, not the request. Revising the query cannot help.
    "internal",
}


class SemanticValidationException(Exception):
    """A deterministic query rejection carrying a structured payload.

    ``payload`` is a ``SemanticValidationError`` so callers revise arguments
    from stable fields instead of parsing exception text.
    """

    def __init__(self, payload: SemanticValidationError):
        self.payload = payload
        super().__init__(payload.message or "semantic validation error")


def _message_with_context(exc: Any) -> str:
    parts = [str(getattr(exc, "message", "") or exc)]
    candidates = list(getattr(exc, "candidates", ()) or ())
    if candidates:
        parts.append(f"candidates: {', '.join(candidates)}")
    # ``where_needs_context``: the condition to move to context_filter; the
    # hint names the parts of the query that read it.
    condition = getattr(exc, "condition", None)
    if condition:
        parts.append(f"condition: {condition}")
    hint = getattr(exc, "hint", None)
    if hint:
        parts.append(str(hint))
    return " | ".join(parts)


# Refusals whose ``missing_dimensions`` name what the group-by must add.
_MISSING_DIMENSION_CODES = frozenset(
    {"lod_dimension_not_grouped", "window_exclude_not_grouped", "time_axis_not_grouped"}
)


def validation_error_from_query_error(
    exc: Any,
    *,
    requested_metrics: Optional[List[str]] = None,
    requested_dimensions: Optional[List[str]] = None,
    requested_time_granularity: Optional[str] = None,
    metric_date_range: bool = False,
) -> SemanticValidationError:
    """Reshape an engine ``QueryError`` into a ``SemanticValidationError``.

    The engine's ``candidates`` become a concrete ``suggested_retry`` only
    when the fix is unambiguous (exactly one candidate); otherwise they stay
    in the message for the agent to choose from.
    """
    code = str(getattr(exc, "code", "") or "validation_error")
    candidates = list(getattr(exc, "candidates", ()) or ())

    raw_retry = getattr(exc, "suggested_retry", None)
    suggested_retry: Optional[Dict[str, Any]] = dict(raw_retry) if isinstance(raw_retry, dict) else None
    if suggested_retry is None and len(candidates) == 1:
        if code == "unknown_metric":
            suggested_retry = {"metrics": candidates}
        elif code in {"unknown_dimension", "ambiguous_dimension"}:
            suggested_retry = {
                "metrics": list(requested_metrics or []),
                "dimensions": candidates,
            }
        elif code == "no_primary_time_dimension":
            dimensions = []
            replaced = False
            for dimension in requested_dimensions or []:
                if dimension == "metric_time":
                    dimensions.append(candidates[0])
                    replaced = True
                else:
                    dimensions.append(dimension)
            if not replaced:
                dimensions.append(candidates[0])
            suggested_retry = {
                "metrics": list(requested_metrics or []),
                "dimensions": dimensions,
            }
            if requested_time_granularity:
                suggested_retry["time_granularity"] = requested_time_granularity

    # The dimensions a metric's definition names and the query left out: a
    # keyed exclude or fixed key, a window's partition exclusion, or the time
    # axis a window orders by. Dosi states its own retry as prose (``hint``);
    # the arguments that satisfy it are the same query plus what is missing.
    missing = [str(d) for d in (getattr(exc, "missing_dimensions", ()) or ())]
    if suggested_retry is None and missing and code in _MISSING_DIMENSION_CODES:
        dimensions = list(requested_dimensions or [])
        if code == "time_axis_not_grouped":
            # Datus groups the time axis as ``metric_time`` at a grain.
            missing = ["metric_time"]
        dimensions += [d for d in missing if d not in dimensions]
        suggested_retry = {"metrics": list(requested_metrics or []), "dimensions": dimensions}
        if code == "time_axis_not_grouped" and requested_time_granularity:
            suggested_retry["time_granularity"] = requested_time_granularity

    if suggested_retry is None and code == "result_filter_metric_not_selected":
        # ``exc.metrics`` names the metric the filter referenced but the query
        # did not select; ``candidates`` are the selected ones. The fix is to
        # select it too, which is concrete enough to state as a retry.
        missing = [m for m in (getattr(exc, "metrics", ()) or ()) if m not in (requested_metrics or [])]
        if missing:
            suggested_retry = {"metrics": list(requested_metrics or []) + missing}

    unsupported_dimensions: List[str] = []
    if code in {"unknown_dimension", "ambiguous_dimension"}:
        # The offending name is whichever requested dimension is not itself
        # a valid candidate; with no request context this stays empty.
        unsupported_dimensions = [d for d in (requested_dimensions or []) if d not in candidates]

    hint = getattr(exc, "hint", None)
    native_message = str(getattr(exc, "message", "") or exc)
    if (
        metric_date_range
        and code == "time_range_needs_dimension"
        and len(candidates) > 1
        and (
            (native_message.startswith("the group-by contains ") and "time dimensions; name the one" in native_message)
            or native_message.startswith("group_by has several time items; name time_range.dimension")
        )
    ):
        hint = (
            "Choose the business time dimension for the date range and keep it as the only time dimension "
            "in dimensions. Keep the original time_start and time_end values. If you need multiple time groups "
            "and an ordinary row-level filter is equivalent to the date range for these metrics, use where "
            "on the confirmed time column instead of time_start and time_end. This alternative does not "
            "apply to metrics that need a lookback window."
        )
        message = f"The date range is ambiguous because dimensions selects multiple time groupings. {hint}"
        suggested_retry = None
    else:
        message = _message_with_context(exc)
    raw_detail = getattr(exc, "detail", None)
    raw_detail = dict(raw_detail) if isinstance(raw_detail, dict) else None
    violations = getattr(exc, "violations", None)
    if violations:
        # value_not_in_domain: [{reference, literal, allowed}] per rejected literal.
        raw_detail = {**(raw_detail or {}), "violations": [dict(v) for v in violations if isinstance(v, dict)]}
    return SemanticValidationError(
        code=code,
        condition=getattr(exc, "condition", None) or None,
        metrics=list(getattr(exc, "metrics", ()) or ()) or list(requested_metrics or []),
        unsupported_dimensions=unsupported_dimensions,
        required_dimensions=(
            candidates
            if code in {"no_primary_time_dimension", "time_range_needs_dimension"}
            else missing
            if code in _MISSING_DIMENSION_CODES
            else []
        ),
        suggested_retry=suggested_retry,
        # Kept verbatim so an agent can retry from them: ontology rejections
        # (value_not_in_domain, invalid_relationship_path) put the allowed
        # literals and the correctly rooted path here, not in the message.
        candidates=candidates,
        hint=str(hint) if hint else None,
        detail=raw_detail,
        message=message,
    )


def raise_mapped(exc: Any, binding: Any, **request_context: Any) -> None:
    """Re-raise an engine exception in the Agent's stable error vocabulary.

    Retryable planner rejections become ``SemanticValidationException``;
    model/execution/config failures become ``SemanticCoreException``.
    """
    if isinstance(exc, binding.QueryError) and exc.code not in _NON_RETRYABLE_QUERY_CODES:
        raise SemanticValidationException(validation_error_from_query_error(exc, **request_context)) from exc
    not_computable_error = getattr(binding, "NotComputableError", None)
    if not_computable_error is not None and isinstance(exc, not_computable_error):
        raise SemanticValidationException(
            SemanticValidationError(
                code=str(getattr(exc, "code", "") or "not_computable"),
                metrics=list(request_context.get("requested_metrics") or []),
                message=_message_with_context(exc),
            )
        ) from exc
    if isinstance(exc, binding.OsiError):
        raise SemanticCoreException(
            f"Dosi {type(exc).__name__} [{exc.code}]: {_message_with_context(exc)}",
            execution_info=getattr(exc, "execution_info", None),
        ) from exc
    raise exc
