# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Native-Dosi metric authoring over the shared OSI file editor."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Optional

import sqlglot
import yaml
from sqlglot import exp
from sqlglot.errors import SqlglotError

from datus.tools.semantic_tools.dosi.engine import load_binding
from datus.tools.semantic_tools.dosi.model import (
    datus_payload,
    iter_named_nodes,
    legacy_window_error,
    legacy_window_findings,
    validation_messages,
)
from datus.tools.semantic_tools.exceptions import SemanticCoreException
from datus.tools.semantic_tools.metric_author import MetricAuthor
from datus.utils.ossie_format import DIALECTS, LEGACY_DIALECTS, load_osi_yaml


class DosiAuthoringError(SemanticCoreException):
    """A model mutation rejected by the native Dosi contract."""


_DERIVE_MISMATCH_HINT = (
    "Include the affected downstream metrics in the same upsert_osi_metrics batch with expression omitted "
    "to re-materialize flattenable filter or compose metrics. If supplying expression explicitly, match "
    "the derive expansion, including member filters, NULL handling and arithmetic. "
    "Read capability-derive.yaml and the authoring skill's complete metric examples."
)
_PORTABLE_DIALECTS = {"ANSI_SQL", "OSSIE_SQL_2026"}


def _dialect_entries(expression: Any) -> list[dict[str, Any]]:
    if not isinstance(expression, dict) or expression.get("sql"):
        return []
    entries = expression.get("nonportable_dialects", expression.get("dialects"))
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, dict) and isinstance(entry.get("dialect"), str)]


def _warehouse_dialects(expression: Any) -> list[str]:
    entries = _dialect_entries(expression)
    if any(entry["dialect"] == "OSSIE_SQL_2026" for entry in entries):
        return []
    return [
        entry["dialect"]
        for entry in entries
        if entry["dialect"] not in _PORTABLE_DIALECTS | {"MDX", "TABLEAU", "MAQL", "OTHER"}
    ]


def _metric_dependencies(name: str, metrics: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    dependencies = []
    seen = {name}
    pending = [name]
    while pending:
        metric = metrics.get(pending.pop(), {})
        derive = datus_payload(metric).get("derive")
        if not isinstance(derive, dict):
            continue
        refs = []
        if derive.get("type") == "filter" and isinstance(derive.get("base"), str):
            refs = [derive["base"]]
        elif derive.get("type") == "compose" and isinstance(derive.get("expr"), str):
            try:
                refs = [column.name for column in sqlglot.parse_one(derive["expr"]).find_all(exp.Column)]
            except SqlglotError:
                # Let Dosi diagnose the invalid formula.
                continue
        for ref in refs:
            if ref in metrics and ref not in seen:
                seen.add(ref)
                pending.append(ref)
                dependencies.append(metrics[ref])
    return dependencies


def materialize_derived_metric_expressions(
    document: dict[str, Any], metric_names: list[str]
) -> dict[str, dict[str, Any]]:
    """Generate missing SQL for the readings used by each derive's dependencies."""
    materialize = getattr(load_binding(), "materialize_derived_metric_expressions", None)
    if materialize is None:
        raise DosiAuthoringError(
            "The installed dosi-engine does not expose materialize_derived_metric_expressions. "
            "Install a build that supports derived metric materialization or supply expression explicitly."
        )

    metrics = {
        metric["name"]: metric for metric in document.get("metrics") or [] if isinstance(metric.get("name"), str)
    }
    legacy = document.get("version") == "0.2.0.dev0"
    targets: dict[str, list[str]] = {}
    for name in metric_names:
        warehouses = dict.fromkeys(
            dialect
            for dependency in _metric_dependencies(name, metrics)
            for dialect in _warehouse_dialects(dependency.get("expression"))
        )
        portable = "ANSI_SQL" if warehouses and not legacy else "OSSIE_SQL_2026"
        for dialect in (portable, *warehouses):
            targets.setdefault(dialect, []).append(name)

    model_text = yaml.safe_dump(document, sort_keys=False)
    expressions: dict[str, dict[str, Any]] = {}
    diagnostics: dict[str, list[dict[str, Any]]] = {name: [] for name in metric_names}
    for dialect, names in targets.items():
        report = materialize(model_text, names, mode="datus", dialect=dialect)
        for name in names:
            metric = report["metrics"].get(name, {})
            diagnostics[name].extend(report["diagnostics"])
            diagnostics[name].extend(metric.get("diagnostics", []))
            expression = metric.get("expression")
            if expression:
                if dialect == "OSSIE_SQL_2026":
                    if not legacy:
                        expressions[name] = expression
                        continue
                    # Legacy files store portable SQL in the ANSI_SQL entry.
                    expression = {DIALECTS: [{"dialect": "ANSI_SQL", "expression": expression["sql"]}]}
                key = LEGACY_DIALECTS if legacy else DIALECTS
                expressions.setdefault(name, {}).setdefault(key, []).extend(expression[DIALECTS])

    mismatches = {
        (issue.get("location"), issue["message"]): {**issue, "hint": _DERIVE_MISMATCH_HINT}
        for issues in diagnostics.values()
        for issue in issues
        if issue["code"] == "derive_expression_mismatch"
    }
    if mismatches:
        raise DosiAuthoringError("\n".join(validation_messages({"compile_errors": list(mismatches.values())})))

    errors = []
    for name in metric_names:
        if name not in expressions:
            details = "\n".join(dict.fromkeys(_materialization_messages(diagnostics[name])))
            errors.append(
                f"Cannot materialize expression for metric {name!r}. Supply expression explicitly.\n{details}"
            )
    if errors:
        raise DosiAuthoringError("\n".join(errors))
    return expressions


def validate_derived_metric_dialects(document: dict[str, Any]) -> str | None:
    """Check target-specific derive equivalence even with legacy planner selection."""
    metrics = {metric["name"]: metric for metric in document.get("metrics") or []}
    targets: dict[str, set[str]] = {}
    for name, metric in metrics.items():
        if datus_payload(metric).get("derive"):
            expressions = [member["expression"] for member in [metric, *_metric_dependencies(name, metrics)]]
            entries = [{entry["dialect"] for entry in _dialect_entries(expr)} for expr in expressions]
            dialects = dict.fromkeys(dialect for expr in expressions for dialect in _warehouse_dialects(expr))
            for dialect in dialects:
                if all(not tags or tags & (_PORTABLE_DIALECTS | {dialect}) for tags in entries):
                    targets.setdefault(dialect, set()).add(f"metric '{name}'")

    errors = []
    for dialect, locations in targets.items():
        projected = deepcopy(document)
        for _, _, node in iter_named_nodes(projected):
            expression = node.get("expression")
            if dialect in _warehouse_dialects(expression):
                # Expose the target's entry as the legacy planner's preferred SQL.
                entry = next(entry for entry in _dialect_entries(expression) if entry["dialect"] == dialect)
                node["expression"] = {"dialects": [entry]}
        payload = dosi_validation_payload(projected)
        mismatches = [
            issue
            for issue in payload.get("compile_errors", [])
            if issue["code"] == "derive_expression_mismatch" and issue.get("location") in locations
        ]
        if mismatches:
            errors.append(f"{dialect}: " + "\n".join(validation_messages({"compile_errors": mismatches})))
    return "\n".join(errors) or None


def _materialization_messages(diagnostics: list[dict[str, Any]]) -> list[str]:
    return [
        f"{issue['code']} at {issue['location']}: {issue['message']}"
        if issue.get("location")
        else f"{issue['code']}: {issue['message']}"
        for issue in diagnostics
    ]


def _invalid_document_payload(code: str, message: str) -> dict[str, Any]:
    return {
        "valid": False,
        "issues": [
            {
                "severity": "error",
                "code": code,
                "location": "semantic_model",
                "message": message,
            }
        ],
        "compile_errors": [],
    }


def dosi_validation_text_payload(
    model_text: str,
    metric_names: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Validate source text and always return structured document issues."""

    try:
        document = load_osi_yaml(model_text)
    except yaml.YAMLError as exc:
        return _invalid_document_payload("invalid_yaml", str(exc))
    if not isinstance(document, dict):
        return _invalid_document_payload(
            "invalid_document_root",
            "OSI model must contain one object",
        )

    findings = legacy_window_findings(document)
    if findings:
        return _invalid_document_payload(
            "legacy_window_hint",
            legacy_window_error(findings),
        )

    if metric_names is None:
        payload = dict(load_binding().validate(model_text))
    else:
        payload = dict(load_binding().validate(model_text, metric_names=metric_names))
    hints = {
        "derive_expression_mismatch": _DERIVE_MISMATCH_HINT,
        "window_in_metric": (
            "Put ranking/frame semantics in the DATUS window object, not OVER(...) in expression. "
            "With window.base, supply the base's basic-mode expression. Read capability-window.yaml "
            "and the authoring skill's complete rank/score examples."
        ),
        "not_an_aggregate": (
            "expression must contain aggregate SQL over dataset.field columns; metric names belong "
            "in derive.expr. Omit expression on a flattenable derive to request expansion. "
            "Read the authoring skill's complete compose and post-window score examples."
        ),
    }
    for issue in payload.get("compile_errors") or []:
        if isinstance(issue, dict) and issue.get("code") in hints:
            issue["hint"] = hints[issue["code"]]
    return payload


def dosi_validation_payload(document: dict[str, Any]) -> dict[str, Any]:
    """Validate a parsed OSI document through every native-Dosi preflight."""

    try:
        model_text = yaml.safe_dump(document, sort_keys=False)
    except yaml.YAMLError as exc:
        raise DosiAuthoringError(f"cannot serialize OSI document: {exc}") from exc
    return dosi_validation_text_payload(model_text)


def validate_dosi_document(document: dict[str, Any] | str) -> None:
    """Validate source text verbatim, or serialize an already parsed OSI document."""

    payload = dosi_validation_text_payload(document) if isinstance(document, str) else dosi_validation_payload(document)
    if payload.get("valid"):
        return
    messages = validation_messages(payload)
    raise DosiAuthoringError("\n".join(messages) or "native Dosi validation failed")


class DosiMetricAuthor(MetricAuthor):
    """Shared file mutations guarded by the native engine's model contract."""

    def __init__(self, semantic_models_path: str, *, load_model=None):
        binding = load_binding()
        super().__init__(
            semantic_models_path,
            validate_document=validate_dosi_document,
            schema_version=str(binding.SPEC_VERSION),
            error_cls=DosiAuthoringError,
            load_model=load_model,
        )
