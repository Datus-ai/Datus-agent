# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Raw OSI/DATUS model helpers used by discovery and validation.

The native Dosi engine remains authoritative for validation and execution.
These helpers only read the presentation metadata that is not currently part
of ``Engine.metrics()`` and detect legacy execution hints that Dosi would
otherwise ignore.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from datus.utils.ossie_format import extension_entries, load_osi_yaml

DATUS_VENDOR = "DATUS"
TIME_GRAINS = ("day", "week", "month", "quarter", "year")

# These keys belonged to the retired semantic execution profile. They are
# not native structured-window aliases. Letting Dosi ignore them would silently
# execute the undecorated base aggregate, so every Dosi entry point fails closed.
LEGACY_WINDOW_KEYS = frozenset(
    {
        "grain_to_date",
        "window_aggregation",
        "offset_window",
        "period_over_period",
    }
)


def load_document(path: str | Path) -> dict[str, Any]:
    """Load one OSI YAML/JSON document."""

    return load_document_source(path)[0]


def load_document_source(path: str | Path) -> tuple[dict[str, Any], str]:
    """Read the exact source and its parsed model from a single file snapshot."""
    model_path = Path(path)
    # Keep CRLF intact so the engine and the artifact digest use the same snapshot.
    text = model_path.read_bytes().decode("utf-8")
    document = json.loads(text) if model_path.suffix.lower() == ".json" else load_osi_yaml(text)
    if not isinstance(document, dict):
        raise TypeError(f"OSI model {str(model_path)!r} must contain one object")
    return document, text


def iter_semantic_models(document: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Read the one model declared at an Ossie document's root."""
    if isinstance(document, dict) and "datasets" in document:
        yield document


def document_model_names(document: dict[str, Any]) -> list[str]:
    """Names carried by a flat model or a mapping's inline model."""
    if not isinstance(document, dict):
        return []
    ref = document.get("semantic_model_ref")
    if isinstance(ref, dict) and isinstance(ref.get("document"), dict):
        return document_model_names(ref["document"])
    name = str(document.get("name") or "").strip()
    if name and not any(key in document for key in ("ontology", "ontology_ref", "concept_mappings")):
        return [name]
    return []


def split_metric_name(name: str) -> tuple[str | None, str]:
    """Parse an external identifier only when its declaration is unavailable."""
    dataset, _, short = name.rpartition(".")
    return dataset or None, short


def iter_scoped_metrics(document: Any) -> Iterator[tuple[str | None, str, dict[str, Any], list[Any]]]:
    """Carry the declaring dataset explicitly because YAML aliases can share a metric list."""
    if not isinstance(document, dict):
        return

    def declarations(
        owner: dict[str, Any], dataset_name: str | None
    ) -> Iterator[tuple[str | None, str, dict[str, Any], list[Any]]]:
        items = owner.get("metrics")
        prefix = f"{dataset_name}." if dataset_name else ""
        if isinstance(items, list):
            for item in items:
                name = item.get("name") if isinstance(item, dict) else None
                if isinstance(name, str) and name.strip():
                    yield dataset_name, prefix + name.strip(), item, items

    yield from declarations(document, None)
    datasets = document.get("datasets")
    if isinstance(datasets, list):
        for dataset in datasets:
            name = dataset.get("name") if isinstance(dataset, dict) else None
            if isinstance(name, str) and name.strip():
                yield from declarations(dataset, name.strip())


def iter_metrics(document: Any) -> Iterator[tuple[str, dict[str, Any], list[Any]]]:
    """Yield full identifiers, declarations and their actual mutable owner lists."""
    for _, name, metric, items in iter_scoped_metrics(document):
        yield name, metric, items


_NESTED_EXECUTION_KEYS = {"derive", "window", "lod", "fill_nulls_with", "time_dimension", "filter", "params"}


def validate_declarations(model: dict, previous: Any = None) -> None:
    """Permit unchanged legacy declarations only at their original scope."""
    old = previous if isinstance(previous, dict) else {}
    if not isinstance(model.get("datasets", []), list):
        raise ValueError("datasets must be a list")
    prior_datasets = {
        d["name"]: d
        for d in (old["datasets"] if isinstance(old.get("datasets"), list) else [])
        if isinstance(d, dict) and isinstance(d.get("name"), str)
    }
    for dataset in model.get("datasets") or []:
        if not isinstance(dataset, dict):
            continue
        name = str(dataset.get("name") or "")
        if "." in name and prior_datasets.get(name) != dataset:
            raise ValueError(f"Dataset declaration {name!r} cannot contain a dot ('.').")
    prior = {(owner, name): metric for owner, name, metric, _ in iter_scoped_metrics(old)}
    for owner, name, metric, _ in iter_scoped_metrics(model):
        if "." in metric["name"] and prior.get((owner, name)) != metric:
            raise ValueError(
                f"Metric declaration {name!r} cannot contain a dot ('.'). Pass a short name and dataset separately."
            )
        if owner is not None:
            keys = _NESTED_EXECUTION_KEYS.intersection(metric)
            for payload in _datus_payloads(metric):
                keys.update(_NESTED_EXECUTION_KEYS.intersection(payload))
            if keys:
                raise ValueError(
                    f"{name}: unsupported dataset-scoped execution extensions: {', '.join(sorted(keys))}. Use an explicit expression."
                )


def iter_named_nodes(
    document: dict[str, Any],
) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """Yield ``(carrier, display_name, node)`` for DATUS extension carriers."""

    for model in iter_semantic_models(document):
        model_name = str(model.get("name") or "<unnamed-model>")
        yield "semantic_model", model_name, model
        for dataset in model.get("datasets") or []:
            if not isinstance(dataset, dict):
                continue
            dataset_name = str(dataset.get("name") or "<unnamed-dataset>")
            yield "dataset", dataset_name, dataset
            for field in dataset.get("fields") or []:
                if isinstance(field, dict):
                    field_name = str(field.get("name") or "<unnamed-field>")
                    yield "field", f"{dataset_name}.{field_name}", field
        for relationship in model.get("relationships") or []:
            if isinstance(relationship, dict):
                yield (
                    "relationship",
                    str(relationship.get("name") or "<unnamed-relationship>"),
                    relationship,
                )
        for name, metric, _ in iter_metrics(model):
            yield "metric", name, metric


def decode_extension_data(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return dict(decoded) if isinstance(decoded, dict) else {}
    return {}


def _datus_payloads(node: dict[str, Any]) -> Iterator[dict[str, Any]]:
    extensions = extension_entries(node) or []
    if isinstance(extensions, dict):
        extensions = [extensions]
    for extension in extensions:
        if not isinstance(extension, dict):
            continue
        if str(extension.get("vendor_name") or "").strip().upper() != DATUS_VENDOR:
            continue
        yield decode_extension_data(extension.get("data"))


def datus_payload(node: dict[str, Any]) -> dict[str, Any]:
    """Return the first DATUS payload, matching the native engine."""
    return next(_datus_payloads(node), {})


def metric_payloads(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for carrier, name, node in iter_named_nodes(document):
        if carrier == "metric" and name and name != "<unnamed-metric>":
            result[name] = datus_payload(node)
    return result


def legacy_window_findings(document: dict[str, Any]) -> list[dict[str, Any]]:
    """Return legacy execution hints that are unsafe under native Dosi."""

    findings: list[dict[str, Any]] = []
    for carrier, name, node in iter_named_nodes(document):
        if carrier != "metric":
            continue
        payload = datus_payload(node)
        keys = sorted(LEGACY_WINDOW_KEYS.intersection(payload))
        if isinstance(payload.get("window"), str):
            keys = sorted({*keys, "window"})
        if keys:
            findings.append({"carrier": carrier, "name": name, "keys": keys})
    return findings


def legacy_window_error(findings: list[dict[str, Any]]) -> str:
    details = "; ".join(f"metric {finding['name']!r}: {', '.join(finding['keys'])}" for finding in findings)
    return (
        "legacy Python-OSI window hints are not executable by native Dosi "
        f"({details}). Replace them with native structured window definitions."
    )


def queryable_grains(native_grain: Any) -> list[str]:
    """Return grains at or above a stored/native grain."""

    normalized = str(native_grain or "").strip().lower()
    if not normalized:
        return list(TIME_GRAINS)
    if normalized not in TIME_GRAINS:
        return list(TIME_GRAINS)
    return list(TIME_GRAINS[TIME_GRAINS.index(normalized) :])


def validation_diagnostics(
    payload: dict[str, Any], seen_hints: set[tuple[str, str]]
) -> Iterator[tuple[str | None, str, str, str, str | None]]:
    """Yield severity, location, group, display text and the first occurrence of each repair hint."""

    for key, default_group in (("issues", "issue"), ("compile_errors", "compile_error")):
        for issue in payload.get(key) or []:
            if not isinstance(issue, dict):
                yield "error", "", default_group, str(issue), None
                continue
            code = issue.get("code")
            group = code or default_group
            message = issue.get("message", "")
            detail = f"{code}: {message}" if code else message
            severity = "error" if key == "compile_errors" else issue.get("severity")
            hint = issue.get("hint") if key == "compile_errors" else None
            if hint and (group, hint) in seen_hints:
                hint = None
            elif hint:
                seen_hints.add((group, hint))
            yield severity, issue.get("location") or "", group, detail, hint


def validation_messages(payload: dict[str, Any]) -> list[str]:
    """Group blocking diagnostics by code and summarize batches before their details."""
    groups: dict[str, list[str]] = {}
    for severity, location, group, message, hint in validation_diagnostics(payload, set()):
        if severity == "error":
            prefix = f"{location}: " if location else ""
            if hint:
                message = f"{message} | {hint}"
            groups.setdefault(group, []).append(f"{prefix}{message}")
    messages = [message for group in groups.values() for message in group]
    if len(messages) > 1:
        counts = ", ".join(f"{code} ({len(group)})" for code, group in groups.items())
        messages.insert(0, f"{len(messages)} validation errors: {counts}")
    return messages
