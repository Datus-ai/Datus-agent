# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Minimal OSI-core document reader for Knowledge Base publication.

Execution validation remains the active semantic engine's responsibility. This
module intentionally uses lightweight read-only dataclass projections to turn
already-authored OSI YAML into the small object view consumed by
``GenerationTools`` when it writes semantic and metric records to storage.
"""

from __future__ import annotations

import json
import re
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from datus.tools.semantic_tools.dosi.model import DATUS_VENDOR, datus_payload, iter_semantic_models
from datus.tools.semantic_tools.metric_identity import validate_metric_uid, validate_unique_metric_uids
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.ossie_format import EXTENSIONS, LEGACY_EXTENSIONS, dialect_entries, extension_entries

_TEMPORAL_DATATYPES = frozenset({"Date", "Time", "DateTime", "DateTimeTz"})


@dataclass
class OsiSource:
    table: str | None = None
    query: str | None = None


@dataclass
class OsiDimension:
    name: str
    expr: str
    type: str = "categorical"
    is_dimension: bool = False
    granularity: str | None = None
    description: str = ""
    ai_context: Any = None
    display_name: str = ""


@dataclass
class OsiDataset:
    name: str
    source: OsiSource
    primary_key: list[str] = field(default_factory=list)
    time_dimension: OsiDimension | None = None
    dimensions: list[OsiDimension] = field(default_factory=list)
    fields: list[OsiDimension] = field(default_factory=list)
    description: str = ""
    ai_context: Any = None
    custom_extensions: list[dict[str, Any]] = field(default_factory=list)
    # Appended rather than grouped with primary_key: inserting a field would
    # shift every positional argument after it. Each entry is one key, which
    # may span several columns.
    unique_keys: list[list[str]] = field(default_factory=list)
    display_name: str = ""


@dataclass
class OsiRelationship:
    name: str
    from_dataset: str
    to_dataset: str
    from_columns: list[str]
    to_columns: list[str]
    type: str = "many_to_one"
    join_type: str | None = None
    ai_context: Any = None


@dataclass
class OsiMetricInput:
    name: str
    alias: str | None = None


@dataclass
class OsiMetric:
    name: str
    description: str = ""
    expression: str | None = None
    dataset: str | None = None
    datasets: list[str] = field(default_factory=list)
    subject_path: list[str] | None = None
    kind: str | None = None
    measures: list[str] = field(default_factory=list)
    inputs: list[str | OsiMetricInput] = field(default_factory=list)
    numerator: str | None = None
    denominator: str | None = None
    window: Any = None
    time_dimension: str | None = None
    unit: str | None = None
    format: str | None = None
    ai_context: Any = None
    uid: str = ""
    is_hidden: bool = False
    display_name: str = ""


@dataclass
class OsiDocument:
    name: str
    datasets: list[OsiDataset]
    relationships: list[OsiRelationship]
    metrics: list[OsiMetric]


def normalize_display_name(value: Any) -> str:
    """Use the same single-line label in stored rows, catalog text and exact lookups."""
    return " ".join(value.split()) if isinstance(value, str) else ""


class _OsiSafeLoader(yaml.SafeLoader):
    _collections = {"model": ("metrics", "datasets"), "datasets": ("fields", EXTENSIONS, LEGACY_EXTENSIONS)}

    def construct_document(self, node: yaml.Node) -> Any:
        # The document is composed but SafeLoader has not converted scalars yet.
        return super().construct_document(self._preserve_labels(node, "model"))

    def _preserve_labels(self, node: yaml.Node, section: str) -> yaml.Node:
        if not isinstance(node, yaml.MappingNode):
            return node

        # Aliases share nodes. Copy each container on the semantic path so
        # references in free-form metadata retain their original YAML types.
        result = copy(node)
        result.value = node.value.copy()
        self.flatten_mapping(result)
        if section in (EXTENSIONS, LEGACY_EXTENSIONS):
            vendor = next((v for k, v in reversed(result.value) if k.value == "vendor_name"), None)
            if not isinstance(vendor, yaml.ScalarNode) or vendor.value.upper() != DATUS_VENDOR:
                return node

        for index, (key, value) in enumerate(result.value):
            if key.value in self._collections.get(section, ()) and isinstance(value, yaml.SequenceNode):
                sequence = copy(value)
                sequence.value = [self._preserve_labels(item, key.value) for item in value.value]
                result.value[index] = (key, sequence)
            elif section in (EXTENSIONS, LEGACY_EXTENSIONS) and key.value == "data":
                result.value[index] = (key, self._preserve_labels(value, "data"))
            elif section in ("metrics", "fields", "data") and key.value == "display_name":
                if isinstance(value, yaml.ScalarNode) and value.tag != "tag:yaml.org,2002:null":
                    result.value[index] = (key, yaml.ScalarNode("tag:yaml.org,2002:str", value.value))
        return result


def _load_osi_yaml(path: Path, *, multiple: bool = False) -> Any:
    """Preserve the caller's single-document or publication-stream boundary."""
    with path.open(encoding="utf-8") as handle:
        if multiple:
            return list(yaml.load_all(handle, Loader=_OsiSafeLoader))
        return yaml.load(handle, Loader=_OsiSafeLoader)


def _extension_payload(node: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    extensions = extension_entries(node) or []
    if isinstance(extensions, dict):
        extensions = [extensions]
    for extension in extensions:
        if not isinstance(extension, dict):
            continue
        if str(extension.get("vendor_name") or "").strip().upper() != "DATUS":
            continue
        data = extension.get("data")
        if isinstance(data, dict):
            payload.update(data)
        elif isinstance(data, str) and data.strip():
            try:
                decoded = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(decoded, dict):
                payload.update(decoded)
    return payload


def _expression(node: dict[str, Any]) -> str | None:
    expression = node.get("expression")
    if isinstance(expression, str):
        return expression
    if not isinstance(expression, dict):
        return None
    dialects = dialect_entries(expression)
    if isinstance(expression.get("sql"), str):
        return expression["sql"]
    for preferred in ("OSSIE_SQL_2026", "ANSI_SQL"):
        for item in dialects:
            if str(item.get("dialect") or "").upper() == preferred and isinstance(item.get("expression"), str):
                return item["expression"]
    for item in dialects:
        if isinstance(item.get("expression"), str):
            return item["expression"]
    return None


def _names(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if str(item)]
    return []


def _source(value: Any, source_type: Any = None) -> OsiSource:
    authored_type = str(source_type or "").strip().lower()
    if isinstance(value, dict):
        query = str(value.get("query") or "").strip()
        table = str(value.get("table") or "").strip()
        if authored_type == "table":
            return OsiSource(table=table or query)
        if authored_type == "query" or query:
            return OsiSource(query=query or table)
        return OsiSource(table=table)

    text = str(value or "").strip()
    if authored_type == "table":
        return OsiSource(table=text)
    if authored_type == "query" or re.match(r"^(?:select|with)\s", text, flags=re.IGNORECASE) or text.startswith("("):
        return OsiSource(query=text)
    return OsiSource(table=text)


def _dimension(field_node: dict[str, Any]) -> OsiDimension:
    payload = _extension_payload(field_node)
    dimension_node = field_node.get("dimension")
    dimension = dimension_node if isinstance(dimension_node, dict) else {}
    explicit_is_time = dimension.get("is_time")
    is_time = (
        explicit_is_time if isinstance(explicit_is_time, bool) else field_node.get("datatype") in _TEMPORAL_DATATYPES
    )
    # Ossie gives temporal datatypes a time-dimension role even without an
    # explicit dimension block. An explicit false keeps the field available
    # as an ordinary dimension when a dimension block is present.
    is_dimension = isinstance(dimension_node, dict) or is_time
    name = str(field_node.get("name") or "")
    return OsiDimension(
        name=name,
        expr=_expression(field_node) or name,
        type="time" if is_time else str(payload.get("type") or "categorical"),
        is_dimension=is_dimension,
        granularity=str(payload.get("time_granularity") or payload.get("granularity") or "") or None,
        description=str(field_node.get("description") or ""),
        ai_context=field_node.get("ai_context"),
        display_name=normalize_display_name(field_node.get("display_name")),
    )


def _unique_keys(value: Any) -> list[list[str]]:
    """Normalize `unique_keys` to a list of column groups.

    A key may span several columns, and a single-column key is often written
    unwrapped, so both `[["a", "b"], ["c"]]` and `["c"]` have to round-trip.
    """
    if not isinstance(value, list):
        return []
    keys: list[list[str]] = []
    for entry in value:
        raw = entry if isinstance(entry, list) else [entry]
        # Only strings name a column. Coercing anything else would persist a
        # key like ["None"] that resolves to no column at all.
        columns = [item.strip() for item in raw if isinstance(item, str) and item.strip()]
        if columns:
            keys.append(columns)
    return keys


def _dataset(node: dict[str, Any]) -> OsiDataset:
    payload = _extension_payload(node)
    fields = [item for item in node.get("fields") or [] if isinstance(item, dict) and item.get("name")]
    field_views = [_dimension(field_node) for field_node in fields]
    time_fields = [field for field in field_views if field.type == "time"]
    explicit_time = payload.get("time_dimension")
    if isinstance(explicit_time, dict):
        explicit_time = explicit_time.get("name")
    primary_time_name = str(explicit_time or "").rsplit(".", 1)[-1]
    if not primary_time_name and len(time_fields) == 1:
        primary_time_name = time_fields[0].name

    primary_time: OsiDimension | None = None
    dimensions: list[OsiDimension] = []
    primary_keys = _names(node.get("primary_key"))
    unique_keys = _unique_keys(node.get("unique_keys"))
    for dimension in field_views:
        if dimension.name == primary_time_name:
            dimension.is_dimension = True
            dimension.type = "time"
            primary_time = dimension
        if dimension.is_dimension and dimension.name != primary_time_name and dimension.name not in primary_keys:
            dimensions.append(dimension)

    return OsiDataset(
        name=str(node.get("name") or ""),
        source=_source(node.get("source"), payload.get("source_type")),
        primary_key=primary_keys,
        display_name=normalize_display_name(datus_payload(node).get("display_name")),
        unique_keys=unique_keys,
        time_dimension=primary_time,
        dimensions=dimensions,
        fields=field_views,
        description=str(node.get("description") or ""),
        ai_context=node.get("ai_context"),
        custom_extensions=[item for item in extension_entries(node) or [] if isinstance(item, dict)],
    )


def _relationship(node: dict[str, Any]) -> OsiRelationship:
    payload = _extension_payload(node)
    return OsiRelationship(
        name=str(node.get("name") or ""),
        from_dataset=str(node.get("from") or ""),
        to_dataset=str(node.get("to") or ""),
        from_columns=_names(node.get("from_columns")),
        to_columns=_names(node.get("to_columns")),
        type=str(payload.get("type") or "many_to_one"),
        join_type=str(payload.get("join_type") or "") or None,
        ai_context=node.get("ai_context"),
    )


def _metric(node: dict[str, Any], dataset_names: list[str]) -> OsiMetric:
    payload = _extension_payload(node)
    expression = _expression(node)
    datasets = _names(payload.get("datasets"))
    dataset = str(payload.get("dataset") or "") or None
    if dataset:
        datasets = [dataset]
    elif not datasets and expression:
        datasets = [
            name for name in dataset_names if re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\.", expression)
        ]
    kind = str(payload.get("metric_kind") or payload.get("metric_type") or "") or None
    if not datasets and len(dataset_names) == 1 and str(kind or "").lower() != "derived":
        datasets = list(dataset_names)
    if dataset is None and len(datasets) == 1:
        dataset = datasets[0]

    inputs: list[str | OsiMetricInput] = []
    for item in payload.get("inputs") or []:
        if isinstance(item, str):
            inputs.append(item)
        elif isinstance(item, dict) and item.get("name"):
            inputs.append(
                OsiMetricInput(
                    name=str(item["name"]),
                    alias=str(item.get("alias") or "") or None,
                )
            )

    subject_path = payload.get("subject_path")
    return OsiMetric(
        name=str(node.get("name") or ""),
        description=str(node.get("description") or ""),
        expression=expression,
        dataset=dataset,
        datasets=datasets,
        subject_path=_names(subject_path) if subject_path is not None else None,
        kind=kind,
        measures=_names(payload.get("measures")),
        inputs=inputs,
        numerator=str(payload.get("numerator") or "") or None,
        denominator=str(payload.get("denominator") or "") or None,
        window=payload.get("window"),
        time_dimension=str(payload.get("time_dimension") or "") or None,
        unit=str(payload.get("unit") or "") or None,
        format=str(payload.get("format") or "") or None,
        ai_context=node.get("ai_context"),
        is_hidden=bool((node.get("extended_metadata") or {}).get("hidden")),
        uid=payload.get("uid", ""),
        display_name=normalize_display_name(node.get("display_name")),
    )


def load_osi_document(path: str, semantic_model_name: str) -> OsiDocument:
    """Read one named OSI core model from one exact publication artifact."""

    model_file = Path(path)
    if not model_file.is_file():
        raise DatusException(
            ErrorCode.TOOL_INVALID_INPUT,
            message=f"OSI publication artifact is not a file: {path!r}",
        )

    from datus.tools.semantic_tools.dosi.files import file_engine

    file_engine(model_file, allow_invalid=True)
    matches: list[dict[str, Any]] = []
    available: set[str] = set()
    try:
        documents = _load_osi_yaml(model_file, multiple=True)
    except (OSError, yaml.YAMLError) as exc:
        raise DatusException(
            ErrorCode.TOOL_INVALID_INPUT,
            message=f"cannot read OSI model {str(model_file)!r}: {exc}",
        ) from exc
    for document in documents:
        if not isinstance(document, dict):
            continue
        for model in iter_semantic_models(document):
            name = str(model.get("name") or "")
            if name:
                available.add(name)
            if name == semantic_model_name:
                matches.append(model)

    if not matches:
        choices = ", ".join(sorted(available)) or "<none>"
        raise DatusException(
            ErrorCode.TOOL_INVALID_INPUT,
            message=f"semantic model {semantic_model_name!r} was not found in {path!r}; available: {choices}",
        )
    if len(matches) != 1:
        raise DatusException(
            ErrorCode.TOOL_INVALID_INPUT,
            message=(
                f"semantic model {semantic_model_name!r} is declared {len(matches)} times "
                f"in publication artifact {path!r}"
            ),
        )

    document = _parse_osi_metadata(matches[0])
    for metric in document.metrics:
        metric.uid = validate_metric_uid(metric.uid, metric.name)
    validate_unique_metric_uids((metric.name, metric.uid) for metric in document.metrics)
    return document


def _parse_osi_metadata(model: dict[str, Any]) -> OsiDocument:
    """Project one OSI model without enforcing publication-time UID constraints."""
    datasets_raw = [item for item in model.get("datasets") or [] if isinstance(item, dict)]
    relationships_raw = [item for item in model.get("relationships") or [] if isinstance(item, dict)]
    metrics_raw = [item for item in model.get("metrics") or [] if isinstance(item, dict)]
    dataset_names = [str(item.get("name") or "") for item in datasets_raw]
    metrics = [_metric(item, dataset_names) for item in metrics_raw]
    return OsiDocument(
        name=str(model.get("name") or ""),
        datasets=[_dataset(item) for item in datasets_raw],
        relationships=[_relationship(item) for item in relationships_raw],
        metrics=metrics,
    )
