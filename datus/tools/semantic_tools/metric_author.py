# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""File-level metric authoring over OSI model documents.

``MetricAuthor`` reads/mutates a single metric *in place* inside its owning
model or dataset ``metrics`` list, preserving the rest of the document (datasets,
relationships, sibling metrics) and DATUS ``nonportable_extensions``. It operates on
the raw core-schema dicts — not any compiled IR — so round-trips keep
OSI-native fields (``expression.dialects``, ``ai_context``) intact.

Agent uses this only for Explorer metric editing. ``DosiMetricAuthor`` supplies
native document validation after a mutation. This editor is not an LLM tool.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

from datus.storage.semantic_model.artifact_file import atomic_write_text, semantic_artifact_lock
from datus.utils.ossie_format import (
    CURRENT_VERSION,
    EXTENSIONS,
    extension_entries,
    load_osi_metric_yaml,
    load_osi_yaml,
    upgrade_document,
    upgrade_extensions,
)

from .authoring import MetricMutationResult, MetricSource
from .dosi.model import iter_metrics, iter_semantic_models, split_metric_name, validate_declarations
from .exceptions import SemanticCoreException
from .metric_identity import prepare_metric_uids, validate_metric_uids
from .models import ValidationIssue, ValidationResult

# OSI-format constants (the on-disk authoring format these helpers operate on).
DATUS_VENDOR = "DATUS"
DEFAULT_SCHEMA_VERSION = CURRENT_VERSION

# MetricSource / MetricMutationResult carry this as their ``format``.
FORMAT = "osi"


class MetricAuthoringError(SemanticCoreException):
    """Raised for structural authoring failures (metric not found, name
    mismatch, unresolvable target, invalid source, ...)."""


@dataclass
class _MetricLocation:
    file_path: str
    docs: List[Any]  # every YAML document in the file
    doc_index: int
    model_index: int  # index in iter_semantic_models(docs[doc_index])
    owner: list[Any]
    metric_index: int

    @property
    def model(self) -> Dict[str, Any]:
        return _core_model(self.docs[self.doc_index], self.model_index)

    @property
    def node(self) -> Dict[str, Any]:
        return self.owner[self.metric_index]


def _model_files(root: str) -> List[str]:
    # A file root pins authoring to exactly that model file; a directory root
    # scans it recursively for OSI YAML and JSON.
    if os.path.isfile(root):
        return [root]
    return sorted(
        glob.glob(os.path.join(root, "**", "*.yaml"), recursive=True)
        + glob.glob(os.path.join(root, "**", "*.yml"), recursive=True)
        + glob.glob(os.path.join(root, "**", "*.json"), recursive=True)
    )


class _DocumentSnapshot(list):
    """Parsed documents together with the bytes that must still exist at commit."""

    def __init__(self, documents, source: bytes):
        super().__init__(documents)
        self.source = source


def _read_docs(file_path: str) -> _DocumentSnapshot:
    source = Path(file_path).read_bytes()
    text = source.decode("utf-8")
    docs = [json.loads(text)] if file_path.lower().endswith(".json") else load_osi_yaml(text, multiple=True)
    for doc in docs:
        upgrade_document(doc)
    return _DocumentSnapshot(docs, source)


def _iter_core_models(docs: List[Any]):
    """Yield (doc_index, model_index, model_dict) for every core semantic model."""
    for doc_index, doc in enumerate(docs):
        if not isinstance(doc, dict):
            continue
        for model_index, model in enumerate(iter_semantic_models(doc)):
            yield doc_index, model_index, model


def _core_model(doc: Dict[str, Any], model_index: int) -> Dict[str, Any]:
    """Resolve the authored model without changing its document envelope."""
    return list(iter_semantic_models(doc))[model_index]


def _dump_yaml(obj: Any) -> str:
    return yaml.safe_dump(obj, sort_keys=False, allow_unicode=True, default_flow_style=False)


def _datus_hints(node: Dict[str, Any]) -> Dict[str, Any]:
    """Merge every DATUS ``nonportable_extensions`` payload on ``node`` into one dict."""
    merged: Dict[str, Any] = {}
    for ext in extension_entries(node) or []:
        if not isinstance(ext, dict) or str(ext.get("vendor_name", "")).upper() != DATUS_VENDOR:
            continue
        raw = ext.get("data")
        if isinstance(raw, dict):
            merged.update(raw)
        elif isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                merged.update(parsed)
    return merged


def _set_datus_hints(node: Dict[str, Any], updates: Dict[str, Any]) -> None:
    """Write ``updates`` into node's DATUS custom extension, preserving other vendor entries."""
    extensions = node.setdefault(EXTENSIONS, [])
    for ext in extensions:
        if isinstance(ext, dict) and str(ext.get("vendor_name", "")).upper() == DATUS_VENDOR:
            ext["data"] = {**ext["data"], **updates}
            return
    extensions.append(
        {
            "vendor_name": DATUS_VENDOR,
            "data": dict(updates),
        }
    )


def json_clone(value: Any) -> Any:
    """Deep-copy plain YAML/JSON data without importing copy for every call site."""
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def default_validate_document(doc: Dict[str, Any]) -> None:
    """Lightweight structural check of a full OSI core document; raises on error.

    Dosi injects its full document validator. This structural check keeps
    ``MetricAuthor`` usable on its own.
    """
    models = list(iter_semantic_models(doc))
    if not models:
        raise MetricAuthoringError("document must contain a semantic model")
    for model in models:
        if not isinstance(model.get("datasets"), list):
            raise MetricAuthoringError("datasets must be a list")
        for owner in [model, *model["datasets"]]:
            if not isinstance(owner, dict) or not isinstance(owner.get("metrics", []), list):
                raise MetricAuthoringError("metrics must be a list of metric objects")
            for metric in owner.get("metrics", []):
                if (
                    not isinstance(metric, dict)
                    or not isinstance(metric.get("name"), str)
                    or not metric["name"].strip()
                ):
                    raise MetricAuthoringError("each metric must be a mapping with a non-empty 'name'")


def _atomic_write(file_path: str, docs: List[Any]) -> None:
    if file_path.lower().endswith(".json"):
        if len(docs) != 1:
            raise MetricAuthoringError("JSON model files must contain exactly one document")
        payload = json.dumps(docs[0], ensure_ascii=False, indent=2) + "\n"
    else:
        payload = yaml.safe_dump_all(docs, sort_keys=False, allow_unicode=True, default_flow_style=False)
    path = Path(file_path).resolve()
    with semantic_artifact_lock(path):
        if path.read_bytes() != docs.source:
            raise MetricAuthoringError("Model changed during editing; read the current metric and retry.")
        atomic_write_text(path, payload)


class MetricAuthor:
    """Read/write/delete/validate a single metric in its OSI source file.

    Mutations use the native loader's file lock and reject a changed source
    snapshot, so concurrent edits cannot silently overwrite each other.

    Args:
        semantic_models_path: a directory scanned for OSI model YAML/JSON files, or a
            single model file to pin authoring to (siblings are never touched).
        validate_document: optional ``(doc_dict) -> None`` that raises on an
            invalid full document; defaults to :func:`default_validate_document`.
        schema_version: ``version`` stamped on the synthetic document built for
            :meth:`validate` when a metric has no resolvable model context.
        error_cls: exception type raised for structural failures.
    """

    def __init__(
        self,
        semantic_models_path: str,
        *,
        validate_document: Optional[Callable[[Dict[str, Any]], None]] = None,
        schema_version: str = DEFAULT_SCHEMA_VERSION,
        error_cls: type[Exception] = MetricAuthoringError,
        load_model: Optional[Callable[[str], Any]] = None,
    ):
        self._load_model = load_model
        self._root = semantic_models_path
        self._validate_document = validate_document or default_validate_document
        self._schema_version = schema_version
        self._error_cls = error_cls

    def _read_docs(self, path: str) -> List[Any]:
        if self._load_model is not None:
            self._load_model(path)
        else:
            from datus.tools.semantic_tools.dosi.files import file_engine

            file_engine(path, allow_invalid=True)
        return _read_docs(path)

    # ---- location -------------------------------------------------------

    def _require_root(self) -> str:
        if not self._root or not (os.path.isdir(self._root) or os.path.isfile(self._root)):
            raise self._error_cls(f"semantic_models_path is not a directory or file: {self._root}")
        return self._root

    def _locate(self, metric_name: str) -> Optional[_MetricLocation]:
        for file_path in _model_files(self._require_root()):
            try:
                docs = self._read_docs(file_path)
            except (yaml.YAMLError, json.JSONDecodeError):
                continue
            for doc_index, model_index, model in _iter_core_models(docs):
                for name, metric, owner in iter_metrics(model):
                    if name == metric_name:
                        return _MetricLocation(file_path, docs, doc_index, model_index, owner, owner.index(metric))
        return None

    def _model_owning_dataset(self, dataset: Optional[str]) -> Optional[Tuple[str, List[Any], int, int]]:
        """Find (file_path, docs, doc_index, model_index) whose model declares ``dataset``."""
        if not dataset:
            return None
        found = None
        for file_path in _model_files(self._require_root()):
            try:
                docs = self._read_docs(file_path)
            except (yaml.YAMLError, json.JSONDecodeError):
                continue
            for doc_index, model_index, model in _iter_core_models(docs):
                for ds in model.get("datasets") or []:
                    if isinstance(ds, dict) and ds.get("name") == dataset:
                        if found is not None:
                            raise self._error_cls(f"Ambiguous dataset {dataset!r}: multiple owners.")
                        found = file_path, docs, doc_index, model_index
        return found

    def _sole_model(self) -> Optional[Tuple[str, List[Any], int, int]]:
        found: List[Tuple[str, List[Any], int, int]] = []
        for file_path in _model_files(self._require_root()):
            try:
                docs = self._read_docs(file_path)
            except (yaml.YAMLError, json.JSONDecodeError):
                continue
            for doc_index, model_index, _model in _iter_core_models(docs):
                found.append((file_path, docs, doc_index, model_index))
                if len(found) > 1:
                    return None
        return found[0] if len(found) == 1 else None

    # ---- read -----------------------------------------------------------

    def read(self, metric_name: str) -> MetricSource:
        loc = self._locate(metric_name)
        if loc is None:
            raise self._error_cls(f"Metric `{metric_name}` was not found in {self._root}.")
        return MetricSource(
            name=metric_name,
            format=FORMAT,
            text=_dump_yaml(loc.node),
            semantic_model=str(loc.model.get("name") or "") or None,
            file_path=loc.file_path,
        )

    # ---- write ----------------------------------------------------------

    def _parse_node(self, source: str) -> Dict[str, Any]:
        try:
            node = load_osi_metric_yaml(source)
        except yaml.YAMLError as exc:
            raise self._error_cls(f"Invalid YAML: {exc}") from exc
        if not isinstance(node, dict) or not node.get("name"):
            raise self._error_cls("Metric source must be a mapping with a `name` field.")
        try:
            upgrade_extensions(node)
        except ValueError as exc:
            raise self._error_cls(str(exc)) from exc
        return node

    def _candidate(
        self, name: str, node: dict, existing: _MetricLocation | None, *, preview: bool = False, restore: bool = False
    ) -> tuple[str, List[Any], int, int]:
        """Stage the same owner-aware mutation for previews and writes."""
        if existing:
            file_path, docs, doc_index, model_index = (
                existing.file_path,
                existing.docs,
                existing.doc_index,
                existing.model_index,
            )
            model = existing.model
            short = existing.node["name"]
            owner = existing.owner
        else:
            dataset, short = split_metric_name(name)
            declared = node.get("name")
            if restore and isinstance(declared, str) and "." in declared:
                # A deleted legacy declaration can itself contain dots, even at the model root.
                if name == declared:
                    dataset, short = None, declared
                elif name.endswith("." + declared):
                    dataset, short = name.removesuffix("." + declared), declared
            target = self._model_owning_dataset(dataset or _datus_hints(node).get("dataset"))
            if dataset and not target:
                raise self._error_cls(f"Dataset {dataset!r} does not exist.")
            target = target or self._sole_model()
            if target:
                file_path, docs, doc_index, model_index = target
                model = _core_model(docs[doc_index], model_index)
            elif preview:
                model = {"version": self._schema_version, "name": "authoring_preview", "datasets": []}
                file_path, docs, doc_index, model_index = "", [model], 0, 0
            else:
                raise self._error_cls(
                    "Cannot resolve a target semantic model for the new metric. Set the metric's DATUS `dataset` or ensure exactly one semantic model exists."
                )
            parent = (
                next(ds for ds in model["datasets"] if isinstance(ds, dict) and ds.get("name") == dataset)
                if dataset
                else model
            )
            owner = parent.setdefault("metrics", [])
            if not isinstance(owner, list):
                raise self._error_cls("metrics must be a list of metric objects")
        if not isinstance(short, str) or node["name"] != short or ("." in short and not restore):
            raise self._error_cls(
                f"Metric name in source (`{node['name']}`) does not match the short name of `{name}`."
            )
        prior = json_clone(model)
        try:
            if existing:
                owner[existing.metric_index] = node
                prepare_metric_uids(model, prior)
            else:
                owner.append(node)
                if restore:
                    # Rollback reinstates an existing declaration at its original scope.
                    prior = model
            validate_declarations(model, prior)
            validate_metric_uids(model)
        except ValueError as exc:
            raise self._error_cls(str(exc)) from exc
        self._validate_document(docs[doc_index])
        return file_path, docs, doc_index, model_index

    def write(
        self,
        metric_name: str,
        source: str,
        *,
        subject_path: Optional[List[str]] = None,
        create: bool = False,
        restore: bool = False,
    ) -> MetricMutationResult:
        node = self._parse_node(source)
        if subject_path is not None:
            _set_datus_hints(node, {"subject_path": list(subject_path)})

        existing = self._locate(metric_name)
        if create and existing is not None:
            raise self._error_cls(f"Metric `{metric_name}` already exists at {existing.file_path}.")
        if not create and existing is None:
            raise self._error_cls(f"Metric `{metric_name}` does not exist; use create=True.")

        file_path, docs, doc_index, model_index = self._candidate(metric_name, node, existing, restore=restore)
        _atomic_write(file_path, docs)
        return MetricMutationResult(
            name=metric_name,
            format=FORMAT,
            file_path=file_path,
            semantic_model=str(_core_model(docs[doc_index], model_index).get("name") or "") or None,
            created=create,
            affected_paths=[file_path],
        )

    # ---- delete ---------------------------------------------------------

    def delete(self, metric_name: str) -> MetricMutationResult:
        loc = self._locate(metric_name)
        if loc is None:
            raise self._error_cls(f"Metric `{metric_name}` was not found in {self._root}.")
        model_name = str(loc.model.get("name") or "") or None
        del loc.owner[loc.metric_index]
        self._validate_document(loc.docs[loc.doc_index])
        _atomic_write(loc.file_path, loc.docs)
        return MetricMutationResult(
            name=metric_name,
            format=FORMAT,
            file_path=loc.file_path,
            semantic_model=model_name,
            deleted=True,
            affected_paths=[loc.file_path],
        )

    # ---- validate -------------------------------------------------------

    def validate(self, source: str, *, metric_name: Optional[str] = None) -> ValidationResult:
        try:
            node = self._parse_node(source)
            name = metric_name or str(node.get("name"))
            if not metric_name and "." in name:
                raise self._error_cls("Use a short metric declaration name without dots.")
            self._candidate(name, node, self._locate(name), preview=True)
        except Exception as exc:  # noqa: BLE001 - surface any validation failure to the caller
            return ValidationResult(
                valid=False,
                issues=[ValidationIssue(severity="error", message=str(exc))],
            )
        return ValidationResult(valid=True, issues=[])
