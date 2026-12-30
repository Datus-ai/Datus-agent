# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Dosi semantic authoring and Agent API helpers."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import weakref
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional

import yaml

from datus.utils.ossie_format import LEGACY_VERSION, upgrade_document

_SEMANTIC_AUTHORING_LOCKS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_DATUS_EXTENSION_VERSION_TOKEN = "<datus_extension_version>"


def semantic_authoring_unavailable_message(agent_config: Any = None) -> str:
    """Return guidance for KB-only edits that cannot preserve Dosi YAML."""
    return "Use semantic_modeling to edit the Dosi source model."


def _normalize_model_name(value: Any) -> str:
    text = str(value or "").strip()
    text = re.sub(r"[^0-9A-Za-z_]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_").lower()
    return text


def _osi_semantic_model_dir(agent_config: Any = None) -> Optional[Path]:
    """Return the active datasource's semantic-model directory when resolvable."""
    if agent_config is None:
        return None

    datasource = str(getattr(agent_config, "current_datasource", "") or "default").strip() or "default"
    path_manager = getattr(agent_config, "path_manager", None)
    semantic_model_path = getattr(path_manager, "semantic_model_path", None)
    if callable(semantic_model_path):
        try:
            return Path(semantic_model_path(datasource)).expanduser()
        except Exception:
            pass

    project_root = getattr(agent_config, "project_root", None)
    if not isinstance(project_root, (str, Path)):
        project_root = getattr(path_manager, "project_root", None)
    if project_root:
        return Path(str(project_root)).expanduser() / "subject" / "semantic_models" / datasource
    return None


def osi_semantic_model_directory(agent_config: Any = None) -> Optional[Path]:
    """Return the active datasource's semantic-model directory."""
    return _osi_semantic_model_dir(agent_config)


def _ontology_dir(agent_config: Any = None) -> Optional[Path]:
    """Return the project's ontology directory when resolvable."""
    ontology_dir = getattr(getattr(agent_config, "path_manager", None), "ontology_dir", None)
    if ontology_dir is None:
        return None
    try:
        return Path(ontology_dir).expanduser()
    except TypeError:
        return None


def _inventory_path_allowed(path: Path, path_allowed: Callable[[Path], bool] | None) -> bool:
    if path_allowed is None:
        return True
    try:
        if not path_allowed(path):
            return False
        resolved = path.resolve()
        return resolved == path or path_allowed(resolved)
    except (OSError, RuntimeError, ValueError):
        return False


@dataclass
class ModelReferenceCheck:
    referencing_documents: list[str] = field(default_factory=list)
    unreadable_documents: list[str] = field(default_factory=list)
    out_of_scope: bool = False

    @property
    def blocked(self) -> bool:
        return bool(self.referencing_documents or self.unreadable_documents or self.out_of_scope)


_MAPPING_KEYS = {"semantic_model_ref", "ontology_ref", "concept_mappings"}


def _valid_reference_document(doc: Any, expected_kind: str) -> bool:
    from datus.tools.semantic_tools.dosi.engine import document_kind

    if not isinstance(doc, dict) or doc.keys() & _MAPPING_KEYS or document_kind(doc) != expected_kind:
        return False
    if expected_kind == "ontology":
        return isinstance(doc["ontology"], list) and all(isinstance(item, dict) for item in doc["ontology"])
    return (
        "ontology" not in doc
        and isinstance(doc["datasets"], list)
        and isinstance(doc["name"], str)
        and bool(doc["name"].strip())
    )


def _valid_mapping_ref(ref: Any, *, expected_kind: str) -> bool:
    if not isinstance(ref, dict) or not ref.keys() & {"document", "iri", "name"}:
        return False
    for key in ("iri", "name"):
        if key in ref and (not isinstance(ref[key], str) or not ref[key].strip()):
            return False
    return "document" not in ref or ("iri" not in ref and _valid_reference_document(ref["document"], expected_kind))


def _mapping_references_model(
    path: Path, doc: dict, target: Path, model_name: str, models_root: Path, path_allowed: Callable[[Path], bool] | None
) -> bool:
    from datus.tools.semantic_tools.dosi.engine import _local_iri
    from datus.tools.semantic_tools.dosi.model import load_document_source

    ref = doc.get("semantic_model_ref")
    if not (
        _valid_mapping_ref(ref, expected_kind="model")
        and _valid_mapping_ref(doc.get("ontology_ref"), expected_kind="ontology")
        and isinstance(doc.get("concept_mappings"), list)
        and all(isinstance(item, dict) for item in doc["concept_mappings"])
    ):
        raise ValueError("Malformed ontology mapping")
    if "document" in ref:
        return False
    name = str(ref.get("name") or "").strip()
    possible_match = bool(name and (not model_name or name == model_name))
    iri = _local_iri(str(path), ref)
    if not iri:
        return possible_match
    local = Path(iri)
    if not _inventory_path_allowed(local, path_allowed):
        return True
    local = local.resolve()
    if local == target:
        return True
    if not possible_match:
        return False
    # Only a concrete model in a datasource can disambiguate a name.
    if not local.is_relative_to(models_root):
        return True
    parts = local.relative_to(models_root).parts
    if (
        len(parts) < 2
        or "metrics" in parts[1:-1]
        or local.suffix.lower() not in {".yml", ".yaml", ".json"}
        or not local.is_file()
    ):
        return True
    try:
        foreign, _ = load_document_source(local)
    except (OSError, TypeError, ValueError, yaml.YAMLError):
        return True
    return not _valid_reference_document(foreign, "model")


def find_semantic_model_references(
    agent_config: Any, target_path: Path, model_name: str = "", *, path_allowed: Callable[[Path], bool] | None = None
) -> ModelReferenceCheck:
    """Inspect the complete ontology inventory without loading or migrating any model."""
    from datus.storage.semantic_model.artifact_file import ontology_dir_for_model
    from datus.tools.semantic_tools.dosi.engine import document_kind
    from datus.tools.semantic_tools.dosi.model import load_document_source

    target = Path(target_path).resolve()
    root = Path(agent_config.project_root).resolve()
    models_root = root / "subject/semantic_models"
    model_dir = models_root / agent_config.current_datasource
    names = {target.stem, model_name} - {""}
    check = ModelReferenceCheck()

    def display(path: Path) -> str:
        return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name

    def inspect(path: Path, sibling: bool) -> None:
        if path == target or path.suffix.lower() not in {".yml", ".yaml", ".json"}:
            return
        paired = path.stem.endswith(".ontology") and path.stem.removesuffix(".ontology") in names
        matching = paired or path.stem in names
        if sibling and not matching:
            return
        if not _inventory_path_allowed(path, path_allowed):
            if not sibling or paired:
                check.out_of_scope = True
            return
        if sibling and paired:
            check.referencing_documents.append(display(path))
            return
        try:
            if not path.is_file():
                raise ValueError("Expected a regular document")
            doc, _ = load_document_source(path)
            kind = document_kind(doc)
            if sibling:
                referenced = kind == "ontology"
            elif "ontology" in doc and not _valid_reference_document(doc, "ontology"):
                raise ValueError("Malformed ontology")
            elif doc.keys() & _MAPPING_KEYS:
                referenced = _mapping_references_model(path, doc, target, model_name, models_root, path_allowed)
            elif kind == "other":
                raise ValueError("Unrecognized ontology document")
            else:
                referenced = kind == "ontology" and matching
            if referenced:
                check.referencing_documents.append(display(path))
        except (OSError, RuntimeError, ValueError, TypeError, yaml.YAMLError):
            if not sibling:
                check.unreadable_documents.append(display(path))

    seen = set()
    for directory, sibling in (
        (_ontology_dir(agent_config), False),
        (ontology_dir_for_model(target), False),
        (model_dir / "ontology", False),
        (target.parent, True),
    ):
        if directory is None:
            continue
        try:
            canonical = directory.resolve()
            if canonical in seen:
                continue
            seen.add(canonical)
            try:
                entries = os.scandir(directory)
            except FileNotFoundError:
                if directory.is_symlink() or directory.exists():
                    raise
                continue
            with entries:
                for entry in entries:
                    inspect(Path(entry.path), sibling)
        except (OSError, RuntimeError):
            if _inventory_path_allowed(directory, path_allowed):
                check.unreadable_documents.append(display(directory))
            else:
                check.out_of_scope = True
    check.referencing_documents.sort()
    check.unreadable_documents.sort()
    return check


def inline_mapping_models(
    agent_config: Any = None, *, path_allowed: Callable[[Path], bool] | None = None
) -> list[Dict[str, Any]]:
    """Ossie mapping documents that carry their semantic model inline.

    Such a model lives inside ``semantic_model_ref.document`` of a file under
    ``subject/ontology/``, next to the ontology it maps. It is a document of
    its own, tied to no datasource, so every datasource loads it. OSI
    authoring edits flat model files only, so these models are readable by
    every agent but not authorable by semantic_modeling.
    """
    from datus.tools.semantic_tools.dosi.engine import document_kind

    ontology_dir = _ontology_dir(agent_config)
    if ontology_dir is None or not ontology_dir.is_dir():
        return []
    found: list[Dict[str, Any]] = []
    paths = sorted(
        path for pattern in ("*.yml", "*.yaml", "*.json") for path in ontology_dir.glob(pattern) if path.is_file()
    )
    for path in paths:
        if not _inventory_path_allowed(path, path_allowed):
            continue
        try:
            document = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            continue
        if document_kind(document if isinstance(document, dict) else None) != "mapping":
            continue
        model_ref = document.get("semantic_model_ref")
        if not isinstance(model_ref, dict) or not isinstance(model_ref.get("document"), dict):
            continue
        found.append(
            {
                "semantic_model_name": str(model_ref.get("name") or model_ref["document"].get("name") or ""),
                "mapping_file": f"subject/ontology/{path.name}",
                "absolute_path": str(path.resolve(strict=False)),
            }
        )
    return found


def require_unique_model_target(
    agent_config: Any, target: Path, model_name: str, *, creating: bool = False, model_directory: Path | None = None
) -> None:
    """Check project-wide artifact identity without returning out-of-scope metadata."""
    from datus.tools.semantic_tools.dosi.engine import document_kind

    directory = model_directory or _osi_semantic_model_dir(agent_config)
    if directory is None:
        return
    root = directory.resolve()
    has_flat_model = False
    for path in directory.rglob("*"):
        if path.suffix.lower() not in {".yml", ".yaml", ".json"} or "metrics" in path.relative_to(directory).parts:
            continue
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            continue
        try:
            document = yaml.safe_load(resolved.read_text(encoding="utf-8"))
        except (OSError, ValueError, yaml.YAMLError):
            continue
        if isinstance(document, dict) and document.get("version") == LEGACY_VERSION:
            with suppress(ValueError):
                upgrade_document(document)
        if document_kind(document) == "model":
            has_flat_model = True
            if resolved != target and isinstance(document, dict) and document.get("name") == model_name:
                raise ValueError("The model name conflicts with another artifact in this datasource")
    if (
        creating
        and not has_flat_model
        and inline_mapping_models(
            agent_config,
            path_allowed=lambda path: path.resolve().is_relative_to(path.parent.resolve()),
        )
    ):
        raise ValueError(
            "An inline model already exists in this project. Creating a flat model would change its binding."
        )


def inline_mapping_message(datasource: str, mappings: Iterable[Dict[str, Any]]) -> str:
    """Guidance returned when semantic_modeling meets models it cannot author."""
    files = ", ".join(str(mapping.get("mapping_file")) for mapping in mappings) or "<none>"
    return (
        f"The semantic model of datasource {datasource!r} is inline in the Ossie mapping document(s) {files}. "
        "semantic_modeling authors flat OSI model files only and cannot edit inside a mapping document, and it "
        "must not create a separate model file beside it. Stop without editing any file and return "
        "status 'blocked' with blocker_code 'semantic_model_inline_in_mapping'; tell the caller that the mapping "
        "document (ontology, concept_params and metrics in one file) has to be edited directly."
    )


def osi_semantic_models_root(agent_config: Any = None) -> Optional[Path]:
    """Return the semantic-model root shared by every datasource.

    File-addressed APIs resolve against this root rather than the active
    datasource's subdirectory, so a project with several datasources can reach
    all of their models.
    """
    if agent_config is None:
        return None

    path_manager = getattr(agent_config, "path_manager", None)
    models_dir = getattr(path_manager, "semantic_models_dir", None)
    if models_dir is not None:
        return Path(str(models_dir)).expanduser()

    project_root = getattr(agent_config, "project_root", None)
    if not isinstance(project_root, (str, Path)):
        project_root = getattr(path_manager, "project_root", None)
    if project_root:
        return Path(str(project_root)).expanduser() / "subject" / "semantic_models"
    return None


def _table_lookup_names(value: Any) -> set[str]:
    """Return stable lookup keys for a logical or fully-qualified table name."""
    parts = [part.strip().strip('`"[]') for part in re.split(r"[./]", str(value or "").strip())]
    parts = [part for part in parts if part]
    if not parts:
        return set()
    normalized = _normalize_model_name(".".join(parts))
    leaf = _normalize_model_name(parts[-1])
    return {candidate for candidate in (normalized, leaf) if candidate}


def _table_reference(value: Any) -> tuple[str, str, bool]:
    """Return ``(qualified, leaf, is_qualified)`` for safe table matching."""
    parts = [part.strip().strip('`"[]') for part in re.split(r"[./]", str(value or "").strip())]
    parts = [part for part in parts if part]
    if not parts:
        return "", "", False
    normalized_parts = [_normalize_model_name(part) for part in parts]
    leaf = normalized_parts[-1]
    qualified = ".".join(normalized_parts)
    return qualified, leaf, len(parts) > 1


def _table_references_match(left: Any, right: Any) -> bool:
    """Match a requested table without discarding explicit qualification."""
    left_qualified, left_leaf, left_is_qualified = _table_reference(left)
    right_qualified, right_leaf, right_is_qualified = _table_reference(right)
    if not left_leaf or not right_leaf:
        return False
    if left_is_qualified:
        return right_is_qualified and left_qualified == right_qualified
    return left_leaf == right_leaf


def _model_covers_table(model: Dict[str, Any], table: Any) -> bool:
    references = model.get("table_references") or []
    return any(_table_references_match(table, reference) for reference in references)


def _is_query_backed_dataset(dataset: Dict[str, Any]) -> bool:
    from datus.utils.ossie_format import extension_entries

    extensions = extension_entries(dataset) or []
    if isinstance(extensions, dict):
        extensions = [extensions]
    for extension in extensions:
        if not isinstance(extension, dict):
            continue
        vendor_name = str(extension.get("vendor_name") or "").strip()
        if vendor_name and vendor_name.upper() != "DATUS":
            continue
        data = extension.get("data")
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError:
                continue
        if isinstance(data, dict) and str(data.get("source_type") or "").strip().lower() == "query":
            return True
    return False


def _dataset_table_references(agent_config: Any, dataset: Dict[str, Any], dataset_source: str) -> list[str]:
    if not dataset_source or not _is_query_backed_dataset(dataset):
        return [dataset_source] if dataset_source else []
    references, _source_names, parse_errors = _source_query_table_references(
        agent_config,
        [{"source_sql_name": str(dataset.get("name") or "query_backed_dataset"), "sql": dataset_source}],
    )
    return references if not parse_errors else []


def validate_osi_authoring_document(document: Any) -> Optional[str]:
    """Validate a Dosi document or its unmodified YAML source text."""
    if not isinstance(document, (dict, str)):
        return "YAML document must be an object"
    from datus.tools.semantic_tools.dosi.authoring import validate_dosi_document
    from datus.tools.semantic_tools.exceptions import SemanticCoreException

    try:
        validate_dosi_document(document)
    except SemanticCoreException as exc:
        return str(exc)
    return None


def inspect_osi_semantic_model_inventory(
    agent_config: Any = None, *, path_allowed: Callable[[Path], bool] | None = None
) -> Dict[str, Any]:
    """Inspect every YAML file in the active datasource semantic-model tree.

    ``models`` contains schema-valid targets that metrics may bind. A parsed
    single-model document with a stable name remains in ``recoverable_models``
    when only core-schema validation fails, so semantic authoring can repair it
    without weakening metric binding.
    """
    model_dir = _osi_semantic_model_dir(agent_config)
    if model_dir is None or not model_dir.is_dir():
        return {
            "models": [],
            "recoverable_models": [],
            "issues": [],
            "discovery_warnings": [],
            "files_scanned": 0,
            "inline_mapping_models": inline_mapping_models(agent_config, path_allowed=path_allowed),
        }

    datasource = str(getattr(agent_config, "current_datasource", "") or "default").strip() or "default"
    model_root = model_dir.resolve(strict=False)
    discovered: list[Dict[str, Any]] = []
    recoverable: list[Dict[str, Any]] = []
    issues: list[Dict[str, Any]] = []
    discovery_warnings: list[Dict[str, Any]] = []
    paths = sorted(
        path
        for path in {*model_dir.rglob("*.yml"), *model_dir.rglob("*.yaml")}
        if "metrics" not in path.relative_to(model_dir).parts and _inventory_path_allowed(path, path_allowed)
    )
    for path in paths:
        relative_path = path.relative_to(model_dir).as_posix()
        semantic_model_file = f"subject/semantic_models/{datasource}/{relative_path}"
        try:
            absolute_path = path.resolve(strict=True)
            absolute_path.relative_to(model_root)
        except (OSError, ValueError) as exc:
            issues.append(
                {
                    "code": "invalid_semantic_model_path",
                    "semantic_model_file": semantic_model_file,
                    "absolute_path": str(path),
                    "error": str(exc),
                }
            )
            continue
        try:
            content = absolute_path.read_bytes()
            document = yaml.safe_load(content.decode("utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            issues.append(
                {
                    "code": "invalid_yaml",
                    "semantic_model_file": semantic_model_file,
                    "absolute_path": str(path),
                    "error": str(exc),
                }
            )
            continue
        upgrade_error = None
        if isinstance(document, dict) and document.get("version") == LEGACY_VERSION:
            try:
                upgrade_document(document)
            except ValueError as exc:
                upgrade_error = str(exc)
        if not isinstance(document, dict) or "datasets" not in document:
            issues.append(
                {
                    "code": "invalid_semantic_model_document",
                    "semantic_model_file": semantic_model_file,
                    "absolute_path": str(path),
                    "error": "YAML must contain one root model with name and datasets",
                }
            )
            continue
        model = document
        model_name = str(model.get("name") or "").strip()
        if not model_name:
            issues.append(
                {
                    "code": "missing_semantic_model_name",
                    "semantic_model_file": semantic_model_file,
                    "absolute_path": str(path),
                    "model_index": 0,
                    "error": "semantic_model.name is required",
                }
            )
            continue

        identity = {
            "semantic_model_name": model_name,
            "semantic_model_file": semantic_model_file,
            "absolute_path": str(absolute_path),
            "artifact_sha256": hashlib.sha256(content).hexdigest(),
        }
        schema_error = upgrade_error or validate_osi_authoring_document(document)
        if schema_error:
            issue_code = (
                "dosi_validator_unavailable"
                if schema_error.startswith("Dosi validator is unavailable:")
                else "invalid_dosi_model"
            )
            issues.append(
                {
                    "code": issue_code,
                    **identity,
                    "error": schema_error,
                }
            )
            if issue_code in {"invalid_osi_core_schema", "invalid_dosi_model"}:
                recoverable.append({**identity, "repair_required": True})
            continue

        dataset_summaries: list[Dict[str, Any]] = []
        authoring_datasets: list[Dict[str, Any]] = []
        table_references: list[str] = []
        for dataset in model.get("datasets") or []:
            if not isinstance(dataset, dict):
                continue
            dataset_name = str(dataset.get("name") or "").strip()
            dataset_source = str(dataset.get("source") or "").strip()
            query_backed = _is_query_backed_dataset(dataset)
            dataset_summary = {
                key: value
                for key, value in {
                    "name": dataset_name,
                    "source": dataset_source if not query_backed else "",
                    "description": str(dataset.get("description") or "").strip(),
                    "query_backed": query_backed,
                }.items()
                if value
            }
            dataset_summaries.append(dataset_summary)

            fields = [field for field in dataset.get("fields") or [] if isinstance(field, dict)]
            authoring_dataset = {
                key: value
                for key, value in {
                    "name": dataset_name,
                    "source": dataset_source if not query_backed else "",
                    "query_backed": query_backed,
                    "primary_key": dataset.get("primary_key") or [],
                    "unique_keys": dataset.get("unique_keys") or [],
                    "fields": [str(field.get("name") or "").strip() for field in fields if field.get("name")],
                    "time_fields": [
                        str(field.get("name") or "").strip()
                        for field in fields
                        if field.get("name")
                        and isinstance(field.get("dimension"), dict)
                        and field["dimension"].get("is_time") is True
                    ],
                }.items()
                if value
            }
            authoring_datasets.append(authoring_dataset)
            dataset_references = _dataset_table_references(agent_config, dataset, dataset_source)
            if dataset_source and query_backed and not dataset_references:
                discovery_warnings.append(
                    {
                        "code": "query_backed_dataset_tables_unknown",
                        "semantic_model_file": semantic_model_file,
                        "absolute_path": str(path),
                        "model_index": 0,
                        "dataset_name": dataset_name,
                        "error": (
                            f"Cannot extract physical tables from query-backed dataset {dataset_name or '<unnamed>'!r}"
                        ),
                    }
                )
            if not dataset_references and dataset_name and not query_backed:
                dataset_references = [dataset_name]
            for table_reference in dataset_references:
                if table_reference not in table_references:
                    table_references.append(table_reference)

        relationships = []
        for relationship in model.get("relationships") or []:
            if not isinstance(relationship, dict):
                continue
            summary = {
                key: value
                for key, value in {
                    "name": str(relationship.get("name") or "").strip(),
                    "from": str(relationship.get("from") or "").strip(),
                    "to": str(relationship.get("to") or "").strip(),
                    "from_columns": relationship.get("from_columns") or [],
                    "to_columns": relationship.get("to_columns") or [],
                }.items()
                if value
            }
            if summary:
                relationships.append(summary)
        metric_names = [
            str(metric.get("name") or "").strip()
            for metric in model.get("metrics") or []
            if isinstance(metric, dict) and metric.get("name")
        ]
        discovered.append(
            {
                **identity,
                "description": str(model.get("description") or "").strip(),
                "datasets": dataset_summaries,
                "table_references": table_references,
                "relationships": [
                    {key: relationship[key] for key in ("name", "from", "to") if relationship.get(key)}
                    for relationship in relationships
                ],
                "metrics": metric_names,
                "authoring_outline": {
                    "datasets": authoring_datasets,
                    "relationships": relationships,
                    "metrics": metric_names,
                },
            }
        )
    models_by_name: Dict[str, list[Dict[str, Any]]] = {}
    for model in [*discovered, *recoverable]:
        models_by_name.setdefault(model["semantic_model_name"], []).append(model)
    for model_name, duplicates in models_by_name.items():
        if len(duplicates) < 2:
            continue
        for duplicate in duplicates:
            issues.append(
                {
                    "code": "duplicate_semantic_model_name",
                    "semantic_model_name": model_name,
                    "semantic_model_file": duplicate["semantic_model_file"],
                    "absolute_path": duplicate["absolute_path"],
                    "error": (f"semantic_model.name {model_name!r} is declared by multiple YAML files"),
                }
            )
    duplicate_names = {
        issue["semantic_model_name"] for issue in issues if issue.get("code") == "duplicate_semantic_model_name"
    }
    if duplicate_names:
        discovered = [model for model in discovered if model["semantic_model_name"] not in duplicate_names]
        recoverable = [model for model in recoverable if model["semantic_model_name"] not in duplicate_names]
    return {
        "models": discovered,
        "recoverable_models": recoverable,
        "issues": issues,
        "discovery_warnings": discovery_warnings,
        "files_scanned": len(paths),
        "inline_mapping_models": inline_mapping_models(agent_config, path_allowed=path_allowed),
    }


def discover_osi_semantic_models(agent_config: Any = None) -> list[Dict[str, Any]]:
    """Return filesystem-backed OSI models for compatibility callers."""
    return inspect_osi_semantic_model_inventory(agent_config)["models"]


def _dedupe_table_references(values: Iterable[Any]) -> list[str]:
    references: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            references.append(text)
    return references


def _source_query_value(source_query: Any, field_name: str) -> Any:
    if isinstance(source_query, dict):
        return source_query.get(field_name)
    return getattr(source_query, field_name, None)


def _source_query_dialect(agent_config: Any) -> str:
    try:
        db_config = agent_config.current_db_config()
    except Exception:
        db_config = None
    candidates = (
        getattr(db_config, "type", ""),
        getattr(db_config, "db_type", ""),
        getattr(db_config, "dialect", ""),
        getattr(agent_config, "db_type", ""),
    )
    for candidate in candidates:
        value = getattr(candidate, "value", candidate)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "snowflake"


def _source_query_parse_dialects(primary_dialect: str) -> list[Optional[str]]:
    candidates: list[Optional[str]] = [primary_dialect]
    if primary_dialect.strip().lower() == "starrocks":
        candidates.append("mysql")
    candidates.append(None)
    return list(dict.fromkeys(candidates))


def _source_query_table_references(
    agent_config: Any,
    source_queries: Iterable[Any],
) -> tuple[list[str], list[str], list[dict[str, str]]]:
    """Parse authoritative source SQL without consulting its rendered prompt."""
    from datus.utils.sql_utils import extract_table_names_strict

    references: list[str] = []
    source_names: list[str] = []
    parse_errors: list[dict[str, str]] = []
    dialects = _source_query_parse_dialects(_source_query_dialect(agent_config))

    for index, source_query in enumerate(source_queries, 1):
        source_name = str(_source_query_value(source_query, "source_sql_name") or f"sql_{index}").strip()
        sql = str(_source_query_value(source_query, "sql") or "").strip()
        source_names.append(source_name)
        if not sql:
            parse_errors.append({"source_sql_name": source_name, "error": "source SQL is empty"})
            continue
        first_error: Optional[Exception] = None
        for dialect in dialects:
            try:
                references.extend(extract_table_names_strict(sql, dialect=dialect, ignore_empty=True))
                break
            except Exception as exc:
                first_error = first_error or exc
        else:
            parse_errors.append({"source_sql_name": source_name, "error": str(first_error)})

    return _dedupe_table_references(references), source_names, parse_errors


def _new_osi_semantic_model_name(business_domain: str, fact_tables: Iterable[str]) -> tuple[str, str]:
    normalized_domain = _normalize_model_name(business_domain)
    if normalized_domain:
        return normalized_domain, "business_domain"

    facts = list(fact_tables)
    if facts:
        table_names = _table_lookup_names(facts[0])
        if not table_names:
            return "", "missing_core_fact_table"
        leaf_name = min(table_names, key=lambda value: (value.count("_"), len(value), value))
        if leaf_name.endswith(("_analytics", "_model", "_semantic_model")):
            return leaf_name, "core_fact_table"
        return f"{leaf_name}_analytics", "core_fact_table"
    return "", "missing_core_fact_table"


def _inventory_path_occupants(inventory: Dict[str, Any], target_file: str) -> list[Dict[str, Any]]:
    """Return every inventory record occupying one semantic-model path."""
    occupants: list[Dict[str, Any]] = []
    seen_paths: set[str] = set()
    for records in (
        inventory["models"],
        inventory["recoverable_models"],
        inventory["issues"],
    ):
        for record in records:
            if record.get("semantic_model_file") != target_file:
                continue
            absolute_path = str(record.get("absolute_path") or "")
            if absolute_path in seen_paths:
                continue
            seen_paths.add(absolute_path)
            occupant = dict(record)
            occupant["_identity_known"] = bool(occupant.get("semantic_model_name"))
            occupant.setdefault("semantic_model_name", Path(target_file).stem or "unknown")
            occupants.append(occupant)
    return occupants


def _ambiguous_osi_target(
    matched_by: str,
    models: Iterable[Dict[str, Any]],
    dimensions: list[str],
    reason: str,
) -> Dict[str, Any]:
    return {
        "ambiguous": True,
        "matched_by": matched_by,
        "reason": reason,
        "candidates": [
            {
                "semantic_model_name": model.get("semantic_model_name") or "unknown",
                "semantic_model_file": model["semantic_model_file"],
            }
            for model in models
        ],
        "dimension_tables": dimensions,
    }


def plan_osi_semantic_model_target(
    agent_config: Any = None,
    semantic_model_name: str = "",
    business_domain: str = "",
    fact_tables: Optional[Iterable[str]] = None,
    dimension_tables: Optional[Iterable[str]] = None,
    *,
    inventory: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve a stable Ossie model name and file from authoring intent.

    Reusing or repairing an existing plain model is always allowed. A new model
    file is refused when the datasource also has a mapping that carries its own
    model: the new file would become a second engine for the datasource and
    change which model every non-ontology agent loads.
    """
    inventory = inventory if inventory is not None else inspect_osi_semantic_model_inventory(agent_config)
    target = _resolve_osi_semantic_model_target(
        agent_config,
        semantic_model_name=semantic_model_name,
        business_domain=business_domain,
        fact_tables=fact_tables,
        dimension_tables=dimension_tables,
        inventory=inventory,
    )
    inline_mappings = inventory.get("inline_mapping_models") or []
    if not inline_mappings or target.get("ambiguous") or target.get("exists"):
        return target
    datasource = str(getattr(agent_config, "current_datasource", "") or "default").strip() or "default"
    return {
        "ambiguous": True,
        "code": "semantic_model_inline_in_mapping",
        "matched_by": "inline_mapping",
        "reason": inline_mapping_message(datasource, inline_mappings),
        "candidates": [
            {"semantic_model_name": mapping["semantic_model_name"], "semantic_model_file": mapping["mapping_file"]}
            for mapping in inline_mappings
        ],
        "dimension_tables": target.get("dimension_tables") or [],
    }


def _resolve_osi_semantic_model_target(
    agent_config: Any = None,
    semantic_model_name: str = "",
    business_domain: str = "",
    fact_tables: Optional[Iterable[str]] = None,
    dimension_tables: Optional[Iterable[str]] = None,
    *,
    inventory: Dict[str, Any],
) -> Dict[str, Any]:
    """Resolve the target name and file, reused or new, without the inline-mapping check.

    An explicit name always wins. Without one, an existing model containing the
    core fact table is reused to keep its durable name. A new model is named by
    business domain when available, then by the first/core fact table. The
    dimension-table list is returned for observability but never participates
    in naming, so adding dimensions cannot rename an existing model.
    """
    facts = [str(value).strip() for value in (fact_tables or []) if str(value).strip()]
    dimensions = [str(value).strip() for value in (dimension_tables or []) if str(value).strip()]
    duplicate_models = [issue for issue in inventory["issues"] if issue.get("code") == "duplicate_semantic_model_name"]
    existing_models = inventory["models"]
    named_models = [*existing_models, *inventory["recoverable_models"], *duplicate_models]
    datasource = str(getattr(agent_config, "current_datasource", "") or "default").strip() or "default"

    explicit_name = _normalize_model_name(semantic_model_name)
    if explicit_name:
        target_file = f"subject/semantic_models/{datasource}/{explicit_name}.yml"
        matches = [
            model for model in named_models if _normalize_model_name(model.get("semantic_model_name")) == explicit_name
        ]
        if len(matches) == 1:
            target = dict(matches[0])
            target.update({"exists": True, "matched_by": "explicit_name", "dimension_tables": dimensions})
            return target
        if len(matches) > 1:
            return _ambiguous_osi_target(
                "explicit_name",
                matches,
                dimensions,
                "The explicit semantic model name matches multiple existing files.",
            )
        occupied_file = _inventory_path_occupants(inventory, target_file)
        if occupied_file:
            reason = (
                "The target filename is already occupied by a differently named semantic model."
                if all(model["_identity_known"] for model in occupied_file)
                else "The target filename already exists but is not a safely recoverable semantic model."
            )
            return _ambiguous_osi_target(
                "explicit_name",
                occupied_file,
                dimensions,
                reason,
            )
        return {
            "semantic_model_name": explicit_name,
            "semantic_model_file": target_file,
            "exists": False,
            "matched_by": "explicit_name",
            "dimension_tables": dimensions,
        }

    fact_matches = [model for model in existing_models if facts and _model_covers_table(model, facts[0])]
    if len(fact_matches) == 1:
        target = dict(fact_matches[0])
        target.update({"exists": True, "matched_by": "existing_fact_table", "dimension_tables": dimensions})
        return target
    if len(fact_matches) > 1:
        return _ambiguous_osi_target(
            "existing_fact_table",
            fact_matches,
            dimensions,
            "The core fact table appears in multiple existing semantic models.",
        )

    new_name, matched_by = _new_osi_semantic_model_name(business_domain, facts)
    if not new_name:
        return _ambiguous_osi_target(
            matched_by,
            [],
            dimensions,
            "A business domain or core fact table is required to name a new semantic model safely.",
        )
    same_name = [model for model in named_models if _normalize_model_name(model.get("semantic_model_name")) == new_name]
    if len(same_name) == 1:
        target = dict(same_name[0])
        target.update({"exists": True, "matched_by": matched_by, "dimension_tables": dimensions})
        return target
    if len(same_name) > 1:
        return _ambiguous_osi_target(
            matched_by,
            same_name,
            dimensions,
            "The inferred semantic model name matches multiple existing files.",
        )
    target_file = f"subject/semantic_models/{datasource}/{new_name}.yml"
    occupied_file = _inventory_path_occupants(inventory, target_file)
    if occupied_file:
        reason = (
            "The inferred target filename is already occupied by a differently named semantic model."
            if all(model["_identity_known"] for model in occupied_file)
            else "The inferred target filename already exists but is not a safely recoverable semantic model."
        )
        return _ambiguous_osi_target(
            matched_by,
            occupied_file,
            dimensions,
            reason,
        )
    return {
        "semantic_model_name": new_name,
        "semantic_model_file": target_file,
        "exists": False,
        "matched_by": matched_by,
        "dimension_tables": dimensions,
    }


def osi_semantic_model_turn_context(agent_config: Any, user_input: Any) -> str:
    """Render raw request-scoped Ossie authoring intent for the user message.

    Semantic-model intent can change between turns in one persisted session, so
    these values must never be frozen into the session system-prompt snapshot.
    """
    requested_name = str(getattr(user_input, "semantic_model_name", "") or "").strip()
    business_domain = str(getattr(user_input, "business_domain", "") or "").strip()
    fact_tables = [
        str(value).strip() for value in (getattr(user_input, "fact_tables", None) or []) if str(value).strip()
    ]
    dimension_tables = [
        str(value).strip() for value in (getattr(user_input, "dimension_tables", None) or []) if str(value).strip()
    ]
    if not (requested_name or business_domain or fact_tables or dimension_tables):
        return ""

    lines = [
        "## Ossie Semantic Model Intent for This Turn",
        "This structured intent is request-scoped and supersedes values from earlier turns.",
    ]
    if requested_name:
        lines.append(f"- Requested semantic model name: `{requested_name}`")
    if business_domain:
        lines.append(f"- Business domain: `{business_domain}`")
    if fact_tables:
        lines.append(f"- Fact tables: `{', '.join(fact_tables)}`")
    if dimension_tables:
        lines.append(f"- Dimension tables: `{', '.join(dimension_tables)}`")
    lines.append("Pass this intent to `plan_osi_semantic_model_target`; only the tool result binds the target.")
    return "\n".join(lines)


def semantic_authoring_lock_key(agent_config: Any = None, datasource: str | None = None) -> str:
    """Return the lock key shared by semantic authoring for one datasource."""
    path_manager = getattr(agent_config, "path_manager", None)
    project_root = getattr(path_manager, "project_root", "")
    datasource = datasource or str(getattr(agent_config, "current_datasource", "") or "default")
    try:
        project_key = str(Path(project_root).expanduser().resolve(strict=False))
    except TypeError:
        project_key = str(project_root)
    return f"{project_key}:{datasource}"


def _semantic_authoring_lock(agent_config: Any = None, datasource: str | None = None) -> asyncio.Lock:
    """Return the event-loop-local lock for one project datasource."""
    loop = asyncio.get_running_loop()
    loop_locks = _SEMANTIC_AUTHORING_LOCKS.setdefault(loop, {})
    return loop_locks.setdefault(semantic_authoring_lock_key(agent_config, datasource), asyncio.Lock())


@asynccontextmanager
async def semantic_authoring_guard(agent_config: Any = None, *, datasources: Iterable[str] = ()):
    """Serialize writes across the datasources a turn can select."""
    async with AsyncExitStack() as stack:
        for datasource in sorted(set(datasources)) or [None]:
            await stack.enter_async_context(_semantic_authoring_lock(agent_config, datasource))
        yield


def required_authoring_skills(agent_config: Any, node_name: str) -> str:
    """Return the host-injected Dosi authoring skill for semantic modeling."""
    del agent_config
    return "dosi-semantic-authoring" if node_name == "semantic_modeling" else ""


def prepare_authoring_references(cache_dir: Path) -> Path:
    """Materialize runtime-owned references without writing to the installed package."""
    from datus.storage.semantic_model.artifact_file import atomic_write_text
    from datus.tools.semantic_tools.dosi.authoring_spec import authoring_reference_documents

    documents = authoring_reference_documents()
    digest = hashlib.sha256(json.dumps(documents, sort_keys=True).encode("utf-8")).hexdigest()
    reference_dir = (cache_dir / digest).resolve()
    for filename, content in documents.items():
        path = reference_dir / filename
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            atomic_write_text(path, content)
    return reference_dir


def render_required_authoring_skill(
    skill_name: str,
    content: str,
    *,
    include_osi_core: bool = False,
    reference_dir: Optional[Path] = None,
) -> str:
    """Append compact core shapes and a complete active capability directory."""
    if skill_name != "dosi-semantic-authoring":
        return content

    from datus.tools.semantic_tools.dosi.authoring_spec import (
        authoring_overview_text,
        compact_authoring_spec_text,
    )
    from datus.tools.semantic_tools.dosi.engine import datus_extension_version

    rendered_skill = content.replace(_DATUS_EXTENSION_VERSION_TOKEN, datus_extension_version())
    extension_spec = authoring_overview_text()
    sections = [rendered_skill]
    if reference_dir is not None:
        sections.append(
            f"## Authoring reference directory\n\n`{reference_dir}`\n\n"
            "Use read_file with this absolute directory plus the directory entry's reference filename. "
            "Full references: osi-core.yaml and datus.yaml. Read linked related_references when using combined capabilities."
        )
    if include_osi_core:
        core_spec = compact_authoring_spec_text("<osi_dialect>")
        sections.append(f"## OSI Core reference shapes\n\n```yaml\n{core_spec.rstrip()}\n```")
    sections.append(f"## Active DATUS capability directory\n\n```yaml\n{extension_spec.rstrip()}\n```")
    return "\n\n".join(sections)


def authoring_prompt_snapshot_meta(agent_config: Any, node_name: str) -> Dict[str, str]:
    """Return runtime authoring values that identify a cached system prompt."""
    skills = {skill.strip() for skill in required_authoring_skills(agent_config, node_name).split(",") if skill.strip()}
    if "dosi-semantic-authoring" not in skills:
        return {}

    from datus.tools.semantic_tools.dosi import authoring_spec
    from datus.tools.semantic_tools.dosi.engine import datus_extension_version

    contract_digest = authoring_spec.datus_extension_authoring_spec_digest()

    core_spec = authoring_spec.authoring_spec_text("<osi_dialect>")
    core_spec_digest = f"sha256:{hashlib.sha256(core_spec.encode('utf-8')).hexdigest()}"

    return {
        "datus_extension_version": datus_extension_version(),
        "datus_authoring_contract_digest": contract_digest,
        "osi_core_authoring_spec_digest": core_spec_digest,
    }
