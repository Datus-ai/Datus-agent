# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
"""Ossie document format shared by model editors and lightweight readers."""

from __future__ import annotations

import json
import math
from copy import copy, deepcopy
from typing import Any

import yaml

LEGACY_VERSION = "0.2.0.dev0"
CURRENT_VERSION = "0.3.0.dev0"
LEGACY_EXTENSIONS = "custom_extensions"
EXTENSIONS = "nonportable_extensions"
LEGACY_DIALECTS = "dialects"
DIALECTS = "nonportable_dialects"


class _OsiSafeLoader(yaml.SafeLoader):
    _root = "model"
    _collections = {
        "model": ("metrics", "datasets", "semantic_model"),
        "semantic_model": ("metrics", "datasets"),
        "datasets": ("metrics", "fields", EXTENSIONS, LEGACY_EXTENSIONS),
        "metrics": (EXTENSIONS, LEGACY_EXTENSIONS),
    }

    def construct_document(self, node: yaml.Node) -> Any:
        # The document is composed but SafeLoader has not converted scalars yet.
        return super().construct_document(self._preserve_labels(node, self._root))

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
            if not isinstance(vendor, yaml.ScalarNode) or vendor.value.upper() != "DATUS":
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


class _MetricSafeLoader(_OsiSafeLoader):
    _root = "metrics"


def load_osi_yaml(source: str | bytes, *, multiple: bool = False) -> Any:
    """Keep semantic display labels textual without changing opaque YAML scalars."""
    if multiple:
        return list(yaml.load_all(source, Loader=_OsiSafeLoader))
    return yaml.load(source, Loader=_OsiSafeLoader)


def load_osi_metric_yaml(source: str) -> Any:
    return yaml.load(source, Loader=_MetricSafeLoader)


def detach_metric_lists(model: Any, *, shared_only: bool = False) -> None:
    """Break aliases across owners and between individual metric definitions."""
    if not isinstance(model, dict):
        return
    datasets = model.get("datasets")
    seen = set()
    for owner in [model, *(datasets if isinstance(datasets, list) else [])]:
        if isinstance(owner, dict) and isinstance(owner.get("metrics"), list):
            items = owner["metrics"]
            if not shared_only or id(items) in seen:
                owner["metrics"] = [deepcopy(metric) for metric in items]
            else:
                for index, metric in enumerate(items):
                    if id(metric) in seen:
                        items[index] = deepcopy(metric)
                    seen.add(id(metric))
            seen.add(id(items))


def dialect_entries(expression: Any) -> list[dict]:
    """An expression's dialect entries under either name.

    Dosi accepts either name in memory and upgrades legacy entries on path
    loads. One expression holding both names is refused by Dosi.
    """
    if not isinstance(expression, dict):
        return []
    entries = expression.get(DIALECTS)
    if entries is None:
        entries = expression.get(LEGACY_DIALECTS)
    return [entry for entry in entries or [] if isinstance(entry, dict)]


def dialect_key(expression: Any) -> str:
    """The key new dialect entries go under: the name the expression already uses, else the 0.3 name."""
    if isinstance(expression, dict) and LEGACY_DIALECTS in expression and DIALECTS not in expression:
        return LEGACY_DIALECTS
    return DIALECTS


def extension_entries(node: dict) -> list:
    """Read either envelope without guessing which one wins a collision."""
    if LEGACY_EXTENSIONS in node and EXTENSIONS in node:
        raise ValueError(f"{node.get('name', 'object')}: conflicting {LEGACY_EXTENSIONS} and {EXTENSIONS}")
    return node.get(EXTENSIONS, node.get(LEGACY_EXTENSIONS, []))


def _unique_keys(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate extension object key")
        result[key] = value
    return result


def _check_json(value: Any) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError("Extension object keys must be strings")
            _check_json(child)
    elif isinstance(value, list):
        for child in value:
            _check_json(child)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Extension numbers must be finite")
    elif value is not None and not isinstance(value, (str, int)):
        raise ValueError("Extension data must contain only JSON values")


def upgrade_extensions(node: dict, *, legacy_document: bool = False) -> None:
    """Upgrade one owned node in place. Vendor payloads and extra metadata are opaque."""
    entries = extension_entries(node)
    if EXTENSIONS not in node and LEGACY_EXTENSIONS not in node:
        return
    if not isinstance(entries, list):
        raise ValueError("Ossie extensions must be a list of objects")
    upgraded = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Ossie extensions must be a list of objects")
        data = entry.get("data")
        if legacy_document and LEGACY_EXTENSIONS in node and not isinstance(data, str):
            raise ValueError("Legacy extension data must be a JSON object encoded as a string")
        if LEGACY_EXTENSIONS in node and isinstance(data, str):
            try:
                data = json.loads(data, object_pairs_hook=_unique_keys)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{entry.get('vendor_name')} extension data is not a JSON object") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{entry.get('vendor_name')} extension data must be an object")
        try:
            _check_json(data)
        except RecursionError as exc:
            raise ValueError("Extension data contains a cycle or is too deeply nested") from exc
        upgraded.append({**entry, "data": data})
    if LEGACY_EXTENSIONS in node:
        del node[LEGACY_EXTENSIONS]
        node[EXTENSIONS] = upgraded


def _children(node: dict, key: str) -> list:
    entries = node.get(key, [])
    if not isinstance(entries, list):
        raise ValueError(f"{key} must be a list")
    return entries


def upgrade_dataset(dataset: dict) -> None:
    upgrade_extensions(dataset)
    for key in ("fields", "metrics"):
        for node in _children(dataset, key):
            if isinstance(node, dict):
                upgrade_extensions(node)


def upgrade_document(document: Any) -> bool:
    """Normalize an owned, parsed model, mapping or ontology. Return whether its format changed."""
    if not isinstance(document, dict):
        return False
    if not any(key in document for key in ("datasets", "semantic_model", "ontology", "concept_mappings")):
        return False
    version = document.get("version")
    if version not in (LEGACY_VERSION, CURRENT_VERSION):
        raise ValueError(f"Unsupported Ossie version: {version!r}")
    wrapped = "semantic_model" in document
    if wrapped:
        models = document["semantic_model"]
        if (
            set(document) != {"version", "semantic_model"}
            or not isinstance(models, list)
            or len(models) != 1
            or not isinstance(models[0], dict)
            or "version" in models[0]
        ):
            raise ValueError("Ossie wrapper must contain exactly one model")
        del document["semantic_model"]
        document.update(models[0])
    changed = wrapped or version == LEGACY_VERSION
    if "datasets" in document:
        detach_metric_lists(document)
        nodes = [document, *_children(document, "metrics"), *_children(document, "relationships")]
        for dataset in _children(document, "datasets"):
            if isinstance(dataset, dict):
                nodes.extend([dataset, *_children(dataset, "fields"), *_children(dataset, "metrics")])
    elif "concept_mappings" in document:
        nodes = [document]
        for key in ("ontology_ref", "semantic_model_ref"):
            ref = document.get(key)
            if isinstance(ref, dict) and isinstance(ref.get("document"), dict):
                changed |= upgrade_document(ref["document"])
    else:
        nodes = []
        for mapping in _children(document, "ontology_mappings"):
            embedded = mapping.get("semantic_model") if isinstance(mapping, dict) else None
            if isinstance(embedded, dict):
                # The deprecated embedded layout permits a model without its own version.
                embedded_version = "version" in embedded
                embedded.setdefault("version", version)
                changed |= upgrade_document(embedded)
                if not embedded_version:
                    del embedded["version"]
    for node in nodes:
        if isinstance(node, dict):
            if version == CURRENT_VERSION and LEGACY_EXTENSIONS in node and not wrapped:
                raise ValueError(f"{node.get('name', 'object')}: {LEGACY_EXTENSIONS} is invalid in Ossie {version}")
            upgrade_extensions(node, legacy_document=True)
    document["version"] = CURRENT_VERSION
    return changed
