# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Source semantics of models rebuilt from existing SQL.

A model whose metrics are copied from one warehouse's SQL (ETL scripts,
report queries) declares that warehouse once, at the model root, with the
DATUS key ``semantics``. Dosi then reads every expression of the model the
way that warehouse evaluates it: rendered back to the same warehouse the
expressions stay as written, and on any other warehouse Dosi rewrites them
so the results stay the same. A model built from scratch declares nothing
and gets Dosi's neutral semantics.

Translating decimal arithmetic needs each column's precision and scale,
which the DATUS key ``decimal`` on a field records. Datus writes it from the
live column type, never from a guess.

Both keys arrived in DATUS extension 1.16. Everything here checks the
installed engine first and writes nothing on an engine without them.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Iterable, Mapping, Optional

from datus.utils.ossie_format import EXTENSIONS, dialect_entries, extension_entries

SEMANTICS_KEY = "semantics"
DECIMAL_KEY = "decimal"
DATUS_VENDOR = "DATUS"

# Datus datasource types whose Dosi profile has another name. Every other
# type is looked up as written, lowercased.
_PROFILE_NAMES = {
    "postgresql": "postgres",
}

_IDENTIFIER = re.compile(r'^(?:[A-Za-z_][\w$]*|"[^"]+"|`[^`]+`|\[[^\]]+\])$')


def _binding(binding: Any = None) -> Any:
    if binding is not None:
        return binding
    from datus.tools.semantic_tools.dosi.engine import load_binding

    return load_binding()


def _engine_keys(binding: Any) -> set[str]:
    capabilities = getattr(binding, "DATUS_EXT", None)
    keys = capabilities.get("keys") if isinstance(capabilities, dict) else None
    names: set[str] = set()
    for spec in keys or []:
        if isinstance(spec, dict) and spec.get("key"):
            names.add(str(spec["key"]))
        elif isinstance(spec, str):
            names.add(spec)
    return names


def supports_source_semantics(binding: Any = None) -> bool:
    """Whether the installed engine reads ``semantics`` and lists its values."""
    binding = _binding(binding)
    return SEMANTICS_KEY in _engine_keys(binding) and callable(getattr(binding, "semantics_dialects", None))


def supports_decimal_sizes(binding: Any = None) -> bool:
    """Whether the installed engine reads ``decimal`` and parses column types."""
    binding = _binding(binding)
    return DECIMAL_KEY in _engine_keys(binding) and callable(getattr(binding, "decimal_size", None))


def semantics_dialects(binding: Any = None) -> list[str]:
    """The values ``semantics`` accepts on the installed engine; empty without support."""
    binding = _binding(binding)
    if not supports_source_semantics(binding):
        return []
    return [str(name) for name in binding.semantics_dialects()]


def semantics_for_datasource(datasource_type: Optional[str], server_type: Optional[str] = None) -> Optional[str]:
    """The Dosi profile name for a Datus datasource type, before checking the engine knows it.

    A Hive connection is Spark or Inceptor when ``server_type`` says so: the
    SQL then follows that engine, not Hive.
    """
    if not datasource_type:
        return None
    name = str(datasource_type).strip().lower()
    if name == "hive":
        server = str(server_type or "hive").strip().lower()
        name = server if server in ("hive", "spark", "inceptor") else "hive"
    return _PROFILE_NAMES.get(name, name) or None


def active_datasource_semantics(agent_config: Any) -> Optional[str]:
    """The profile name for the active datasource's own SQL, before checking the engine knows it.

    Reads the configured type rather than the connection profile handed to
    the engine, which folds Spark into Hive.
    """
    try:
        db_config = agent_config.current_db_config()
    except Exception:
        return None
    if getattr(db_config, "is_databricks_warehouse", False):
        return "databricks"
    extra = db_config.extra if isinstance(db_config.extra, dict) else {}
    return semantics_for_datasource(db_config.type, extra.get("server_type"))


def resolve_source_semantics(
    datasource_type: Optional[str],
    server_type: Optional[str] = None,
    *,
    binding: Any = None,
) -> Optional[str]:
    """The ``semantics`` value for SQL written for this datasource type, or None if the engine has none."""
    name = semantics_for_datasource(datasource_type, server_type)
    if name is None:
        return None
    return name if name in semantics_dialects(binding) else None


def decimal_size(dialect: Optional[str], type_string: Any, *, binding: Any = None) -> Optional[tuple[int, int]]:
    """Precision and scale of a column type as the warehouse reports it, or None.

    None for a type that is not a decimal, a decimal without a stated size,
    or an engine that cannot parse types.
    """
    if not dialect or not isinstance(type_string, str) or not type_string.strip():
        return None
    binding = _binding(binding)
    if not supports_decimal_sizes(binding):
        return None
    try:
        size = binding.decimal_size(dialect, type_string)
    except Exception:
        return None
    if not size:
        return None
    precision, scale = size
    return int(precision), int(scale)


def _datus_entry(node: dict) -> Optional[dict]:
    for entry in extension_entries(node) or []:
        if isinstance(entry, dict) and str(entry.get("vendor_name") or "").upper() == DATUS_VENDOR:
            return entry
    return None


def _datus_payload(node: dict) -> dict:
    entry = _datus_entry(node)
    data = entry.get("data") if entry is not None else None
    return data if isinstance(data, dict) else {}


def _set_datus_payload(node: dict, payload: dict) -> None:
    """Replace the node's DATUS payload, dropping the entry once nothing but the version is left."""
    entries = list(extension_entries(node) or [])
    entry = _datus_entry(node)
    meaningful = {key for key in payload if key != "v"}
    if entry is not None:
        index = entries.index(entry)
        if meaningful:
            entries[index] = {**entry, "data": payload}
        else:
            del entries[index]
    elif meaningful:
        entries.append({"vendor_name": DATUS_VENDOR, "data": payload})
    if entries:
        node[EXTENSIONS] = entries
    else:
        node.pop(EXTENSIONS, None)


def model_semantics(document: Mapping[str, Any]) -> Optional[str]:
    """The ``semantics`` a model declares at its root, if any."""
    if not isinstance(document, dict):
        return None
    value = _datus_payload(document).get(SEMANTICS_KEY)
    return str(value) if value else None


def declare_model_semantics(document: dict, value: str, version: str) -> None:
    """Declare the source warehouse at the model root.

    The key is listed under ``requires``: an engine that does not know it
    would read the model with neutral semantics and return other numbers,
    so it must refuse the model instead.
    """
    payload = dict(_datus_payload(document))
    requires = [key for key in payload.get("requires") or [] if isinstance(key, str)]
    if SEMANTICS_KEY not in requires:
        requires.append(SEMANTICS_KEY)
    payload.update({"v": version, SEMANTICS_KEY: value, "requires": requires})
    _set_datus_payload(document, payload)


def bare_column(field: Mapping[str, Any]) -> Optional[str]:
    """The column a field reads unchanged, or None for a computed field.

    Only the portable expression counts; a field written for one warehouse
    in ``nonportable_dialects`` is left alone.
    """
    expression = field.get("expression") if isinstance(field, Mapping) else None
    sql = expression.get("sql") if isinstance(expression, dict) else None
    if not isinstance(sql, str):
        sql = next(
            (
                entry.get("expression")
                for entry in dialect_entries(expression)
                if str(entry.get("dialect") or "").upper() == "ANSI_SQL"
            ),
            None,
        )
    if not isinstance(sql, str):
        return None
    parts = [part.strip() for part in sql.strip().split(".")]
    if not parts or len(parts) > 2 or not all(_IDENTIFIER.match(part) for part in parts):
        return None
    return parts[-1].strip('"`[]')


def sync_decimal_sizes(
    dataset: dict,
    column_types: Mapping[str, Any],
    dialect: str,
    version: str,
    *,
    binding: Any = None,
) -> list[str]:
    """Write each bare-column field's ``decimal`` from the live column type.

    Dosi reads the key only on a field typed ``Decimal`` or not typed at all,
    so a field with another ``datatype`` never gets one. A field whose column
    is no longer a sized decimal, or that is now typed otherwise, loses the
    key; a computed field, or one whose column the table does not report,
    keeps whatever it has. Returns the names of the fields changed.
    """
    by_name = {str(name).lower(): value for name, value in column_types.items()}
    changed: list[str] = []
    for field in dataset.get("fields") or []:
        if not isinstance(field, dict):
            continue
        column = bare_column(field)
        if column is None or column.lower() not in by_name:
            continue
        datatype = str(field.get("datatype") or "").strip().lower()
        size = decimal_size(dialect, by_name[column.lower()], binding=binding) if datatype in ("", "decimal") else None
        payload = dict(_datus_payload(field))
        before = payload.get(DECIMAL_KEY)
        if size is None:
            if before is None:
                continue
            payload.pop(DECIMAL_KEY)
        else:
            wanted = {"precision": size[0], "scale": size[1]}
            if before == wanted:
                continue
            payload.update({"v": version, DECIMAL_KEY: wanted})
        _set_datus_payload(field, payload)
        changed.append(str(field.get("name") or column))
    return changed


ColumnTypes = Callable[[str], Optional[Mapping[str, Any]]]


def physical_source(dataset: Mapping[str, Any]) -> Optional[str]:
    """The table or view a dataset reads, or None for a query-backed one."""
    source = dataset.get("source") if isinstance(dataset, Mapping) else None
    if not isinstance(source, str) or not source.strip():
        return None
    if re.match(r"^\s*(?:select|with)\s", source, re.IGNORECASE):
        return None
    return source.strip()


def sync_datasets(
    datasets: Iterable[dict],
    column_types: ColumnTypes,
    dialect: Optional[str],
    version: str,
    *,
    binding: Any = None,
) -> dict[str, list[str]]:
    """Run :func:`sync_decimal_sizes` over physical datasets; returns changed fields by dataset."""
    if not dialect or not supports_decimal_sizes(binding):
        return {}
    changed: dict[str, list[str]] = {}
    for dataset in datasets:
        source = physical_source(dataset)
        if source is None:
            continue
        types = column_types(source)
        if not types:
            continue
        fields = sync_decimal_sizes(dataset, types, dialect, version, binding=binding)
        if fields:
            changed[str(dataset.get("name") or source)] = fields
    return changed
