# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Build LanceDB WHERE filters from ScopedContext for sub-agent storage scoping.

Instead of copying data into separate sub-agent directories, sub-agents
apply a scope filter at query time against the shared global storage.
"""

from __future__ import annotations

import re
from glob import escape
from typing import Callable, List, Optional

from datus_storage_base.conditions import Node, and_, eq, like, or_

from datus.utils.loggings import get_logger
from datus.utils.reference_paths import EXACT_SCOPE_PREFIX, split_reference_path, split_scope_reference
from datus.utils.sql_utils import parse_table_name_parts

logger = get_logger(__name__)


def legacy_subject_allows_hint(
    patterns: str,
    *,
    field: str,
    subject_path: List[str],
    name: str,
    match: Callable[[List[str], bool], Optional[List[int]]],
) -> bool:
    """Check a reference's address without loading its metric or SQL definition."""
    path = [*subject_path, name]
    for token in _split_csv(patterns):
        if token.startswith(tuple(EXACT_SCOPE_PREFIX.values())):
            if split_scope_reference(token, field=field) == path:
                return True
            continue
        parts = split_reference_path(token.replace("/", "."))
        if not parts or not subject_path:
            continue
        allowed_ids = match(parts, True)
        if allowed_ids is None:
            continue
        if not allowed_ids and len(parts) > 1:
            leaf = re.escape(parts[-1].strip()).replace(r"\*", ".*")
            if re.fullmatch(leaf, name, flags=re.DOTALL):
                allowed_ids = match(parts[:-1], False)
        if allowed_ids and set(allowed_ids).intersection(match([escape(part) for part in subject_path], False) or []):
            return True
    return False


def build_selected_subject_filter(selections, subject_tree, resolve_exact_sql=None) -> Optional[Node]:
    """Match literal path components and a typed leaf against one source's tree."""
    tree = subject_tree.get_tree_structure()
    conditions = []
    for selection in selections:
        parts = selection.path if selection.include_descendants else selection.path[:-1]
        nodes = tree
        node = None
        for part in parts:
            node = nodes.get(part)
            if node is None:
                break
            nodes = node.get("children", {})
        if node is None:
            continue

        if selection.include_descendants:
            ids = []
            pending = [node]
            while pending:
                child = pending.pop()
                ids.append(child["node_id"])
                pending.extend(child.get("children", {}).values())
            conditions.append(_build_id_condition(ids))
        else:
            condition = and_(eq("subject_node_id", node["node_id"]), eq("name", selection.path[-1]))
            if selection.kind == "reference_sql" and resolve_exact_sql is not None:
                condition = resolve_exact_sql(condition, ".".join(selection.path))
            conditions.append(condition)

    return or_(*conditions) if conditions else None


class ScopedFilterBuilder:
    """Build LanceDB WHERE filters from ScopedContext attributes."""

    @staticmethod
    def build_table_filter(tables_str: str, dialect: str = "", table_column: str = "table_name") -> Optional[Node]:
        """Build a filter for table-scoped stores from table identifiers.

        Args:
            tables_str: Comma/newline-separated table identifiers (e.g. "public.users, orders")
            dialect: Database dialect (e.g. DBType.SQLITE) for field-order resolution
            table_column: Column holding the physical table name in the target
                store. Every store that carries table coordinates names the
                namespace columns the same way, so only the leaf differs.

        Returns:
            Combined OR condition, or None if no valid tokens
        """
        tokens = _split_csv(tables_str)
        if not tokens:
            return None

        conditions: List[Node] = []
        for token in tokens:
            cond = _table_condition_for_token(token, dialect, table_column)
            if cond is not None:
                conditions.append(cond)

        if not conditions:
            return None
        return conditions[0] if len(conditions) == 1 else or_(*conditions)

    @staticmethod
    def build_subject_filter(
        paths_str: str,
        subject_tree,
        *,
        field: str = "sqls",
        resolve_exact_sql: Optional[Callable[[Node, str], Node]] = None,
    ) -> Optional[Node]:
        """Build a filter for metrics/reference_sql from subject paths.

        `@Metrics <path>.<name>` and `@Sql <path>.<name>` bind an item to its exact parent.
        Unprefixed tokens retain the two-pass logic in
        ``BaseSubjectEmbeddingStore.search_with_subject_filter``:

        1. Try all parts as a full subject path (``descendant=True``).
        2. If that yields no matches **and** ``len(parts) > 1``, fall back to
           treating ``parts[:-1]`` as the path and ``parts[-1]`` as a name
           filter (``descendant=False``, ``name LIKE '…'``).

        Multiple tokens are OR'd together.

        Args:
            paths_str: Comma/newline-separated subject paths
                       (e.g. ``"Finance.Revenue, Sales.total_revenue"``)
            subject_tree: SubjectTreeStore instance used to resolve paths to
                          node IDs

        Returns:
            Combined condition, or None if nothing resolved
        """
        tokens = _split_csv(paths_str)
        if not tokens:
            return None

        # Backends can provide a fresh snapshot matcher so every token and its
        # name fallback share one tree read, rather than reloading per match.
        snapshot_factory = getattr(type(subject_tree), "snapshot_matcher", None)
        matcher = subject_tree.snapshot_matcher() if callable(snapshot_factory) else None
        token_conditions: List[Node] = []
        for token in tokens:
            if token.startswith(EXACT_SCOPE_PREFIX[field]):
                parts = split_scope_reference(token, field=field)
                if not parts:
                    raise ValueError(f"Invalid exact scope reference for {field}.")
                match = matcher or subject_tree.get_matched_children_id
                parent_ids = match(parts[:-1], False)
                if parent_ids:
                    item = and_(_build_id_condition(parent_ids), eq("name", parts[-1]))
                    if field == "sqls":
                        if resolve_exact_sql is None:
                            raise ValueError("Exact SQL scope requires a reference SQL store.")
                        item = resolve_exact_sql(item, token)
                    token_conditions.append(item)
                continue
            # Normalize '/' separators to '.' before parsing so paths like
            # "Finance/Revenue" are handled consistently with "Finance.Revenue".
            normalized_token = token.replace("/", ".")
            parts = split_reference_path(normalized_token)
            if not parts:
                continue

            cond = _subject_condition_for_parts(parts, subject_tree, matcher)
            if cond is not None:
                token_conditions.append(cond)

        if not token_conditions:
            return None
        return token_conditions[0] if len(token_conditions) == 1 else or_(*token_conditions)


def _split_csv(value: Optional[str]) -> List[str]:
    """Split a comma/newline-separated string into trimmed, non-empty tokens."""
    if not value:
        return []
    tokens = [t.strip() for t in str(value).replace("\n", ",").split(",")]
    seen = set()
    result: List[str] = []
    for t in tokens:
        if t and t not in seen:
            result.append(t)
            seen.add(t)
    return result


def _build_id_condition(ids: List[int]) -> Node:
    """Build a subject_node_id equality/OR condition from a list of IDs."""
    unique_ids = list(dict.fromkeys(ids))
    if len(unique_ids) == 1:
        return eq("subject_node_id", unique_ids[0])
    return or_(*[eq("subject_node_id", sid) for sid in unique_ids])


def _subject_condition_for_parts(
    parts: List[str], subject_tree, matcher: Optional[Callable[[List[str], bool], Optional[List[int]]]] = None
) -> Optional[Node]:
    """Build a filter for a single subject token using two-pass resolution.

    Pass 1: treat all *parts* as a full subject path (descendant=True).
    Pass 2 (fallback): if pass 1 yields nothing and len(parts) > 1,
            treat parts[:-1] as the path and parts[-1] as the item name.
    """
    # Pass 1 - full path
    match = matcher or subject_tree.get_matched_children_id
    matched_ids = match(parts, True)
    if matched_ids:
        return _build_id_condition(matched_ids)

    # Pass 2 - last component might be a name
    if len(parts) > 1:
        path, name = parts[:-1], parts[-1]
        matched_ids = match(path, False)
        if matched_ids:
            return and_(_build_id_condition(matched_ids), _value_condition("name", name))

    return None


def _value_condition(field: str, value: str) -> Node:
    """Build an eq or LIKE condition depending on wildcard presence."""
    value = value.strip()
    if not value:
        return eq(field, "")
    if "*" in value:
        return like(field, value)
    return eq(field, value)


def _table_condition_for_token(token: str, dialect: str = "", table_column: str = "table_name") -> Optional[Node]:
    """Parse a single table identifier token into a LanceDB condition.

    Uses right-aligned field mapping based on the dialect's supported fields.
    """
    parsed = parse_table_name_parts(token, dialect)
    if not parsed["table_name"]:
        return None

    conditions: List[Node] = []
    for field, value in parsed.items():
        if not value:
            continue
        conditions.append(_value_condition(table_column if field == "table_name" else field, value))

    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else and_(*conditions)
