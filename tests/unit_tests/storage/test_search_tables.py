# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Tests for SchemaWithValueRAG.search_tables table-name parsing logic."""

from unittest.mock import MagicMock, patch

import pyarrow as pa
import pytest

from datus.storage.schema_metadata.store import SchemaWithValueRAG, _build_where_clause
from datus.tools.db_tools import connector_registry


@pytest.fixture(autouse=True)
def _register_test_capabilities():
    """Register dialect capabilities for testing, with snapshot/restore for isolation."""
    from datus_db_core import ConnectorRegistry

    attrs = ("_capabilities", "_uri_builders", "_context_resolvers")
    snapshots = {a: getattr(ConnectorRegistry, a).copy() for a in attrs}
    connector_registry.register_handlers("starrocks", capabilities={"catalog", "database"})
    connector_registry.register_handlers("postgresql", capabilities={"database", "schema"})
    connector_registry.register_handlers("mysql", capabilities={"database"})
    yield
    for a, snap in snapshots.items():
        setattr(ConnectorRegistry, a, snap)


@pytest.mark.parametrize(
    "dialect, name, catalog, database, schema",
    [
        ("sqlite", "tbl", "default_cat", "default_db", "default_schema"),
        ("sqlite", "db.tbl", "default_cat", "db", "default_schema"),
        ("mysql", "db.tbl", "default_cat", "db", "default_schema"),
        ("starrocks", "db.tbl", "default_cat", "db", "default_schema"),
        ("postgresql", "sch.tbl", "default_cat", "default_db", "sch"),
        ("postgresql", "db.sch.tbl", "default_cat", "db", "sch"),
        ("starrocks", "cat.db.tbl", "cat", "db", "default_schema"),
        ("four_part_test", "cat.db.sch.tbl", "cat", "db", "sch"),
    ],
)
def test_search_tables_applies_qualified_name_to_both_stores(
    real_agent_config, dialect, name, catalog, database, schema
):
    schema_store, value_store = MagicMock(), MagicMock()
    for store in (schema_store, value_store):
        store.query_with_filter.return_value = pa.table({})
    with patch("datus.storage.registry.get_storage", side_effect=[schema_store, value_store]):
        rag = SchemaWithValueRAG(real_agent_config)

    rag.search_tables(
        [name], catalog_name="default_cat", database_name="default_db", schema_name="default_schema", dialect=dialect
    )

    expected = _build_where_clause(
        catalog_name=catalog, database_name=database, schema_name=schema, table_name="tbl", table_type="full"
    )
    expected = rag._add_sub_agent_filter(expected)
    for store in (schema_store, value_store):
        store._ensure_table_ready.assert_called_once()
        assert store.query_with_filter.call_args.kwargs["where"] == expected
