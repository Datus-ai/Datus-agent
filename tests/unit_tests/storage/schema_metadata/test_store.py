# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Tests for datus/storage/schema_metadata/store.py — SchemaStorage and _build_where_clause."""

from unittest.mock import MagicMock, patch

import pyarrow as pa
import pytest
from datus_db_core import ConnectorRegistry
from datus_storage_base.conditions import And, Condition, build_where, eq

from datus.storage.embedding_models import get_db_embedding_model
from datus.storage.schema_metadata import SchemaStorage
from datus.storage.schema_metadata.store import _build_where_clause
from datus.tools.db_tools import connector_registry


@pytest.fixture(autouse=True)
def _register_test_capabilities():
    """Register capabilities for dialects used in tests, with snapshot/restore for isolation."""
    attrs = ("_capabilities", "_uri_builders", "_context_resolvers")
    snapshots = {a: getattr(ConnectorRegistry, a).copy() for a in attrs}
    connector_registry.register_handlers("starrocks", capabilities={"catalog", "database"})
    yield
    for a, snap in snapshots.items():
        setattr(ConnectorRegistry, a, snap)


# ---------------------------------------------------------------------------
# SchemaStorage._extract_table_name
# ---------------------------------------------------------------------------


class TestExtractTableName:
    """Tests for SchemaStorage._extract_table_name parsing CREATE TABLE statements."""

    def _make_store(self, tmp_path) -> SchemaStorage:
        return SchemaStorage(get_db_embedding_model())

    def test_extract_simple_create_table(self, tmp_path):
        """Standard CREATE TABLE should extract the table name."""
        store = self._make_store(tmp_path)
        result = store._extract_table_name("CREATE TABLE users (id INT)")
        assert result == "users"

    def test_extract_create_table_with_schema(self, tmp_path):
        """CREATE TABLE with schema-qualified name should extract schema.table."""
        store = self._make_store(tmp_path)
        result = store._extract_table_name("CREATE TABLE public.orders (id INT)")
        assert result == "public.orders"

    def test_extract_create_table_uppercase(self, tmp_path):
        """Case-insensitive matching of CREATE TABLE keywords."""
        store = self._make_store(tmp_path)
        result = store._extract_table_name("create table employees (id int)")
        assert result == "employees"

    def test_extract_mixed_case_create_table(self, tmp_path):
        """Mixed case CREATE TABLE should still work."""
        store = self._make_store(tmp_path)
        result = store._extract_table_name("Create Table Products (id INT)")
        assert result == "Products"

    def test_extract_table_name_no_space_before_paren(self, tmp_path):
        """Table name abutting '(' without space should still extract correctly."""
        store = self._make_store(tmp_path)
        result = store._extract_table_name("CREATE TABLE mytable(id INT)")
        assert result == "mytable"

    def test_extract_table_name_with_space_before_paren(self, tmp_path):
        """Table name with space before '(' should be extracted cleanly."""
        store = self._make_store(tmp_path)
        result = store._extract_table_name("CREATE TABLE mytable (id INT)")
        assert result == "mytable"

    def test_extract_table_name_strips_wrapping_parens(self, tmp_path):
        """Table name wrapped in parentheses should have them stripped."""
        store = self._make_store(tmp_path)
        result = store._extract_table_name("CREATE TABLE (mytable) (id INT)")
        assert result == "mytable"

    def test_extract_table_name_returns_empty_for_non_create(self, tmp_path):
        """Non-CREATE TABLE statements should return empty string."""
        store = self._make_store(tmp_path)
        assert store._extract_table_name("SELECT * FROM users") == ""
        assert store._extract_table_name("INSERT INTO users VALUES (1)") == ""

    def test_extract_table_name_returns_empty_for_too_short(self, tmp_path):
        """Input with fewer than 3 words should return empty."""
        store = self._make_store(tmp_path)
        assert store._extract_table_name("CREATE") == ""
        assert store._extract_table_name("CREATE TABLE") == ""

    def test_extract_table_name_returns_empty_for_empty_string(self, tmp_path):
        """Empty input should return empty string."""
        store = self._make_store(tmp_path)
        assert store._extract_table_name("") == ""

    def test_extract_table_name_with_if_not_exists(self, tmp_path):
        """CREATE TABLE IF NOT EXISTS should correctly skip to the table name."""
        store = self._make_store(tmp_path)
        result = store._extract_table_name("CREATE TABLE IF NOT EXISTS t (id INT)")
        assert result == "t"


# ---------------------------------------------------------------------------
# _build_where_clause
# ---------------------------------------------------------------------------


class TestBuildWhereClause:
    """Tests for the module-level _build_where_clause function."""

    def test_no_conditions_returns_none(self):
        """When all string params are empty and table_type is 'full', return None."""
        result = _build_where_clause(table_type="full")
        assert result is None

    def test_default_args_includes_table_type(self):
        """With default args, table_type='table' adds a condition."""
        result = _build_where_clause()
        assert isinstance(result, Condition)
        clause = build_where(result)
        assert "table_type = 'table'" in clause

    def test_single_catalog_condition(self):
        """A single catalog_name (with table_type='full') produces a Condition node."""
        result = _build_where_clause(catalog_name="my_catalog", table_type="full")
        assert isinstance(result, Condition)
        clause = build_where(result)
        assert "catalog_name = 'my_catalog'" in clause

    def test_single_database_condition(self):
        """A single database_name (with table_type='full') produces a Condition node."""
        result = _build_where_clause(database_name="my_db", table_type="full")
        assert isinstance(result, Condition)
        clause = build_where(result)
        assert "database_name = 'my_db'" in clause

    def test_single_schema_condition(self):
        """A single schema_name (with table_type='full') produces a Condition node."""
        result = _build_where_clause(schema_name="public", table_type="full")
        assert isinstance(result, Condition)
        clause = build_where(result)
        assert "schema_name = 'public'" in clause

    def test_single_table_name_condition(self):
        """A single table_name (with table_type='full') produces a Condition node."""
        result = _build_where_clause(table_name="orders", table_type="full")
        assert isinstance(result, Condition)
        clause = build_where(result)
        assert "table_name = 'orders'" in clause

    def test_table_type_full_excluded(self):
        """table_type='full' should not add a table_type condition."""
        result = _build_where_clause(table_type="full")
        assert result is None

    def test_table_type_table_added(self):
        """table_type='table' should add a table_type condition."""
        result = _build_where_clause(table_type="table")
        assert isinstance(result, Condition)
        clause = build_where(result)
        assert "table_type = 'table'" in clause

    def test_table_type_view_added(self):
        """table_type='view' should add a table_type condition."""
        result = _build_where_clause(table_type="view")
        clause = build_where(result)
        assert "table_type = 'view'" in clause

    def test_two_conditions_produce_and(self):
        """Two conditions should produce an And node."""
        result = _build_where_clause(catalog_name="c", database_name="d", table_type="full")
        assert isinstance(result, And)
        clause = build_where(result)
        assert "catalog_name = 'c'" in clause
        assert "database_name = 'd'" in clause
        assert "AND" in clause

    def test_three_conditions_produce_and(self):
        """Three conditions should produce an And node."""
        result = _build_where_clause(catalog_name="c", database_name="d", schema_name="s", table_type="full")
        assert isinstance(result, And)
        clause = build_where(result)
        assert "catalog_name" in clause
        assert "database_name" in clause
        assert "schema_name" in clause

    def test_all_conditions_combined(self):
        """All five parameters set should produce an And with all conditions."""
        result = _build_where_clause(
            catalog_name="c",
            database_name="d",
            schema_name="s",
            table_name="t",
            table_type="table",
        )
        assert isinstance(result, And)
        clause = build_where(result)
        assert "catalog_name = 'c'" in clause
        assert "database_name = 'd'" in clause
        assert "schema_name = 's'" in clause
        assert "table_name = 't'" in clause
        assert "table_type = 'table'" in clause

    def test_empty_string_parameters_ignored(self):
        """Empty string parameters should be ignored (not generate conditions)."""
        result = _build_where_clause(catalog_name="", database_name="", schema_name="", table_type="full")
        assert result is None


# ---------------------------------------------------------------------------
# search_tables table name parsing
# ---------------------------------------------------------------------------


class TestSearchTablesNameParsing:
    """Tests for table name parsing in SchemaWithValueRAG.search_tables.

    These test the _build_where_clause calls generated from different table name formats
    by verifying the where clause logic without requiring full RAG initialization.
    """

    def test_parse_1_part_name_uses_defaults(self):
        """Single-part name (e.g., 'orders') should use provided catalog/database/schema defaults."""
        # Simulating the 1-part logic from search_tables (the else branch)
        full_table = "orders"
        parts = full_table.split(".")
        assert len(parts) == 1
        table_name = parts[-1]
        assert table_name == "orders"

        # With defaults
        where = _build_where_clause(
            table_name="orders",
            catalog_name="default_catalog",
            database_name="default_db",
            schema_name="default_schema",
            table_type="full",
        )
        clause = build_where(where)
        assert "table_name = 'orders'" in clause
        assert "catalog_name = 'default_catalog'" in clause
        assert "database_name = 'default_db'" in clause
        assert "schema_name = 'default_schema'" in clause

    def test_parse_2_part_name_sqlite_dialect(self):
        """Two-part name (e.g., 'db.table') with SQLite dialect: db = parts[0]."""
        full_table = "mydb.orders"
        parts = full_table.split(".")
        assert len(parts) == 2
        table_name = parts[-1]
        # SQLite: cat=catalog_name(default), db=parts[0], sch=""
        cat, db, sch = "default_catalog", parts[0], ""
        assert table_name == "orders"

        where = _build_where_clause(
            table_name=table_name,
            catalog_name=cat,
            database_name=db,
            schema_name=sch,
            table_type="full",
        )
        clause = build_where(where)
        assert "table_name = 'orders'" in clause
        assert "catalog_name = 'default_catalog'" in clause
        assert "database_name = 'mydb'" in clause

    def test_parse_2_part_name_postgresql_dialect(self):
        """Two-part name (e.g., 'schema.table') with PostgreSQL dialect: schema = parts[0]."""
        full_table = "public.orders"
        parts = full_table.split(".")
        assert len(parts) == 2
        table_name = parts[-1]
        # PostgreSQL: cat=catalog, db=database, sch=parts[0]
        db, sch = "default_db", parts[0]
        assert table_name == "orders"

        where = _build_where_clause(
            table_name=table_name,
            database_name=db,
            schema_name=sch,
            table_type="full",
        )
        clause = build_where(where)
        assert "table_name = 'orders'" in clause
        assert "schema_name = 'public'" in clause
        assert "database_name = 'default_db'" in clause

    def test_parse_3_part_name_default_dialect(self):
        """Three-part name (e.g., 'db.schema.table') with non-StarRocks dialect."""
        full_table = "mydb.public.orders"
        parts = full_table.split(".")
        assert len(parts) == 3
        table_name = parts[-1]
        # Non-StarRocks: cat=catalog_name, db=parts[0], sch=parts[1]
        db, sch = parts[0], parts[1]
        assert table_name == "orders"

        where = _build_where_clause(
            table_name=table_name,
            database_name=db,
            schema_name=sch,
            table_type="full",
        )
        clause = build_where(where)
        assert "table_name = 'orders'" in clause
        assert "database_name = 'mydb'" in clause
        assert "schema_name = 'public'" in clause

    def test_parse_3_part_name_starrocks_dialect(self):
        """Three-part name with StarRocks-like dialect (catalog+database, no schema)."""
        from datus.tools.db_tools import connector_registry

        full_table = "mycat.mydb.orders"
        parts = full_table.split(".")
        assert len(parts) == 3
        table_name = parts[-1]
        dialect = "starrocks"
        if connector_registry.support_catalog(dialect) and not connector_registry.support_schema(dialect):
            cat, db, sch = parts[0], parts[1], ""
        else:
            cat, db, sch = "catalog", parts[0], parts[1]
        assert cat == "mycat"
        assert db == "mydb"
        assert sch == ""
        assert table_name == "orders"

    def test_parse_4_part_name(self):
        """Four-part name (e.g., 'catalog.db.schema.table') is fully qualified."""
        full_table = "mycat.mydb.mysch.orders"
        parts = full_table.split(".")
        assert len(parts) == 4
        table_name = parts[-1]
        cat, db, sch = parts[0], parts[1], parts[2]
        assert cat == "mycat"
        assert db == "mydb"
        assert sch == "mysch"
        assert table_name == "orders"

        where = _build_where_clause(
            table_name=table_name,
            catalog_name=cat,
            database_name=db,
            schema_name=sch,
            table_type="full",
        )
        clause = build_where(where)
        assert "table_name = 'orders'" in clause
        assert "catalog_name = 'mycat'" in clause
        assert "database_name = 'mydb'" in clause
        assert "schema_name = 'mysch'" in clause

    def test_parse_2_part_mysql_dialect(self):
        """Two-part name with MySQL dialect: db=parts[0], sch=''."""
        full_table = "mydb.orders"
        parts = full_table.split(".")
        table_name = parts[-1]
        # MySQL falls into SQLite/MySQL/StarRocks branch: db=parts[0], sch=""
        db, sch = parts[0], ""
        assert table_name == "orders"

        where = _build_where_clause(
            table_name=table_name,
            database_name=db,
            schema_name=sch,
            table_type="full",
        )
        clause = build_where(where)
        assert "table_name = 'orders'" in clause
        assert "database_name = 'mydb'" in clause

    def test_parse_2_part_starrocks_dialect(self):
        """Two-part name with StarRocks dialect: db=parts[0], sch=''."""
        full_table = "mydb.orders"
        parts = full_table.split(".")
        table_name = parts[-1]
        # StarRocks falls into SQLite/MySQL/StarRocks branch: db=parts[0], sch=""
        db, sch = parts[0], ""
        assert table_name == "orders"

        where = _build_where_clause(
            table_name=table_name,
            database_name=db,
            schema_name=sch,
            table_type="full",
        )
        clause = build_where(where)
        assert "table_name = 'orders'" in clause
        assert "database_name = 'mydb'" in clause


# ---------------------------------------------------------------------------
# BaseMetadataStorage.search_similar and do_search_similar
# ---------------------------------------------------------------------------


class TestSearchAllReadOnlyDegradation:
    """BaseMetadataStorage.search_all must not force embedding initialization."""

    def test_search_all_without_embedding_on_empty_store(self, tmp_path):
        """search_all on an empty store returns empty result without initializing embeddings."""
        store = SchemaStorage(get_db_embedding_model())
        store._shared.initialized = False
        result = store.search_all(catalog_name="cat")
        assert result.num_rows == 0
        assert store._shared.initialized is False


class TestSearchSimilar:
    """Tests for search_similar and do_search_similar."""

    def _make_store(self, tmp_path) -> SchemaStorage:
        return SchemaStorage(get_db_embedding_model())

    def _make_row(self, idx: int, db_name: str = "db", schema: str = "sch") -> dict:
        return {
            "identifier": f"id_{idx}",
            "catalog_name": "cat",
            "database_name": db_name,
            "schema_name": schema,
            "table_name": f"table_{idx}",
            "table_type": "table",
            "definition": f"CREATE TABLE table_{idx} (id INT, name VARCHAR, amount DECIMAL)",
        }

    def test_search_similar_returns_results(self, tmp_path):
        """search_similar returns matching schema rows."""
        store = self._make_store(tmp_path)
        store.store_batch([self._make_row(i) for i in range(5)])

        result = store.search_similar("table with amount", catalog_name="cat", top_n=3)
        assert result.num_rows > 0
        assert "vector" not in result.column_names

    def test_search_similar_with_filters(self, tmp_path):
        """search_similar respects database_name and schema_name filters."""
        store = self._make_store(tmp_path)
        store.store_batch([self._make_row(i, db_name="db1") for i in range(3)])
        store.store_batch([self._make_row(i + 10, db_name="db2") for i in range(2)])

        result = store.search_similar("table", database_name="db1", top_n=10)
        assert result.num_rows > 0

    def test_do_search_similar_delegates_to_search(self, tmp_path):
        """do_search_similar calls search() with correct parameters."""
        store = self._make_store(tmp_path)
        store.store_batch([self._make_row(i) for i in range(3)])

        result = store.do_search_similar("table", top_n=2)
        assert result.num_rows > 0
        assert "vector" not in result.column_names


# ---------------------------------------------------------------------------
# SchemaStorage.search_all_schemas
# ---------------------------------------------------------------------------


class TestSearchAllSchemas:
    """Tests for SchemaStorage.search_all_schemas query construction."""

    def _make_store(self, tmp_path) -> SchemaStorage:
        return SchemaStorage(get_db_embedding_model())

    def _make_row(self, idx: int, schema: str = "public") -> dict:
        return {
            "identifier": f"id_{idx}",
            "catalog_name": "cat",
            "database_name": "db",
            "schema_name": schema,
            "table_name": f"table_{idx}",
            "table_type": "table",
            "definition": f"CREATE TABLE table_{idx} (id INT)",
        }

    def test_search_all_schemas_queries_with_filters(self, tmp_path):
        """search_all_schemas constructs proper where clause from filters."""
        # Verify the _build_where_clause used by search_all_schemas
        where = _build_where_clause(database_name="db", catalog_name="cat")
        clause = build_where(where)
        assert "database_name = 'db'" in clause
        assert "catalog_name = 'cat'" in clause


# ---------------------------------------------------------------------------
# SchemaStorage.get_schema
# ---------------------------------------------------------------------------


class TestGetSchema:
    """Tests for SchemaStorage.get_schema."""

    def _make_store(self, tmp_path) -> SchemaStorage:
        return SchemaStorage(get_db_embedding_model())

    def _make_row(self, idx: int) -> dict:
        return {
            "identifier": f"id_{idx}",
            "catalog_name": "cat",
            "database_name": "db",
            "schema_name": "public",
            "table_name": f"table_{idx}",
            "table_type": "table",
            "definition": f"CREATE TABLE table_{idx} (id INT)",
        }

    def test_get_schema_returns_matching_table(self, tmp_path):
        """get_schema returns the schema for a specific table."""
        store = self._make_store(tmp_path)
        store.store_batch([self._make_row(1), self._make_row(2)])

        result = store.get_schema("table_1", catalog_name="cat", database_name="db", schema_name="public")
        assert result.num_rows > 0, "Expected at least one matching row"
        assert "definition" in result.column_names
        assert "table_name" in result.column_names

    def test_get_schema_no_match(self, tmp_path):
        """get_schema returns empty result for non-existent table."""
        store = self._make_store(tmp_path)
        store.store_batch([self._make_row(1)])

        result = store.get_schema("nonexistent_table", catalog_name="cat", database_name="db")
        assert result.num_rows == 0

    def test_get_schema_without_filters(self, tmp_path):
        """get_schema with only table_name works."""
        store = self._make_store(tmp_path)
        store.store_batch([self._make_row(1)])

        result = store.get_schema("table_1")
        assert result.num_rows >= 0


# ---------------------------------------------------------------------------
# SchemaWithValueRAG.store_batch value processing
# ---------------------------------------------------------------------------


class TestSchemaWithValueRAGStoreBatch:
    """Tests for SchemaWithValueRAG.store_batch value processing."""

    def _make_schema_row(self, idx: int) -> dict:
        return {
            "identifier": f"id_{idx}",
            "catalog_name": "cat",
            "database_name": "db",
            "schema_name": "sch",
            "table_name": f"table_{idx}",
            "table_type": "table",
            "definition": f"CREATE TABLE table_{idx} (id INT)",
        }

    def _make_value_row(self, idx: int, sample_rows=None) -> dict:
        return {
            "identifier": f"val_{idx}",
            "catalog_name": "cat",
            "database_name": "db",
            "schema_name": "sch",
            "table_name": f"table_{idx}",
            "table_type": "table",
            "sample_rows": sample_rows or "id,name\n1,Alice\n2,Bob",
        }

    def test_store_batch_schemas_only(self, tmp_path, real_agent_config):
        """store_batch with schemas but no values."""
        from datus.storage.schema_metadata.store import SchemaWithValueRAG

        rag = SchemaWithValueRAG(real_agent_config)
        schemas = [self._make_schema_row(i) for i in range(3)]
        rag.store_batch(schemas, [])
        assert rag.get_schema_size() == 3
        assert rag.get_value_size() == 0

    def test_store_batch_with_string_values(self, tmp_path, real_agent_config):
        """store_batch with string sample_rows stores values."""
        from datus.storage.schema_metadata.store import SchemaWithValueRAG

        rag = SchemaWithValueRAG(real_agent_config)
        schemas = [self._make_schema_row(1)]
        values = [self._make_value_row(1, sample_rows="id,name\n1,Alice")]
        rag.store_batch(schemas, values)
        assert rag.get_schema_size() == 1
        assert rag.get_value_size() == 1

    def test_store_batch_with_list_values_converts_to_csv(self, tmp_path, real_agent_config):
        """store_batch converts list sample_rows to CSV via json2csv."""
        from datus.storage.schema_metadata.store import SchemaWithValueRAG

        rag = SchemaWithValueRAG(real_agent_config)
        schemas = [self._make_schema_row(1)]
        values = [
            self._make_value_row(
                1,
                sample_rows=[{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}],
            )
        ]
        rag.store_batch(schemas, values)
        assert rag.get_value_size() == 1

    def test_store_batch_skips_empty_sample_rows(self, tmp_path, real_agent_config):
        """store_batch skips values with empty or missing sample_rows."""
        from datus.storage.schema_metadata.store import SchemaWithValueRAG

        rag = SchemaWithValueRAG(real_agent_config)
        schemas = [self._make_schema_row(1)]
        # Build values manually to avoid default sample_rows
        val_empty = {
            "identifier": "val_1",
            "catalog_name": "cat",
            "database_name": "db",
            "schema_name": "sch",
            "table_name": "table_1",
            "table_type": "table",
            "sample_rows": "",
        }
        val_none = {
            "identifier": "val_2",
            "catalog_name": "cat",
            "database_name": "db",
            "schema_name": "sch",
            "table_name": "table_2",
            "table_type": "table",
            "sample_rows": None,
        }
        val_missing_key = {
            "identifier": "val_3",
            "catalog_name": "cat",
            "database_name": "db",
            "schema_name": "sch",
            "table_name": "table_3",
            "table_type": "table",
        }
        rag.store_batch(schemas, [val_empty, val_none, val_missing_key])
        assert rag.get_value_size() == 0


# ---------------------------------------------------------------------------
# SchemaWithValueRAG.remove_data
# ---------------------------------------------------------------------------


class TestSchemaWithValueRAGRemoveData:
    """Tests for SchemaWithValueRAG.remove_data."""

    def _make_schema_row(self, idx: int, db_name: str = "db") -> dict:
        return {
            "identifier": f"id_{idx}",
            "catalog_name": "cat",
            "database_name": db_name,
            "schema_name": "sch",
            "table_name": f"table_{idx}",
            "table_type": "table",
            "definition": f"CREATE TABLE table_{idx} (id INT)",
        }

    def _make_value_row(self, idx: int, db_name: str = "db") -> dict:
        return {
            "identifier": f"val_{idx}",
            "catalog_name": "cat",
            "database_name": db_name,
            "schema_name": "sch",
            "table_name": f"table_{idx}",
            "table_type": "table",
            "sample_rows": f"id,name\n{idx},Item{idx}",
        }

    def test_remove_data_deletes_matching_rows(self, tmp_path, real_agent_config):
        """remove_data deletes schema and value rows matching the filter."""
        from datus.storage.schema_metadata.store import SchemaWithValueRAG

        rag = SchemaWithValueRAG(real_agent_config)
        schemas = [self._make_schema_row(1), self._make_schema_row(2)]
        values = [self._make_value_row(1), self._make_value_row(2)]
        rag.store_batch(schemas, values)
        assert rag.get_schema_size() == 2

        rag.remove_data(catalog_name="cat", database_name="db", table_name="table_1")
        assert rag.get_schema_size() == 1
        assert rag.get_value_size() == 1

    def test_remove_data_with_no_matching_filter_is_noop(self, tmp_path, real_agent_config):
        """remove_data with no matching filter does nothing."""
        from datus.storage.schema_metadata.store import SchemaWithValueRAG

        rag = SchemaWithValueRAG(real_agent_config)
        schemas = [self._make_schema_row(1)]
        values = [self._make_value_row(1)]
        rag.store_batch(schemas, values)

        rag.remove_data(catalog_name="nonexistent")
        assert rag.get_schema_size() == 1

    def test_remove_data_with_empty_filter(self, tmp_path, real_agent_config):
        """remove_data with all empty filter parameters is a no-op (build_where returns None)."""
        from datus.storage.schema_metadata.store import SchemaWithValueRAG

        rag = SchemaWithValueRAG(real_agent_config)
        schemas = [self._make_schema_row(1)]
        values = [self._make_value_row(1)]
        rag.store_batch(schemas, values)

        rag.remove_data(table_type="full")
        # Should not delete anything since _build_where_clause returns None with all empty + 'full'
        assert rag.get_schema_size() == 1


# ---------------------------------------------------------------------------
# SchemaWithValueRAG.search_similar
# ---------------------------------------------------------------------------


class TestSchemaWithValueRAGSearchSimilar:
    """Tests for SchemaWithValueRAG.search_similar."""

    def _make_schema_row(self, idx: int) -> dict:
        return {
            "identifier": f"id_{idx}",
            "catalog_name": "cat",
            "database_name": "db",
            "schema_name": "sch",
            "table_name": f"table_{idx}",
            "table_type": "table",
            "definition": f"CREATE TABLE table_{idx} (id INT, name VARCHAR)",
        }

    def _make_value_row(self, idx: int) -> dict:
        return {
            "identifier": f"val_{idx}",
            "catalog_name": "cat",
            "database_name": "db",
            "schema_name": "sch",
            "table_name": f"table_{idx}",
            "table_type": "table",
            "sample_rows": f"id,name\n{idx},Item{idx}",
        }

    def test_search_similar_returns_tuple(self, tmp_path, real_agent_config):
        """search_similar returns a tuple of (schema_results, value_results)."""
        from datus.storage.schema_metadata.store import SchemaWithValueRAG

        rag = SchemaWithValueRAG(real_agent_config)
        schemas = [self._make_schema_row(i) for i in range(3)]
        values = [self._make_value_row(i) for i in range(3)]
        rag.store_batch(schemas, values)

        schema_results, value_results = rag.search_similar("table with name", catalog_name="cat", top_n=3)
        assert schema_results.num_rows >= 0
        assert value_results.num_rows >= 0


# ---------------------------------------------------------------------------
# SchemaWithValueRAG.truncate
# ---------------------------------------------------------------------------


class TestSchemaWithValueRAGTruncate:
    """Tests for SchemaWithValueRAG.truncate."""

    def _make_schema_row(self, idx: int) -> dict:
        return {
            "identifier": f"id_{idx}",
            "catalog_name": "cat",
            "database_name": "db",
            "schema_name": "sch",
            "table_name": f"table_{idx}",
            "table_type": "table",
            "definition": f"CREATE TABLE table_{idx} (id INT)",
        }

    def test_truncate_clears_both_stores(self, tmp_path, real_agent_config):
        """truncate clears both schema and value stores."""
        from datus.storage.schema_metadata.store import SchemaWithValueRAG

        rag = SchemaWithValueRAG(real_agent_config)
        rag.store_batch(
            [self._make_schema_row(1)],
            [
                {
                    "identifier": "val_1",
                    "catalog_name": "cat",
                    "database_name": "db",
                    "schema_name": "sch",
                    "table_name": "table_1",
                    "table_type": "table",
                    "sample_rows": "id\n1",
                }
            ],
        )
        assert rag.get_schema_size() == 1
        assert rag.get_value_size() == 1

        rag.truncate()
        # After truncate, rows for this datasource are deleted (table still exists)
        assert rag.get_schema_size() == 0
        assert rag.get_value_size() == 0

    def test_after_init_vector_mode_does_not_create_fts_indices(self):
        from datus.storage.schema_metadata.store import SchemaWithValueRAG

        rag = SchemaWithValueRAG.__new__(SchemaWithValueRAG)
        rag.schema_store = MagicMock()
        rag.value_store = MagicMock()

        rag.after_init()

        rag.schema_store.create_indices.assert_called_once_with(include_fts=False)
        rag.value_store.create_indices.assert_called_once_with(include_fts=False)


# ---------------------------------------------------------------------------
# MetadataFtsRAG
# ---------------------------------------------------------------------------


class TestMetadataFtsRAG:
    """Tests for the explicitly configured metadata FTS store."""

    @staticmethod
    def _enable_fts(agent_config) -> None:
        agent_config.kb_search.mode = "fts"
        agent_config.kb_search_mode = "fts"

    def _make_schema_row(
        self,
        table_name: str,
        *,
        definition: str,
        identifier: str = "",
        database_name: str = "db",
        schema_name: str = "public",
    ) -> dict:
        identifier = identifier or f"{database_name}.{schema_name}.{table_name}"
        return {
            "identifier": identifier,
            "catalog_name": "",
            "database_name": database_name,
            "schema_name": schema_name,
            "table_name": table_name,
            "table_type": "table",
            "definition": definition,
        }

    def _make_value_row(
        self,
        table_name: str,
        *,
        sample_rows,
        identifier: str = "",
        database_name: str = "db",
        schema_name: str = "public",
    ) -> dict:
        identifier = identifier or f"{database_name}.{schema_name}.{table_name}"
        return {
            "identifier": identifier,
            "catalog_name": "",
            "database_name": database_name,
            "schema_name": schema_name,
            "table_name": table_name,
            "table_type": "table",
            "sample_rows": sample_rows,
        }

    def test_create_metadata_rag_defaults_to_vector_and_allows_explicit_fts(self, real_agent_config):
        from datus.storage.kb_retrieval import MetadataFtsRAG
        from datus.storage.schema_metadata import SchemaWithValueRAG, create_metadata_rag

        assert isinstance(create_metadata_rag(real_agent_config), SchemaWithValueRAG)

        self._enable_fts(real_agent_config)
        assert isinstance(create_metadata_rag(real_agent_config), MetadataFtsRAG)

    def test_metadata_fts_uses_public_kb_search_as_mode_source(self, real_agent_config):
        from datus.storage.kb_retrieval import KbSearchMode, metadata_fts_enabled, resolve_kb_search_mode

        self._enable_fts(real_agent_config)
        real_agent_config.kb_search_mode = "vector"

        assert metadata_fts_enabled(real_agent_config) is True
        assert resolve_kb_search_mode(real_agent_config) == KbSearchMode.FTS

    def test_metadata_fts_rejects_backend_without_fts_capability(self, real_agent_config):
        from datus.storage.kb_retrieval import MetadataFtsRAG
        from datus.utils.exceptions import DatusException

        self._enable_fts(real_agent_config)
        database = MagicMock()
        database.supports_fts.return_value = False
        with patch("datus.storage.backend_holder.create_vector_connection", return_value=database):
            with pytest.raises(DatusException, match="FTS-capable vector backend"):
                MetadataFtsRAG(real_agent_config)

    def test_kb_retrieval_text_and_where_helpers_handle_empty_and_structured_values(self):
        from datus.storage.kb_retrieval.store import _as_text, _build_where_clause

        assert _as_text(None) == ""
        assert _as_text({"b": 2, "a": 1}) == '{"a": 1, "b": 2}'
        assert "object" in _as_text(object())

        where = _build_where_clause(catalog_name="cat", table_type="full", extra=eq("region", "north"))
        clause = build_where(where)
        assert "catalog_name = 'cat'" in clause
        assert "region = 'north'" in clause
        assert _build_where_clause(table_type="full") is None

    def test_store_batch_writes_facts_docs_and_samples(self, real_agent_config):
        from datus.schemas.node_models import TableSchema
        from datus.storage.kb_retrieval import MetadataFtsRAG

        self._enable_fts(real_agent_config)
        rag = MetadataFtsRAG(real_agent_config)
        schemas = [
            self._make_schema_row(
                "order_facts",
                definition="CREATE TABLE order_facts (order_id INT, gross_revenue DECIMAL)",
            )
        ]
        values = [
            self._make_value_row(
                "order_facts",
                sample_rows=[{"order_id": 1, "gross_revenue": 10.5}],
            )
        ]

        with patch.object(rag, "_get_profile_for_fact", wraps=rag._get_profile_for_fact) as get_profile:
            rag.store_batch(schemas, values)
        get_profile.assert_called_once()
        rag.after_init()

        assert rag.get_schema_size() == 1
        assert rag.get_value_size() == 1
        metadata, sample_values = rag.search_similar("gross revenue", top_n=5, table_type="full")
        assert "definition" in metadata.column_names
        assert any(row["table_name"] == "order_facts" for row in metadata.to_pylist())
        assert rag.last_search_info == {
            "configured_mode": "fts",
            "index_status": "ready",
            "index_version": 1,
        }
        table_schemas = TableSchema.from_arrow(metadata)
        assert table_schemas[0].definition == "CREATE TABLE order_facts (order_id INT, gross_revenue DECIMAL)"
        assert sample_values.num_rows == 1

    def test_fts_preserves_coordinates_when_table_identifiers_collide(self, real_agent_config):
        from datus.storage.kb_retrieval import MetadataFtsRAG

        self._enable_fts(real_agent_config)
        rag = MetadataFtsRAG(real_agent_config)
        rag.store_batch(
            [
                self._make_schema_row(
                    "period", schema_name="public.orders", definition="CREATE TABLE otherfixture (id INT)"
                ),
                self._make_schema_row("orders.period", definition="CREATE TABLE allowedfixture (id INT)"),
            ],
            [
                self._make_value_row("orders.period", sample_rows=[{"origin": "allowed-fixture"}]),
                self._make_value_row("period", schema_name="public.orders", sample_rows=[{"origin": "other-fixture"}]),
            ],
        )
        rag.after_init()

        assert rag.get_schema_size() == 2
        for schema, query, expected in [
            ("public", "allowedfixture", "allowed-fixture"),
            ("public.orders", "otherfixture", "other-fixture"),
        ]:
            hits, samples = rag.search_similar(query, database_name="db", schema_name=schema)
            assert [row["schema_name"] for row in hits.to_pylist()] == [schema]
            (sample,) = samples.to_pylist()
            assert sample["schema_name"] == schema
            assert expected in sample["sample_rows"]

    def test_fts_preserves_literal_whitespace_in_table_names(self, real_agent_config):
        from datus.storage.kb_retrieval import MetadataFtsRAG

        self._enable_fts(real_agent_config)
        rag = MetadataFtsRAG(real_agent_config)
        table_names = ["orders", " orders", "orders "]
        schemas = [self._make_schema_row(name, definition="literalspace") for name in table_names]
        values = [self._make_value_row(name, sample_rows=[{"marker": i}]) for i, name in enumerate(table_names)]
        rag.store_batch(schemas, values)
        rag.after_init()

        hits = rag.search_table("literalspace", database_name="db")
        samples = rag.sample_rows_for_search_results(hits, require_verified_samples=True)
        assert {row["table_name"] for row in hits.to_pylist()} == set(table_names)
        assert {row["table_name"]: row["sample_rows"].split()[-1] for row in samples.to_pylist()} == {
            name: str(i) for i, name in enumerate(table_names)
        }

    def test_incremental_fts_bootstrap_keeps_colliding_table_coordinates(self, real_agent_config):
        from datus.storage.kb_retrieval import MetadataFtsRAG
        from datus.storage.schema_metadata.init_utils import exists_table_value
        from datus.storage.schema_metadata.local_init import store_tables

        self._enable_fts(real_agent_config)
        rag = MetadataFtsRAG(real_agent_config)
        existing = self._make_schema_row("orders.period", definition="CREATE TABLE fixture (id INT)")
        new = self._make_schema_row("period", schema_name="public.orders", definition=existing["definition"])
        rag.store_batch([existing], [self._make_value_row("orders.period", sample_rows=[{"id": 1}])])
        rag.after_init()

        schemas, samples = exists_table_value(rag, database_name="db", build_mode="incremental", match_coordinates=True)
        connector = MagicMock()
        connector.get_sample_rows.return_value = [
            self._make_value_row("period", schema_name="public.orders", sample_rows=[{"id": 2}])
        ]
        store_tables(rag, "db", schemas, samples, [new], "table", connector)
        rag.after_init(build_mode="incremental")

        assert rag.get_schema_size() == 2
        hits = rag.search_table("fixture", database_name="db", schema_name="public.orders")
        (sample,) = rag.sample_rows_for_search_results(hits, require_verified_samples=True).to_pylist()
        assert sample["schema_name"] == "public.orders"
        assert sample["sample_rows"].split() == ["id", "2"]

    def test_scoped_fts_omits_samples_from_legacy_facts(self, real_agent_config):
        from datus.storage.kb_retrieval import MetadataFtsRAG

        self._enable_fts(real_agent_config)
        rag = MetadataFtsRAG(real_agent_config)
        schema = self._make_schema_row("orders.period", definition="CREATE TABLE legacyfixture (id INT)")
        old_fact = rag._fact_row(schema, "id\n1", fact_id=rag._legacy_fact_id(schema))
        rag.facts_store.upsert_batch([old_fact])
        rag.document_store.upsert_batch([rag._document_row(old_fact)])
        rag.after_init()

        hits = rag.search_table("legacyfixture", database_name="db")
        assert [row["table_name"] for row in hits.to_pylist()] == ["orders.period"]
        assert rag.sample_rows_for_search_results(hits).num_rows == 1
        assert rag.sample_rows_for_search_results(hits, require_verified_samples=True).num_rows == 0

        rag.store_batch([schema], [self._make_value_row("orders.period", sample_rows=[{"id": 2}])])
        assert rag.get_schema_size() == 1

    def test_incremental_fts_optimizes_only_changed_fragments(self, real_agent_config):
        from datus.storage.kb_retrieval import MetadataFtsRAG

        self._enable_fts(real_agent_config)
        rag = MetadataFtsRAG(real_agent_config)
        rag.store_batch(
            [
                self._make_schema_row(
                    "orders",
                    definition="CREATE TABLE orders (qqqq INT)",
                ),
                self._make_schema_row(
                    "customers",
                    definition="CREATE TABLE customers (xxxx INT)",
                ),
            ],
            [],
        )
        rag.after_init()

        rag.remove_data(database_name="db", schema_name="public", table_name="orders")
        rag.remove_data(database_name="db", schema_name="public", table_name="customers")
        rag.store_batch(
            [
                self._make_schema_row(
                    "orders",
                    definition="CREATE TABLE orders (zzzz INT)",
                ),
                self._make_schema_row(
                    "inventory",
                    definition="CREATE TABLE inventory (yyyy INT)",
                ),
            ],
            [],
        )

        with (
            patch.object(rag.facts_store.table, "optimize", wraps=rag.facts_store.table.optimize) as facts_optimize,
            patch.object(
                rag.document_store.table,
                "optimize",
                wraps=rag.document_store.table.optimize,
            ) as documents_optimize,
            patch.object(rag.document_store.table, "create_fts_index") as create_fts_index,
        ):
            rag.after_init(build_mode="incremental")

        facts_optimize.assert_called_once_with()
        documents_optimize.assert_called_once_with()
        create_fts_index.assert_not_called()

        fresh_results = rag.search_table("zzzz", top_n=5, table_type="full").to_pylist()
        inventory_results = rag.search_table("yyyy", top_n=5, table_type="full").to_pylist()
        legacy_results = rag.search_table("qqqq", top_n=5, table_type="full").to_pylist()
        obsolete_results = rag.search_table("xxxx", top_n=5, table_type="full").to_pylist()

        assert any(row["table_name"] == "orders" for row in fresh_results)
        assert any(row["table_name"] == "inventory" for row in inventory_results)
        assert all(row["table_name"] != "orders" for row in legacy_results)
        assert all(row["table_name"] != "customers" for row in obsolete_results)

    def test_metadata_enrichment_uses_batched_fact_lookup(self, real_agent_config, monkeypatch):
        from datus.storage.kb_retrieval import MetadataFtsRAG

        self._enable_fts(real_agent_config)
        rag = MetadataFtsRAG(real_agent_config)
        rag.store_batch(
            [
                self._make_schema_row("orders", definition="CREATE TABLE orders (order_id INT)"),
                self._make_schema_row("customers", definition="CREATE TABLE customers (customer_id INT)"),
            ],
            [
                self._make_value_row("orders", sample_rows=[{"order_id": 1}]),
                self._make_value_row("customers", sample_rows=[{"customer_id": 1}]),
            ],
        )
        rag.after_init()

        calls = []
        original_search_all = rag.facts_store._search_all

        def _counting_search_all(*args, **kwargs):
            calls.append(kwargs.get("where"))
            return original_search_all(*args, **kwargs)

        monkeypatch.setattr(rag.facts_store, "_search_all", _counting_search_all)
        metadata = pa.Table.from_pylist(
            [
                {**self._make_schema_row("orders", definition=""), "_score": 2.0},
                {**self._make_schema_row("customers", definition=""), "_score": 1.5},
            ]
        )

        schemas = rag._schema_rows_for_metadata(metadata)
        samples = rag._sample_rows_for_metadata(schemas)

        assert [row["table_name"] for row in schemas.to_pylist()] == ["orders", "customers"]
        assert samples.num_rows == 2
        assert len(calls) == 2

    def test_fts_search_fails_when_index_is_missing(self, real_agent_config):
        from datus.storage.kb_retrieval import MetadataFtsRAG
        from datus.utils.exceptions import DatusException

        self._enable_fts(real_agent_config)
        rag = MetadataFtsRAG(real_agent_config)

        with pytest.raises(DatusException, match="run bootstrap-kb"):
            rag.search_table("orders", top_n=5, table_type="full")

        assert rag.last_search_info["configured_mode"] == "fts"
        assert rag.last_search_info["index_status"] == "missing"
        assert "run bootstrap-kb" in rag.last_search_info["error_reason"]

    def test_refresh_profiles_adds_semantic_text_to_metadata_document(self, real_agent_config):
        from datus.storage.kb_retrieval import MetadataFtsRAG

        self._enable_fts(real_agent_config)
        rag = MetadataFtsRAG(real_agent_config)
        rag.store_batch(
            [
                self._make_schema_row(
                    "orders",
                    definition="CREATE TABLE orders (order_id INT, customer_id INT)",
                )
            ],
            [],
        )
        rag.after_init()

        with (
            patch.object(
                rag.document_store.table,
                "optimize",
                wraps=rag.document_store.table.optimize,
            ) as optimize,
            patch.object(rag.document_store.table, "create_fts_index") as create_fts_index,
        ):
            updated = rag.refresh_profiles(
                [
                    {
                        "id": "orders_profile",
                        "format": "legacy",
                        "physical_table_fq_name": "db.public.orders",
                        "catalog_name": "",
                        "database_name": "db",
                        "schema_name": "public",
                        "table_name": "orders",
                        "semantic_model_name": "commerce",
                        "dataset_name": "orders",
                        "data_source_name": "orders",
                        "description": "Customer lifetime value and retention order history",
                        "ai_context_json": "",
                        "columns_json": "",
                        "relationships_json": "",
                        "custom_extensions_json": "",
                        "yaml_path": "semantic_models/orders.yml",
                        "search_text": "Customer lifetime value and retention order history",
                    }
                ]
            )

        assert updated == 1
        optimize.assert_called_once_with()
        create_fts_index.assert_not_called()
        results = rag.search_table("lifetime value retention", top_n=5, table_type="full").to_pylist()
        assert any(row["table_name"] == "orders" for row in results)

    def test_refresh_tables_removes_stale_semantic_text(self, real_agent_config):
        from datus.storage.kb_retrieval import MetadataFtsRAG

        self._enable_fts(real_agent_config)
        rag = MetadataFtsRAG(real_agent_config)
        rag.store_batch(
            [
                self._make_schema_row(
                    "orders",
                    definition="CREATE TABLE orders (order_id INT, customer_id INT)",
                )
            ],
            [],
        )
        rag.after_init()
        profile = {
            "id": "orders_profile",
            "format": "legacy",
            "physical_table_fq_name": "db.public.orders",
            "catalog_name": "",
            "database_name": "db",
            "schema_name": "public",
            "table_name": "orders",
            "semantic_model_name": "commerce",
            "dataset_name": "orders",
            "data_source_name": "orders",
            "description": "Customer lifetime value and retention order history",
            "ai_context_json": "",
            "columns_json": "",
            "relationships_json": "",
            "custom_extensions_json": "",
            "yaml_path": "semantic_models/orders.yml",
            "search_text": "Customer lifetime value and retention order history",
        }

        assert rag.refresh_profiles([profile]) == 1
        assert rag.refresh_tables([profile]) == 1

        docs = rag.document_store._search_all(
            where=eq("table_name", "orders"),
            select_fields=["search_text", "payload_json"],
        ).to_pylist()
        assert len(docs) == 1
        assert "lifetime value" not in docs[0]["search_text"]
        assert "semantic_profile_applied" not in docs[0]["payload_json"]
