# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Tests for datus/storage/metric/store.py — MetricStorage."""

import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from datus.storage.embedding_models import get_metric_embedding_model
from datus.storage.metric.store import MetricStorage, metric_definition_conflict
from datus.storage.vector.metric_lookup import create_postgres_display_name_index, create_postgres_metric_indexes


def test_postgres_base_measure_names_match_native_catalog_only_for_the_same_dependencies():
    stored = {"base_measures": "{orders_count,items_sum}"}
    assert metric_definition_conflict(stored, {"base_measures": ["items_sum", "orders_count"]}) is None
    assert metric_definition_conflict(stored, {"base_measures": ["orders_count"]}) == "base_measures"


@pytest.fixture
def metric_storage(tmp_path) -> MetricStorage:
    """Create a MetricStorage instance backed by a tmp_path vector store."""
    return MetricStorage(embedding_model=get_metric_embedding_model())


def _make_metric(idx: int, subject_path: list[str] | None = None, yaml_path: str = "") -> dict:
    """Build a single metric dict with required fields."""
    return {
        "subject_path": subject_path or ["Finance", "Revenue"],
        "id": f"metric:test_{idx}",
        "name": f"test_metric_{idx}",
        "semantic_model_name": "orders_model",
        "description": f"Test metric number {idx} for measuring things",
        "metric_type": "simple",
        "measure_expr": f"COUNT(DISTINCT col_{idx})",
        "base_measures": [f"measure_{idx}"],
        "dimensions": ["dim_a", "dim_b"],
        "entities": ["entity_x"],
        "catalog_name": "default",
        "database_name": "analytics",
        "schema_name": "public",
        "sql": f"SELECT COUNT(DISTINCT col_{idx}) FROM orders",
        "yaml_path": yaml_path,
    }


# ---------------------------------------------------------------------------
# MetricStorage schema construction
# ---------------------------------------------------------------------------


class TestMetricStorageSchema:
    """Tests for MetricStorage schema and initialization."""

    def test_table_name_is_metrics(self, metric_storage: MetricStorage):
        """The table should be named 'metrics'."""
        assert metric_storage.table_name == "metrics"

    def test_vector_source_name_is_description(self, metric_storage: MetricStorage):
        """Vector source should be 'description' field."""
        assert metric_storage.vector_source_name == "description"

    def test_vector_column_name_is_vector(self, metric_storage: MetricStorage):
        """Vector column should be named 'vector'."""
        assert metric_storage.vector_column_name == "vector"

    def test_postgres_legacy_metric_columns_preserve_boolean_type(self, metric_storage):
        import duckdb
        from datus_storage_postgresql.vector.backend import PgVectorDb

        # Exercise the adapter's schema inspection and DDL on a local SQL engine.
        with duckdb.connect() as connection:

            def execute(statement, params=None):
                sql = statement if isinstance(statement, str) else statement.as_string(None)
                return connection.execute(sql.replace("%s", "?"), params)

            client = SimpleNamespace(execute=execute, commit=connection.commit)
            db = PgVectorDb(pool=SimpleNamespace(connection=lambda: nullcontext(client)), config={}, namespace="proj")
            connection.execute("CREATE TABLE proj.metrics (id TEXT, uid TEXT, datasource_id TEXT, storage_key TEXT)")
            connection.execute("INSERT INTO proj.metrics (id) VALUES ('original')")
            metric_storage.db = db
            table = metric_storage._open_existing_table_for_read()
            assert {"display_name", "ai_context_json", "is_hidden"} <= set(table.column_names)
            connection.execute("INSERT INTO proj.metrics (id, is_hidden) VALUES ('legacy', NULL), ('helper', TRUE)")
            assert connection.execute(
                "SELECT id, display_name, ai_context_json, is_hidden FROM proj.metrics WHERE is_hidden IS NOT TRUE ORDER BY id"
            ).fetchall() == [("legacy", None, None, None), ("original", "", "", False)]

    def test_postgres_lookup_index_names_fit_long_table_prefixes(self):
        connection = Mock()
        pool = SimpleNamespace(connection=lambda: nullcontext(connection))
        prefix = "p" * 50
        for suffix in ("a", "b"):
            table = SimpleNamespace(table_name=f"public.{prefix}{suffix}metrics", _pool=pool)
            create_postgres_metric_indexes(table, 120)
            create_postgres_display_name_index(table)

        statements = [call.args[0] for call in connection.execute.call_args_list]
        ddl = [s if isinstance(s, str) else s.as_string(None) for s in statements]
        assert sum("USING hash (display_name)" in s for s in ddl) == 2
        names = [s.split('"', 2)[1] for s in ddl if s.startswith("CREATE INDEX")]
        # PostgreSQL compares at most the first 63 bytes of these identifiers.
        assert len({name.encode()[:63] for name in names}) == 6
        assert all(len(name.encode()) <= 63 for name in names)

    @pytest.mark.parametrize("count", [0, 1, 3])
    def test_postgres_exact_lookup_binds_project_and_metric_scope(self, metric_storage, monkeypatch, count):
        import pyarrow as pa
        from datus_storage_base.backend_config import LOGICAL_NAMESPACE_COLUMN, IsolationType
        from datus_storage_base.conditions import compile_where_params, eq
        from datus_storage_postgresql.vector.backend import PgVectorTable

        connection = Mock()
        ids = [f"metric:revenue_{i}" for i in range(count)]
        connection.execute.return_value.fetchall.return_value = [{"id": value} for value in ids]
        table = PgVectorTable(
            table_name="project.metrics",
            pool=SimpleNamespace(connection=lambda: nullcontext(connection)),
            isolation=IsolationType.LOGICAL,
            logical_namespace="workspace_a",
        )
        monkeypatch.setattr(metric_storage, "_open_existing_table_for_read", lambda: table)
        read_rows = Mock(return_value=pa.Table.from_pylist([{"id": value, "name": "Revenue"} for value in ids]))
        monkeypatch.setattr(metric_storage, "_search_all", read_rows)

        model = "Retailer's 20% cohort"
        result = metric_storage.search_indexed_exact_metrics({"revenue"}, None, [eq("semantic_model_name", model)])
        query, params = connection.execute.call_args.args
        statement = query.as_string(None)
        assert 'FROM "project"."metrics"' in statement
        assert f"{LOGICAL_NAMESPACE_COLUMN} = %s" in statement
        assert "datasource_id" in statement and "semantic_model_name = %s" in statement
        assert statement.count("= ANY(%s)") == 2
        assert model not in statement and params[0] == "workspace_a" and model in params
        assert params[-2:] == [["revenue"], ["revenue"]]
        if count == 1:
            assert result == [{"id": ids[0], "name": "Revenue", "subject_path": []}]
            fragment, values = compile_where_params(read_rows.call_args.kwargs["where"])
            assert "id IN (" in fragment and ids[0] in values and model in values
        else:
            read_rows.assert_not_called()
            assert result == ([] if count == 0 else None)

    def test_schema_has_expected_fields(self, metric_storage: MetricStorage):
        """Schema should contain all expected metric fields."""
        expected_fields = {
            "id",
            "name",
            "semantic_model_name",
            "description",
            "display_name",
            "ai_context_json",
            "is_hidden",
            "vector",
            "metric_type",
            "measure_expr",
            "base_measures",
            "dimensions",
            "entities",
            "catalog_name",
            "database_name",
            "schema_name",
            "sql",
            "yaml_path",
            "updated_at",
            "subject_node_id",
            "created_at",
        }
        schema_names = set(metric_storage._schema.names)
        for field in expected_fields:
            assert field in schema_names, f"Field '{field}' missing from schema"


# ---------------------------------------------------------------------------
# batch_store_metrics validation
# ---------------------------------------------------------------------------


class TestBatchStoreMetricsValidation:
    """Tests for batch_store_metrics input validation."""

    def test_batch_store_metrics_empty_list_noop(self, metric_storage: MetricStorage):
        """Storing an empty list should be a no-op."""
        metric_storage.batch_store_metrics([])
        assert metric_storage._shared.initialized is False
        assert metric_storage.table is None

    def test_batch_store_metrics_missing_subject_path_raises(self, metric_storage: MetricStorage):
        """Missing subject_path should raise ValueError."""
        bad_metric = {
            "id": "metric:bad",
            "name": "bad_metric",
            "description": "no subject path",
            "semantic_model_name": "model",
        }
        with pytest.raises(ValueError, match="subject_path is required"):
            metric_storage.batch_store_metrics([bad_metric])

    def test_batch_store_metrics_empty_subject_path_raises(self, metric_storage: MetricStorage):
        """Empty subject_path list should raise ValueError."""
        bad_metric = {
            "subject_path": [],
            "id": "metric:bad",
            "name": "bad_metric",
            "description": "empty subject path",
            "semantic_model_name": "model",
        }
        with pytest.raises(ValueError, match="subject_path is required"):
            metric_storage.batch_store_metrics([bad_metric])

    def test_batch_store_metrics_none_subject_path_raises(self, metric_storage: MetricStorage):
        """None subject_path should raise ValueError."""
        bad_metric = {
            "subject_path": None,
            "id": "metric:bad",
            "name": "bad_metric",
            "description": "none subject path",
            "semantic_model_name": "model",
        }
        with pytest.raises(ValueError, match="subject_path is required"):
            metric_storage.batch_store_metrics([bad_metric])


# ---------------------------------------------------------------------------
# batch_upsert_metrics validation
# ---------------------------------------------------------------------------


class TestBatchUpsertMetricsValidation:
    """Tests for batch_upsert_metrics input validation."""

    def test_batch_upsert_metrics_empty_list_noop(self, metric_storage: MetricStorage):
        """Upserting an empty list should be a no-op."""
        metric_storage.batch_upsert_metrics([])
        assert metric_storage._shared.initialized is False
        assert metric_storage.table is None

    def test_batch_upsert_metrics_missing_subject_path_raises(self, metric_storage: MetricStorage):
        """Missing subject_path should raise ValueError."""
        bad_metric = {
            "id": "metric:bad",
            "name": "bad_metric",
            "description": "no subject path",
            "semantic_model_name": "model",
        }
        with pytest.raises(ValueError, match="subject_path is required"):
            metric_storage.batch_upsert_metrics([bad_metric])

    def test_resync_overwrites_same_metric_with_changed_semantic_model(self, metric_storage: MetricStorage):
        """Re-syncing a metric whose owning model was renamed must overwrite the
        existing row (same name == same id), not raise a name-conflict.

        Metric ids are name-derived, so a same-name write is the same identity;
        the YAML file is the source of truth on re-sync. Regression for an OSI
        metric edit failing with 'existing metric id ... has a different
        semantic_model_name'."""
        metric = _make_metric(1)
        metric["name"] = "gross_revenue"
        metric["semantic_model_name"] = "old_model"
        metric_storage.batch_store_metrics([metric])

        renamed = _make_metric(1)
        renamed["name"] = "gross_revenue"
        renamed["semantic_model_name"] = "new_model"
        renamed["description"] = "edited description"

        # Must not raise despite the changed semantic_model_name.
        metric_storage.batch_upsert_metrics([renamed])

        rows = metric_storage.search_all_metrics(subject_path=["Finance", "Revenue", "gross_revenue"])
        assert len(rows) == 1
        assert rows[0]["semantic_model_name"] == "new_model"
        assert rows[0]["description"] == "edited description"

    def test_upsert_still_raises_for_distinct_id_name_collision(self, metric_storage: MetricStorage):
        """A same-name row with a *different* id and a conflicting definition is
        a genuine identity collision and must still be rejected."""
        from datus.storage.metric.store import build_metric_id

        existing = _make_metric(1)
        existing["name"] = "gross_revenue"
        existing["semantic_model_name"] = "model_a"
        metric_storage.batch_store_metrics([existing])

        # Force a legacy-style differing id for the same name to exercise the guard.
        real_build = build_metric_id
        with __import__("unittest").mock.patch(
            "datus.storage.metric.store.build_metric_id",
            side_effect=lambda subject_path, name: real_build(subject_path, name) + ":legacy",
        ):
            incoming = _make_metric(1)
            incoming["name"] = "gross_revenue"
            incoming["semantic_model_name"] = "model_b"
            with pytest.raises(ValueError, match="Metric name conflict within datasource"):
                metric_storage.batch_upsert_metrics([incoming])


# ---------------------------------------------------------------------------
# YAML deletion logic in delete_metric
# ---------------------------------------------------------------------------


class TestDeleteMetricYaml:
    """Tests for YAML file handling in delete_metric."""

    def test_delete_metric_not_found_returns_failure(self, metric_storage: MetricStorage):
        """Deleting a non-existent metric should return success=False."""
        result = metric_storage.delete_metric(["Nonexistent"], "no_such_metric")
        assert result["success"] is False
        assert "not found" in result["message"]

    def test_delete_metric_removes_from_yaml_file(self, metric_storage: MetricStorage):
        """delete_metric should remove the metric entry from the yaml file."""
        # Create a temporary yaml file with two metrics
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False, encoding="utf-8") as f:
            yaml_path = f.name
            docs = [
                {"metric": {"name": "to_delete", "description": "will be removed"}},
                {"metric": {"name": "to_keep", "description": "should stay"}},
            ]
            yaml.safe_dump_all(docs, f, allow_unicode=True, sort_keys=False)

        try:
            # Store the metric with yaml_path
            metric = _make_metric(1, subject_path=["Finance", "Revenue"], yaml_path=yaml_path)
            metric["name"] = "to_delete"
            metric["id"] = "metric:to_delete"
            metric_storage.batch_store_metrics([metric])

            # Delete the metric
            result = metric_storage.delete_metric(["Finance", "Revenue"], "to_delete")
            assert result["success"] is True
            assert result.get("yaml_updated") is True

            # Verify yaml file still exists with remaining doc
            with open(yaml_path, "r", encoding="utf-8") as f:
                remaining = list(yaml.safe_load_all(f))
            remaining = [d for d in remaining if d is not None]
            assert len(remaining) == 1
            assert remaining[0]["metric"]["name"] == "to_keep"
        finally:
            if os.path.exists(yaml_path):
                os.remove(yaml_path)

    def test_delete_metric_removes_empty_yaml_file(self, metric_storage: MetricStorage):
        """If yaml file becomes empty after deletion, the file should be removed."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False, encoding="utf-8") as f:
            yaml_path = f.name
            docs = [{"metric": {"name": "only_metric", "description": "sole entry"}}]
            yaml.safe_dump_all(docs, f, allow_unicode=True, sort_keys=False)

        try:
            metric = _make_metric(1, subject_path=["Finance"], yaml_path=yaml_path)
            metric["name"] = "only_metric"
            metric["id"] = "metric:only_metric"
            metric_storage.batch_store_metrics([metric])

            result = metric_storage.delete_metric(["Finance"], "only_metric")
            assert result["success"] is True
            assert result.get("yaml_updated") is True
            assert result.get("yaml_deleted") is True
            assert not os.path.exists(yaml_path)
        finally:
            if os.path.exists(yaml_path):
                os.remove(yaml_path)

    def test_delete_metric_no_yaml_path(self, metric_storage: MetricStorage):
        """Deleting a metric without yaml_path should still succeed from vector store."""
        metric = _make_metric(1, subject_path=["Finance", "Revenue"])
        metric["name"] = "no_yaml_metric"
        metric["id"] = "metric:no_yaml"
        metric_storage.batch_store_metrics([metric])

        result = metric_storage.delete_metric(["Finance", "Revenue"], "no_yaml_metric")
        assert result["success"] is True
        assert result.get("yaml_updated", False) is False


# ---------------------------------------------------------------------------
# YAML update logic in update_entry
# ---------------------------------------------------------------------------


class TestUpdateMetricYaml:
    """Tests for YAML file sync in update_entry."""

    def test_update_metric_syncs_to_yaml_file(self, metric_storage: MetricStorage):
        """update_entry should write the updated description back to the yaml file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False, encoding="utf-8") as f:
            yaml_path = f.name
            docs = [
                {"metric": {"name": "to_update", "description": "original description"}},
                {"metric": {"name": "other_metric", "description": "should stay unchanged"}},
            ]
            yaml.safe_dump_all(docs, f, allow_unicode=True, sort_keys=False)

        try:
            metric = _make_metric(1, subject_path=["Finance", "Revenue"], yaml_path=yaml_path)
            metric["name"] = "to_update"
            metric["id"] = "metric:to_update"
            metric_storage.batch_store_metrics([metric])

            result = metric_storage.update_entry(
                ["Finance", "Revenue"], "to_update", {"description": "Updated description"}
            )
            assert result is True

            with open(yaml_path, "r", encoding="utf-8") as f:
                remaining = [d for d in yaml.safe_load_all(f) if d is not None]

            updated_doc = next(d for d in remaining if d["metric"]["name"] == "to_update")
            other_doc = next(d for d in remaining if d["metric"]["name"] == "other_metric")

            assert updated_doc["metric"]["description"] == "Updated description"
            assert other_doc["metric"]["description"] == "should stay unchanged"
        finally:
            if os.path.exists(yaml_path):
                os.remove(yaml_path)

    def test_update_metric_no_yaml_path_still_succeeds(self, metric_storage: MetricStorage):
        """update_entry without yaml_path should update vector DB and return True."""
        metric = _make_metric(3, subject_path=["Finance", "Revenue"])
        metric["name"] = "no_yaml_update"
        metric["id"] = "metric:no_yaml_update"
        metric["yaml_path"] = ""
        metric_storage.batch_store_metrics([metric])

        result = metric_storage.update_entry(["Finance", "Revenue"], "no_yaml_update", {"description": "new desc"})
        assert result is True

    def test_update_metric_nonexistent_yaml_file_still_succeeds(self, metric_storage: MetricStorage):
        """update_entry with a yaml_path pointing to a missing file should still return True."""
        metric = _make_metric(4, subject_path=["Finance"], yaml_path="/nonexistent/path/metrics.yml")
        metric["name"] = "ghost_metric"
        metric["id"] = "metric:ghost_metric"
        metric_storage.batch_store_metrics([metric])

        result = metric_storage.update_entry(["Finance"], "ghost_metric", {"description": "updated"})
        assert result is True

    def test_update_metric_skips_unmapped_fields_in_yaml(self, metric_storage: MetricStorage):
        """update_entry with fields not in the YAML mapping should leave the file unchanged."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False, encoding="utf-8") as f:
            yaml_path = f.name
            original_docs = [{"metric": {"name": "stable_metric", "description": "stays the same"}}]
            yaml.safe_dump_all(original_docs, f, allow_unicode=True, sort_keys=False)

        try:
            metric = _make_metric(5, subject_path=["Finance"], yaml_path=yaml_path)
            metric["name"] = "stable_metric"
            metric["id"] = "metric:stable_metric"
            metric_storage.batch_store_metrics([metric])

            result = metric_storage.update_entry(["Finance"], "stable_metric", {"sql": "SELECT 1"})
            assert result is True

            with open(yaml_path, "r", encoding="utf-8") as f:
                docs_out = [d for d in yaml.safe_load_all(f) if d is not None]

            assert docs_out[0]["metric"]["description"] == "stays the same"
            assert "sql" not in docs_out[0]["metric"]
        finally:
            if os.path.exists(yaml_path):
                os.remove(yaml_path)

    def test_update_metric_corrupt_yaml_does_not_raise(self, metric_storage: MetricStorage):
        """_sync_metric_update_to_yaml catches exceptions on corrupt YAML files."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False, encoding="utf-8") as f:
            yaml_path = f.name
            f.write("{{invalid yaml")

        try:
            metric = _make_metric(10, subject_path=["Finance"], yaml_path=yaml_path)
            metric["name"] = "corrupt_yaml_metric"
            metric["id"] = "metric:corrupt"
            metric_storage.batch_store_metrics([metric])

            result = metric_storage.update_entry(["Finance"], "corrupt_yaml_metric", {"description": "new"})
            assert result is True
        finally:
            if os.path.exists(yaml_path):
                os.remove(yaml_path)

    # ---------------------------------------------------------------------------
    def test_update_metric_entry_not_found_does_not_touch_yaml(self, metric_storage: MetricStorage):
        """update_entry on a non-existent metric should raise and leave the YAML file untouched."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False, encoding="utf-8") as f:
            yaml_path = f.name
            docs = [{"metric": {"name": "existing", "description": "original"}}]
            yaml.safe_dump_all(docs, f, allow_unicode=True, sort_keys=False)

        try:
            with pytest.raises(ValueError):
                metric_storage.update_entry(["Finance", "Revenue"], "nonexistent_metric", {"description": "new"})

            with open(yaml_path, "r", encoding="utf-8") as f:
                remaining = [d for d in yaml.safe_load_all(f) if d is not None]
            assert remaining[0]["metric"]["description"] == "original"
        finally:
            if os.path.exists(yaml_path):
                os.remove(yaml_path)


# ---------------------------------------------------------------------------


class TestRenameMetricSubjectTreeYaml:
    """Tests for YAML subject_tree sync in rename."""

    def test_rename_move_replaces_subject_tree_tag(self, metric_storage: MetricStorage):
        """Moving a metric to a new parent path should replace subject_tree in locked_metadata.tags."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False, encoding="utf-8") as f:
            yaml_path = f.name
            docs = [
                {
                    "metric": {
                        "name": "move_me",
                        "description": "to be moved",
                        "locked_metadata": {"tags": ["subject_tree: Finance/Revenue", "other_tag"]},
                    }
                }
            ]
            yaml.safe_dump_all(docs, f, allow_unicode=True, sort_keys=False)

        try:
            # Pre-create the destination subject path so rename() can resolve it
            metric_storage.subject_tree.find_or_create_path(["Finance", "Costs"])

            metric = _make_metric(1, subject_path=["Finance", "Revenue"], yaml_path=yaml_path)
            metric["name"] = "move_me"
            metric["id"] = "metric:move_me"
            metric_storage.batch_store_metrics([metric])

            result = metric_storage.rename(
                ["Finance", "Revenue", "move_me"],
                ["Finance", "Costs", "move_me"],
            )
            assert result is True

            with open(yaml_path, "r", encoding="utf-8") as f:
                docs_out = [d for d in yaml.safe_load_all(f) if d is not None]
            tags = docs_out[0]["metric"]["locked_metadata"]["tags"]
            assert "subject_tree: Finance/Costs" in tags
            assert "subject_tree: Finance/Revenue" not in tags
            assert "other_tag" in tags  # unrelated tag preserved
        finally:
            if os.path.exists(yaml_path):
                os.remove(yaml_path)

    def test_rename_move_appends_subject_tree_tag_when_missing(self, metric_storage: MetricStorage):
        """Moving a metric with no existing subject_tree tag should append a new one."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False, encoding="utf-8") as f:
            yaml_path = f.name
            docs = [{"metric": {"name": "untagged", "description": "no subject tree tag"}}]
            yaml.safe_dump_all(docs, f, allow_unicode=True, sort_keys=False)

        try:
            metric_storage.subject_tree.find_or_create_path(["Finance", "Costs"])

            metric = _make_metric(2, subject_path=["Finance", "Revenue"], yaml_path=yaml_path)
            metric["name"] = "untagged"
            metric["id"] = "metric:untagged"
            metric_storage.batch_store_metrics([metric])

            result = metric_storage.rename(
                ["Finance", "Revenue", "untagged"],
                ["Finance", "Costs", "untagged"],
            )
            assert result is True

            with open(yaml_path, "r", encoding="utf-8") as f:
                docs_out = [d for d in yaml.safe_load_all(f) if d is not None]
            tags = docs_out[0]["metric"]["locked_metadata"]["tags"]
            assert tags == ["subject_tree: Finance/Costs"]
        finally:
            if os.path.exists(yaml_path):
                os.remove(yaml_path)

    def test_rename_only_does_not_touch_subject_tree_tag(self, metric_storage: MetricStorage):
        """Renaming without moving should leave YAML subject_tree untouched."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False, encoding="utf-8") as f:
            yaml_path = f.name
            docs = [
                {
                    "metric": {
                        "name": "old_name",
                        "description": "same parent",
                        "locked_metadata": {"tags": ["subject_tree: Finance/Revenue"]},
                    }
                }
            ]
            yaml.safe_dump_all(docs, f, allow_unicode=True, sort_keys=False)

        try:
            metric = _make_metric(3, subject_path=["Finance", "Revenue"], yaml_path=yaml_path)
            metric["name"] = "old_name"
            metric["id"] = "metric:old_name"
            metric_storage.batch_store_metrics([metric])

            result = metric_storage.rename(
                ["Finance", "Revenue", "old_name"],
                ["Finance", "Revenue", "new_name"],
            )
            assert result is True

            with open(yaml_path, "r", encoding="utf-8") as f:
                docs_out = [d for d in yaml.safe_load_all(f) if d is not None]
            tags = docs_out[0]["metric"]["locked_metadata"]["tags"]
            # YAML subject_tree tag unchanged — rename() does not touch it when parent is unchanged
            assert tags == ["subject_tree: Finance/Revenue"]
        finally:
            if os.path.exists(yaml_path):
                os.remove(yaml_path)

    def test_rename_move_without_yaml_path_still_succeeds(self, metric_storage: MetricStorage):
        """Moving a metric without a yaml_path should still return True."""
        metric_storage.subject_tree.find_or_create_path(["Finance", "Costs"])

        metric = _make_metric(4, subject_path=["Finance", "Revenue"])
        metric["name"] = "no_yaml_move"
        metric["id"] = "metric:no_yaml_move"
        metric["yaml_path"] = ""
        metric_storage.batch_store_metrics([metric])

        result = metric_storage.rename(
            ["Finance", "Revenue", "no_yaml_move"],
            ["Finance", "Costs", "no_yaml_move"],
        )
        assert result is True


# ---------------------------------------------------------------------------
# YAML subject_tree sync when a subject_node is renamed/moved
# ---------------------------------------------------------------------------


class TestSyncYamlSubjectTreeForSubtree:
    """Tests for sync_yaml_subject_tree_for_subtree — triggered after a
    subject_tree node is renamed/moved, to sync YAML files of all descendants.
    """

    def _write_metric_yaml(self, tmp_path, metric_name: str, subject_tree_tag: str) -> str:
        """Write a simple metric YAML with a subject_tree tag and return its path."""
        yaml_path = os.path.join(tmp_path, f"{metric_name}.yml")
        docs = [
            {
                "metric": {
                    "name": metric_name,
                    "description": f"desc for {metric_name}",
                    "locked_metadata": {"tags": [f"subject_tree: {subject_tree_tag}", "keep_me"]},
                }
            }
        ]
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump_all(docs, f, allow_unicode=True, sort_keys=False)
        return yaml_path

    def _read_subject_tree_tags(self, yaml_path: str, metric_name: str) -> list:
        with open(yaml_path, "r", encoding="utf-8") as f:
            docs = [d for d in yaml.safe_load_all(f) if d is not None]
        for doc in docs:
            if doc.get("metric", {}).get("name") == metric_name:
                return doc["metric"]["locked_metadata"]["tags"]
        return []

    def test_rename_node_syncs_yaml_for_direct_and_descendant_metrics(self, metric_storage: MetricStorage, tmp_path):
        """Renaming an intermediate subject_node should update YAML subject_tree for
        metrics under that node AND metrics under descendant nodes."""
        tmp_path_str = str(tmp_path)

        # Create subject tree:  Finance / Revenue / Q1
        #                                         \ Detail (sub-folder of Q1)
        metric_storage.subject_tree.find_or_create_path(["Finance", "Revenue", "Q1"])
        metric_storage.subject_tree.find_or_create_path(["Finance", "Revenue", "Q1", "Detail"])

        # Write YAML files referencing the OLD subject_tree paths
        top_yaml = self._write_metric_yaml(tmp_path_str, "top_metric", "Finance/Revenue/Q1")
        deep_yaml = self._write_metric_yaml(tmp_path_str, "deep_metric", "Finance/Revenue/Q1/Detail")

        # Insert metrics pointing at each path
        top_metric = _make_metric(10, subject_path=["Finance", "Revenue", "Q1"], yaml_path=top_yaml)
        top_metric["name"] = "top_metric"
        top_metric["id"] = "metric:top_metric"

        deep_metric = _make_metric(11, subject_path=["Finance", "Revenue", "Q1", "Detail"], yaml_path=deep_yaml)
        deep_metric["name"] = "deep_metric"
        deep_metric["id"] = "metric:deep_metric"

        metric_storage.batch_store_metrics([top_metric, deep_metric])

        # Capture node_id BEFORE rename (stable across rename)
        q1_node = metric_storage.subject_tree.get_node_by_path(["Finance", "Revenue", "Q1"])
        root_id = q1_node["node_id"]

        # Rename Q1 -> Quarter1 (in place)
        metric_storage.subject_tree.rename(
            ["Finance", "Revenue", "Q1"],
            ["Finance", "Revenue", "Quarter1"],
        )

        # Sync YAML files for the renamed subtree
        metric_storage.sync_yaml_subject_tree_for_subtree(root_id)

        # Both YAMLs should reflect the new path
        top_tags = self._read_subject_tree_tags(top_yaml, "top_metric")
        assert "subject_tree: Finance/Revenue/Quarter1" in top_tags
        assert "subject_tree: Finance/Revenue/Q1" not in top_tags
        assert "keep_me" in top_tags

        deep_tags = self._read_subject_tree_tags(deep_yaml, "deep_metric")
        assert "subject_tree: Finance/Revenue/Quarter1/Detail" in deep_tags
        assert "subject_tree: Finance/Revenue/Q1/Detail" not in deep_tags
        assert "keep_me" in deep_tags

        try:
            pass
        finally:
            for p in (top_yaml, deep_yaml):
                if os.path.exists(p):
                    os.remove(p)

    def test_move_node_syncs_yaml_for_descendant_metrics(self, metric_storage: MetricStorage, tmp_path):
        """Moving a subject_node to a different parent should update YAML subject_tree
        for all descendant metrics."""
        tmp_path_str = str(tmp_path)

        metric_storage.subject_tree.find_or_create_path(["Finance", "Revenue", "Q1"])
        metric_storage.subject_tree.find_or_create_path(["Finance", "Costs"])

        yaml_path = self._write_metric_yaml(tmp_path_str, "movable", "Finance/Revenue/Q1")

        metric = _make_metric(12, subject_path=["Finance", "Revenue", "Q1"], yaml_path=yaml_path)
        metric["name"] = "movable"
        metric["id"] = "metric:movable"
        metric_storage.batch_store_metrics([metric])

        q1_node = metric_storage.subject_tree.get_node_by_path(["Finance", "Revenue", "Q1"])
        root_id = q1_node["node_id"]

        # Move Q1 from Finance/Revenue to Finance/Costs
        metric_storage.subject_tree.rename(
            ["Finance", "Revenue", "Q1"],
            ["Finance", "Costs", "Q1"],
        )

        metric_storage.sync_yaml_subject_tree_for_subtree(root_id)

        tags = self._read_subject_tree_tags(yaml_path, "movable")
        assert "subject_tree: Finance/Costs/Q1" in tags
        assert "subject_tree: Finance/Revenue/Q1" not in tags

        try:
            pass
        finally:
            if os.path.exists(yaml_path):
                os.remove(yaml_path)

    def test_sync_skips_entries_without_yaml_path(self, metric_storage: MetricStorage, tmp_path):
        """Metrics with an empty yaml_path should be silently skipped."""
        metric_storage.subject_tree.find_or_create_path(["Finance", "Revenue", "Q1"])

        metric = _make_metric(13, subject_path=["Finance", "Revenue", "Q1"])
        metric["name"] = "no_yaml"
        metric["id"] = "metric:no_yaml"
        metric["yaml_path"] = ""
        metric_storage.batch_store_metrics([metric])

        q1_node = metric_storage.subject_tree.get_node_by_path(["Finance", "Revenue", "Q1"])
        root_id = q1_node["node_id"]

        metric_storage.sync_yaml_subject_tree_for_subtree(root_id)
        stored = metric_storage.search_all_metrics(select_fields=["name", "yaml_path"])
        assert stored == [
            {
                "name": "no_yaml",
                "yaml_path": "",
                "subject_path": ["Finance", "Revenue", "Q1"],
            }
        ]

    def test_sync_handles_subtree_with_no_metrics(self, metric_storage: MetricStorage):
        """A subtree with no metric entries should be a no-op (no errors)."""
        metric_storage.subject_tree.find_or_create_path(["Empty", "Branch"])
        node = metric_storage.subject_tree.get_node_by_path(["Empty", "Branch"])
        assert node["name"] == "Branch"

        # Should not raise
        metric_storage.sync_yaml_subject_tree_for_subtree(node["node_id"])


# ---------------------------------------------------------------------------
# MetricRAG provenance enrichment
# ---------------------------------------------------------------------------


class TestMetricRAGProvenance:
    def _rag(self, tmp_path, enabled=True):
        from types import SimpleNamespace

        from datus.storage.metric.store import MetricRAG

        config = SimpleNamespace(
            knowledge_base={"provenance": {"enabled": enabled}},
            path_manager=SimpleNamespace(project_data_dir=tmp_path),
        )
        rag = MetricRAG.__new__(MetricRAG)
        rag.agent_config = config
        rag._provenance_enabled = enabled
        return rag, config

    def test_selected_fields_adds_internal_id_only_when_needed(self, tmp_path):
        rag, _ = self._rag(tmp_path, enabled=True)

        assert rag._selected_fields_with_provenance_id(None) == (None, False)
        assert rag._selected_fields_with_provenance_id(["name", "id"]) == (["name", "id"], False)
        assert rag._selected_fields_with_provenance_id(["name"]) == (["name", "id"], True)

        disabled, _ = self._rag(tmp_path, enabled=False)
        assert disabled._selected_fields_with_provenance_id(["name"]) == (["name"], False)

    def test_enrich_metric_results_adds_provenance_and_strips_internal_id(self, tmp_path):
        from datus.storage.knowledge_provenance import KnowledgeProvenanceStore, build_metric_provenance_rows

        rag, config = self._rag(tmp_path, enabled=True)
        KnowledgeProvenanceStore(config).upsert_many(
            build_metric_provenance_rows(
                [
                    {
                        "id": "metric:Sales.order_count",
                        "source_id": "seed_context.csv:0",
                        "source_context_id": "metric:seed:0",
                    }
                ]
            )
        )

        result = rag._enrich_metric_results(
            [{"id": "metric:Sales.order_count", "name": "order_count"}],
            strip_internal_id=True,
        )

        assert result == [
            {
                "name": "order_count",
                "source_ids": ["seed_context.csv:0"],
                "source_context_ids": ["metric:seed:0"],
                "source_metadata": [],
            }
        ]


class TestMetricRAGSearch:
    def _rag(self):
        from datus.storage.metric.store import MetricRAG

        rag = MetricRAG.__new__(MetricRAG)
        rag.storage = Mock()
        rag.storage.search_metrics_by_display_name.return_value = []
        rag.datasource_id = ""
        rag.agent_config = None
        rag.sub_agent_name = None
        rag._provenance_enabled = False
        return rag

    @pytest.mark.parametrize(
        ("query", "top_n", "expected_names"),
        [
            ("order_count", 3, ["Order-Count", "order_count", "order_total"]),
            ("ORDER_COUNT", 1, ["Order-Count"]),
            ("Finance.order-count", 2, ["Order-Count", "order_total"]),
        ],
    )
    def test_search_metrics_prefers_exact_name_matches(self, query, top_n, expected_names):
        rag = self._rag()
        first_exact = {"id": "metric:Finance.order_count", "name": "Order-Count"}
        second_exact = {"id": "metric:order_count", "name": "order_count"}
        vector_metric = {"id": "metric:order_total", "name": "order_total"}
        candidates = [vector_metric, first_exact, second_exact]

        def search_all_metrics(*, row_filter=None, **kwargs):
            return [row for row in candidates if row_filter is None or row_filter(row)]

        rag.storage.search_all_metrics.side_effect = search_all_metrics
        rag.storage.search_metrics.return_value = [vector_metric, first_exact]

        result = rag.search_metrics(query, top_n=top_n)

        assert result == [{row["name"]: row for row in candidates}[name] for name in expected_names]
        rag.storage.search_all_metrics.assert_called_once()
        rag.storage.search_metrics.assert_called_once()

    @pytest.mark.parametrize(
        ("query", "expected_names", "max_tree_reads"),
        [
            ("order_count", ["Order-Count", "order_count", "order/count"], 1),
            ("missing_metric", [], 0),
        ],
    )
    def test_identifier_search_batches_subject_paths_for_exact_hits(
        self, real_agent_config, monkeypatch, query, expected_names, max_tree_reads
    ):
        from datus.storage.metric.store import MetricRAG

        rag = MetricRAG(real_agent_config)
        expected_paths = {
            "Order-Count": ["Finance", "Revenue", "Orders", "Daily"],
            "order_count": ["Sales", "Orders", "Retail", "Daily"],
            "order/count": ["Operations", "Wholesale"],
            "Order.Count": ["Operations", "Orders", "Support", "Daily"],
        }
        other_path = ["Operations", "Inventory", "Retail", "Daily"]
        rag.store_batch(
            [{**_make_metric(i, path), "name": name} for i, (name, path) in enumerate(expected_paths.items())]
            + [_make_metric(i, other_path) for i in range(3, 12)]
        )

        # Leave exact matching and path enrichment on their real storage paths.
        monkeypatch.setattr(rag.storage, "search", lambda **kwargs: rag.storage._empty_result())
        subject_table = rag.storage.subject_tree._table
        queried = []
        query_subjects = subject_table.query

        def observe_subject_query(*args, **kwargs):
            queried.append(kwargs)
            return query_subjects(*args, **kwargs)

        monkeypatch.setattr(subject_table, "query", observe_subject_query)

        results = rag.search_metrics(query, top_n=3)

        assert len(results) == len(expected_names)
        assert {row["name"]: row["subject_path"] for row in results} == {
            name: expected_paths[name] for name in expected_names
        }
        assert len(queried) <= max_tree_reads

    @pytest.mark.parametrize(
        ("query", "expected_names", "expected_candidates"),
        [
            ("FINANCE.order-count", ["Order-Count"], 1),
            ("order/count", ["Order-Count", "order_count"], 2),
            ("i_revk", ["İ RevK"], 1),
            ("missing_metric", [], 0),
        ],
    )
    def test_exact_index_limits_candidates_and_preserves_legacy_matches(
        self, real_agent_config, monkeypatch, query, expected_names, expected_candidates
    ):
        from datus_storage_base.conditions import eq

        from datus.storage.metric.store import MetricRAG

        rag = MetricRAG(real_agent_config)
        rag.store_batch(
            [
                {**_make_metric(0), "name": "Order-Count"},
                {**_make_metric(1), "name": "order_count"},
                {**_make_metric(2), "name": "İ RevK"},
                *[_make_metric(i) for i in range(3, 12)],
            ]
        )
        table = rag.storage.table
        table.update(eq("id", "metric:Order-Count"), {"id": "metric:Finance.order_count"})
        monkeypatch.setattr(rag.storage, "search", lambda **kwargs: rag.storage._empty_result())
        legacy_names = [row["name"] for row in rag.search_metrics(query)]
        assert sorted(legacy_names) == sorted(expected_names)
        rag.storage.prepare_exact_lookup()
        table = rag.storage.table
        assert [row["name"] for row in rag.search_metrics(query)] == legacy_names
        real_agent_config.kb_search.metric_exact_index = True

        candidate_counts = []
        empty_limits = []
        search_all = table.search_all

        def observe_candidate_count(*args, **kwargs):
            result = search_all(*args, **kwargs)
            if len(result):
                candidate_counts.append(len(result))
            else:
                empty_limits.append(kwargs["limit"])
            return result

        monkeypatch.setattr(table, "search_all", observe_candidate_count)
        results = rag.search_metrics(query)
        assert [row["name"] for row in results] == legacy_names
        assert [row["name"] for row in rag.search_metrics(query, top_n=1)] == legacy_names[:1]
        assert all("name_lookup_key" not in row and "id_lookup_key" not in row for row in results)
        # A tie may use the original scan to retain its ordering. Hits and
        # misses must never materialize unrelated rows after backfill.
        # Neither label lookup matches. Both are bounded in the database.
        assert empty_limits == [5, 1]
        if expected_candidates == 2:
            assert 2 in candidate_counts
        else:
            assert candidate_counts == ([expected_candidates] * 2 if expected_candidates else [])

    def test_exact_index_preserves_rename_and_unbackfilled_rows(
        self, real_agent_config, monkeypatch, _init_storage_backends
    ):
        from datus_storage_base.conditions import eq

        from datus.storage.metric.store import MetricRAG

        real_agent_config.kb_search.metric_exact_index = True
        rag = MetricRAG(real_agent_config)
        rag.store_batch([_make_metric(1), _make_metric(2)])
        rag.storage.prepare_exact_lookup()
        monkeypatch.setattr(rag.storage, "search", lambda **kwargs: rag.storage._empty_result())
        assert rag.storage.rename(["Finance", "Revenue", "test_metric_1"], ["Finance", "Revenue", "Renamed-Orders"])

        materialized_keys = _init_storage_backends.vector_type == "lance"
        table = rag.storage.table
        if materialized_keys:
            table.update(eq("id", "metric:test_metric_2"), {"name_lookup_key": None, "id_lookup_key": None})

        for query, expected in [
            ("renamed_orders", [("metric:test_metric_1", "Renamed-Orders")]),
            ("test_metric_1", [("metric:test_metric_1", "Renamed-Orders")]),
            ("test_metric_2", [("metric:test_metric_2", "test_metric_2")]),
        ]:
            assert [(row["id"], row["name"]) for row in rag.search_metrics(query)] == expected

        rag.upsert_batch([{**_make_metric(4), "name": "test-metric-2"}])
        tie_before_repair = [row["name"] for row in rag.search_metrics("test_metric_2")]
        assert sorted(tie_before_repair) == ["test-metric-2", "test_metric_2"]
        rag.storage.prepare_exact_lookup()
        table = rag.storage.table

        assert [row["name"] for row in rag.search_metrics("test_metric_2")] == tie_before_repair
        rag.upsert_batch([_make_metric(3)])
        assert [row["name"] for row in rag.search_metrics("test_metric_3")] == ["test_metric_3"]

        # An older writer can rename a row without refreshing its persisted key.
        real_agent_config.kb_search.metric_exact_index = False
        table.update(eq("id", "metric:test_metric_1"), {"name": "Legacy-Rename"})
        assert [row["name"] for row in rag.search_metrics("legacy_rename")] == ["Legacy-Rename"]
        rag.storage.prepare_exact_lookup()
        real_agent_config.kb_search.metric_exact_index = True
        assert [row["name"] for row in rag.search_metrics("legacy_rename")] == ["Legacy-Rename"]
        assert rag.search_metrics("renamed_orders") == []

    def test_normal_metric_sync_maintains_exact_indexes(self, real_agent_config, monkeypatch, _init_storage_backends):
        from datus.storage.metric.store import MetricRAG

        real_agent_config.kb_search.metric_exact_index = True
        rag = MetricRAG(real_agent_config)
        metrics = [_make_metric(i) for i in range(3)]
        rag.upsert_batch(metrics)
        rag.create_indices()

        monkeypatch.setattr(rag.storage, "search", lambda **kwargs: rag.storage._empty_result())
        table = rag.storage.table
        indexed_reads = []
        read = table.search_all

        def observe_candidates(*args, **kwargs):
            result = read(*args, **kwargs)
            indexed_reads.append(len(result))
            return result

        monkeypatch.setattr(table, "search_all", observe_candidates)
        assert [row["name"] for row in rag.search_metrics("test_metric_1")] == ["test_metric_1"]
        assert indexed_reads == [1, 0]

        rag.upsert_batch([{**metric, "description": "Updated metric description"} for metric in metrics])
        indexed_reads.clear()
        assert [row["description"] for row in rag.search_metrics("test_metric_1")] == ["Updated metric description"]
        assert indexed_reads == [1, 0]
        rag.create_indices()

        table = rag.storage.table
        if _init_storage_backends.vector_type == "lance":
            for name in ("name_lookup_key_idx", "id_lookup_key_idx", "display_name_idx"):
                stats = table._table.index_stats(name)
                assert (stats.num_indexed_rows, stats.num_unindexed_rows) == (3, 0)
        else:
            with table._pool.connection() as connection:
                lookup_indexes = connection.execute(
                    "SELECT count(*) AS n FROM pg_indexes WHERE tablename = %s AND indexname LIKE %s",
                    (table.table_name.rsplit(".", 1)[-1], "%_lookup_key_v2_btree"),
                ).fetchone()
                labels = connection.execute(
                    "SELECT indexdef FROM pg_indexes WHERE schemaname = %s AND tablename = %s AND indexdef LIKE %s",
                    (*table.table_name.split("."), "%(display_name)%"),
                ).fetchall()
            assert lookup_indexes["n"] == 2
            assert len(labels) == 1
            assert "USING hash (display_name)" in labels[0]["indexdef"]

    def test_long_display_name_does_not_block_upsert_after_index_creation(self, real_agent_config):
        from hashlib import shake_256

        from datus.storage.metric.store import MetricRAG

        real_agent_config.kb_search.metric_exact_index = False
        rag = MetricRAG(real_agent_config)
        rag.upsert_batch([_make_metric(1)])
        rag.create_indices()
        # Repeated characters compress too well to exercise PostgreSQL's B-tree item limit.
        label = shake_256(b"business label").hexdigest(3000)
        rag.upsert_batch([{**_make_metric(1), "display_name": label}])
        (updated,) = rag.search_all_metrics()
        assert updated["display_name"] == label

    def test_display_name_matches_precede_unrelated_vectors_and_follow_logical_names(
        self, real_agent_config, monkeypatch
    ):
        from datus.storage.metric.store import MetricRAG

        rag = MetricRAG(real_agent_config)
        revenue = {**_make_metric(1), "name": "net_rev_usd", "display_name": "净营收"}
        other = {
            **_make_metric(2, ["Europe"]),
            "name": "net_rev_eur",
            "display_name": "净营收",
            "semantic_model_name": "europe",
        }
        vector = _make_metric(3)
        rag.store_batch([dict(revenue), dict(other), vector])
        # Keep both exact lookups on real storage even when the vector misses.
        monkeypatch.setattr(rag.storage, "search_metrics", lambda **kwargs: [vector])
        assert [r["name"] for r in rag.search_metrics(" 净营收 ", subject_path=["Finance"])] == [
            "net_rev_usd",
            vector["name"],
        ]
        hits = rag.search_metrics("净营收", top_n=2)
        assert {r["name"] for r in hits} == {"net_rev_usd", "net_rev_eur"}
        (eur,) = rag.storage.search_metrics_by_display_name("净营收", semantic_model_names=["europe"])
        assert eur["subject_path"] == ["Europe"]
        assert rag.storage.search_metrics_by_display_name("  ") == []
        assert rag.storage.search_metrics_by_display_name("x" * 121) == []

        rag.upsert_batch([{**revenue, "display_name": "Net revenue"}, {**other, "display_name": "net_rev_usd"}])
        assert rag.search_metrics("净营收") == [vector]
        assert rag.search_metrics("Net revenue", top_n=1)[0]["name"] == "net_rev_usd"
        assert [r["name"] for r in rag.search_metrics("net_rev_usd", top_n=2)] == ["net_rev_usd", "net_rev_eur"]
        rag.upsert_batch([{**revenue, "display_name": ""}])
        assert rag.search_metrics("Net revenue") == [vector]
        assert rag.search_metrics("net_rev_usd", top_n=1)[0]["name"] == "net_rev_usd"

    def test_search_metrics_does_not_scan_for_natural_language_queries(self):
        rag = self._rag()
        vector_metric = {"id": "metric:order_count", "name": "order_count"}
        rag.storage.search_metrics.return_value = [vector_metric]

        rag.storage.search_metrics_by_display_name.side_effect = RuntimeError("label lookup unavailable")
        result = rag.search_metrics("show  order count\nby month", top_n=2)
        rag.storage.search_metrics_by_display_name.assert_called_once_with(
            "show order count by month",
            subject_path=None,
            top_n=2,
            extra_conditions=rag.storage.search_metrics.call_args.kwargs["extra_conditions"],
        )

        assert result == [vector_metric]
        rag.storage.search_all_metrics.assert_not_called()
        rag.storage.search_metrics.assert_called_once()

    def test_search_metrics_uses_vector_search_after_transient_exact_scope_read_failure(self):
        rag = self._rag()
        rag._sub_agent_conditions = Mock(side_effect=[RuntimeError("transient scope read failure"), []])
        metric = {"id": "metric:order_count", "name": "order_count"}
        rag.storage.search_metrics.return_value = [metric]

        assert rag.search_metrics("order_count") == [metric]
        rag.storage.search_metrics_by_display_name.assert_called_once()
        assert rag._sub_agent_conditions.call_count == 2
        rag.storage.search_all_metrics.assert_not_called()
        rag.storage.search_metrics.assert_called_once()

    def test_search_metrics_does_not_scan_for_long_queries(self):
        rag = self._rag()
        rag.storage.search_metrics.return_value = [{"id": "metric:order_count", "name": "order_count"}]

        result = rag.search_metrics("x" * 121)
        rag.storage.search_metrics_by_display_name.assert_not_called()

        assert result == [{"id": "metric:order_count", "name": "order_count"}]
        rag.storage.search_all_metrics.assert_not_called()
        rag.storage.search_metrics.assert_called_once()

    def test_merge_search_results_preserves_distinct_idless_rows(self):
        from datus.storage.metric.store import MetricRAG

        first = {"name": "order_count", "subject_path": ["commerce"], "description": "Order count by order date"}
        second = {"name": "order_count", "subject_path": ["commerce"], "description": "Order count by ship date"}

        result = MetricRAG._merge_search_results([first], [second], top_n=5)

        assert result == [first, second]


class TestMetricRAGArtifactDelete:
    class _Rows:
        def __init__(self, rows):
            self._rows = rows

        def to_pylist(self):
            return self._rows

    def test_delete_artifact_rows_uses_sub_agent_scope(self):
        from datus.storage.metric.store import MetricRAG

        rag = MetricRAG.__new__(MetricRAG)
        rag.storage = Mock()
        rag._sub_agent_conditions = Mock(return_value=[])

        rag.delete_artifact_rows("metrics/orders.yml")

        rag._sub_agent_conditions.assert_called_once_with()
        rag.storage._delete_rows.assert_called_once()

    def test_delete_artifact_rows_ignores_empty_yaml_path(self):
        from datus.storage.metric.store import MetricRAG

        rag = MetricRAG.__new__(MetricRAG)
        rag.storage = Mock()
        rag._sub_agent_conditions = Mock(return_value=[])

        rag.delete_artifact_rows("")

        rag._sub_agent_conditions.assert_not_called()
        rag.storage._delete_rows.assert_not_called()

    def test_delete_artifact_rows_except_keeps_current_ids(self):
        from datus.storage.metric.store import MetricRAG

        rag = MetricRAG.__new__(MetricRAG)
        rag.storage = Mock()
        rag._sub_agent_conditions = Mock(return_value=[])

        rag.delete_artifact_rows_except("metrics/orders.yml", ["metric:orders"])

        rag._sub_agent_conditions.assert_called_once_with()
        rag.storage._delete_rows.assert_called_once()

    def test_delete_artifact_rows_except_deletes_all_when_keep_ids_empty(self):
        from datus.storage.metric.store import MetricRAG

        rag = MetricRAG.__new__(MetricRAG)
        rag.delete_artifact_rows = Mock()

        rag.delete_artifact_rows_except("metrics/orders.yml", ["", None])

        rag.delete_artifact_rows.assert_called_once_with("metrics/orders.yml")

    def test_list_artifact_rows_returns_empty_for_empty_yaml_path(self):
        from datus.storage.metric.store import MetricRAG

        rag = MetricRAG.__new__(MetricRAG)
        rag.storage = Mock()

        assert rag.list_artifact_rows("") == []
        rag.storage._search_all.assert_not_called()

    def test_list_artifact_rows_returns_storage_rows(self):
        from datus.storage.metric.store import MetricRAG

        rag = MetricRAG.__new__(MetricRAG)
        rag.storage = Mock()
        rag._sub_agent_conditions = Mock(return_value=[])
        rag.storage._search_all.return_value = self._Rows([{"id": "metric:orders"}])

        assert rag.list_artifact_rows("metrics/orders.yml") == [{"id": "metric:orders"}]
        rag._sub_agent_conditions.assert_called_once_with()
        rag.storage._search_all.assert_called_once()

    def test_restore_artifact_rows_ignores_empty_yaml_path(self):
        from datus.storage.metric.store import MetricRAG

        rag = MetricRAG.__new__(MetricRAG)
        rag.delete_artifact_rows = Mock()
        rag.upsert_batch = Mock()
        rag.create_indices = Mock()

        rag.restore_artifact_rows("", [{"id": "metric:orders"}])

        rag.delete_artifact_rows.assert_not_called()
        rag.upsert_batch.assert_not_called()
        rag.create_indices.assert_not_called()

    def test_restore_artifact_rows_replaces_snapshot(self):
        from datus.storage.metric.store import MetricRAG

        rag = MetricRAG.__new__(MetricRAG)
        rag.delete_artifact_rows = Mock()
        rag.upsert_batch = Mock()
        rag.create_indices = Mock()
        rows = [{"id": "metric:orders"}]

        rag.restore_artifact_rows("metrics/orders.yml", rows)

        rag.delete_artifact_rows.assert_called_once_with("metrics/orders.yml")
        rag.upsert_batch.assert_called_once_with(rows)
        rag.create_indices.assert_called_once_with()


class TestMetricRAGScopeReads:
    @pytest.mark.parametrize("interrupted", [False, True])
    def test_legacy_lance_metric_projection(self, real_agent_config, _init_storage_backends, interrupted):
        from datus.storage.datasource_scope import build_storage_key
        from datus.storage.metric.store import MetricRAG, metric_definition_conflict

        if _init_storage_backends.vector_type != "lance":
            pytest.skip("LanceDB schema migration")
        rag = MetricRAG(real_agent_config)
        row = {**_make_metric(1, yaml_path="sales.yml"), "uid": "tz4a98xxat96iws9zmbrgj"}
        rag.store_batch([row])
        storage = rag.storage
        storage.table._table.drop_columns(["display_name", "ai_context_json", "is_hidden"])
        legacy = storage.table._table.to_arrow().to_pandas()
        if interrupted:
            storage.table._table.add_columns({"display_name": "''", "ai_context_json": "''", "is_hidden": "false"})
        assert [f.nullable for f in storage.table._table.schema if f.name == "display_name"] == (
            [False] if interrupted else []
        )
        storage.table = None
        (upgraded,) = rag.search_all_metrics()
        assert (upgraded["display_name"], upgraded["ai_context_json"], upgraded["is_hidden"]) == ("", "", False)
        for name in ("display_name", "ai_context_json", "is_hidden"):
            assert storage.table._table.schema.field(name).nullable
        other = MetricRAG(real_agent_config, datasource_id="other")
        other.store_batch([{**row, "description": "Other sales"}])
        hidden = {**row, "description": "Internal", "is_hidden": True, "ai_context_json": '"Use monthly"'}
        assert metric_definition_conflict(upgraded, hidden) is None
        rag.upsert_batch([hidden])
        assert rag.search_all_metrics() == []
        assert [item["description"] for item in other.search_all_metrics()] == ["Other sales"]
        (stored,) = rag.list_artifact_rows("sales.yml")
        assert (stored["uid"], stored["sql"], stored["ai_context_json"]) == (row["uid"], row["sql"], '"Use monthly"')
        rag.upsert_batch([row])
        (visible,) = rag.search_all_metrics()
        assert (visible["uid"], visible["sql"], visible["ai_context_json"]) == (row["uid"], row["sql"], "")

        # A pre-upgrade writer omits the new columns in merge_insert.
        legacy["id"] = "metric:legacy"
        legacy["name"] = "legacy"
        legacy["storage_key"] = build_storage_key(rag.datasource_id, "metric:legacy")
        storage.table.merge_insert(legacy, "storage_key")
        hit = rag.search_metrics("legacy", top_n=1)[0]
        assert (hit["name"], hit["is_hidden"], hit["ai_context_json"], hit["display_name"]) == (
            "legacy",
            None,
            None,
            None,
        )

    @pytest.mark.parametrize("indexed", [False, True])
    def test_hidden_metrics_excluded_before_ranking_and_tree_assembly(self, real_agent_config, indexed):
        from datus.storage.metric.store import MetricRAG
        from datus.tools.func_tool.context_search import ContextSearchTools

        rag = MetricRAG(real_agent_config)
        rag.store_batch(
            [
                {**_make_metric(1, ["Sales"]), "is_hidden": True, "display_name": "Internal total"},
                {**_make_metric(2, ["Sales"]), "is_hidden": None, "ai_context_json": None},
            ]
        )
        if indexed:
            rag.storage.prepare_exact_lookup()
            real_agent_config.kb_search.metric_exact_index = True
        assert rag.get_metrics_size() == 1
        assert rag.storage.search_metrics_by_display_name("Internal total") == []
        assert [r["name"] for r in rag.storage.search_metrics("test_metric_1")] == ["test_metric_2"]
        assert [r["name"] for r in rag.search_metrics("test_metric_1", top_n=1)] == ["test_metric_2"]
        assert [r["name"] for r in rag.search_metrics("Test metric number 1 for measuring things")] == ["test_metric_2"]
        context = ContextSearchTools(real_agent_config)
        for tree in (context.list_subject_tree(), context._metric_subject_tree()):
            assert tree.result == {"Sales": {"metrics": ["test_metric_2"]}}

    def test_exact_selection_survives_a_new_subject_with_the_same_name(self, real_agent_config, mock_llm_create):
        from datus.storage.metric.store import MetricRAG
        from datus.tools.func_tool.context_search import ContextSearchTools

        writer = MetricRAG(real_agent_config)
        writer.store_batch([{**_make_metric(1, ["Sales"]), "name": "revenue"}])
        row = ContextSearchTools(real_agent_config).search_metrics("revenue").result[0]
        real_agent_config.agentic_nodes["reader"] = {"scoped_context": {"metrics": row["scope_reference"]}}
        reader = MetricRAG(real_agent_config, sub_agent_name="reader")
        assert [item["name"] for item in reader.search_all_metrics()] == ["revenue"]

        writer.store_batch([{**_make_metric(2, ["Sales", "revenue"]), "name": "refund_count"}])
        assert [item["name"] for item in reader.search_all_metrics()] == ["revenue"]
        real_agent_config.agentic_nodes["directory"] = {"scoped_context": {"metrics": "Sales.revenue"}}
        directory = MetricRAG(real_agent_config, sub_agent_name="directory")
        assert [item["name"] for item in directory.search_all_metrics()] == ["refund_count"]

    @staticmethod
    def _scoped_rag(config):
        from datus.storage.metric.store import MetricRAG

        writer = MetricRAG(config)
        writer.store_batch(
            [
                _make_metric(1, ["Finance", "Allowed"]),
                {**_make_metric(2, ["Private", "Other"]), "display_name": "Private total"},
            ]
        )
        config.agentic_nodes["metric_reader"] = {
            "tools": "context_search_tools.*",
            "scoped_context": {"metrics": "Finance.Allowed"},
        }
        return MetricRAG(config, sub_agent_name="metric_reader")

    @pytest.mark.parametrize("indexed", [False, True])
    def test_context_search_denies_unresolved_metric_scope(self, real_agent_config, mock_llm_create, indexed):
        from datus.tools.func_tool.context_search import ContextSearchTools

        rag = self._scoped_rag(real_agent_config)
        if indexed:
            rag.storage.prepare_exact_lookup()
            real_agent_config.kb_search.metric_exact_index = True
        context = ContextSearchTools(real_agent_config, sub_agent_name="metric_reader")
        assert [row["name"] for row in rag.search_all_metrics()] == ["test_metric_1"]
        assert [r["name"] for r in rag.search_metrics("Private total")] == ["test_metric_1"]
        result = context.search_metrics("test_metric_2")
        assert result.success == 1
        assert {row["name"] for row in result.result} <= {"test_metric_1"}
        assert rag.search_metrics("test_metric_1", subject_path=["Private", "Other"]) == []
        tree = rag.storage.subject_tree
        assert tree.rename(["Finance"], ["ArchivedFinance"]) is True

        result = context.search_metrics("test_metric_2")
        assert result.success == 0
        assert "scope" in result.error
        taxonomy = json.dumps(context.list_subject_tree().result)
        assert "test_metric_1" not in taxonomy
        assert "test_metric_2" not in taxonomy

        fresh = ContextSearchTools(real_agent_config, sub_agent_name="metric_reader")
        assert fresh.has_metrics is False
        assert "search_metrics" not in {tool.name for tool in fresh.available_tools()}
        with pytest.raises(ValueError, match="scope"):
            fresh.metric_rag.search_all_metrics()

        assert tree.rename(["ArchivedFinance"], ["Finance"]) is True
        assert [row["name"] for row in rag.search_all_metrics()] == ["test_metric_1"]
        assert fresh.has_metrics is True
        assert "search_metrics" in {tool.name for tool in fresh.available_tools()}
        assert [row["name"] for row in fresh.search_metrics("test_metric_1").result] == ["test_metric_1"]

    def test_concurrent_invalid_scope_never_broadens_a_filtered_read(
        self, real_agent_config, mock_llm_create, monkeypatch
    ):
        rag = self._scoped_rag(real_agent_config)
        entered, release = Event(), Event()
        original = rag.storage.search_all_metrics

        def paused(*args, **kwargs):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("Concurrent scope test did not release the reader")
            return original(*args, **kwargs)

        monkeypatch.setattr(rag.storage, "search_all_metrics", paused)
        with ThreadPoolExecutor(max_workers=1) as executor:
            reader = executor.submit(rag.search_all_metrics)
            try:
                started = entered.wait(5)
                assert started is True
                assert rag.storage.subject_tree.rename(["Finance"], ["ArchivedFinance"]) is True
                with pytest.raises(ValueError, match="scope"):
                    rag.search_all_metrics()
            finally:
                release.set()
            rows = reader.result(timeout=5)
        assert [row["name"] for row in rows] == ["test_metric_1"]


@pytest.mark.parametrize("indexed", [True, False])
def test_strict_identifiers_and_ranked_tail_search(real_agent_config, monkeypatch, indexed):
    from datus.storage.metric.store import MetricRAG, metric_lookup_key

    assert metric_lookup_key("orders.revenue") != metric_lookup_key("orders_revenue")
    rag = MetricRAG(real_agent_config)
    names = ["orders.revenue", "returns.revenue", "items.revenue", "invoices.revenue", "orders_revenue"]
    rag.store_batch(
        [{**_make_metric(i), "name": name} for i, name in enumerate(names)]
        + [
            {**_make_metric(6, ["External"]), "name": "revenue"},
            {**_make_metric(7), "name": "private.revenue", "is_hidden": True},
        ]
    )
    real_agent_config.kb_search.metric_exact_index = indexed
    if indexed:
        rag.create_indices()
    vector = Mock(return_value=[])
    monkeypatch.setattr(rag.storage, "search_metrics", vector)
    assert [r["name"] for r in rag.resolve_exact_metrics("REVENUE")] == ["revenue"]
    assert {r["name"] for r in rag.resolve_exact_metrics("revenue", ["Finance"])} == set(names[:4])
    assert [r["name"] for r in rag.resolve_exact_metrics("ORDERS.revenue")] == ["orders.revenue"]
    assert [r["name"] for r in rag.resolve_exact_metrics("orders_revenue")] == ["orders_revenue"]
    assert rag.resolve_exact_metrics("missing.revenue") == []
    assert rag.resolve_exact_metrics("orders-revenue") == []
    vector.assert_not_called()
    ranked = rag.search_metrics("revenue", subject_path=["Finance"], top_n=1)
    assert len(ranked) == 1 and ranked[0]["name"] in names[:4]
    vector.assert_called_once()


def test_legacy_non_null_dot_keys_migrate_once(real_agent_config, monkeypatch, _init_storage_backends):
    if _init_storage_backends.vector_type != "lance":
        pytest.skip("LanceDB schema migration")
    from datus.storage.metric.store import MetricRAG

    rag = MetricRAG(real_agent_config)
    rag.store_batch([{**_make_metric(1), "name": "orders.revenue"}])
    table = rag.storage.table
    table.ensure_columns({"name_lookup_key": "'orders_revenue'", "id_lookup_key": "'orders_revenue'"})
    prepare = Mock(wraps=rag.storage.prepare_exact_lookup)
    monkeypatch.setattr(rag.storage, "prepare_exact_lookup", prepare)
    real_agent_config.kb_search.metric_exact_index = True
    rag.create_indices()
    rag.create_indices()
    assert prepare.call_count == 1
    assert [r["name"] for r in rag.resolve_exact_metrics("orders.revenue")] == ["orders.revenue"]
    assert rag.resolve_exact_metrics("orders_revenue") == []
