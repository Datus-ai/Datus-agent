# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Tests for reconciling the KB and subject tree with semantic YAML on disk."""

import copy
import hashlib
import json
import shutil
import time
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import yaml

from datus.storage.metric.store import MetricRAG
from datus.storage.registry import get_subject_tree_store
from datus.storage.semantic_dataset.store import KIND_DATASET, SemanticDatasetRAG, dataset_row_id
from datus.storage.semantic_model.reconcile import reconcile_semantic_artifacts
from datus.storage.semantic_model.sync_state import file_digest, load_digests, record_digests

DATASOURCE = "california_schools"
OTHER = "warehouse"


def _model(name: str, metrics: dict[str, list[str]]) -> str:
    """An OSI model file declaring ``metrics`` (name -> subject_path)."""
    return yaml.safe_dump(
        {
            "version": "0.3.0.dev0",
            "name": name,
            "datasets": [{"name": name, "source": f"public.{name}"}],
            "metrics": [
                {
                    "name": metric,
                    "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "COUNT(*)"}]},
                    "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"subject_path": subject_path}}],
                }
                for metric, subject_path in metrics.items()
            ],
        }
    )


def _fake_sync(agent_config):
    """Stand-in for ``sync_osi_to_db``: projects the file's metrics into the real KB."""

    def sync(yaml_path, **_kwargs):
        rag = MetricRAG(agent_config)
        doc = yaml.safe_load(Path(yaml_path).read_text())
        rows = []
        for metric in doc.get("metrics") or []:
            hints = metric["nonportable_extensions"][0]["data"]
            rows.append(
                {
                    "subject_path": hints["subject_path"],
                    "id": f"metric:{metric['name']}",
                    "name": metric["name"],
                    "semantic_model_name": doc["name"],
                    "description": metric["name"],
                    "metric_type": "simple",
                    "measure_expr": "COUNT(*)",
                    "base_measures": [],
                    "dimensions": [],
                    "entities": [],
                    "catalog_name": "",
                    "database_name": "",
                    "schema_name": "",
                    "sql": "SELECT COUNT(*)",
                    "yaml_path": yaml_path,
                }
            )
        if rows:
            rag.upsert_batch(rows)
        rag.delete_artifact_rows_except(yaml_path, [row["id"] for row in rows])
        model = doc["name"]
        datasets = SemanticDatasetRAG(agent_config)
        datasets.upsert_batch(
            [
                {
                    "id": dataset_row_id(model, model),
                    "kind": KIND_DATASET,
                    "semantic_model_name": model,
                    "dataset_name": model,
                    "name": model,
                    "source_table": model,
                    "search_text": model,
                    "yaml_path": yaml_path,
                }
            ]
        )
        record_digests(agent_config, agent_config.current_datasource, {yaml_path: file_digest(Path(yaml_path))})
        return {"success": True}

    return sync


@pytest.fixture
def project(real_agent_config):
    """A Dosi project with a second datasource bound next to the default one."""
    datasources = real_agent_config.services.datasources
    datasources[OTHER] = copy.copy(datasources[DATASOURCE])
    root = Path(real_agent_config.project_root) / "subject" / "semantic_models"
    (root / DATASOURCE).mkdir(parents=True)
    (root / OTHER).mkdir(parents=True)
    return real_agent_config, root


def _reconcile(agent_config, paths=()):
    return _reconcile_with(agent_config, _fake_sync, paths)


def _reconcile_with(agent_config, make_sync, paths=()):
    """Reconcile with ``make_sync(config)`` standing in for each datasource's ``sync_osi_to_db``."""

    from datus.tools.func_tool.generation_tools import GenerationTools

    class _Tools(GenerationTools):
        def __init__(self, agent_config, **_kwargs):
            self.sync_osi_to_db = make_sync(agent_config)

    with patch("datus.tools.func_tool.generation_tools.GenerationTools", _Tools):
        return reconcile_semantic_artifacts(agent_config, paths)


def _metric_names(agent_config, datasource=DATASOURCE) -> set[str]:
    from datus_storage_base.conditions import and_

    rag = MetricRAG(agent_config, datasource_id=datasource)
    rows = rag.storage._search_all(where=and_(*rag._sub_agent_conditions())).to_pylist()
    return {row["name"] for row in rows}


def _state_file(agent_config) -> Path:
    return Path(agent_config.path_manager.project_data_dir) / "semantic_sync_state.json"


def _node(agent_config, path, datasource=DATASOURCE):
    store = get_subject_tree_store(project=agent_config.project_name, datasource_id=datasource)
    return store.get_node_by_path(path)


def _seed(agent_config, root):
    """Two datasources, each with a model file; ``orders.yml`` holds two metrics."""
    orders = root / DATASOURCE / "orders.yml"
    orders.write_text(_model("orders", {"order_count": ["sales", "orders"], "order_total": ["sales", "orders"]}))
    users = root / DATASOURCE / "users.yml"
    users.write_text(_model("users", {"user_count": ["sales", "users"]}))
    stock = root / OTHER / "stock.yml"
    stock.write_text(_model("stock", {"stock_level": ["ops"]}))
    result = _reconcile(agent_config, ["subject/semantic_models"])
    assert not result.failures
    assert _metric_names(agent_config) == {"order_count", "order_total", "user_count"}
    assert _metric_names(agent_config, OTHER) == {"stock_level"}
    return orders, users, stock


def test_new_files_are_projected_per_datasource(project):
    agent_config, root = project
    _seed(agent_config, root)

    assert _node(agent_config, ["sales", "orders"])["name"] == "orders"
    assert _node(agent_config, ["ops"], OTHER)["name"] == "ops"
    # The other datasource's metric landed in its own scope, not the active one.
    assert _node(agent_config, ["ops"]) is None


def test_deleting_a_model_file_drops_its_metrics_and_emptied_directory(project):
    agent_config, root = project
    orders, _, _ = _seed(agent_config, root)

    orders.unlink()
    result = _reconcile(agent_config)

    assert result.pruned_files == [str(orders)]
    assert _metric_names(agent_config) == {"user_count"}
    assert _node(agent_config, ["sales", "orders"]) is None
    # ``sales`` still holds ``users``.
    assert _node(agent_config, ["sales", "users"])["name"] == "users"
    assert result.removed_subject_paths == [["sales", "orders"]]


def test_deleting_a_datasource_directory_prunes_only_that_datasource(project):
    agent_config, root = project
    _seed(agent_config, root)

    shutil.rmtree(root / DATASOURCE)
    result = _reconcile(agent_config)

    assert not result.failures
    assert _metric_names(agent_config) == set()
    assert _node(agent_config, ["sales"]) is None
    assert _metric_names(agent_config, OTHER) == {"stock_level"}


@pytest.mark.parametrize("deleted", ["subject/semantic_models", "subject"])
def test_deleting_an_ancestor_directory_prunes_every_datasource(project, deleted):
    agent_config, root = project
    _seed(agent_config, root)

    shutil.rmtree(Path(agent_config.project_root) / deleted)
    _reconcile(agent_config)

    assert _metric_names(agent_config) == set()
    assert _metric_names(agent_config, OTHER) == set()
    assert _node(agent_config, ["sales"]) is None
    assert _node(agent_config, ["ops"], OTHER) is None


def test_editing_a_file_removes_dropped_metrics_and_moves_the_rest(project):
    agent_config, root = project
    orders, _, _ = _seed(agent_config, root)

    orders.write_text(_model("orders", {"order_count": ["finance"]}))
    result = _reconcile(agent_config, ["subject/semantic_models/california_schools/orders.yml"])

    assert result.synced_files == [str(orders.resolve())]
    assert _metric_names(agent_config) == {"order_count", "user_count"}
    assert _node(agent_config, ["finance"])["name"] == "finance"
    assert _node(agent_config, ["sales", "orders"]) is None


def test_renaming_a_file_keeps_its_metrics(project):
    agent_config, root = project
    orders, _, _ = _seed(agent_config, root)

    renamed = orders.with_name("orders_v2.yml")
    orders.rename(renamed)
    result = _reconcile(agent_config, ["subject/semantic_models/california_schools/orders_v2.yml"])

    assert _metric_names(agent_config) == {"order_count", "order_total", "user_count"}
    assert _node(agent_config, ["sales", "orders"])["name"] == "orders"
    assert result.removed_subject_paths == []


def test_directories_that_were_already_empty_are_kept(project):
    agent_config, root = project
    orders, _, _ = _seed(agent_config, root)
    store = get_subject_tree_store(project=agent_config.project_name, datasource_id=DATASOURCE)
    store.find_or_create_path(["sales", "orders", "drafts"])
    store.find_or_create_path(["handmade"])

    orders.unlink()
    _reconcile(agent_config)

    # ``orders`` lost its metrics but still holds a child someone created.
    assert _node(agent_config, ["sales", "orders", "drafts"])["name"] == "drafts"
    assert _node(agent_config, ["handmade"])["name"] == "handmade"


def test_a_file_under_an_unbound_datasource_is_reported(project):
    agent_config, root = project
    stray = root / "unbound" / "model.yml"
    stray.parent.mkdir()
    stray.write_text(_model("model", {"m": ["x"]}))

    result = _reconcile(agent_config, ["subject/semantic_models/unbound"])

    assert "not a datasource of this project" in result.failures[str(stray.parent.resolve())]
    assert result.synced_files == []


def test_a_file_edited_behind_the_save_path_is_re_projected(project):
    """An agent ``edit_file`` or a shell ``sed`` names no path; the digest notices."""
    agent_config, root = project
    orders, _, _ = _seed(agent_config, root)

    orders.write_text(_model("orders", {"order_count": ["sales", "orders"], "refund_count": ["sales", "orders"]}))
    result = _reconcile(agent_config)

    assert result.synced_files == [str(orders.resolve())]
    assert _metric_names(agent_config) == {"order_count", "refund_count", "user_count"}


def test_hidden_metric_round_trip_with_native_catalog(project):
    import inspect

    import dosi_engine
    from datus_storage_base.conditions import eq

    from datus.tools.func_tool.semantic_tools import SemanticTools

    if "include_hidden" not in inspect.signature(dosi_engine.Engine.metrics).parameters:
        pytest.skip("Native extended metadata requires the complete Dosi catalog")
    config, root = project
    path = (root / DATASOURCE / "schools.yml").resolve()
    path.write_text("""version: 0.3.0.dev0
name: education
datasets:
  - name: schools
    source: schools
    ai_context: One row per school
    fields:
      - name: id
        display_name: School ID
        expression: {sql: CDSCode}
        ai_context: {examples: ["001"]}
  - name: enrollments
    source: frpm
    fields:
      - name: school_id
        expression: {sql: CDSCode}
relationships:
  - name: enrollment_school
    from: enrollments
    to: schools
    from_columns: [school_id]
    to_columns: [id]
    ai_context: Each enrollments row references one schools row
metrics:
  - name: school_count
    expression: {sql: COUNT(schools.id)}
    display_name: Schools
    ai_context: Count registered schools
    extended_metadata: {hidden: true, desired_direction: neutral}
    nonportable_extensions:
      - vendor_name: DATUS
        data: {subject_path: [Education, Schools], uid: tz4a98xxat96iws9zmbrgj}
""")
    first = reconcile_semantic_artifacts(config)
    assert first.synced_files == [str(path)], first.failures
    rag = MetricRAG(config)
    assert rag.search_metrics("school_count") == []
    assert rag.search_metrics("Schools") == []
    assert json.loads(rag.list_artifact_rows(str(path))[0]["ai_context_json"]) == "Count registered schools"
    config.agentic_nodes["reader"] = {"scoped_context": {"metrics": "Education.Schools"}}
    tool = SemanticTools(config, sub_agent_name="reader", enforce_metric_scope=True)
    unscoped = SemanticTools(config).engine_tools().call("list_metrics", {})
    assert unscoped.success == 1 and "school_count" not in unscoped.result
    listing = tool.engine_tools().call("list_metrics", {})
    assert listing.success == 1 and "school_count" not in listing.result
    assert tool.metric_scope_signature(None) == ("school_count",)
    detail = tool.engine_tools().call("get_metric", {"name": "school_count"})
    assert detail.success == 1, detail.error
    assert {
        "school_count -- Schools",
        "desired_direction: neutral",
        "ai_context: Count registered schools",
    } <= set(detail.result.splitlines())
    assert tool.metric_record("school_count").result["path"] == ["Education", "Schools"]
    assert tool.runtime.artifact_metric_binding("school_count")["datasets"] == ["schools"]
    schools = tool.engine_tools().call("get_dataset", {"name": "schools"})
    enrollments = tool.engine_tools().call("get_dataset", {"name": "enrollments"})
    for dataset in (schools, enrollments):
        assert dataset.success == 1, dataset.error
        assert "Each enrollments row references one schools row" in dataset.result.splitlines()[-1]
    assert "ai_context: One row per school" in schools.result
    assert "School ID; examples: 001" in schools.result
    query = tool.query_metrics(metrics=["school_count"])
    assert query.success == 1, query.error
    cached = query.result
    assert cached["data"] == [{"school_count": 17686}]
    sql = "SELECT COUNT(CDSCode) FROM schools"
    rag.storage.update(eq("name", "school_count"), {"sql": sql})
    for hidden in (False, True):
        doc = yaml.safe_load(path.read_text())
        metric = doc["metrics"][0]
        metric["extended_metadata"]["hidden"] = hidden
        metric["display_name"] = "Registered schools"
        metric.pop("ai_context", None)
        path.write_text(yaml.safe_dump(doc))
        synced = reconcile_semantic_artifacts(config)
        assert synced.synced_files == [str(path)], synced.failures
        (row,) = rag.list_artifact_rows(str(path))
        assert row["display_name"] == "Registered schools"
        listing = tool.engine_tools().call("list_metrics", {})
        assert listing.success == 1
        assert ("school_count -- Registered schools" in listing.result) is (not hidden)
        assert (row["is_hidden"], row["uid"], row["sql"], row["ai_context_json"]) == (
            hidden,
            "tz4a98xxat96iws9zmbrgj",
            sql,
            "",
        )
        assert [r["name"] for r in rag.search_all_metrics()] == ([] if hidden else ["school_count"])
    config.agentic_nodes["reader"] = {"scoped_context": {"metrics": "Education.Restricted"}}
    assert tool.metric_scope_signature(None) == ()
    denied = tool.engine_tools().call("get_metric", {"name": "school_count"})
    assert denied.success == 0 and "metric_not_allowed" in denied.error
    path.unlink()
    assert reconcile_semantic_artifacts(config).pruned_files == [str(path)]
    assert _node(config, ["Education", "Schools"]) is None


@pytest.mark.parametrize("prefix", ["", "v2:"])
def test_legacy_digest_reprojects_context_and_display_names_once(project, prefix):
    config, root = project
    path = (root / DATASOURCE / "orders.yml").resolve()
    doc = yaml.safe_load(_model("orders", {"order_count": ["sales"]}))
    metric = doc["metrics"][0]
    metric["ai_context"] = {"synonyms": ["Purchases"]}
    metric["display_name"] = "Order count"
    doc["datasets"][0].update(
        nonportable_extensions=[{"vendor_name": "DATUS", "data": {"display_name": "Purchases"}}],
        fields=[{"name": "id", "expression": {"sql": "id"}, "display_name": "Order number"}],
    )
    metric["expression"] = {"sql": "COUNT(*)"}
    path.write_text(yaml.safe_dump(doc))
    _fake_sync(config)(str(path))
    raw = hashlib.sha256(path.read_bytes()).hexdigest()
    record_digests(config, DATASOURCE, {str(path): prefix + raw})

    result = reconcile_semantic_artifacts(config)
    assert result.synced_files == [str(path)], result.failures
    assert load_digests(config, DATASOURCE) == {str(path): f"v3:{raw}"}
    rag = MetricRAG(config)
    (row,) = rag.list_artifact_rows(str(path))
    assert json.loads(row["ai_context_json"]) == metric["ai_context"]
    assert row["display_name"] == "Order count"
    rows = SemanticDatasetRAG(config).list_artifact_rows(str(path))
    assert {r["id"]: r["display_name"] for r in rows} == {
        "dataset:orders:orders": "Purchases",
        "field:orders:orders.id": "Order number",
    }
    assert reconcile_semantic_artifacts(config).synced_files == []


@pytest.mark.parametrize(
    "previous,metadata",
    [
        pytest.param({}, {"display_name": "Orders"}, id="added-label"),
        pytest.param({"display_name": "Orders"}, {"display_name": "Purchases"}, id="changed-label"),
        pytest.param({"display_name": "Orders"}, {}, id="removed-label"),
        pytest.param({}, {"ai_context": {"synonyms": ["Purchases"]}}, id="missing-context"),
        pytest.param({}, {"extended_metadata": {"hidden": True}}, id="missing-hidden"),
        pytest.param({"extended_metadata": {"hidden": True}}, {}, id="omitted-hidden"),
        pytest.param({"extended_metadata": {"hidden": True}}, {"extended_metadata": {"hidden": False}}, id="visible"),
        pytest.param(
            {"ai_context": {"synonyms": ["Orders"]}},
            {"ai_context": {"synonyms": ["Purchases"]}},
            id="changed-context",
        ),
        pytest.param({"ai_context": "Count orders"}, {}, id="removed-context"),
    ],
)
def test_missing_state_reprojects_stale_metric_metadata(project, previous, metadata):
    config, root = project
    path = (root / DATASOURCE / "orders.yml").resolve()
    doc = yaml.safe_load(_model("orders", {"order_count": ["sales"]}))
    metric = dict(doc["metrics"][0], expression={"sql": "COUNT(*)"})
    doc["metrics"][0] = metric | previous
    path.write_text(yaml.safe_dump(doc))
    if previous:
        initial = reconcile_semantic_artifacts(config)
        assert initial.synced_files == [str(path)], initial.failures
    else:
        _fake_sync(config)(str(path))
    _state_file(config).unlink()
    doc["metrics"][0] = metric | metadata
    path.write_text(yaml.safe_dump(doc))

    result = reconcile_semantic_artifacts(config)
    assert result.synced_files == [str(path)], result.failures
    (row,) = MetricRAG(config).list_artifact_rows(str(path))
    assert json.loads(row["ai_context_json"] or "null") == metadata.get("ai_context")
    assert row["display_name"] == metadata.get("display_name", "")
    assert row["is_hidden"] is metadata.get("extended_metadata", {}).get("hidden", False)
    assert load_digests(config, DATASOURCE) == {str(path): file_digest(path)}

    _state_file(config).unlink()
    repeated = reconcile_semantic_artifacts(config)
    assert not repeated.failures
    assert repeated.synced_files == []


@pytest.mark.parametrize("kind", ["dataset", "field"])
def test_missing_state_checks_labels_by_dataset_and_field_identity(project, kind):
    config, root = project
    path = (root / DATASOURCE / "shop.yml").resolve()
    orders, returns = [
        {"name": name, "source": name, "fields": [{"name": "id", "expression": {"sql": "id"}}]}
        for name in ("orders", "returns")
    ]
    returns["fields"][0]["display_name"] = "Return number"
    orders["nonportable_extensions"] = [{"vendor_name": "DATUS", "data": {"source_type": "table"}}]
    target = orders["nonportable_extensions"][0]["data"] if kind == "dataset" else orders["fields"][0]
    doc = {"version": "0.3.0.dev0", "name": "shop", "datasets": [orders, returns]}
    path.write_text(yaml.safe_dump(doc))
    initial = reconcile_semantic_artifacts(config)
    assert initial.synced_files == [str(path)], initial.failures
    key = "dataset:shop:orders" if kind == "dataset" else "field:shop:orders.id"
    for label in ("Orders", "Purchases", ""):
        if label:
            target["display_name"] = label
        else:
            target.pop("display_name")
        path.write_text(yaml.safe_dump(doc))
        _state_file(config).unlink()
        result = reconcile_semantic_artifacts(config)
        assert result.synced_files == [str(path)], result.failures
        rows = SemanticDatasetRAG(config).list_artifact_rows(str(path))
        labels = {r["id"]: r["display_name"] for r in rows}
        assert labels[key] == label
        assert labels["field:shop:returns.id"] == "Return number"
        _state_file(config).unlink()
        baseline = reconcile_semantic_artifacts(config)
        assert not baseline.failures and baseline.synced_files == []


def test_unquoted_labels_round_trip_from_catalog_to_exact_search_and_baseline(project, monkeypatch):
    from datus.tools.func_tool.semantic_tools import SemanticTools

    config, root = project
    path = (root / DATASOURCE / "orders.yml").resolve()
    path.write_text("""version: 0.3.0.dev0
name: sales
datasets:
  - name: orders
    source: orders
    fields:
      - name: amount
        display_name: 001
        expression: {sql: amount}
metrics:
  - name: margin
    display_name: |-
      Gross
         margin
    expression: {sql: SUM(orders.amount)}
  - name: orders_count
    display_name: ON
    expression: {sql: COUNT(orders.amount)}
""")
    result = reconcile_semantic_artifacts(config)
    assert result.synced_files == [str(path)], result.failures
    rag = MetricRAG(config)
    labels = {row["name"]: row["display_name"] for row in rag.list_artifact_rows(str(path))}
    assert labels == {"margin": "Gross margin", "orders_count": "ON"}
    (field,) = SemanticDatasetRAG(config).list_fields("sales", "orders")
    assert field["display_name"] == "001"
    page = SemanticTools(config).engine_tools().call("list_metrics", {})
    assert page.success == 1, page.error
    label = next(line for line in page.result.splitlines() if "margin -- " in line).partition("margin -- ")[2].strip()
    assert label == "Gross margin"
    monkeypatch.setattr(rag.storage, "search", lambda **kwargs: rag.storage._empty_result())
    for query in (label, " Gross  \n  margin "):
        assert [row["name"] for row in rag.search_metrics(query)] == ["margin"]
        assert [row["name"] for row in rag.storage.search_metrics_by_display_name(query)] == ["margin"]
    _state_file(config).unlink()
    baseline = reconcile_semantic_artifacts(config)
    assert not baseline.failures and baseline.synced_files == []


def test_metadata_baseline_skips_uid_validation_and_isolates_bad_yaml(project):
    config, root = project
    orders = (root / DATASOURCE / "orders.yml").resolve()
    doc = yaml.safe_load(_model("orders", {"order_count": ["sales"]}))
    doc["metrics"][0]["nonportable_extensions"][0]["data"]["uid"] = "bad"
    orders.write_text(yaml.safe_dump(doc))
    _fake_sync(config)(str(orders))
    _state_file(config).unlink()
    broken = (root / DATASOURCE / "broken.yml").resolve()
    broken.write_text("datasets: [")
    valid = (root / DATASOURCE / "sales.yml").resolve()
    valid.write_text(_model("sales", {"sales_count": ["sales"]}))
    result = _reconcile(config)
    assert set(result.failures) == {str(broken)}
    assert result.synced_files == [str(valid)]
    assert load_digests(config, DATASOURCE) == {str(p): file_digest(p) for p in (orders, valid)}


def test_an_untouched_file_is_not_re_projected(project):
    agent_config, root = project
    _seed(agent_config, root)

    result = _reconcile(agent_config)

    assert result.synced_files == []


@pytest.mark.parametrize("metadata", [{}, {"ai_context": "   "}, {"ai_context": {}}], ids=["absent", "blank", "empty"])
def test_the_first_run_records_a_baseline_for_a_matching_projection(project, metadata):
    """Without digests, a projection that still matches its file is trusted, not re-embedded."""
    agent_config, root = project
    orders = root / DATASOURCE / "orders.yml"
    doc = yaml.safe_load(_model("orders", {"order_count": ["sales"]}))
    doc["metrics"][0].update(metadata)
    orders.write_text(yaml.safe_dump(doc))
    _fake_sync(agent_config)(str(orders.resolve()))
    _state_file(agent_config).unlink()

    result = _reconcile(agent_config)

    assert not result.failures
    assert result.synced_files == []
    assert load_digests(agent_config, DATASOURCE) == {str(orders.resolve()): file_digest(orders)}


def test_the_first_run_re_projects_a_file_the_kb_does_not_match(project):
    """Lost state must not bless a stale KB: a declared metric missing from it is synced."""
    agent_config, root = project
    orders = root / DATASOURCE / "orders.yml"
    orders.write_text(_model("orders", {"order_count": ["sales"]}))
    _fake_sync(agent_config)(str(orders.resolve()))
    _state_file(agent_config).unlink()
    orders.write_text(_model("orders", {"order_count": ["sales"], "refund_count": ["sales"]}))

    result = _reconcile(agent_config)

    assert result.synced_files == [str(orders.resolve())]
    assert _metric_names(agent_config) == {"order_count", "refund_count"}


def test_a_prune_that_fails_is_reported(project, monkeypatch):
    agent_config, root = project
    orders, _, _ = _seed(agent_config, root)
    orders.unlink()

    def boom(self, yaml_path):
        raise RuntimeError("storage down")

    monkeypatch.setattr(MetricRAG, "delete_artifact_rows", boom)
    result = _reconcile(agent_config)

    assert result.failures[str(orders.resolve())] == "storage down"


def test_a_pruned_file_is_forgotten(project):
    agent_config, root = project
    orders, _, _ = _seed(agent_config, root)

    orders.unlink()
    _reconcile(agent_config)

    assert str(orders.resolve()) not in load_digests(agent_config, DATASOURCE)


def test_rows_recorded_outside_the_models_root_are_left_alone(project, tmp_path):
    """A relocated mount must not read as every file deleted."""
    agent_config, root = project
    elsewhere = tmp_path / "old_mount" / "orders.yml"
    elsewhere.parent.mkdir()
    elsewhere.write_text(_model("orders", {"order_count": ["sales"]}))
    _fake_sync(agent_config)(str(elsewhere))
    elsewhere.unlink()

    _reconcile(agent_config)

    assert _metric_names(agent_config) == {"order_count"}


def test_a_sync_that_lands_while_waiting_for_the_lock_is_not_repeated(project, monkeypatch):
    """Every open browser reconciles on the same fs:changed event. One that
    finds the file already projected once it holds the lock must skip it."""
    from contextlib import contextmanager

    from datus.storage.semantic_model import artifact_file

    agent_config, root = project
    orders, _, _ = _seed(agent_config, root)
    orders.write_text(_model("orders", {"order_count": ["sales", "orders"]}))

    calls = []

    def counting_sync(config):
        sync = _fake_sync(config)
        return lambda yaml_path, **kw: calls.append(yaml_path) or sync(yaml_path, **kw)

    real_lock = artifact_file.semantic_artifact_lock
    raced = []

    @contextmanager
    def lock_after_a_competing_reconcile(path):
        # The competing request wins the race: it projects the file first.
        if not raced:
            raced.append(path)
            _reconcile_with(agent_config, counting_sync)
        with real_lock(path):
            yield

    monkeypatch.setattr(artifact_file, "semantic_artifact_lock", lock_after_a_competing_reconcile)
    _reconcile_with(agent_config, counting_sync)

    assert calls == [str(orders.resolve())]


def test_reconcile_remembers_compile_failure_until_inputs_change(project, monkeypatch):
    import dosi_engine

    from datus.tools.semantic_tools.dosi import files

    config, root = project
    model = root / DATASOURCE / "invalid.yml"
    model.write_text("name: broken\ndatasets: [{name: x, source: x, unknown_property: true}]\n")
    key = str(model.resolve())
    with patch.object(files, "file_engine", wraps=files.file_engine) as load:
        first = _reconcile(config, [key])
        assert "unknown_property" in first.failures[key]
        assert key not in load_digests(config, DATASOURCE)
        load.reset_mock()
        assert _reconcile(config).failures == first.failures
        assert not load.called

        # A named request is an explicit retry, even with identical bytes.
        assert key in _reconcile(config, [key]).failures
        assert load.called
        load.reset_mock()
        monkeypatch.setattr(dosi_engine, "__version__", "next")
        assert key in _reconcile(config).failures
        assert load.called

    model.write_text(_model("fixed", {"count_rows": ["sales"]}))
    assert _reconcile(config).synced_files == [key]
    assert not _reconcile(config).failures


def test_reconcile_retries_transient_failure_with_bounded_backoff(project, monkeypatch):
    config, root = project
    model = root / DATASOURCE / "retry.yml"
    model.write_text(_model("orders", {"order_count": ["sales"]}))
    waits = []
    global_sleep = time.sleep
    monkeypatch.setattr("datus.storage.semantic_model.reconcile.sleep", waits.append)
    assert time.sleep is global_sleep
    calls = []

    def unavailable(path, **kwargs):
        calls.append(path)
        raise TimeoutError("storage timeout")

    result = _reconcile_with(config, lambda _: unavailable)
    assert calls == [str(model.resolve())] * 3
    assert len(waits) == 2 and 0 < waits[0] < waits[1]
    assert result.failures[str(model.resolve())] == "storage timeout"
    assert _reconcile(config).synced_files == [str(model.resolve())]


def test_failed_compile_is_forgotten_after_deletion(project):
    from datus.storage.semantic_model.sync_state import load_compile_failures

    config, root = project
    model = root / DATASOURCE / "broken.yml"
    model.write_text("name: broken\ndatasets: [")
    assert _reconcile(config).failures
    assert load_compile_failures(config, DATASOURCE)
    model.unlink()
    assert not _reconcile(config).failures
    assert not load_compile_failures(config, DATASOURCE)


def test_storage_timeout_survives_sync_error_envelope(project, monkeypatch):
    from datus.tools.func_tool.generation_tools import GenerationTools

    config, root = project
    model = root / DATASOURCE / "orders.yml"
    model.write_text(_model("orders", {"order_count": ["sales"]}))
    tools = GenerationTools(agent_config=config)

    def timeout(**kwargs):
        raise ConnectionError("connection lost")

    monkeypatch.setattr(tools, "_load_osi_document", timeout)
    assert tools.sync_osi_to_db(str(model))["retryable"]
    assert tools._sync_osi_semantic_objects_to_db(str(model))["retryable"]


def test_failure_cache_lock_error_keeps_diagnostics_and_syncs_valid_model(project):
    config, root = project
    invalid = root / DATASOURCE / "broken.yml"
    invalid.write_text("name: broken\ndatasets: [")
    valid = root / DATASOURCE / "orders.yml"
    valid.write_text(_model("orders", {"order_count": ["sales"]}))
    # A directory in place of the lock file makes open fail on every platform.
    lock = Path(config.path_manager.project_data_dir) / "semantic_compile_failures.json.lock"
    lock.mkdir(parents=True)

    result = _reconcile(config)

    assert set(result.failures) == {str(invalid.resolve())}
    assert "broken.yml" in result.failures[str(invalid.resolve())]
    assert result.synced_files == [str(valid.resolve())]


@pytest.mark.parametrize("cause", [TimeoutError(), ConnectionError()])
def test_transient_storage_error_follows_wrapped_causes(cause):
    from datus.storage.semantic_model.reconcile import is_transient_storage_error

    outer = RuntimeError("sync failed")
    inner = RuntimeError("storage failed")
    outer.__cause__ = inner
    inner.__cause__ = cause
    assert is_transient_storage_error(outer)


def test_transient_storage_error_stops_at_cause_cycle():
    from datus.storage.semantic_model.reconcile import is_transient_storage_error

    error = ValueError("bad input")
    error.__cause__ = error
    assert not is_transient_storage_error(error)


@pytest.mark.parametrize("fail_cleanup", [False, True])
def test_prune_deleted_model_only_removes_its_own_projection(project, monkeypatch, fail_cleanup):
    from datus.storage.semantic_model import subject_cleanup
    from datus.storage.semantic_model.reconcile import prune_deleted_semantic_artifact
    from datus.storage.semantic_model.sync_state import load_compile_failures, update_compile_failures

    config, root = project
    orders, users, _ = _seed(config, root)
    datasets = SemanticDatasetRAG(config)
    update_compile_failures(config, DATASOURCE, {}, {str(orders): {"error": "bad model"}})
    orders.unlink()
    users.unlink()  # An unrelated missing model still belongs to its own reconciliation.
    if fail_cleanup:
        monkeypatch.setattr(subject_cleanup, "finish_cleanup", Mock(side_effect=OSError("cleanup failed")))
    prune_deleted_semantic_artifact(config, DATASOURCE, str(orders))
    assert datasets.list_artifact_rows(str(orders)) == []
    assert [row["name"] for row in datasets.list_artifact_rows(str(users))] == ["users"]
    assert _metric_names(config) == {"user_count"}
    assert _node(config, ["sales", "users"])["name"] == "users"
    assert str(orders) not in load_digests(config, DATASOURCE)
    assert str(orders) not in load_compile_failures(config, DATASOURCE)
    if fail_cleanup:
        assert str(orders) in json.loads(subject_cleanup._path(config).read_text())[DATASOURCE]
    else:
        assert _node(config, ["sales", "orders"]) is None


@pytest.mark.parametrize("failure", ["metric_delete", "silent_upsert", "dataset_restore", "missing_subject"])
def test_delete_compensates_kb_before_yaml_rollback(project, mock_llm_create, monkeypatch, failure):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.storage.subject_tree.store import SUBJECT_ID_COLUMN_NAME, SubjectTreeStore

    config, root = project
    orders, _, _ = _seed(config, root)
    orders.chmod(0o640)
    original = orders.read_bytes()
    node = SemanticModelingAgenticNode(config)
    session = node.authoring_session
    result = node.semantic_model_editing_tools.delete_osi_semantic_model(str(orders))
    assert result.success == 1, result.error
    assert not orders.exists()
    assert result.result["deleted_metrics"] == ["order_count", "order_total"]
    datasets = SemanticDatasetRAG(config)
    metrics = MetricRAG(config)
    delete = MetricRAG.delete_artifact_rows
    deleted = []

    def fail_after_delete(rag, path):
        delete(rag, path)
        if not deleted:
            deleted.append((path, datasets.list_artifact_rows(path)))
            raise OSError("metric deletion failed")

    monkeypatch.setattr(MetricRAG, "delete_artifact_rows", fail_after_delete)
    if failure == "silent_upsert":
        monkeypatch.setattr(MetricRAG, "upsert_batch", lambda self, rows: None)
    if failure == "dataset_restore":
        monkeypatch.setattr(SemanticDatasetRAG, "restore_artifact_rows", Mock(side_effect=OSError("disk full")))
    if failure == "missing_subject":
        monkeypatch.setattr(SubjectTreeStore, "get_full_paths", lambda self, nodes: {})
    expected = {"missing_subject": "subject_path", "metric_delete": "metric deletion failed"}.get(
        failure, "Incomplete restoration"
    )
    with pytest.raises((OSError, RuntimeError), match=expected):
        session.finalize()
    assert deleted == ([] if failure == "missing_subject" else [(str(orders), [])])
    assert session.rollback()
    assert orders.read_bytes() == original
    assert orders.stat().st_mode & 0o777 == 0o640
    assert str(orders) not in load_digests(config, DATASOURCE)
    assert [row["name"] for row in datasets.list_artifact_rows(str(orders))] == (
        [] if failure == "dataset_restore" else ["orders"]
    )
    rows = metrics.list_artifact_rows(str(orders))
    assert {row["name"] for row in rows} == (set() if failure == "silent_upsert" else {"order_count", "order_total"})
    tree = get_subject_tree_store(project=config.project_name, datasource_id=DATASOURCE)
    for row in rows:
        assert tree.get_full_path(row[SUBJECT_ID_COLUMN_NAME]) == ["sales", "orders"]


def test_prune_matches_normalized_paths_without_rewriting_storage_keys(project):
    from datus.storage.semantic_model.reconcile import prune_deleted_semantic_artifact

    config, root = project
    target = root / DATASOURCE / "sales.yaml"
    target.write_text(_model("sales", {"revenue": ["accounts", "daily"]}))
    stored = f"{target.parent}/./{target.name}"
    _fake_sync(config)(stored)
    metrics, datasets = MetricRAG(config), SemanticDatasetRAG(config)
    assert [row["name"] for row in metrics.list_artifact_rows(stored)] == ["revenue"]
    assert [row["name"] for row in datasets.list_artifact_rows(stored)] == ["sales"]
    for invalid in (target.name, str(root / OTHER / target.name), str(target)):
        with pytest.raises(ValueError, match="absent absolute"):
            prune_deleted_semantic_artifact(config, DATASOURCE, invalid)
    target.unlink()
    prune_deleted_semantic_artifact(config, DATASOURCE, str(target))
    assert metrics.list_artifact_rows(stored) == []
    assert datasets.list_artifact_rows(stored) == []
    assert _node(config, ["accounts"]) is None
