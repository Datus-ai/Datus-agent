"""Metric source authoring and OSI sync share the flat document contract."""

import copy
import json

import pytest
import yaml

from datus.tools.semantic_tools.metric_author import MetricAuthor
from datus.tools.semantic_tools.osi_document import load_osi_document


@pytest.mark.parametrize("suffix", ["yaml", "json"])
def test_synced_metrics_can_be_read_and_mutated_without_rewrapping(tmp_path, suffix):
    model = {
        "name": "shop",
        "datasets": [
            {
                "name": "customers",
                "source": "crm.customers",
                "fields": [{"name": "id", "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "id"}]}}],
            }
        ],
        "metrics": [
            {
                "name": "customer_count",
                "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "COUNT(customers.id)"}]},
            }
        ],
    }
    document = model
    document["version"] = "0.3.0.dev0"
    original = copy.deepcopy(document)
    path = tmp_path / f"model.{suffix}"
    path.write_text(json.dumps(document) if suffix == "json" else yaml.safe_dump(document))
    published = load_osi_document(str(path), "shop")
    author = MetricAuthor(str(tmp_path))
    for metric in published.metrics:
        source = author.read(metric.name)
        assert source.semantic_model == model["name"]
        assert yaml.safe_load(source.text) == model["metrics"][0]
    assert yaml.safe_load(path.read_text()) == original

    updated = {**model["metrics"][0], "description": "Updated"}
    assert author.validate(yaml.safe_dump(updated)).valid
    author.write("customer_count", yaml.safe_dump(updated))
    assert yaml.safe_load(author.read("customer_count").text) == updated
    created = {**updated, "name": "new_count"}
    assert author.validate(yaml.safe_dump(created)).valid
    author.write("new_count", yaml.safe_dump(created), create=True)
    assert yaml.safe_load(author.read("new_count").text) == created
    author.delete("customer_count")
    author.delete("new_count")
    expected = copy.deepcopy(original)
    expected["metrics"] = []
    assert yaml.safe_load(path.read_text()) == expected


def test_page_editor_rejects_ambiguous_ownership_and_preserves_local_uid(tmp_path):
    from datus.tools.semantic_tools.metric_author import MetricAuthoringError, default_validate_document
    from datus.tools.semantic_tools.metric_identity import metric_uid
    from datus.utils.ossie_format import load_osi_metric_yaml

    target = tmp_path / "shop.yml"
    base = """version: 0.3.0.dev0
name: shop
datasets:
- name: orders
  source: orders
  metrics:
  - name: total
    display_name: ON
    nonportable_extensions: [{vendor_name: DATUS, data: {uid: aaaaaaaaaaaaaaaaaaaaaaaa}}]
metrics: [{name: orders.legacy}]
"""
    target.write_text(base)
    author = MetricAuthor(str(tmp_path), load_model=lambda path: None)
    snippet = "name: total\ndisplay_name: 001\nexpression: {sql: 'COUNT(*)'}\n"
    assert author.validate(snippet, metric_name="orders.total").valid
    for details in ["", "nonportable_extensions: [{vendor_name: DATUS, data: {uid: bbbbbbbbbbbbbbbbbbbbbbbb}}]"]:
        author.write("orders.total", snippet + details)
        node = load_osi_metric_yaml(author.read("orders.total").text)
        assert metric_uid(node) == "a" * 24 and node["display_name"] == "001"
    assert not author.validate(
        snippet + "nonportable_extensions: [{vendor_name: DATUS, data: {filter: x}}]", metric_name="orders.total"
    ).valid
    assert author.delete("orders.legacy").deleted
    assert yaml.safe_load(target.read_text())["metrics"] == []
    (tmp_path / "duplicate.yml").write_text(base.replace("shop", "other"))
    with pytest.raises(MetricAuthoringError, match="Ambiguous"):
        author.write("orders.new", "name: new", create=True)
    with pytest.raises(MetricAuthoringError, match="metrics must"):
        default_validate_document({"datasets": [{"name": "orders", "metrics": {}}]})


def test_prepare_rejects_compose_rename_into_a_qualified_reference():
    from datus.tools.semantic_tools.dosi.editing import prepare_metric_definitions

    result = prepare_metric_definitions(
        """version: 0.3.0.dev0
name: shop
datasets:
- name: orders
  metrics: [{name: revenue, expression: {sql: "SUM(amount)"}}]
metrics:
- name: double
  nonportable_extensions:
  - vendor_name: DATUS
    data: {derive: {type: compose, expr: "revenue * 2"}}
""",
        ["orders.revenue"],
        rename_from="revenue",
        rename_to="orders.revenue",
    )
    assert not result["valid"] and result["patches"] == []
    assert "compose cannot reference dotted metric" in result["validation"]["issues"][0]["message"]


@pytest.mark.parametrize("dataset,nested", [("sales", False), ("orders", False), ("sales", True)])
def test_restore_legacy_dotted_metric_to_original_owner(tmp_path, dataset, nested):
    from datus.tools.semantic_tools.dosi.authoring import DosiAuthoringError
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    target = tmp_path / "shop.yml"
    owner = {"name": dataset, "source": dataset, "fields": [{"name": "id", "expression": {"sql": "id"}}]}
    model = {"version": "0.3.0.dev0", "name": "shop", "datasets": [owner]}
    metric = {
        "name": "orders.legacy",
        "expression": {"sql": "COUNT(id)" if nested else f"COUNT({dataset}.id)"},
        "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"uid": "a" * 24}}],
    }
    (owner if nested else model)["metrics"] = [metric]
    target.write_text(yaml.safe_dump(model))
    runtime = DosiRuntime(DosiConfig(semantic_model_path=str(target)))
    name = f"{dataset}.orders.legacy" if nested else "orders.legacy"
    source = runtime.read_metric_source(name)
    assert runtime.delete_metric_source(name).deleted
    deleted = yaml.safe_load(target.read_text())
    assert (deleted["datasets"][0] if nested else deleted)["metrics"] == []
    with pytest.raises(DosiAuthoringError, match="does not exist|short name"):
        runtime.write_metric_source(name, source.text, create=True)
    invalid = source.model_copy(update={"name": f"{dataset}.orders.legacy", "text": source.text + "filter: id > 0\n"})
    with pytest.raises(DosiAuthoringError, match="unsupported dataset-scoped execution extensions"):
        runtime.restore_metric_source(invalid)
    assert yaml.safe_load(target.read_text()) == deleted
    assert runtime.restore_metric_source(source).created
    assert yaml.safe_load(target.read_text()) == model
