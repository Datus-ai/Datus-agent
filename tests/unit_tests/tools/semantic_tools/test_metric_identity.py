# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

import copy
import json
import re

import dosi_engine
import pytest
import yaml

from datus.tools.semantic_tools.metric_identity import ensure_metric_uid, metric_uid, prepare_metric_uids

UID = "tz4a98xxat96iws9zmbrgj3a"


def _metric(uid=UID):
    return {"name": "revenue", "custom_extensions": [{"vendor_name": "DATUS", "data": json.dumps({"uid": uid})}]}


def test_generated_identity_is_stable_and_preserves_extension_metadata():
    metric = {
        "name": "revenue",
        "custom_extensions": [
            {"vendor_name": "OTHER", "data": '{"other":true}'},
            {"vendor_name": "DATUS", "data": '{"v":"1.2","subject_path":["sales"],"unit":"USD"}'},
        ],
    }
    assert ensure_metric_uid(metric)
    assert re.fullmatch(r"[a-z][a-z0-9]{23}", metric_uid(metric))
    payload = metric["nonportable_extensions"][1]["data"]
    assert {key: value for key, value in payload.items() if key != "uid"} == {
        "v": "1.2",
        "subject_path": ["sales"],
        "unit": "USD",
    }
    assert metric["nonportable_extensions"][0] == {"vendor_name": "OTHER", "data": {"other": True}}
    original = copy.deepcopy(metric)
    assert not ensure_metric_uid(metric)
    assert metric == original


@pytest.mark.parametrize("incoming", [None, "", "different", "az4a98xxat96iws9zmbrgj3a"])
@pytest.mark.parametrize("previous_uid", [UID[:22], UID, "0" + UID[1:20], "1" + UID[1:]])
def test_existing_identity_wins_over_model_output(incoming, previous_uid):
    candidate = _metric(incoming)
    assert ensure_metric_uid(candidate, _metric(previous_uid))
    assert metric_uid(candidate) == previous_uid


@pytest.mark.parametrize("uid", [123, "a" * 19, "a" * 25, "A" + "a" * 23, "a" * 23 + "-"])
def test_invalid_identity_is_rejected(uid):
    with pytest.raises(ValueError, match="20-24 lowercase ASCII letters or digits"):
        ensure_metric_uid(_metric(uid))


@pytest.mark.parametrize("data", ["{bad", "[]", "null"])
def test_malformed_extension_is_not_replaced(data):
    candidate = {"name": "revenue", "custom_extensions": [{"vendor_name": "DATUS", "data": data}]}
    original = copy.deepcopy(candidate)
    with pytest.raises(ValueError, match="DATUS extension"):
        ensure_metric_uid(candidate)
    assert candidate == original


def test_multiple_datus_extensions_are_rejected():
    candidate = _metric()
    candidate["custom_extensions"].append({"vendor_name": "datus", "data": "{}"})
    with pytest.raises(ValueError, match="single DATUS"):
        ensure_metric_uid(candidate)


def test_renaming_keeps_identity_and_copying_requires_a_new_identity():
    renamed = _metric()
    renamed["name"] = "net_revenue"
    assert not ensure_metric_uid(renamed)
    document = {"metrics": [_metric(), renamed]}
    with pytest.raises(ValueError, match="Duplicate metric uid"):
        prepare_metric_uids(document)
    renamed.pop("custom_extensions")
    assert prepare_metric_uids(document) == ["net_revenue"]
    assert metric_uid(renamed) != UID


@pytest.mark.parametrize("names", [("revenue", "REVENUE"), ("Revenue", " revenue "), ("revenue", "revenue")])
def test_conflicting_names_are_rejected_before_assigning_uids(names):
    document = {"metrics": [{"name": name} for name in names]}
    original = copy.deepcopy(document)
    with pytest.raises(ValueError, match="Metric name conflict"):
        prepare_metric_uids(document)
    assert document == original


def test_name_uniqueness_matches_kb_lowercase_rules():
    metrics = [{"name": "straße"}, {"name": "strasse"}]
    document = {"metrics": metrics}
    assert prepare_metric_uids(document) == ["straße", "strasse"]
    assert len({metric_uid(metric) for metric in metrics}) == 2


def test_case_only_rename_preserves_existing_uid_when_omitted():
    document = {"metrics": [{"name": "REVENUE"}]}
    previous = {"metrics": [_metric()]}
    assert prepare_metric_uids(document, previous) == ["REVENUE"]
    assert metric_uid(document["metrics"][0]) == UID


@pytest.mark.parametrize("ambiguous_side", ["previous", "candidate"])
def test_ambiguous_rename_cannot_reuse_prior_identity(ambiguous_side):
    previous_metrics = [_metric()]
    candidates = [{**_metric(), "name": "net_revenue"}]
    if ambiguous_side == "previous":
        previous_metrics.append({**_metric(), "name": "gross_revenue"})
    else:
        candidates.append({**_metric(), "name": "gross_revenue"})
    previous = {"metrics": previous_metrics}
    document = {"metrics": candidates}

    assert prepare_metric_uids(document, previous) == [metric["name"] for metric in candidates]
    assert [metric_uid(metric) for metric in candidates] == [""] * len(candidates)
    assert prepare_metric_uids(document) == [metric["name"] for metric in candidates]
    assert len({metric_uid(metric) for metric in candidates}) == len(candidates)
    assert UID not in {metric_uid(metric) for metric in candidates}


def test_native_dosi_accepts_host_identity_metadata():
    metric = {
        "name": "revenue",
        "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "SUM(orders.amount)"}]},
    }
    ensure_metric_uid(metric)
    document = {
        "version": "0.2.0.dev0",
        "name": "sales",
        "datasets": [
            {
                "name": "orders",
                "source": "orders",
                "fields": [
                    {"name": "amount", "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "amount"}]}}
                ],
            }
        ],
        "metrics": [metric],
    }
    result = dosi_engine.validate(json.dumps(document))
    assert result["valid"], result


def test_shop_anchors_detach_per_metric_without_a_format_upgrade():
    from datus.tools.semantic_tools.dosi.model import iter_metrics, legacy_window_findings, metric_payloads
    from datus.tools.semantic_tools.osi_document import _parse_osi_metadata
    from datus.utils.ossie_format import load_osi_yaml, upgrade_document

    text = """version: 0.3.0.dev0
name: shop
metrics: &totals
- &count
  name: customer_count
  expression: {sql: "COUNT(customer_id)"}
  display_name: ON
  extended_metadata: {hidden: true}
  nonportable_extensions:
  - vendor_name: DATUS
    data: {unit: people}
datasets:
- name: orders
  source: orders
  metrics: *totals
- name: returns
  source: returns
  metrics:
  - *count
  - name: amount
    display_name: 001
    nonportable_extensions:
    - vendor_name: DATUS
      data: {offset_window: 1}
- name: customers
  source: customers
"""
    model = yaml.safe_load(text)
    assert upgrade_document(model) is False
    expected = ["customer_count", "orders.customer_count", "returns.customer_count", "returns.amount"]
    assert prepare_metric_uids(model) == expected
    assert len({metric_uid(m) for _, m, _ in iter_metrics(model)}) == 4
    model["datasets"][0]["metrics"][0]["expression"]["sql"] = "COUNT(*)"
    model["datasets"][1]["metrics"].pop(0)
    assert model["metrics"][0]["expression"]["sql"] == "COUNT(customer_id)"
    assert [name for name, _, _ in iter_metrics(model)] == [expected[0], expected[1], expected[3]]
    parsed = load_osi_yaml(text)
    assert list(metric_payloads(parsed)) == expected
    assert legacy_window_findings(parsed) == [
        {"carrier": "metric", "name": "returns.amount", "keys": ["offset_window"]}
    ]
    projected = _parse_osi_metadata(parsed).metrics
    assert [(m.name, m.display_name, m.is_hidden) for m in projected] == [
        (name, "ON", True) for name in expected[:3]
    ] + [(expected[3], "001", False)]
    assert projected[1].dataset == "orders" and projected[1].datasets == ["orders"]
    assert "metrics" not in parsed["datasets"][2]
    duplicated = load_osi_yaml(text.replace("unit: people", f"uid: {UID}"))
    with pytest.raises(ValueError, match="Duplicate metric uid"):
        prepare_metric_uids(duplicated)


def test_shared_metric_list_projects_each_declaring_dataset():
    from datus.tools.semantic_tools.osi_document import _parse_osi_metadata

    model = yaml.safe_load("""
name: shop
datasets:
  - name: orders
    source: orders
    metrics: &shared
      - {name: total_amount, expression: {sql: "SUM(amount)"}}
  - name: returns
    source: returns
    metrics: *shared
""")
    assert model["datasets"][0]["metrics"] is model["datasets"][1]["metrics"]
    metrics = _parse_osi_metadata(model).metrics
    assert [(m.name, m.dataset, m.datasets) for m in metrics] == [
        ("orders.total_amount", "orders", ["orders"]),
        ("returns.total_amount", "returns", ["returns"]),
    ]


def test_shared_root_metric_list_still_enforces_nested_execution_boundary():
    from datus.tools.semantic_tools.dosi.model import validate_declarations

    model = yaml.safe_load("""
metrics: &shared
  - name: total
    expression: {sql: "COUNT(*)"}
    nonportable_extensions: [{vendor_name: DATUS, data: {fill_nulls_with: 0}}]
datasets:
  - {name: orders, source: orders, metrics: *shared}
""")
    assert model["metrics"] is model["datasets"][0]["metrics"]
    with pytest.raises(ValueError, match=r"orders\.total: .*fill_nulls_with"):
        validate_declarations(model)


def test_qualified_uid_moves_and_case_conflicts_are_document_wide():
    from datus.tools.semantic_tools.dosi.model import iter_metrics, split_metric_name
    from datus.tools.semantic_tools.metric_identity import metric_definitions, validate_metric_uids

    old = {
        "datasets": [{"name": "orders", "metrics": [_metric()]}, {"name": "returns", "metrics": [_metric("b" * 24)]}]
    }
    assert split_metric_name("orders.revenue") == ("orders", "revenue")
    assert split_metric_name("revenue") == (None, "revenue")
    moved = {"metrics": [_metric()], "datasets": [{"name": "Returns", "metrics": [{"name": "Revenue"}]}]}
    assert prepare_metric_uids(moved, old) == ["Returns.Revenue"]
    assert {name: metric_uid(item) for name, item in metric_definitions(moved).items()} == {
        "revenue": UID,
        "Returns.Revenue": "b" * 24,
    }
    moved["datasets"].append({"name": "returns", "metrics": [{"name": "revenue"}]})
    with pytest.raises(ValueError, match="Metric name conflict"):
        validate_metric_uids(moved)
    malformed = {
        "metrics": 42,
        "datasets": [None, {"name": "a", "metrics": [None, {}, {"name": 3}]}, {"metrics": [_metric()]}],
    }
    original = copy.deepcopy(malformed)
    assert list(iter_metrics(malformed)) == [] and malformed == original


def test_cross_file_identity_conflicts_only_on_same_qualified_name(tmp_path):
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    paths = [str((tmp_path / name).resolve()) for name in ["sales.yml", "refunds.yml"]]
    candidates = {
        paths[0]: {"name": "sales", "datasets": [{"name": "orders", "metrics": [{"name": "total"}]}]},
        paths[1]: {"name": "refunds", "datasets": [{"name": "returns", "metrics": [{"name": "TOTAL"}]}]},
    }
    assert DosiRuntime._cross_file_identity_issues(paths, candidate_documents=candidates) == []
    candidates[paths[1]]["datasets"][0]["name"] = "Orders"
    (issue,) = DosiRuntime._cross_file_identity_issues(paths, candidate_documents=candidates, disclose_paths=False)
    assert issue.location == "metrics" and "Orders.TOTAL" in issue.message
    assert str(tmp_path) not in issue.message
