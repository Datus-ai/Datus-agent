# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

import json

import pytest

from datus.tools.semantic_tools.osi_document import _load_osi_yaml, load_osi_document
from datus.utils.exceptions import DatusException


def test_load_osi_document_reads_core_fields_and_datus_hints(tmp_path):
    model = tmp_path / "orders.yml"
    model.write_text(
        """
version: 0.3.0.dev0
name: orders_model
datasets:
  - name: orders
    source: analytics.orders
    primary_key: [order_id]
    nonportable_extensions:
      - vendor_name: DATUS
        data: '{"display_name":"  Sales orders  "}'
    fields:
      - name: order_id
        display_name: " Order number "
        expression: {dialects: [{dialect: ANSI_SQL, expression: order_id}]}
      - name: order_date
        expression: {dialects: [{dialect: ANSI_SQL, expression: order_date}]}
        dimension: {is_time: true}
        nonportable_extensions:
          - vendor_name: DATUS
            data: {\"v\":\"1.2\",\"time_granularity\":\"day\"}
      - name: status
        expression: {dialects: [{dialect: ANSI_SQL, expression: status}]}
        dimension: {}
metrics:
  - name: running_revenue
    display_name: " Running sales "
    expression:
      dialects: [{dialect: ANSI_SQL, expression: 'SUM(orders.amount)'}]
    nonportable_extensions:
      - vendor_name: DATUS
        data: {\"v\":\"1.2\",\"uid\":\"tz4a98xxat96iws9zmbrgj3a\",\"window\":{\"type\":\"cumulative\",\"function\":\"sum\"},\"subject_path\":[\"sales\",\"revenue\"]}
""".lstrip(),
        encoding="utf-8",
    )

    document = load_osi_document(str(model), "orders_model")

    assert document.name == "orders_model"
    assert document.datasets[0].display_name == "Sales orders"
    assert [f.display_name for f in document.datasets[0].fields] == ["Order number", "", ""]
    assert document.metrics[0].display_name == "Running sales"
    assert document.datasets[0].source.table == "analytics.orders"
    assert document.datasets[0].time_dimension.name == "order_date"
    assert document.datasets[0].time_dimension.granularity == "day"
    assert [item.name for item in document.datasets[0].fields] == ["order_id", "order_date", "status"]
    assert [item.name for item in document.datasets[0].dimensions] == ["status"]
    assert document.datasets[0].fields[0].is_dimension is False
    assert document.datasets[0].fields[1].is_dimension is True
    assert document.datasets[0].fields[2].is_dimension is True
    assert document.metrics[0].dataset == "orders"
    assert document.metrics[0].subject_path == ["sales", "revenue"]
    assert document.metrics[0].window == {"type": "cumulative", "function": "sum"}
    assert document.metrics[0].uid == "tz4a98xxat96iws9zmbrgj3a"


@pytest.mark.parametrize(("scalar", "expected"), [("ON", "ON"), ("001", "001"), ("null", "")])
def test_unquoted_display_names_match_dosi_without_changing_other_scalars(tmp_path, scalar, expected):
    import dosi_engine

    model = tmp_path / "sales.yml"
    text = f"""version: 0.3.0.dev0
name: sales
datasets:
  - name: orders
    source: orders
    fields:
      - name: amount
        display_name: {scalar}
        expression: {{sql: amount}}
metrics:
  - name: revenue
    display_name: {scalar}
    extended_metadata: {{hidden: false}}
    ai_context: {{examples: [ON]}}
    expression: {{sql: SUM(orders.amount)}}
"""
    model.write_text(text)
    engine = dosi_engine.Engine(model_text=text)
    document = load_osi_document(str(model), "sales")
    field = engine.dataset("orders")["fields"][0]
    assert document.datasets[0].fields[0].display_name == (field.get("display_name") or "") == expected
    assert document.metrics[0].display_name == (engine.metrics()[0].get("display_name") or "") == expected
    assert document.metrics[0].is_hidden is False
    assert document.metrics[0].ai_context == {"examples": [True]}


@pytest.mark.parametrize("extensions", ["nonportable_extensions", "custom_extensions"])
def test_only_semantic_labels_keep_scalar_spelling_across_yaml_aliases(tmp_path, extensions):
    model = tmp_path / "sales.yml"
    model.write_text(
        """
name: sales
datasets:
  - name: orders
    fields: &fields
      - name: amount
        display_name: 001
    EXTENSIONS:
      - vendor_name: dAtUs
        data: &label {display_name: ON}
      - vendor_name: ACME
        data: {display_name: false}
      - vendor_name: OTHER
        data: *label
metrics:
  - name: revenue
    display_name: ON
    ai_context:
      examples: [{display_name: false, count: 1}]
      fields: *fields
relationships:
  - name: linked
    display_name: false
""".replace("EXTENSIONS", extensions)
    )

    document = _load_osi_yaml(model)
    metric = document["metrics"][0]
    dataset = document["datasets"][0]
    datus, acme, other = dataset[extensions]
    assert metric["display_name"] == "ON"
    assert dataset["fields"][0]["display_name"] == "001"
    assert datus["data"]["display_name"] == "ON"
    example = metric["ai_context"]["examples"][0]
    assert example["display_name"] is False
    assert example["count"] == 1
    assert acme["data"]["display_name"] is False
    assert document["relationships"][0]["display_name"] is False
    assert other["data"]["display_name"] is True
    assert metric["ai_context"]["fields"][0]["display_name"] == 1


def test_dataset_display_name_uses_first_datus_extension_like_dosi(tmp_path):
    import dosi_engine

    model = tmp_path / "orders.yml"
    text = """version: 0.3.0.dev0
name: sales
datasets:
  - name: orders
    source: orders
    nonportable_extensions:
      - vendor_name: DATUS
        data: {display_name: Purchases}
      - vendor_name: DATUS
        data: {display_name: Other}
"""
    model.write_text(text)
    engine = dosi_engine.Engine(model_text=text)
    document = load_osi_document(str(model), "sales")
    assert document.datasets[0].display_name == engine.dataset("orders")["display_name"] == "Purchases"


def test_load_osi_document_does_not_scan_sibling_artifacts(tmp_path):
    model = tmp_path / "model.yml"
    model.write_text(
        "\nversion: 0.3.0.dev0\nname: finance\ndatasets:\n  - name: budgets\n    source: budgets\n".lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "invalid-sibling.yml").write_text("datasets: [", encoding="utf-8")

    document = load_osi_document(str(model), "finance")

    assert [item.name for item in document.datasets] == ["budgets"]
    assert document.metrics == []


@pytest.mark.parametrize("uid", [123, False, "a" * 19, "a" * 25, "A" + "a" * 23, "a" * 23 + "-"])
def test_load_osi_document_rejects_invalid_metric_uid(tmp_path, uid):
    model = tmp_path / "sales.yml"
    model.write_text(
        json.dumps(
            {
                "version": "0.3.0.dev0",
                "name": "sales",
                "datasets": [],
                "metrics": [
                    {
                        "name": "revenue",
                        "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"uid": uid}}],
                    }
                ],
            }
        )
    )

    with pytest.raises(ValueError, match="revenue: uid must contain 20-24 lowercase ASCII letters or digits"):
        load_osi_document(str(model), "sales")


@pytest.mark.parametrize("length", [20, 22, 23, 24])
@pytest.mark.parametrize("first", ["t", "9"])
def test_load_osi_document_preserves_metric_uid(tmp_path, first, length):
    uid = first + "z4a98xxat96iws9zmbrgj3a"[: length - 1]
    model = tmp_path / "sales.yml"
    model.write_text(
        json.dumps(
            {
                "version": "0.2.0.dev0",
                "name": "sales",
                "datasets": [{"name": "orders", "source": "orders", "fields": []}],
                "metrics": [
                    {
                        "name": "revenue",
                        "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "COUNT(*)"}]},
                        "custom_extensions": [{"vendor_name": "DATUS", "data": json.dumps({"uid": uid})}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    assert load_osi_document(str(model), "sales").metrics[0].uid == uid


@pytest.mark.parametrize("payload", [{}, {"uid": None}, {"uid": ""}])
def test_load_osi_document_preserves_missing_legacy_identity(tmp_path, payload):
    model = tmp_path / "sales.yml"
    model.write_text(
        json.dumps(
            {
                "version": "0.3.0.dev0",
                "name": "sales",
                "datasets": [],
                "metrics": [
                    {"name": name, "nonportable_extensions": [{"vendor_name": "DATUS", "data": payload}]}
                    for name in ("revenue", "order_count")
                ],
            }
        )
    )
    original = model.read_bytes()

    assert [metric.uid for metric in load_osi_document(str(model), "sales").metrics] == ["", ""]
    assert model.read_bytes() == original


@pytest.mark.parametrize("length", [22, 24])
def test_load_osi_document_rejects_duplicate_metric_uids(tmp_path, length):
    model = tmp_path / "sales.yml"
    uid = "tz4a98xxat96iws9zmbrgj3a"[:length]
    model.write_text(
        json.dumps(
            {
                "version": "0.3.0.dev0",
                "name": "sales",
                "datasets": [],
                "metrics": [
                    {"name": name, "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"uid": uid}}]}
                    for name in ("revenue", "order_count")
                ],
            }
        )
    )
    original = model.read_bytes()
    with pytest.raises(ValueError, match="Duplicate metric uid .*: revenue and order_count"):
        load_osi_document(str(model), "sales")
    assert model.read_bytes() == original


def test_load_osi_document_preserves_authored_source_types(tmp_path):
    model = tmp_path / "sources.yml"
    model.write_text(
        """
version: 0.3.0.dev0
name: source_model
datasets:
  - name: mapped_table
    source: {table: analytics.orders}
  - name: whitespace_query
    source: \"SELECT\\tCOUNT(*) FROM analytics.orders\"
  - name: extension_query
    source: \"VALUES (1)\"
    nonportable_extensions:
      - vendor_name: DATUS
        data: {\"source_type\":\"query\"}
  - name: extension_table
    source: \"SELECT_table\"
    nonportable_extensions:
      - vendor_name: DATUS
        data: {\"source_type\":\"table\"}
""".lstrip(),
        encoding="utf-8",
    )

    document = load_osi_document(str(model), "source_model")

    assert document.datasets[0].source.table == "analytics.orders"
    assert document.datasets[1].source.query == "SELECT\tCOUNT(*) FROM analytics.orders"
    assert document.datasets[2].source.query == "VALUES (1)"
    assert document.datasets[3].source.table == "SELECT_table"


def test_load_osi_document_leaves_multiple_time_fields_unresolved(tmp_path):
    model = tmp_path / "events.yml"
    model.write_text(
        """
version: 0.3.0.dev0
name: events_model
datasets:
  - name: events
    source: events
    fields:
      - name: created_at
        dimension: {is_time: true}
      - name: completed_at
        datatype: DateTime
      - name: invalid_dimension_marker
        dimension: true
""".lstrip(),
        encoding="utf-8",
    )

    document = load_osi_document(str(model), "events_model")

    assert document.datasets[0].time_dimension is None
    assert [item.name for item in document.datasets[0].dimensions] == [
        "created_at",
        "completed_at",
    ]
    assert document.datasets[0].fields[-1].is_dimension is False


def test_load_osi_document_infers_single_time_field_from_datatype(tmp_path):
    model = tmp_path / "events.yml"
    model.write_text(
        """
version: 0.3.0.dev0
name: events_model
datasets:
  - name: events
    source: events
    fields:
      - name: occurred_at
        datatype: DateTimeTz
      - name: event_name
        datatype: String
        dimension: {}
""".lstrip(),
        encoding="utf-8",
    )

    dataset = load_osi_document(str(model), "events_model").datasets[0]

    assert dataset.time_dimension.name == "occurred_at"
    assert dataset.time_dimension.type == "time"
    assert dataset.time_dimension.is_dimension is True
    assert [item.name for item in dataset.dimensions] == ["event_name"]


def test_load_osi_document_explicit_time_role_overrides_datatype(tmp_path):
    model = tmp_path / "periods.yml"
    model.write_text(
        """
version: 0.3.0.dev0
name: periods_model
datasets:
  - name: periods
    source: periods
    fields:
      - name: date_label
        datatype: Date
        dimension: {is_time: false}
      - name: fiscal_year
        datatype: Integer
        dimension: {is_time: true}
""".lstrip(),
        encoding="utf-8",
    )

    dataset = load_osi_document(str(model), "periods_model").datasets[0]

    assert dataset.time_dimension.name == "fiscal_year"
    fields = {field.name: field for field in dataset.fields}
    assert fields["date_label"].type == "categorical"
    assert fields["date_label"].is_dimension is True
    assert fields["fiscal_year"].type == "time"
    assert [item.name for item in dataset.dimensions] == ["date_label"]


def test_load_osi_document_rejects_duplicate_model_declarations(tmp_path):
    model = tmp_path / "model.yml"
    model.write_text(
        """
version: 0.3.0.dev0
name: finance
datasets: []
---
version: 0.3.0.dev0
name: finance
datasets: []
metrics: []
""".lstrip(),
        encoding="utf-8",
    )

    with pytest.raises(DatusException, match="declared 2 times"):
        load_osi_document(str(model), "finance")


def test_load_osi_document_reads_composite_unique_keys(tmp_path):
    """A dataset can declare uniqueness without a DDL primary key to
    transcribe, and such a key routinely spans several columns."""
    model = tmp_path / "activity.yml"
    model.write_text(
        """
version: 0.3.0.dev0
name: ops
datasets:
  - name: activity
    source: mart.activity
    unique_keys:
      - [ac_code, subject_seq, product_code]
      - [surrogate_id]
    fields:
      - name: ac_code
        expression: {dialects: [{dialect: ANSI_SQL, expression: ac_code}]}
"""
    )

    dataset = load_osi_document(str(model), semantic_model_name="ops").datasets[0]

    assert dataset.unique_keys == [["ac_code", "subject_seq", "product_code"], ["surrogate_id"]]
    assert dataset.primary_key == []


def test_load_osi_document_defaults_unique_keys_to_empty(tmp_path):
    model = tmp_path / "plain.yml"
    model.write_text(
        """
version: 0.3.0.dev0
name: ops
datasets:
  - name: activity
    source: mart.activity
    fields:
      - name: ac_code
        expression: {dialects: [{dialect: ANSI_SQL, expression: ac_code}]}
"""
    )

    assert load_osi_document(str(model), semantic_model_name="ops").datasets[0].unique_keys == []


def test_load_osi_document_ignores_non_string_unique_key_entries(tmp_path):
    """Coercing a non-string would persist a key like ["None"] that resolves
    to no column at all."""
    model = tmp_path / "loose.yml"
    model.write_text(
        """
version: 0.3.0.dev0
name: ops
datasets:
  - name: activity
    source: mart.activity
    unique_keys:
      - [ac_code, null, subject_seq]
      - [123]
      - []
      - [surrogate_id]
    fields:
      - name: ac_code
        expression: {dialects: [{dialect: ANSI_SQL, expression: ac_code}]}
"""
    )

    dataset = load_osi_document(str(model), semantic_model_name="ops").datasets[0]

    assert dataset.unique_keys == [["ac_code", "subject_seq"], ["surrogate_id"]]
