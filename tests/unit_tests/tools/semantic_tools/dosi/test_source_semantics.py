"""Source semantics and live decimal sizes written for models rebuilt from existing SQL."""

import re
from types import SimpleNamespace

import pytest

from datus.tools.semantic_tools.dosi import source_semantics as semantics


def _parse_decimal(dialect, type_string):
    match = re.fullmatch(r"\s*(?:decimal|numeric|number)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*", type_string, re.IGNORECASE)
    return (int(match.group(1)), int(match.group(2))) if match else None


@pytest.fixture
def engine():
    """An engine with both 1.16 keys: knows four source warehouses and parses decimal types."""
    return SimpleNamespace(
        DATUS_EXT={"version": "1.16", "keys": [{"key": "semantics"}, {"key": "decimal"}, {"key": "time"}]},
        semantics_dialects=lambda: ["duckdb", "postgres", "spark", "trino"],
        decimal_size=_parse_decimal,
    )


@pytest.fixture
def old_engine():
    """An engine from before 1.16."""
    return SimpleNamespace(DATUS_EXT={"version": "1.15", "keys": [{"key": "time"}]})


@pytest.mark.parametrize(
    ("datasource_type", "server_type", "expected"),
    [
        ("postgresql", None, "postgres"),
        ("Trino", None, "trino"),
        ("spark", None, "spark"),
        ("hive", "spark", "spark"),
        ("hive", "inceptor", "inceptor"),
        ("hive", None, "hive"),
        ("greenplum", None, "greenplum"),
        ("", None, None),
    ],
)
def test_datasource_types_name_dosi_profiles(datasource_type, server_type, expected):
    assert semantics.semantics_for_datasource(datasource_type, server_type) == expected


def test_resolve_keeps_only_values_the_engine_knows(engine, old_engine):
    assert semantics.resolve_source_semantics("postgresql", binding=engine) == "postgres"
    assert semantics.resolve_source_semantics("sqlite", binding=engine) is None
    assert semantics.resolve_source_semantics("postgresql", binding=old_engine) is None
    assert semantics.semantics_dialects(old_engine) == []


def test_active_datasource_reads_the_configured_type_not_the_engine_profile():
    """Spark is folded into Hive for connections; its SQL still follows Spark."""

    def config(db):
        return SimpleNamespace(current_db_config=lambda: db)

    spark = SimpleNamespace(type="spark", extra=None, is_databricks_warehouse=False)
    thrift = SimpleNamespace(type="hive", extra={"server_type": "spark"}, is_databricks_warehouse=False)
    warehouse = SimpleNamespace(type="spark", extra={"http_path": "/sql"}, is_databricks_warehouse=True)
    assert semantics.active_datasource_semantics(config(spark)) == "spark"
    assert semantics.active_datasource_semantics(config(thrift)) == "spark"
    assert semantics.active_datasource_semantics(config(warehouse)) == "databricks"


def test_declaration_requires_the_key_and_keeps_other_payload():
    document = {
        "name": "ads",
        "nonportable_extensions": [
            {"vendor_name": "OTHER", "data": {"x": 1}},
            {"vendor_name": "DATUS", "data": {"v": "1.15", "requires": ["time"], "owner": "etl"}},
        ],
    }
    semantics.declare_model_semantics(document, "spark", "1.16")
    assert document["nonportable_extensions"] == [
        {"vendor_name": "OTHER", "data": {"x": 1}},
        {
            "vendor_name": "DATUS",
            "data": {"v": "1.16", "requires": ["time", "semantics"], "owner": "etl", "semantics": "spark"},
        },
    ]
    assert semantics.model_semantics(document) == "spark"
    assert semantics.model_semantics({"name": "scratch"}) is None


@pytest.mark.parametrize(
    ("sql", "column"),
    [
        ("spend", "spend"),
        ("ads.spend", "spend"),
        ('"Spend"', "Spend"),
        ("`spend`", "spend"),
        ("spend * 2", None),
        ("CAST(spend AS DECIMAL(25, 6))", None),
        ("a.b.c", None),
    ],
)
def test_only_bare_columns_take_a_live_size(sql, column):
    assert semantics.bare_column({"expression": {"sql": sql}}) == column


def test_legacy_ansi_expression_counts_and_dialect_only_does_not():
    legacy = {"expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "spend"}]}}
    native = {"expression": {"nonportable_dialects": [{"dialect": "SPARK", "expression": "spend"}]}}
    assert semantics.bare_column(legacy) == "spend"
    assert semantics.bare_column(native) is None


def test_sync_writes_updates_and_drops_sizes_from_the_live_schema(engine):
    dataset = {
        "name": "ads",
        "source": "warehouse.ads",
        "fields": [
            {"name": "spend", "expression": {"sql": "spend"}},
            {
                "name": "cost",
                "expression": {"sql": "cost"},
                "nonportable_extensions": [
                    {"vendor_name": "DATUS", "data": {"v": "1.16", "decimal": {"precision": 10, "scale": 2}}}
                ],
            },
            {
                "name": "clicks",
                "expression": {"sql": "clicks"},
                "nonportable_extensions": [
                    {
                        "vendor_name": "DATUS",
                        "data": {"v": "1.16", "decimal": {"precision": 10, "scale": 0}, "unit": "count"},
                    }
                ],
            },
            {
                "name": "legacy_rate",
                "expression": {"sql": "rate"},
                "nonportable_extensions": [
                    {"vendor_name": "DATUS", "data": {"v": "1.16", "decimal": {"precision": 9, "scale": 4}}}
                ],
            },
            {"name": "double_spend", "expression": {"sql": "spend * 2"}},
            {"name": "unknown", "expression": {"sql": "not_in_table"}},
            {"name": "typed_spend", "expression": {"sql": "spend"}, "datatype": "Decimal"},
            {"name": "spend_as_number", "expression": {"sql": "spend"}, "datatype": "Float"},
            {
                "name": "retyped_cost",
                "expression": {"sql": "cost"},
                "datatype": "Integer",
                "nonportable_extensions": [
                    {"vendor_name": "DATUS", "data": {"v": "1.16", "decimal": {"precision": 25, "scale": 6}}}
                ],
            },
        ],
    }
    types = {"SPEND": "decimal(25,6)", "cost": "DECIMAL(25, 6)", "clicks": "bigint", "rate": "decimal"}
    changed = semantics.sync_decimal_sizes(dataset, types, "spark", "1.16", binding=engine)
    assert changed == ["spend", "cost", "clicks", "legacy_rate", "typed_spend", "retyped_cost"]
    fields = {field["name"]: field for field in dataset["fields"]}
    assert fields["spend"]["nonportable_extensions"] == [
        {"vendor_name": "DATUS", "data": {"v": "1.16", "decimal": {"precision": 25, "scale": 6}}}
    ]
    assert fields["cost"]["nonportable_extensions"][0]["data"]["decimal"] == {"precision": 25, "scale": 6}
    assert fields["clicks"]["nonportable_extensions"] == [
        {"vendor_name": "DATUS", "data": {"v": "1.16", "unit": "count"}}
    ]
    # Only the version would be left, so the entry goes.
    assert "nonportable_extensions" not in fields["legacy_rate"]
    assert "nonportable_extensions" not in fields["double_spend"]
    assert "nonportable_extensions" not in fields["unknown"]
    # Dosi refuses the key beside a datatype other than Decimal.
    assert fields["typed_spend"]["nonportable_extensions"][0]["data"]["decimal"] == {"precision": 25, "scale": 6}
    assert "nonportable_extensions" not in fields["spend_as_number"]
    assert "nonportable_extensions" not in fields["retyped_cost"]
    assert semantics.sync_decimal_sizes(dataset, types, "spark", "1.16", binding=engine) == []


def test_sync_skips_query_sources_and_old_engines(engine, old_engine):
    datasets = [
        {"name": "q", "source": "SELECT spend FROM ads", "fields": [{"name": "spend", "expression": {"sql": "spend"}}]},
        {"name": "t", "source": "ads", "fields": [{"name": "spend", "expression": {"sql": "spend"}}]},
    ]
    looked_up = []

    def column_types(source):
        looked_up.append(source)
        return {"spend": "decimal(25,6)"}

    assert semantics.sync_datasets(datasets, column_types, "spark", "1.15", binding=old_engine) == {}
    assert looked_up == []
    assert semantics.sync_datasets(datasets, column_types, "spark", "1.16", binding=engine) == {"t": ["spend"]}
    assert looked_up == ["ads"]
    assert "nonportable_extensions" not in datasets[0]["fields"][0]
