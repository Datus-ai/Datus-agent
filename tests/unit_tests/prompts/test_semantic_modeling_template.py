"""The active semantic modeling prompt uses the Dosi authoring contract."""

import pytest

from datus.prompts.prompt_manager import get_prompt_manager


@pytest.mark.parametrize(
    "datasource_dialect, expected_dialect",
    [
        ("duckdb", "DUCKDB"),
        ("postgresql", "POSTGRESQL"),
        ("greenplum", "POSTGRESQL"),
        ("snowflake", "SNOWFLAKE"),
        ("sqlite", "ANSI_SQL"),
        ("athena", "ANSI_SQL"),
        ("hive", "HIVE"),
        ("spark", "HIVE"),
        ("mssql", "MSSQL"),
        ("sqlserver", "MSSQL"),
        ("hana", "HANA"),
        ("dws", "DWS"),
        ("  duckdb  ", "DUCKDB"),
    ],
)
def test_semantic_modeling_template_maps_dialect_to_engine_enum(datasource_dialect: str, expected_dialect: str):
    text = get_prompt_manager().render_template(
        template_name="semantic_modeling_system",
        authoring_scope="full",
        current_datasource="warehouse",
        current_datasource_dialect=datasource_dialect,
        kind_subdir="subject/semantic_models/warehouse",
        has_ask_user_tool=False,
    )
    assert "write `expression.sql` in Ossie SQL" in text
    if expected_dialect == "ANSI_SQL":
        # Planner v2 sends an ANSI_SQL entry to any warehouse as written: a
        # type with no dialect of its own writes expression.sql only.
        assert "nonportable_dialects" not in text
    else:
        assert f"`nonportable_dialects` entry with dialect `{expected_dialect}`" in text
    assert 'scope="all"' in text
    assert 'scope="semantic_model"' in text
    assert "<required_skill>" in text


@pytest.mark.parametrize(
    ("mounted", "interactive", "instruction"),
    [
        (True, True, "call `submit_semantic_delivery` after the last edit and validation"),
        (True, False, "call `submit_semantic_delivery` after the last edit and validation"),
        (False, True, "For a formal modeling outcome only, return one bare JSON object."),
        (False, False, "Return only one JSON object:"),
    ],
)
def test_semantic_delivery_prompt_follows_mounted_tool(mounted, interactive, instruction):
    text = get_prompt_manager().render_template(
        template_name="semantic_modeling_system",
        authoring_scope="datasets",
        has_semantic_delivery_tool=mounted,
        allow_conversational_response=interactive,
    )
    assert instruction in text
    assert ("reply in natural Markdown" in text) is interactive
