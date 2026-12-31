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


def test_semantic_modeling_stops_after_covered_metric_queries_or_cancelled_reviews():
    text = get_prompt_manager().render_template(
        template_name="semantic_modeling_system", authoring_scope="full", has_semantic_delivery_tool=True
    )
    prompt = " ".join(text.split())
    assert (
        "For a request that only asks for existing metric values, use `query_metrics` and answer directly "
        "when its results cover the request. Do not recompute covered metrics with `execute_sql` unless "
        "the user explicitly requests an independent comparison."
    ) in prompt
    assert (
        "On `cancelled`, authoring is closed for this turn. Do not call any more tools, including "
        "`submit_semantic_delivery`. Acknowledge the cancellation in plain text and finish."
    ) in prompt
    assert "On `expired` or write conflict, do not author or automatically resubmit the unchanged plan." in prompt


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


def test_modeling_delegation_and_yaml_contract():
    manager = get_prompt_manager()
    chat = manager.render_template(template_name="chat_system", prompt_version="1.3", has_task_tool=True)
    delegation = chat.split("## Delegation", 1)[1]
    assert "requirements verbatim without adding restrictions" in delegation
    assert "its own validation and reconciliation" in delegation
    assert "existing `session_id`" in delegation
    assert "Batch independent read-only calls" in delegation
    assert "serialize dependent edits, validation, and delivery" in delegation
    modeling = manager.render_template(
        template_name="semantic_modeling_system",
        authoring_scope="full",
        current_datasource="orders",
        kind_subdir="subject/semantic_models/orders",
    )
    assert "Do not use YAML anchors (&) or aliases (*)" in modeling
