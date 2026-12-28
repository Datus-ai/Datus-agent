"""Progressive references preserve the native contract and core structure."""

import copy
import re
from importlib import resources
from pathlib import Path

import pytest
import yaml

from datus.agent.node.semantic_authoring import prepare_authoring_references
from datus.tools.semantic_tools.dosi import authoring_spec, engine


def _skill_examples() -> list[str]:
    skill = resources.files("datus.resources.skills").joinpath("dosi-semantic-authoring/SKILL.md").read_text()
    return re.findall(r"```yaml\n(.*?)```", skill, re.S)


def _advanced_model(dialect):
    example = next(text for text in _skill_examples() if yaml.safe_load(text).get("name") == "sales_patterns")
    return example.replace("<osi_dialect>", dialect).replace(
        "<datus_extension_version>", engine.datus_extension_version()
    )


@pytest.mark.parametrize("mode", ["basic", "datus"])
def test_skill_relationship_fragment_validates_with_native_engine(mode: str):
    fragment = next(text for text in _skill_examples() if "relationships" in yaml.safe_load(text))
    model = f"version: 0.3.0.dev0\nname: order_relationships\n{fragment}"
    validated = engine.load_binding().validate(model, mode=mode)
    assert validated["valid"], validated
    document = yaml.safe_load(fragment)
    relationship = document["relationships"][0]
    assert (relationship["from"], relationship["to"], relationship["cardinality"]) == (
        "order_lines",
        "orders",
        "ManyToOne",
    )
    orders = next(dataset for dataset in document["datasets"] if dataset["name"] == "orders")
    assert relationship["to_columns"] == orders["primary_key"]


@pytest.mark.parametrize("dialect", ["STARROCKS", "DUCKDB"])
def test_complete_skill_patterns_compile_with_native_engine(dialect):
    binding = engine.load_binding()
    model = _advanced_model(dialect)
    validated = binding.validate(model)
    assert validated["valid"], validated
    compiled = binding.Engine(model_text=model).compile(
        {
            "metrics": ["average_order_value", "revenue_rank", "market_count", "revenue_score"],
            "group_by": [{"field": "metric_time", "grain": "month"}, {"field": "orders.market"}],
        },
        dialect=dialect,
    )
    assert "sql" in compiled
    if dialect == "DUCKDB":
        import duckdb

        with duckdb.connect() as db:
            db.execute("CREATE SCHEMA analytics")
            db.execute(
                "CREATE TABLE analytics.orders AS SELECT '2024-01' AS month, "
                "'market' || CAST(i AS VARCHAR) AS market, i AS order_id, (9-i)*10 AS amount "
                "FROM range(1,9) t(i)"
            )
            rows = [dict(zip([c[0] for c in db.description], row)) for row in db.execute(compiled["sql"]).fetchall()]
        by_market = {r["market"]: r for r in rows}
        for i in range(1, 9):
            row = by_market[f"market{i}"]
            assert row["average_order_value"] == (9 - i) * 10
            assert row["revenue_rank"] == i
            assert row["market_count"] == 8
            assert row["revenue_score"] == (90 if i <= 3 else 0 if i >= 6 else 40)


def test_minimal_skill_model_compiles_with_business_labels():
    example = next(text for text in _skill_examples() if yaml.safe_load(text).get("name") == "sales")
    model = example.replace("<datus_extension_version>", engine.datus_extension_version())
    binding = engine.load_binding()
    validated = binding.validate(model, mode="datus")
    assert validated["valid"], validated
    native = binding.Engine(model_text=model)
    assert native.datasets()[0]["display_name"] == "Sales orders"
    assert native.metrics()[0]["display_name"] == "Order revenue"
    assert "sql" in native.compile({"metrics": ["revenue"]}, dialect="DUCKDB")


def test_native_authoring_errors_explain_complete_object_repairs():
    from datus.tools.semantic_tools.dosi.authoring import (
        DosiAuthoringError,
        dosi_validation_text_payload,
        validate_dosi_document,
    )

    document = yaml.safe_load(_advanced_model("STARROCKS"))
    metrics = document["metrics"]
    metrics[2]["expression"]["sql"] = "SUM(orders.amount)"
    result = dosi_validation_text_payload(yaml.safe_dump(document))
    mismatch = next(e for e in result["compile_errors"] if e["code"] == "derive_expression_mismatch")
    assert "same upsert_osi_metrics batch with expression omitted" in mismatch["hint"]
    second_ratio = copy.deepcopy(metrics[2])
    second_ratio["name"] = "another_ratio"
    second_ratio["expression"]["sql"] = "COUNT(DISTINCT orders.order_id)"
    metrics.append(second_ratio)
    # A structured window reads window.base, so its fallback SQL is ignored in Datus mode.
    metrics.append({"name": "inline_rank", "expression": {"sql": "RANK() OVER (ORDER BY SUM(orders.amount))"}})
    result = dosi_validation_text_payload(yaml.safe_dump(document))
    window = next(e for e in result["compile_errors"] if e["code"] == "window_in_metric")
    assert window["location"] == "metric 'inline_rank'"
    assert "capability-window.yaml" in window["hint"]
    with pytest.raises(DosiAuthoringError) as rejected:
        validate_dosi_document(document)
    text = str(rejected.value)
    assert "derive_expression_mismatch (2)" in text.splitlines()[0]
    assert "window_in_metric" in text.splitlines()[0]
    for issue in result["compile_errors"]:
        assert issue["location"] in text
        assert issue["message"] in text
    assert {"metric 'average_order_value'", "metric 'another_ratio'"} <= {
        issue["location"] for issue in result["compile_errors"]
    }
    assert text.count("capability-derive.yaml") == 1
    assert text.count("capability-window.yaml") == 1
    assert "rejected batch" not in text


@pytest.fixture
def contract(monkeypatch):
    value = {
        "extension_version": "7.3",
        "envelope": {"requires": {"current_silent_keys": ["params"]}},
        "capabilities": [
            {"key": key, "extension": extension, "carriers": ["metric"], "since": "7.3"}
            for key, extension in [("window", "D-WINDOW"), ("params", "D-PARAM")]
        ],
        "carriers": {
            "metric": {"window": {"schema_ref": "definitions.window"}, "params": {"type": "array"}},
        },
        "definitions": {
            "window": {"shape": {"partition": {"schema_ref": "definitions.partition"}}},
            "partition": {"mode": {"enum": ["query_dimensions"]}, "rules": ["Keep the complete population."]},
        },
        "authoring_guidance": [
            {"capability": "D-WINDOW", "use_when": "Rank a population."},
            {"capability": "D-PARAM", "use_when": "Vary a bounded input."},
        ],
        "examples": {"rolling": {"v": "7.3", "window": {"count": 3}, "params": [{"name": "n"}]}},
        "expression_language": {"rules": ["a / b is a true quotient."], "functions": ["ABS(x) -> x"]},
    }
    monkeypatch.setattr(engine, "datus_authoring_contract", lambda: copy.deepcopy(value))
    monkeypatch.setattr(engine, "datus_extension_version", lambda: "7.3")
    monkeypatch.setattr(authoring_spec, "datus_extension_authoring_spec_digest", lambda: "sha256:contract")
    monkeypatch.setattr(
        authoring_spec, "datus_extension_authoring_spec_text", lambda: yaml.safe_dump(value, sort_keys=False)
    )
    return value


def test_vendored_core_spec_is_the_ossie_shape_dosi_reads():
    """The spec Dosi tracks: nonportable_dialects and relationship cardinality."""
    documents = [document for document in yaml.safe_load_all(authoring_spec.authoring_spec_text("DUCKDB")) if document]
    shapes = {key: value for document in documents for key, value in document.items()}
    assert shapes["version"] == "0.3.0.dev0"
    assert shapes["cardinalities"] == ["ManyToOne", "OneToOne", "OneToMany"]
    assert "cardinality" in shapes["relationships"][0]
    field, metric = shapes["fields"][0], shapes["metrics"][0]
    assert field["display_name"] == metric["display_name"] == "string"
    assert set(field["extended_metadata"]) == {
        "default_aggregation",
        "default_time_granularity",
        "hidden",
        "group_labels",
    }
    assert set(metric["extended_metadata"]) == {"desired_direction", "hidden", "group_labels"}
    for expression in (field["expression"], metric["expression"]):
        assert set(expression) == {"sql", "nonportable_dialects"}


def test_compact_core_preserves_every_shape_and_enum():
    assert list(yaml.safe_load_all(authoring_spec.compact_authoring_spec_text("STARROCKS"))) == list(
        document
        for document in yaml.safe_load_all(authoring_spec.authoring_spec_text("STARROCKS"))
        if document is not None
    )


def test_directory_covers_every_capability_and_points_to_native_rules(contract):
    overview = yaml.safe_load(authoring_spec.authoring_overview_text())
    documents = authoring_spec.authoring_reference_documents()
    assert {row["key"] for row in overview["capabilities"]} == {row["key"] for row in contract["capabilities"]}
    assert overview["carriers"] == contract["carriers"]
    assert overview["envelope"] == contract["envelope"]
    assert overview["authoring_guidance"] == contract["authoring_guidance"]
    assert overview["expression_language"] == contract["expression_language"]
    for row in overview["capabilities"]:
        details = yaml.safe_load(documents[row["reference"]])
        assert "expression_language" not in details
        assert details["capabilities"] == [c for c in contract["capabilities"] if c["key"] == row["key"]]
        assert details["carriers"]["metric"][row["key"]] == contract["carriers"]["metric"][row["key"]]
        assert details["examples"] == contract["examples"]
        assert details["contract_digest"] == "sha256:contract"
        assert all(name in documents for name in details["related_references"].values())
    window = yaml.safe_load(documents["capability-window.yaml"])
    assert window["definitions"] == contract["definitions"]
    assert yaml.safe_load(documents["datus.yaml"]) == contract
    assert documents["osi-core.yaml"] == authoring_spec.authoring_spec_text("<osi_dialect>")


@pytest.mark.parametrize("reference", ["window", 7])
def test_invalid_schema_reference_returns_contract_error(contract, reference):
    from datus.tools.semantic_tools.exceptions import SemanticCoreException

    contract["carriers"]["metric"]["window"]["schema_ref"] = reference
    with pytest.raises(SemanticCoreException, match="Unresolved authoring schema reference"):
        authoring_spec.authoring_reference_documents()


def test_native_validation_retains_non_object_compile_diagnostics(monkeypatch):
    from types import SimpleNamespace

    from datus.tools.semantic_tools.dosi import authoring

    errors = ["Native diagnostic", {"code": "not_an_aggregate", "message": "Aggregate required"}]
    monkeypatch.setattr(
        authoring, "load_binding", lambda: SimpleNamespace(validate=lambda _: {"compile_errors": errors})
    )
    result = authoring.dosi_validation_text_payload("name: model\ndatasets: []\n")
    assert result["compile_errors"][0] == "Native diagnostic"
    assert "aggregate SQL" in result["compile_errors"][1]["hint"]


def test_reference_cache_reuses_content_and_refreshes_same_version_changes(contract, tmp_path):
    first = prepare_authoring_references(tmp_path)
    before = {p.name: p.stat().st_mtime_ns for p in first.iterdir()}
    assert prepare_authoring_references(tmp_path) == first
    assert {p.name: p.stat().st_mtime_ns for p in first.iterdir()} == before

    contract["definitions"]["partition"]["rules"].append("Preserve tied values.")
    second = prepare_authoring_references(tmp_path)
    assert second != first
    assert yaml.safe_load((second / "capability-window.yaml").read_text())["definitions"] == contract["definitions"]
    assert {p.name: p.stat().st_mtime_ns for p in first.iterdir()} == before


@pytest.mark.parametrize("authoring_scope", ["full", "datasets"])
@pytest.mark.parametrize("custom_root", [False, True])
def test_modeling_reads_generated_references_in_strict_mode_and_resumes(
    contract, real_agent_config, mock_llm_create, tmp_path, authoring_scope, custom_root
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.schemas.semantic_agentic_node_models import SemanticNodeInput

    if custom_root:
        real_agent_config.session_dir = str(tmp_path / "custom_sessions")

    def new_node(session_id):
        node = SemanticModelingAgenticNode(
            agent_config=real_agent_config,
            execution_mode="workflow",
            session_id=session_id,
            authoring_scope=authoring_scope,
        )
        if custom_root:
            node.relocate_session(scope="tenant", session_subdir="parent_session")
        node.input = SemanticNodeInput(user_message="Model order revenue", authoring_scope=authoring_scope)
        return node

    node = new_node("authoring_references")
    filesystem = node._make_filesystem_tool(strict=True)
    context = node._prepare_template_context(node.input)
    prompt = node._get_session_system_prompt(template_context=context)
    data_dir = Path(node._resolve_session_data_dir())
    reference = next(data_dir.rglob("capability-window.yaml"))
    assert str(reference.parent) in prompt
    assert yaml.safe_load(filesystem.read_file(str(reference)).result)["definitions"] == contract["definitions"]
    assert filesystem._classify(str(reference)).read_only
    assert not filesystem.write_file(str(reference), "changed").success
    assert reference.is_relative_to(node._make_filesystem_policy().session_data_dir)
    other = new_node("another_session")
    assert not other._make_filesystem_tool(strict=True).read_file(str(reference)).success

    # A resumed prompt must retain readable references even after cache cleanup.
    reference.unlink()
    resumed = new_node(node.session_id)
    assert resumed._get_session_system_prompt(template_context=context) == prompt
    assert (
        yaml.safe_load(resumed.filesystem_func_tool.read_file(str(reference)).result)["definitions"]
        == contract["definitions"]
    )

    contract["definitions"]["partition"]["rules"].append("Preserve tied values.")
    updated = new_node(node.session_id)
    new_prompt = updated._get_session_system_prompt(template_context=context)
    assert new_prompt != prompt
    current = prepare_authoring_references(data_dir / "semantic_authoring") / "capability-window.yaml"
    assert str(current.parent) in new_prompt
    assert (
        yaml.safe_load(updated.filesystem_func_tool.read_file(str(current)).result)["definitions"]
        == contract["definitions"]
    )
