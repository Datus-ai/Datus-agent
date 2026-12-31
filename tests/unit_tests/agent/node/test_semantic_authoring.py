"""Unit tests for Dosi semantic authoring."""

import hashlib
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
import yaml

from datus.agent.node import semantic_authoring
from datus.agent.node.semantic_authoring import (
    discover_osi_semantic_models,
    plan_osi_semantic_model_target,
    required_authoring_skills,
    validate_osi_authoring_document,
)


@pytest.fixture(autouse=True)
def _accept_any_authoring_document(monkeypatch):
    """Target selection is what these exercise; the validator is covered on its own."""
    monkeypatch.setattr(semantic_authoring, "validate_osi_authoring_document", lambda document, **kwargs: None)


def _agent_config():
    return SimpleNamespace()


def _osi_config(tmp_path):
    model_dir = tmp_path / "subject" / "semantic_models" / "warehouse"
    return SimpleNamespace(
        current_datasource="warehouse",
        project_root=str(tmp_path),
        path_manager=SimpleNamespace(semantic_model_path=lambda datasource: model_dir),
    )


def _write_osi_model(tmp_path, filename, model_name, datasets):
    target = tmp_path / "subject" / "semantic_models" / "warehouse" / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(
            {"version": "0.2.0.dev0", "name": model_name, "datasets": datasets},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return target


def test_validate_dosi_authoring_document_uses_native_validator(monkeypatch):
    from datus.tools.semantic_tools.dosi import authoring

    calls = []
    monkeypatch.setattr(authoring, "validate_dosi_document", calls.append)
    document = {"version": "0.2.0.dev0"}
    assert validate_osi_authoring_document(document) is None
    assert calls == [document]


def test_inventory_normalizes_legacy_wrapper_without_rewriting_it(tmp_path, monkeypatch):
    config = _osi_config(tmp_path)
    monkeypatch.setattr(semantic_authoring, "validate_osi_authoring_document", validate_osi_authoring_document)
    model = config.path_manager.semantic_model_path("warehouse") / "orders.yml"
    model.parent.mkdir(parents=True)
    content = b"""# Preserve the original wrapper and comments.
version: 0.2.0.dev0
semantic_model:
  - name: orders
    datasets:
      - name: orders
        source: main.orders
        fields:
          - name: amount
            expression:
              dialects: [{dialect: ANSI_SQL, expression: amount}]
"""
    model.write_bytes(content)
    mtime = model.stat().st_mtime_ns

    inventory = semantic_authoring.inspect_osi_semantic_model_inventory(config)

    assert model.read_bytes() == content
    assert model.stat().st_mtime_ns == mtime
    assert sorted(model.parent.iterdir()) == [model]
    assert inventory["issues"] == []
    assert [(entry["semantic_model_name"], entry["artifact_sha256"]) for entry in inventory["models"]] == [
        ("orders", hashlib.sha256(content).hexdigest())
    ]


def test_dosi_prompt_uses_engine_owned_contract(monkeypatch):
    from datus.tools.semantic_tools.dosi import authoring_spec, engine

    monkeypatch.setattr(authoring_spec, "compact_authoring_spec_text", lambda dialect: f"core dialect: {dialect}")
    monkeypatch.setattr(authoring_spec, "authoring_overview_text", lambda: "engine contract")
    monkeypatch.setattr(engine, "datus_extension_version", lambda: "1.8")
    rendered = semantic_authoring.render_required_authoring_skill(
        "dosi-semantic-authoring", 'extension version: "<datus_extension_version>"', include_osi_core=True
    )
    assert 'extension version: "1.8"' in rendered
    assert "core dialect: <osi_dialect>" in rendered
    assert "engine contract" in rendered


def test_dosi_prompt_snapshot_includes_engine_and_core_contract_digests(monkeypatch):
    from datus.tools.semantic_tools.dosi import authoring_spec, engine

    monkeypatch.setattr(authoring_spec, "authoring_spec_text", lambda dialect: f"core {dialect}")
    monkeypatch.setattr(authoring_spec, "datus_extension_authoring_spec_digest", lambda: "sha256:contract")
    monkeypatch.setattr(engine, "datus_extension_version", lambda: "1.8")
    core_digest = hashlib.sha256(b"core <osi_dialect>").hexdigest()
    assert semantic_authoring.authoring_prompt_snapshot_meta(_agent_config(), "semantic_modeling") == {
        "datus_extension_version": "1.8",
        "datus_authoring_contract_digest": "sha256:contract",
        "osi_core_authoring_spec_digest": f"sha256:{core_digest}",
    }


def test_osi_target_explicit_name_wins_over_domain_and_existing_fact(tmp_path):
    config = _osi_config(tmp_path)
    _write_osi_model(
        tmp_path,
        "legacy_sales.yml",
        "legacy_sales",
        [{"name": "orders", "source": "analytics.fact_orders"}],
    )

    target = plan_osi_semantic_model_target(
        config,
        semantic_model_name="Executive Sales",
        business_domain="commerce",
        fact_tables=["analytics.fact_orders"],
    )

    assert target["semantic_model_name"] == "executive_sales"
    assert target["semantic_model_file"] == "subject/semantic_models/warehouse/executive_sales.yml"
    assert target["matched_by"] == "explicit_name"
    assert target["exists"] is False


def test_osi_target_uses_business_domain_for_a_new_model(tmp_path):
    target = plan_osi_semantic_model_target(
        _osi_config(tmp_path),
        business_domain="Order Fulfillment",
        fact_tables=["analytics.fact_orders"],
        dimension_tables=["analytics.dim_customer"],
    )

    assert target["semantic_model_name"] == "order_fulfillment"
    assert target["matched_by"] == "business_domain"


def test_osi_target_fact_fallback_does_not_change_when_dimensions_change(tmp_path):
    config = _osi_config(tmp_path)
    first = plan_osi_semantic_model_target(
        config,
        fact_tables=["analytics.fact_order_items"],
        dimension_tables=["analytics.dim_customer"],
    )
    second = plan_osi_semantic_model_target(
        config,
        fact_tables=["analytics.fact_order_items"],
        dimension_tables=["analytics.dim_customer", "analytics.dim_product"],
    )

    assert first["semantic_model_name"] == "fact_order_items_analytics"
    assert second["semantic_model_name"] == first["semantic_model_name"]
    assert second["semantic_model_file"] == first["semantic_model_file"]


def test_osi_target_reuses_existing_model_name_when_dimensions_are_added(tmp_path):
    config = _osi_config(tmp_path)
    existing = _write_osi_model(
        tmp_path,
        "durable_revenue.yml",
        "revenue_v1",
        [{"name": "orders", "source": "analytics.fact_orders"}],
    )

    target = plan_osi_semantic_model_target(
        config,
        business_domain="new_domain_label",
        fact_tables=["analytics.fact_orders"],
        dimension_tables=["analytics.dim_customer"],
    )

    assert target["semantic_model_name"] == "revenue_v1"
    assert target["semantic_model_file"].endswith("/durable_revenue.yml")
    assert target["absolute_path"] == str(existing)
    assert target["matched_by"] == "existing_fact_table"


def test_osi_target_identity_uses_only_the_core_fact_table(tmp_path):
    config = _osi_config(tmp_path)
    _write_osi_model(
        tmp_path,
        "shared_inventory.yml",
        "shared_inventory",
        [{"name": "inventory", "source": "analytics.fact_inventory"}],
    )

    target = plan_osi_semantic_model_target(
        config,
        business_domain="support",
        fact_tables=["support.fact_tickets", "analytics.fact_inventory"],
    )

    assert target["semantic_model_name"] == "support"
    assert target["matched_by"] == "business_domain"
    assert target["exists"] is False


def test_osi_target_creates_a_different_file_for_an_unrelated_fact(tmp_path):
    config = _osi_config(tmp_path)
    _write_osi_model(
        tmp_path,
        "orders_analytics.yml",
        "orders_analytics",
        [{"name": "orders", "source": "analytics.fact_orders"}],
    )

    target = plan_osi_semantic_model_target(config, fact_tables=["finance.fact_payments"])

    assert target["semantic_model_name"] == "fact_payments_analytics"
    assert target["semantic_model_file"].endswith("/fact_payments_analytics.yml")
    assert target["exists"] is False
    assert len(discover_osi_semantic_models(config)) == 1


def test_osi_target_does_not_reuse_same_leaf_table_from_another_schema(tmp_path):
    config = _osi_config(tmp_path)
    _write_osi_model(
        tmp_path,
        "sales_orders.yml",
        "sales_orders",
        [{"name": "orders", "source": "sales.fact_orders"}],
    )

    target = plan_osi_semantic_model_target(config, fact_tables=["finance.fact_orders"])

    assert target["semantic_model_name"] == "fact_orders_analytics"
    assert target["semantic_model_file"].endswith("/fact_orders_analytics.yml")
    assert target["exists"] is False


def test_osi_target_preserves_qualified_table_component_boundaries(tmp_path):
    config = _osi_config(tmp_path)
    _write_osi_model(
        tmp_path,
        "sales_orders.yml",
        "sales_orders",
        [{"name": "orders", "source": "sales_fact.orders"}],
    )

    target = plan_osi_semantic_model_target(config, fact_tables=["sales.fact_orders"])

    assert target["semantic_model_name"] == "fact_orders_analytics"
    assert target["exists"] is False


def test_osi_target_allows_leaf_fallback_for_unqualified_fact_reference(tmp_path):
    config = _osi_config(tmp_path)
    _write_osi_model(
        tmp_path,
        "sales_orders.yml",
        "sales_orders",
        [{"name": "orders", "source": "sales.fact_orders"}],
    )

    target = plan_osi_semantic_model_target(config, fact_tables=["fact_orders"])

    assert target["semantic_model_name"] == "sales_orders"
    assert target["matched_by"] == "existing_fact_table"


def test_osi_target_refuses_to_overwrite_an_unparseable_target_file(tmp_path):
    config = _osi_config(tmp_path)
    target_path = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text("datasets: [\n", encoding="utf-8")

    target = plan_osi_semantic_model_target(config, semantic_model_name="sales")

    assert target["ambiguous"] is True
    assert "already exists" in target["reason"]
    assert target["candidates"][0]["semantic_model_file"].endswith("/sales.yml")


def test_osi_target_refuses_an_unsafe_generic_fallback(tmp_path):
    target = plan_osi_semantic_model_target(
        _osi_config(tmp_path),
        dimension_tables=["analytics.dim_customer"],
    )

    assert target["ambiguous"] is True
    assert target["matched_by"] == "missing_core_fact_table"
    assert "business domain or core fact table" in target["reason"]


def test_osi_target_refuses_to_reuse_an_occupied_filename_with_a_different_model_name(tmp_path):
    config = _osi_config(tmp_path)
    _write_osi_model(
        tmp_path,
        "sales.yml",
        "legacy_sales_model",
        [{"name": "orders", "source": "analytics.fact_orders"}],
    )

    target = plan_osi_semantic_model_target(
        config,
        semantic_model_name="sales",
        fact_tables=["analytics.fact_payments"],
    )

    assert target["ambiguous"] is True
    assert "already occupied" in target["reason"]


def test_semantic_modeling_required_skills_are_dosi_native():
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    node = SemanticModelingAgenticNode.__new__(SemanticModelingAgenticNode)
    node.agent_config = _agent_config()
    assert node._get_required_skills() == ["dosi-semantic-authoring"]
    assert required_authoring_skills(None, "semantic_modeling") == "dosi-semantic-authoring"


def test_semantic_authoring_base_configuration_is_neutral():
    from datus.agent.node.semantic_authoring_agentic_node import SemanticAuthoringAgenticNode

    assert SemanticAuthoringAgenticNode.NODE_NAME == "semantic_authoring"
    assert SemanticAuthoringAgenticNode.INCLUDE_OSI_CORE_SPEC is False


@pytest.mark.asyncio
async def test_semantic_authoring_base_resets_request_local_state(monkeypatch):
    from datus.agent.node.agentic_node import AgenticNode
    from datus.agent.node.semantic_authoring_agentic_node import SemanticAuthoringAgenticNode

    resets: list[str] = []

    async def _parent_before_stream(_self, _ctx):
        resets.append("parent")

    monkeypatch.setattr(AgenticNode, "_before_stream", _parent_before_stream)
    node = SemanticAuthoringAgenticNode.__new__(SemanticAuthoringAgenticNode)
    node.result = object()
    node.generation_evidence = SimpleNamespace(reset=lambda: resets.append("evidence"))
    node.osi_target_state = SimpleNamespace(reset=lambda: resets.append("target"))
    node.osi_target_tools = SimpleNamespace(invalidate_inventory=lambda: resets.append("inventory"))

    await node._before_stream(object())

    assert node.result is None
    assert resets == ["parent", "evidence", "target", "inventory"]


@pytest.mark.asyncio
async def test_semantic_authoring_base_rolls_back_terminal_failure(monkeypatch):
    from datus.agent.node.agentic_node import AgenticNode
    from datus.agent.node.semantic_authoring_agentic_node import SemanticAuthoringAgenticNode

    marker = object()
    rolled_back: list[bool] = []

    @asynccontextmanager
    async def _guard(_agent_config):
        yield

    async def _parent_execute_stream(_self, _manager):
        yield marker

    monkeypatch.setattr(semantic_authoring, "semantic_authoring_guard", _guard)
    monkeypatch.setattr(AgenticNode, "execute_stream", _parent_execute_stream)
    node = SemanticAuthoringAgenticNode.__new__(SemanticAuthoringAgenticNode)
    node.agent_config = _agent_config()
    node.result = SimpleNamespace(success=False)
    node.semantic_model_workspace = SimpleNamespace(
        rollback_failed_authoring=lambda: rolled_back.append(True) or True,
    )

    actions = [action async for action in node.execute_stream()]

    assert actions == [marker]
    assert rolled_back == [True]


def test_semantic_authoring_base_reports_unavailable_warehouse_connection():
    from datus.agent.node.semantic_authoring_agentic_node import SemanticAuthoringAgenticNode

    node = SemanticAuthoringAgenticNode.__new__(SemanticAuthoringAgenticNode)
    node.db_func_tool = None

    assert node._warehouse_dry_run_compiled_sql("SELECT 1") == {
        "status": "failed",
        "error": "Database connection is unavailable.",
    }


@pytest.mark.parametrize(
    ("read_result", "expected"),
    [
        (
            SimpleNamespace(success=False, error="EXPLAIN rejected"),
            {"status": "failed", "error": "EXPLAIN rejected"},
        ),
        (
            SimpleNamespace(success=True, error=None),
            {"status": "success", "datasource": "warehouse", "database": "analytics"},
        ),
    ],
)
def test_semantic_authoring_base_validates_compiled_sql_with_warehouse_explain(read_result, expected):
    from datus.agent.node.semantic_authoring_agentic_node import SemanticAuthoringAgenticNode

    calls: list[tuple[str, str, str]] = []
    node = SemanticAuthoringAgenticNode.__new__(SemanticAuthoringAgenticNode)
    node._semantic_runtime_db_context = lambda: {"datasource": "warehouse", "database": "analytics"}
    node.db_func_tool = SimpleNamespace(
        read_query=lambda sql, *, datasource, database: calls.append((sql, datasource, database)) or read_result,
    )

    assert node._warehouse_dry_run_compiled_sql("SELECT 1;") == expected
    assert calls == [("EXPLAIN SELECT 1", "warehouse", "analytics")]


def _ontology_config(ontology_dir):
    return SimpleNamespace(current_datasource="warehouse", path_manager=SimpleNamespace(ontology_dir=ontology_dir))


@pytest.mark.parametrize(
    "config",
    [None, SimpleNamespace(current_datasource="warehouse", path_manager=SimpleNamespace()), _ontology_config(object())],
    ids=["no_config", "no_ontology_dir", "ontology_dir_not_a_path"],
)
def test_inline_mapping_models_is_empty_when_the_ontology_dir_is_unresolvable(config):
    assert semantic_authoring.inline_mapping_models(config) == []


def test_inline_mapping_models_skips_unreadable_and_non_mapping_files(tmp_path):
    """A broken or unrelated file beside a mapping never breaks the authoring inventory."""
    ontology_dir = tmp_path / "subject" / "ontology"
    ontology_dir.mkdir(parents=True)
    (ontology_dir / "broken.yaml").write_text("ontology: [\n", encoding="utf-8")
    (ontology_dir / "notes.json").write_text("[1, 2]", encoding="utf-8")
    (ontology_dir / "northstar.mapping.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "northstar_mapping",
                "ontology_ref": {"name": "Northstar", "document": {"name": "Northstar", "ontology": []}},
                "semantic_model_ref": {"name": "northstar", "document": {"name": "northstar", "datasets": []}},
                "concept_mappings": [],
            }
        ),
        encoding="utf-8",
    )

    # The ontology directory is flat: a subdirectory is not part of it.
    (ontology_dir / "archive").mkdir()
    (ontology_dir / "archive" / "old.mapping.yaml").write_text(
        (ontology_dir / "northstar.mapping.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )

    found = semantic_authoring.inline_mapping_models(_ontology_config(ontology_dir))

    assert [(m["semantic_model_name"], m["mapping_file"]) for m in found] == [
        ("northstar", "subject/ontology/northstar.mapping.yaml")
    ]


@pytest.fixture
def deletion_inventory(tmp_path):
    config = _osi_config(tmp_path)
    model = _write_osi_model(tmp_path, "orders.yml", "sales", [])
    directory = tmp_path / "subject/ontology"
    directory.mkdir()
    config.path_manager.ontology_dir = directory
    return config, model, directory / "business.yaml"


def _mapping(ref):
    return {"semantic_model_ref": ref, "concept_mappings": [], "ontology_ref": {"name": "business"}}


@pytest.mark.parametrize(
    "ref,name,blocked",
    [
        ({"iri": "../semantic_models/warehouse/orders.yml", "name": "other"}, "sales", True),
        ({"name": "sales"}, "sales", True),
        ({"name": "sales"}, "", True),
        ({"name": "other"}, "sales", False),
        ({"name": "sales", "document": {"name": "sales", "datasets": []}}, "sales", False),
        ({"name": "sales", "iri": "../semantic_models/warehouse/missing.yml"}, "sales", True),
        ({"name": "sales", "iri": "https://example.org/model"}, "sales", True),
    ],
)
def test_model_deletion_resolves_mapping_identity(deletion_inventory, ref, name, blocked):
    config, target, mapping = deletion_inventory
    mapping.write_text(yaml.safe_dump(_mapping(ref)))
    check = semantic_authoring.find_semantic_model_references(config, target, name)
    assert check.blocked is blocked
    assert check.referencing_documents == (["subject/ontology/business.yaml"] if blocked else [])
    assert check.unreadable_documents == []


def test_model_deletion_accepts_valid_embedded_documents(deletion_inventory):
    config, target, mapping = deletion_inventory
    doc = _mapping({"document": {"name": "sales", "datasets": []}})
    doc["ontology_ref"] = {"document": {"ontology": [{"name": "Order"}]}}
    mapping.write_text(yaml.safe_dump(doc))
    assert not semantic_authoring.find_semantic_model_references(config, target, "sales").blocked


def test_model_deletion_requires_authorized_foreign_model(deletion_inventory, monkeypatch):
    config, target, mapping = deletion_inventory
    foreign = target.parents[1] / "crm/sales.yaml"
    foreign.parent.mkdir()
    mapping.write_text(yaml.safe_dump(_mapping({"name": "sales", "iri": "../semantic_models/crm/sales.yaml"})))
    foreign.write_text("name: sales\ndatasets: []")
    assert not semantic_authoring.find_semantic_model_references(config, target, "sales").blocked
    foreign.write_text("name: sales\nontology: []")
    assert semantic_authoring.find_semantic_model_references(config, target, "sales").blocked
    foreign.write_text("name: sales\ndatasets: []")
    original = type(foreign).is_file

    def check_access(path):
        if path == foreign:
            pytest.fail("Inspected an unauthorized model")
        return original(path)

    monkeypatch.setattr(type(foreign), "is_file", check_access)
    check = semantic_authoring.find_semantic_model_references(
        config, target, "sales", path_allowed=lambda p: p != foreign
    )
    assert check.referencing_documents == ["subject/ontology/business.yaml"]


@pytest.mark.parametrize(
    "doc",
    [
        None,
        [],
        {"other": 1},
        {"ontology": {}},
        {"ontology": [None]},
        {"ontology": ["bad"]},
        {"concept_mappings": []},
        {"ontology_ref": {}},
        {"semantic_model_ref": {"name": "other"}},
        _mapping({}),
        _mapping("model"),
        _mapping({"name": " "}),
        _mapping({"name": 5}),
        _mapping({"iri": 5}),
        _mapping({"iri": ""}),
        _mapping({"document": []}),
        _mapping({"document": {}, "iri": "other.yml"}),
        _mapping({"document": {"name": "other"}}),
        _mapping({"document": {"name": "other", "datasets": "bad"}}),
        _mapping({"document": {"datasets": []}}),
        _mapping({"document": {"name": " ", "datasets": []}}),
        _mapping({"document": {"name": "other", "datasets": [], "ontology_ref": {}}}),
        _mapping({"document": {"name": "other", "datasets": [], "ontology": []}}),
        {**_mapping({"name": "other"}), "ontology_ref": {"document": {"ontology": [None]}}},
        {**_mapping({"name": "other"}), "ontology_ref": {"document": {"ontology": [], "concept_mappings": []}}},
        {**_mapping({"name": "other"}), "ontology_ref": "bad"},
        {**_mapping({"name": "other"}), "concept_mappings": {}},
    ],
)
def test_model_deletion_blocks_incomplete_inventory(deletion_inventory, doc):
    config, target, mapping = deletion_inventory
    mapping.write_text(yaml.safe_dump(doc))
    check = semantic_authoring.find_semantic_model_references(config, target, "sales")
    assert check.unreadable_documents == ["subject/ontology/business.yaml"]


@pytest.mark.parametrize(
    "location,filename,body,blocked",
    [
        ("project", "orders.yaml", "ontology: []", True),
        ("project", "orders.ontology.yml", "ontology: []", True),
        ("local", "sales.json", '{"ontology":[]}', True),
        ("local", "other.json", "ontology: []", True),
        ("sibling", "sales.ontology.yaml", "broken: [", True),
        ("sibling", "orders.ontology.json", "broken", True),
        ("sibling", "orders.yaml", "ontology: []", True),
        ("sibling", "sales.yaml", "invalid: [", False),
        ("sibling", "other.yml", "invalid: [", False),
        ("sibling", "other.yml", "ontology: []", False),
    ],
)
def test_model_deletion_checks_paired_ontologies(deletion_inventory, location, filename, body, blocked):
    config, target, mapping = deletion_inventory
    directory = {"project": mapping.parent, "local": target.parent / "ontology", "sibling": target.parent}[location]
    directory.mkdir(exist_ok=True)
    candidate = directory / filename
    candidate.write_text(body)
    check = semantic_authoring.find_semantic_model_references(config, target, "sales")
    assert check.blocked is blocked
    assert check.unreadable_documents + check.referencing_documents == (
        [candidate.relative_to(config.project_root).as_posix()] if blocked else []
    )


@pytest.mark.parametrize("failure", ["file", "directory"])
def test_model_deletion_cannot_ignore_io_failures(deletion_inventory, monkeypatch, failure):
    config, target, mapping = deletion_inventory
    mapping.write_text("ontology: []")
    owner, operation, denied = (
        (type(mapping), "read_text", mapping)
        if failure == "file"
        else (semantic_authoring.os, "scandir", mapping.parent)
    )
    original = getattr(owner, operation)

    def fail(path, *args, **kwargs):
        if path == denied:
            raise PermissionError("denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(owner, operation, fail)
    check = semantic_authoring.find_semantic_model_references(config, target, "sales")
    assert check.unreadable_documents == [denied.relative_to(config.project_root).as_posix()]
