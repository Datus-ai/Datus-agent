"""Independent file consumers must load historical models before reading fields."""

import os
from types import SimpleNamespace

import pytest
import yaml

from datus.agent.node.semantic_authoring import inspect_osi_semantic_model_inventory
from datus.api.services.database_service import DatasourceService
from datus.storage.semantic_model.artifact_file import artifact_revision
from datus.tools.func_tool.filesystem_tools import FilesystemFuncTool
from datus.tools.func_tool.osi_target_tools import OsiSemanticModelTargetTools
from datus.tools.func_tool.semantic_model_editing_tools import SemanticModelEditingTools
from datus.tools.func_tool.semantic_model_filesystem_tools import SemanticModelFilesystemTools
from datus.tools.semantic_tools.dosi.config import DosiConfig
from datus.tools.semantic_tools.dosi.files import _file_config, file_engine
from datus.tools.semantic_tools.dosi.model import load_document_source
from datus.tools.semantic_tools.dosi.runtime import DosiRuntime
from datus.tools.semantic_tools.exceptions import SemanticCoreException
from datus.tools.semantic_tools.metric_author import MetricAuthor, MetricAuthoringError
from datus.tools.semantic_tools.osi_document import load_osi_document

MODEL = """version: 0.2.0.dev0
name: shop
datasets:
  - name: orders
    source: orders
    fields:
      - name: amount
        expression: {dialects: [{dialect: ANSI_SQL, expression: amount}]}
metrics:
  - name: revenue
    expression: {dialects: [{dialect: ANSI_SQL, expression: 'SUM(orders.amount)'}]}
    custom_extensions:
      - vendor_name: DATUS
        data: '{"uid":"tz4a98xxat96iws9zmbrgj3a"}'
"""


def historical_model():
    """Historical input is confined to file-upgrade regression tests."""
    model = yaml.safe_load(MODEL)
    version = model.pop("version")
    return yaml.safe_dump({"version": version, "semantic_model": [model]}, sort_keys=False)


@pytest.fixture
def project(tmp_path, request):
    root = tmp_path / "subject" / "semantic_models"
    model = root / "warehouse" / "shop.yml"
    model.parent.mkdir(parents=True)
    newline = getattr(request, "param", "\n")
    model.write_bytes(historical_model().replace("\n", newline).encode("utf-8"))
    config = SimpleNamespace(
        current_datasource="warehouse",
        project_root=str(tmp_path),
        datasource_configs={"warehouse": SimpleNamespace()},
        path_manager=SimpleNamespace(semantic_models_dir=root, semantic_model_path=lambda ds: root / ds),
    )
    return tmp_path, model, config


@pytest.mark.parametrize("entry", ["api_get", "read", "grep", "source", "edit", "rejected_edit", "runtime", "package"])
def test_first_entry_loads_and_exposes_the_current_file(project, entry):
    root, path, config = project
    relative = path.relative_to(root).as_posix()
    expected = yaml.safe_load(MODEL)
    for node in [expected["datasets"][0]["fields"][0], expected["metrics"][0]]:
        expression = node["expression"]
        expression["nonportable_dialects"] = expression.pop("dialects")
    if entry == "api_get":
        service = DatasourceService.__new__(DatasourceService)
        service.agent_config = config
        result = service.get_semantic_model(relative)
        assert result.success is True, result.errorMessage
        assert result.data.yaml == path.read_text()
        assert result.data.revision == artifact_revision(path.read_bytes())
    elif entry in {"read", "grep"}:
        tool = FilesystemFuncTool(root_path=str(root), current_node="semantic_modeling")
        result = tool.read_file(relative) if entry == "read" else tool.grep("^name: shop", "subject")
        assert result.success == 1, result.error
        assert "name: shop" in str(result.result)
    elif entry == "package":
        from datus.cli.package_builder import StagedEntry

        content = StagedEntry(arcname=relative, source=path).read_bytes()
        assert yaml.safe_load(content)["name"] == "shop"
        assert content == path.read_bytes()
    elif entry == "source":
        result = load_osi_document(str(path), "shop")
        assert result.metrics[0].uid == "tz4a98xxat96iws9zmbrgj3a"
    elif entry == "edit":
        author = MetricAuthor(str(path))
        metric = yaml.safe_load(MODEL)["metrics"][0]
        metric["description"] = "Edited after file loading"
        author.write("revenue", yaml.safe_dump(metric))
        assert yaml.safe_load(author.read("revenue").text)["description"] == metric["description"]
    elif entry == "rejected_edit":
        tool = SemanticModelFilesystemTools(root_path=str(root), current_node="semantic_modeling")
        result = tool.edit_file(relative, "SUM(orders.amount)", "ROW_NUMBER() OVER (ORDER BY orders.amount)")
        assert result.success == 0
        assert result.result["written"] is False
        assert "window_in_metric" in result.error
        assert "The requested edit was not applied." in result.error
        assert yaml.safe_load(path.read_text())["metrics"][0]["expression"] == expected["metrics"][0]["expression"]
    else:
        runtime = DosiRuntime(DosiConfig(semantic_models_path=str(path.parent)))
        assert runtime.initialize() == {}
        assert [item.name for item in runtime.list_semantic_models()] == ["orders"]
    document = yaml.safe_load(path.read_text())
    assert document["name"] == "shop"
    assert document["datasets"] == expected["datasets"]
    assert document["version"] == "0.3.0.dev0"
    assert document["metrics"][0]["nonportable_extensions"][0]["data"] == {"uid": "tz4a98xxat96iws9zmbrgj3a"}
    # Dosi upgrades in place without keeping a backup. The shared lock file is gone too, except
    # on Windows, which keeps it: its writers open the file without delete sharing.
    kept = [] if os.name == "posix" else [f".{path.name}.dosi.lock"]
    assert sorted(p.name for p in path.parent.iterdir() if p.name.startswith(".")) == kept


def test_inventory_reads_historical_model_without_rewriting_disk(project):
    _, path, config = project
    before = path.read_bytes()
    result = inspect_osi_semantic_model_inventory(config)
    assert [item["semantic_model_name"] for item in result["models"]] == ["shop"]
    assert path.read_bytes() == before
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]


@pytest.fixture
def bound_historical_workspace(project):
    root, path, config = project
    targets = OsiSemanticModelTargetTools(config)
    before = path.read_bytes(), path.stat().st_mtime_ns
    inventory = targets.list_existing_osi_semantic_models()
    assert inventory.success == 1, inventory.error
    candidate = inventory.result["semantic_models"][0]
    bound = targets.bind_osi_semantic_model_target(semantic_model_file=candidate["semantic_model_file"])
    assert bound.success == 1, bound.error
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    tool = SemanticModelFilesystemTools(
        root_path=str(root),
        current_node="semantic_modeling",
        osi_target_state=targets.target_state,
        mutation_callback=targets.target_state.record_selected_write,
    )
    return tool, path, before


@pytest.mark.parametrize("operation", ["read", "grep"])
def test_bound_legacy_read_preserves_revision_for_metric_deletion(bound_historical_workspace, operation):
    tool, path, before = bound_historical_workspace

    result = tool.read_file(str(path)) if operation == "read" else tool.grep("name: shop", str(path.parent))

    assert result.success == 1, result.error
    assert "name: shop" in str(result.result)
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    tool.workspace.target_state.require_selected_revision(path)
    deleted = SemanticModelEditingTools(tool.workspace).delete_osi_metrics(str(path), ["revenue"])
    assert deleted.success == 1, deleted.error
    assert deleted.result["deleted"] == ["revenue"]


@pytest.mark.parametrize(
    ("old_string", "new_string", "error"),
    [
        ("source: missing", "source: orders", "old_string not found"),
        ("SUM(orders.amount)", "ROW_NUMBER() OVER (ORDER BY orders.amount)", "window_in_metric"),
        ("name: shop", "name: other_shop", "The selected semantic model name must remain 'shop'"),
    ],
    ids=["missing-text", "invalid-metric", "changed-name"],
)
def test_rejected_raw_edit_preserves_bound_legacy_file(bound_historical_workspace, old_string, new_string, error):
    tool, path, before = bound_historical_workspace

    result = tool.edit_file(str(path), old_string, new_string)

    assert result.success == 0
    assert error in result.error
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    tool.workspace.target_state.require_selected_revision(path)


def test_valid_raw_edit_upgrades_bound_legacy_file_and_rolls_back(bound_historical_workspace):
    tool, path, (original_content, _) = bound_historical_workspace
    state = tool.workspace.target_state

    result = tool.edit_file(str(path), "source: orders", "source: sales_orders")

    assert result.success == 1, result.error
    edited = yaml.safe_load(path.read_bytes())
    assert (edited["version"], edited["name"], edited["datasets"][0]["source"]) == (
        "0.3.0.dev0",
        "shop",
        "sales_orders",
    )
    assert state.artifact_snapshot_content == original_content
    assert state.touched_metric_names == []
    state.require_selected_revision(path)
    assert tool.workspace.rollback_failed_authoring() is True
    assert path.read_bytes() == original_content
    state.require_selected_revision(path)


@pytest.mark.parametrize("project", ["\r\n"], indirect=True, ids=["crlf"])
def test_edit_file_matches_multiline_text_read_from_bound_crlf_model(bound_historical_workspace):
    tool, path, (original_content, _) = bound_historical_workspace
    read = tool.read_file(str(path))
    assert read.success == 1, read.error
    assert "\r\n" in original_content.decode("utf-8")
    assert read.result == original_content.decode("utf-8").replace("\r\n", "\n")

    result = tool.edit_file(str(path), read.result, read.result.replace("source: orders", "source: sales_orders"))

    assert result.success == 1, result.error
    assert yaml.safe_load(path.read_bytes())["datasets"][0]["source"] == "sales_orders"
    assert tool.workspace.target_state.artifact_snapshot_content == original_content
    assert tool.workspace.rollback_failed_authoring() is True
    assert path.read_bytes() == original_content
    tool.workspace.target_state.require_selected_revision(path)


@pytest.mark.parametrize("operation", ["upsert", "delete"])
def test_rejected_dataset_change_preserves_bound_legacy_file(bound_historical_workspace, operation):
    tool, path, before = bound_historical_workspace
    workspace = tool.workspace
    editor = SemanticModelEditingTools(workspace)

    if operation == "upsert":
        result = editor.upsert_osi_datasets(
            str(path),
            [{"name": "orders", "source": "orders", "fields": []}],
        )
    else:
        result = editor.delete_osi_datasets(str(path), ["orders"])

    assert result.success == 0
    assert result.result["written"] is False
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    workspace.target_state.require_selected_revision(path)


@pytest.mark.parametrize("operation", ["delete_metric", "ensure_uids"])
def test_metric_mutation_uses_bound_legacy_file_revision(bound_historical_workspace, operation):
    tool, path, before = bound_historical_workspace
    workspace = tool.workspace

    if operation == "delete_metric":
        result = SemanticModelEditingTools(workspace).delete_osi_metrics(str(path), ["revenue"])
        assert result.success == 1, result.error
        assert result.result["deleted"] == ["revenue"]
        assert yaml.safe_load(path.read_bytes())["metrics"] == []
    else:
        assert workspace.ensure_metric_uids(str(path)) == {"revenue": "tz4a98xxat96iws9zmbrgj3a"}
        assert yaml.safe_load(path.read_bytes())["metrics"][0]["name"] == "revenue"

    assert yaml.safe_load(path.read_bytes())["version"] == "0.3.0.dev0"
    workspace.target_state.require_selected_revision(path)
    assert workspace.rollback_failed_authoring() is True
    assert path.read_bytes() == before[0]


def test_engine_reuse_and_external_historical_replacement(project):
    _, path, _ = project
    first = file_engine(path)
    current, modified = path.read_bytes(), path.stat().st_mtime_ns
    assert file_engine(path) is first
    assert (path.read_bytes(), path.stat().st_mtime_ns) == (current, modified)
    replacement = path.with_suffix(".tmp")
    replacement.write_text(historical_model().replace("name: revenue", "name: gross_revenue"))
    replacement.replace(path)
    second = file_engine(path)
    assert second is not first
    assert [metric["name"] for metric in second.metrics()] == ["gross_revenue"]
    assert yaml.safe_load(path.read_text())["metrics"][0]["name"] == "gross_revenue"


@pytest.mark.parametrize("failure", ["read", "io", "internal", "invalid_model"])
def test_file_engine_retries_only_transient_failures(tmp_path, fake_binding, monkeypatch, failure):
    path = tmp_path / "shop.yml"
    path.write_text("version: 0.3.0.dev0\nname: shop\ndatasets: []\n")
    attempts = []
    engine = object()

    def build(**kwargs):
        attempts.append(kwargs["model_text"])
        if len(attempts) == 1 and failure != "read":
            raise fake_binding.ModelError("load failed", code=failure)
        return engine

    reads = []

    def read_model(_path):
        reads.append(_path)
        if len(reads) == 1 and failure == "read":
            raise OSError("temporary read failure")
        return load_document_source(_path)

    monkeypatch.setattr(fake_binding, "Engine", build)
    monkeypatch.setattr("datus.tools.semantic_tools.dosi.engine.load_document_source", read_model)
    with pytest.raises(SemanticCoreException, match="failed|temporary read failure"):
        file_engine(path)
    if failure == "invalid_model":
        with pytest.raises(SemanticCoreException, match="load failed"):
            file_engine(path)
        assert len(reads) == len(attempts) == 1
    else:
        assert file_engine(path) is engine
        assert len(reads) == 2
        assert len(attempts) == (1 if failure == "read" else 2)


def test_broken_file_does_not_hide_healthy_catalog_and_remains_repairable(project):
    _, path, _ = project
    bad = path.with_name("broken.yml")
    bad.write_text(
        historical_model().replace("name: shop", "name: broken").replace("SUM(orders.amount)", "SUM(orders.missing)")
    )
    runtime = DosiRuntime(DosiConfig(semantic_models_path=str(path.parent)))
    # Dosi loads a model whose metric does not compile without that metric
    # (Ossie 0.3): the healthy catalog stays whole, and validation names it.
    assert runtime.initialize() == {}
    assert yaml.safe_load(bad.read_text())["name"] == "broken"
    import dosi_engine

    validated = dosi_engine.validate(bad.read_text(), mode="datus")
    assert not validated["valid"]
    assert any("missing" in issue["message"] for issue in validated["compile_errors"])
    bad.write_text(MODEL.replace("name: shop", "name: repaired").replace("name: revenue", "name: other_revenue"))
    assert runtime.initialize() == {}
    assert len(runtime.list_semantic_models()) == 2


def test_author_rejects_concurrent_edits(project):
    _, path, _ = project

    def concurrent_edit(document):
        path.write_text(path.read_text() + "description: Another writer\n")

    author = MetricAuthor(str(path), validate_document=concurrent_edit)
    with pytest.raises(MetricAuthoringError, match="changed during editing"):
        author.delete("revenue")
    document = yaml.safe_load(path.read_text())
    assert document["description"] == "Another writer"
    assert document["metrics"][0]["name"] == "revenue"


def test_file_context_uses_target_datasource_without_mutating_request(project):
    root, _, config = project
    seen = []
    config.runtime_db_context = lambda: {"datasource": "warehouse", "database": "active_db"}
    config.current_db_config = lambda datasource: seen.append(datasource)
    result = _file_config(root / "subject/semantic_models/other/model.yml", config)
    assert result.datasource == "other"
    assert seen == ["other"]
    assert config.current_datasource == "warehouse"
    assert config.runtime_db_context()["database"] == "active_db"


@pytest.mark.asyncio
async def test_catalog_reloads_atomic_replacement_with_preserved_size_and_mtime(project):
    _, path, _ = project
    runtime = DosiRuntime(DosiConfig(semantic_models_path=str(path.parent)))
    assert [metric.name for metric in await runtime.list_metrics()] == ["revenue"]
    snapshot = path.stat()
    replacement = path.with_suffix(".tmp")
    replacement.write_text(path.read_text().replace("name: revenue", "name: income_"))
    os.utime(replacement, ns=(snapshot.st_atime_ns, snapshot.st_mtime_ns))
    replacement.replace(path)
    assert (path.stat().st_size, path.stat().st_mtime_ns) == (snapshot.st_size, snapshot.st_mtime_ns)
    assert [metric.name for metric in await runtime.list_metrics()] == ["income_"]
