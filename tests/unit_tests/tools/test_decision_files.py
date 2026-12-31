"""Decision tools read, save, validate and run project files without a server."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from types import SimpleNamespace

import pytest

from datus.configuration.agent_config import AgentConfig
from datus.schemas.decision import Evaluation, Preview
from datus.tools import decision_files as files
from datus.tools.func_tool.decision_authoring_tools import DecisionAuthoringTools
from datus.tools.semantic_tools.dosi import decision


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "files"
    model = root / "subject/semantic_models/retail/items.yml"
    model.parent.mkdir(parents=True)
    model.write_text("""version: "0.3.0.dev0"
name: inventory
datasets:
  - name: items
    source: items
    primary_key: [id]
    fields:
      - {name: id, expression: {sql: id}}
      - {name: qty, expression: {sql: qty}}
metrics:
  - name: quantity
    expression: {sql: SUM(items.qty)}
""")
    db = tmp_path / "stock.sqlite"
    with sqlite3.connect(db) as connection:
        connection.executescript(
            "CREATE TABLE items(id INTEGER PRIMARY KEY, qty INTEGER); INSERT INTO items VALUES (1, 3), (2, 20);"
        )
    config = AgentConfig(
        nodes={},
        home=str(tmp_path),
        project_root=str(root),
        project_name="inventory",
        services={
            "datasources": {"retail": {"type": "sqlite", "uri": str(db), "datasource_id": "data-id", "default": True}}
        },
    )
    config.current_datasource = "retail"
    return files.DecisionFiles(config)


def create(store):
    tools = DecisionAuthoringTools(store)
    draft = tools.start_new_decision("stock", "Stock", "Sample availability").result
    assert tools.read_decision("stock").result["fileDigest"] == draft["fileDigest"]
    saved = tools.save_decision(
        "stock",
        "decision stock for items\n  param floor = 10 range 0..100\n  OK\n",
        "subject/semantic_models/retail/items.yml",
        {"names": {"OK": "Available"}, "parameters": {"floor": {"label": "Minimum Quantity"}}, "rules": {}},
        draft["fileDigest"],
    )
    assert saved.success == 1, saved.error
    return saved.result


@pytest.mark.parametrize(
    ("language", "locale", "label"),
    [(None, "en", "Review"), ("en", "en", "Review"), ("zh", "zh-CN", "建议评估"), ("ja", "ja", "確認")],
)
def test_save_uses_request_locale_and_reports_conflicts(store, language, locale, label):
    tools = DecisionAuthoringTools(store, language)
    draft = tools.start_new_decision("reorder", "Stock", "Review inventory").result
    args = (
        "reorder",
        "decision reorder for items\n  REVIEW",
        "subject/semantic_models/retail/items.yml",
        {"names": {"REVIEW": label}, "parameters": {}, "rules": {}},
        draft["fileDigest"],
    )
    saved = tools.save_decision(*args)
    assert saved.success == 1, saved.error
    assert saved.result["defaultLocale"] == locale
    assert saved.result["labelsByLocale"] == {locale: {"names": {"REVIEW": label}, "parameters": {}, "rules": {}}}
    conflict = tools.save_decision(*args)
    assert conflict.success == 0
    assert "files changed" in conflict.error
    assert store.read_files("reorder")["fileDigest"] == saved.result["fileDigest"]


def test_decision_manifest_tracks_saved_model_and_times(store, monkeypatch):
    times = iter(["2026-11-19T10:21:03Z", "2026-11-19T10:22:40Z", "2026-11-20T01:00:00Z"])
    monkeypatch.setattr(files, "utc_now_iso", lambda: next(times))
    draft = store.create(slug="stock", name="Stock", description="Inventory")
    manifest = store.root / "decisions/stock/manifest.json"
    initial = json.loads(manifest.read_text())
    assert initial["created_at"] == "2026-11-19T10:21:03Z"
    assert initial["updated_at"] is None and initial["datasource_ids"] == []
    assert initial["models"] == [] and "modelPath" not in initial

    tools = DecisionAuthoringTools(store)
    code = "decision stock for items\n  OK\n"
    path = "subject/semantic_models/retail/items.yml"
    saved = tools.save_decision(
        "stock", code, path, {"names": {"OK": "Available"}, "parameters": {}, "rules": {}}, draft["fileDigest"]
    ).result
    assert json.loads(manifest.read_text()) == {
        **initial,
        "updated_at": "2026-11-19T10:22:40Z",
        "datasource_ids": ["data-id"],
        "models": [{"datasource_id": "data-id", "path": path}],
    }
    other = "subject/semantic_models/retail/other.yaml"
    (store.root / other).write_text((store.root / path).read_text().replace("primary_key: [id]", "primary_key: [qty]"))
    assert tools.save_decision("stock", code, other, saved["labels"], saved["fileDigest"]).success == 1
    assert json.loads(manifest.read_text()) == {
        **initial,
        "updated_at": "2026-11-20T01:00:00Z",
        "datasource_ids": ["data-id"],
        "models": [{"datasource_id": "data-id", "path": other}],
    }
    assert decision.detail(store, "stock")["subjectKeys"] == ["qty"]


def test_file_contract_and_concurrent_edits(store):
    saved = create(store)
    assert saved["tree"] == {"id": "always", "outcome": {"name": "OK", "args": {}}}
    assert saved["name"] == "Stock" and saved["decisionName"] == "stock"
    assert saved["defaultLocale"] == "en"
    assert saved["labels"] == saved["labelsByLocale"]["en"]
    assert saved["labelsByLocale"] == {
        "en": {"names": {"OK": "Available"}, "parameters": {"floor": {"label": "Minimum Quantity"}}, "rules": {}}
    }
    assert set(p.name for p in (store.root / "decisions/stock").iterdir()) == set(files.FILES)
    tools = DecisionAuthoringTools(store)
    assert not tools.start_new_decision("stock", "Other", "Other").success

    def update(name):
        return tools.save_decision(
            "stock", saved["code"], saved["models"][0]["path"], saved["labels"], saved["fileDigest"], name=name
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(result.success for result in pool.map(update, ["First", "Second"])) == [0, 1]
    assert store.read_files("stock")["name"] in {"First", "Second"}


def test_failed_save_and_external_model_preserve_definition(store):
    saved = create(store)
    with pytest.raises(ValueError, match="model_path.*YAML"):
        store.read_model("items")
    outside = store.root.parent / "elsewhere.yml"
    outside.write_text("outside")
    (store.root / "subject/semantic_models/retail/link.yml").symlink_to(outside)
    for code, model in [
        ("decision stock for items\n  if quantity() > then OK", saved["models"][0]["path"]),
        ("decision stock for items\n  if missing_metric() > 0 then OK\n  else LOW", saved["models"][0]["path"]),
        ('use python "program.py"', saved["models"][0]["path"]),
        (saved["code"], "subject/semantic_models/retail/link.yml"),
    ]:
        result = DecisionAuthoringTools(store).save_decision("stock", code, model, {}, saved["fileDigest"])
        assert not result.success
        assert store.read_files("stock")["fileDigest"] == saved["fileDigest"]


def test_decision_detail_resolves_expression_and_column_key_types(store):
    model = store.root / "subject/semantic_models/retail/items.yml"
    model.write_text(
        model.read_text()
        .replace("primary_key: [id]", "primary_key: [text_id, id, computed]")
        .replace(
            "      - {name: id, expression: {sql: id}}",
            '      - {name: text_id, expression: {sql: "CAST(id AS TEXT)"}}\n'
            "      - {name: id, expression: {sql: id}}\n"
            '      - {name: computed, expression: {sql: "NULLIF(qty, 0)"}}',
        )
    )
    create(store)
    catalog_free = decision.detail(store, "stock")
    assert catalog_free["subjectKeyTypes"] == {"text_id": "string", "id": "unknown", "computed": "unknown"}

    detail = decision.detail(store, "stock", resolve_catalog_types=True)
    assert detail["subjectKeys"] == ["text_id", "id", "computed"]
    assert detail["subjectKeyTypes"] == {"text_id": "string", "id": "integer", "computed": "unknown"}
    assert "_subjectKeyCatalog" not in detail
    assert decision.detail(store, "stock")["subjectKeyTypes"]["id"] == "unknown"


def test_manual_labels_cannot_override_project_binding(store):
    saved = create(store)
    labels = store.root / "decisions/stock/labels.json"
    labels.write_text(
        '{"defaultLocale":"en","labelsByLocale":{"en":{"names": {"OK":"Available"}, "parameters": {}, "rules": {}}},"slug":"other","models":[{"datasource_id":"other","path":"other.yml"}]}'
    )
    read = store.read_files("stock")
    assert read["slug"] == "stock" and read["models"] == saved["models"]
    labels.write_text('{"defaultLocale":"en","labelsByLocale":{"en":{"OK":[]}}}')
    with pytest.raises(ValueError, match="labels"):
        decision.detail(store, "stock")


def test_preview_binds_request_policy_to_the_decision_datasource(store, monkeypatch):
    create(store)
    detail = decision.detail(store, "stock")
    context = {"row_filter": {"access_mode": "scoped"}}
    bound = object()
    calls = []

    def protects(self, policy_context, *, datasource):
        assert datasource == "retail" and policy_context is context
        return True

    def bind(semantic):
        assert semantic._runtime_db_context() == {"datasource": "retail"}
        assert semantic._policy_context_provider() is context
        return bound

    def decide(request, *, connection, timeout_secs, policy, policy_required):
        assert request["keys"] == {"id": [1, 2]}
        assert connection == "retail" and policy is bound and policy_required is True
        calls.append(request)
        return {"total": 1, "counts": [], "subjects": [{"key": {"id": 1}, "outcome": "OK"}]}

    def engine_handle(profile):
        assert profile.datasource == "retail"
        return SimpleNamespace(profile_name=profile.datasource, get=lambda: SimpleNamespace(decide=decide))

    monkeypatch.setattr(AgentConfig, "runtime_db_context", lambda self: {"datasource": "other", "catalog": "other"})
    monkeypatch.setattr(decision.PolicyRuntime, "protects_raw_reads", protects)
    monkeypatch.setattr(decision.SemanticTools, "_bind_dosi_read", bind)
    monkeypatch.setattr(decision, "EngineHandle", engine_handle)
    sample = Preview(digest=detail["previewDigest"], as_of="2026-12-01", keys={"id": [1, 2]})
    assert decision.preview(store, "stock", sample, context)["subjects"][0]["key"] == {"id": 1}

    monkeypatch.setattr(decision.SemanticTools, "_bind_dosi_read", lambda self: None)
    with pytest.raises(ValueError, match="required read policy"):
        decision.preview(store, "stock", sample, context)
    assert len(calls) == 1


def test_decision_impersonation_refuses_greenplum_before_building_profile(store, monkeypatch):
    from datus.tools.db_impersonation import db_impersonation_scope
    from datus.utils.exceptions import DatusException, ErrorCode

    create(store)
    detail = decision.detail(store, "stock")
    store.config.services.datasources["retail"].type = "greenplum"
    profiles = []
    make_profile = decision.SemanticTools.runtime_connection_config

    def record_profile(semantic):
        profiles.append(True)
        return make_profile(semantic)

    monkeypatch.setattr(decision.SemanticTools, "runtime_connection_config", record_profile)
    payload = {
        "version": 1,
        "datasources": {
            "data-id": {
                "datasourceId": "data-id",
                "datasourceName": "retail",
                "dialect": "postgres",
                "status": "resolved",
                "mode": "role",
                "target": "analyst",
            }
        },
    }
    sample = Preview(digest=detail["previewDigest"], as_of="2026-12-01", keys={"id": [1]})
    with db_impersonation_scope(payload), pytest.raises(DatusException, match="unsupported") as error:
        decision.preview(store, "stock", sample, {})
    assert error.value.code == ErrorCode.DB_PERMISSION_DENIED
    assert profiles == []


def test_installed_engine_project_decision(store):
    relative = "subject/semantic_models/retail/items.yml"
    tools = DecisionAuthoringTools(store)
    draft = tools.start_new_decision("stock", "Stock", "Review low stock").result
    code = "decision stock for items\n  param floor = 10\n  if quantity() < floor then LOW\n  else OK\n  expect LOW.share <= 0.5\n"
    saved = tools.save_decision(
        "stock",
        code,
        relative,
        {
            "names": {"LOW": "Reorder", "OK": "Available"},
            "parameters": {"floor": {"label": "Stock", "comparison": "lt"}},
            "rules": {"1": "Stock below {floor}"},
        },
        draft["fileDigest"],
    )
    assert saved.success == 1, saved.error
    detail = decision.detail(store, "stock")
    sample = Preview(digest=detail["previewDigest"], as_of="2026-12-01", keys={"id": [1, 2]})
    result = decision.preview(store, "stock", sample, {})
    assert {row["outcome"]: row["count"] for row in result["counts"]} == {"LOW": 1, "OK": 1}
    assert {r["key"]["id"]: r["outcome"] for r in result["subjects"]} == {1: "LOW", 2: "OK"}
    sample.params["floor"] = 25
    changed = decision.preview(store, "stock", sample, {})
    assert {r["outcome"]: (r["count"], r["share"]) for r in changed["counts"]} == {"LOW": (2, 1.0), "OK": (0, 0.0)}
    assert store.read_files("stock")["code"] == code


def test_preview_reuses_only_matching_plans(store, monkeypatch):
    create(store)
    calls = []
    describe = decision.describe

    def track(self, code, model, as_of, *, source_name):
        calls.append(as_of)
        return describe(self, code, model, as_of, source_name=source_name)

    monkeypatch.setattr(decision, "describe", track)
    detail = decision.detail(store, "stock")
    sample = Preview(digest=detail["previewDigest"], as_of=date.today(), keys={"id": [1]})
    decision.preview(store, "stock", sample, {})
    sample.keys = {"id": [2]}
    assert decision.preview(files.DecisionFiles(store.config), "stock", sample, {})["subjects"][0]["key"] == {"id": 2}
    assert len(calls) == 1
    with monkeypatch.context() as denied:
        denied.setattr(decision.PolicyRuntime, "protects_raw_reads", lambda *args, **kwargs: True)
        with pytest.raises(ValueError, match="policy"):
            decision.preview(store, "stock", sample, {})
    sample.as_of = date(2001, 1, 1)
    decision.preview(store, "stock", sample, {})
    assert len(calls) == 2
    with (store.root / detail["models"][0]["path"]).open("a") as model:
        model.write("# changed\n")
    with pytest.raises(files.DecisionConflict):
        decision.preview(store, "stock", sample, {})
    assert len(calls) == 3


def test_preview_preserves_wide_integer_key(store):
    create(store)
    with sqlite3.connect(store.root.parent / "stock.sqlite") as connection:
        connection.execute("INSERT INTO items VALUES (9007199254740993, 5)")
    detail = decision.detail(store, "stock")
    sample = Preview(digest=detail["previewDigest"], as_of="2026-12-01", keys={"id": ["9007199254740993"]})
    assert decision.preview(store, "stock", sample, {})["subjects"][0]["key"] == {"id": "9007199254740993"}


def test_snapshot_recovers_interrupted_commit(store):
    saved = create(store)
    journal = store.root / ".datus/decision-stock.txn"
    files_before = store.snapshot_files("stock")
    journal.write_text(json.dumps({name: data.decode() for name, data in files_before.items()}))
    (store.root / saved["path"]).unlink()
    assert store.snapshot_files("stock") == files_before
    assert not journal.exists()
    assert store.read_files("stock")["fileDigest"] == saved["fileDigest"]


def test_evaluate_validates_sample_against_saved_definition(store):
    create(store)
    sample = Evaluation(as_of="2026-11-19", keys={"id": [1]})
    assert decision.evaluate(store, "stock", sample, {})["subjects"][0]["outcome"] == "OK"
    for params in ({"floor": False}, {"floor": 101}, {"unknown": 1}):
        with pytest.raises(ValueError, match="parameter|range"):
            decision.evaluate(store, "stock", sample.model_copy(update={"params": params}), {})
    for keys in ({"other": 1}, {"id": []}, {"id": list(range(101))}):
        with pytest.raises(ValueError, match="keys|key fields"):
            decision.evaluate(store, "stock", sample.model_copy(update={"keys": keys}), {})


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"names": {"LOW": "Reorder"}}, "OK"),
        ({"rules": {"2": "Below target"}}, "ordered condition IDs"),
        ({"rules": {"1": "Below {missing}"}}, "placeholder"),
        ({"rules": {"1": "Below {limit}", "else": "At least {missing}"}}, "placeholder"),
        ({"rules": {"1": "Stock at most {limit}"}}, "strict wording"),
        ({"rules": {"1": "库存为 {limit} 以下"}}, "strict wording"),
        (
            {"rules": {"1": "增加 {limit} 以上"}, "parameters": {"limit": {"label": "增幅", "comparison": "gt"}}},
            "strict wording",
        ),
        ({"parameters": {}}, "labels.parameters"),
        ({"parameters": {"limit": {"label": "Amount", "format": "percent", "unit": "%"}}}, "unit"),
        ({"parameters": {"limit": {"label": "Amount", "comparison": "<"}}}, "comparison"),
    ],
)
def test_invalid_presentation_does_not_write(store, change, expected):
    tools = DecisionAuthoringTools(store)
    draft = tools.start_new_decision("stock", "Stock", "Check").result
    labels = {
        "names": {"LOW": "Reorder", "OK": "Stock available"},
        "rules": {"1": "Stock below {limit}"},
        "parameters": {"limit": {"label": "Stock", "comparison": "lt"}},
        **change,
    }
    code = "decision stock for items\n  param limit = 10\n  if quantity() < limit then LOW\n  else OK\n"
    result = tools.save_decision("stock", code, "subject/semantic_models/retail/items.yml", labels, draft["fileDigest"])
    assert not result.success
    assert expected in result.error
    assert store.read_files("stock")["fileDigest"] == draft["fileDigest"]


def test_fresh_session_revises_decision_by_display_name(store):
    initial = create(store)
    tools = DecisionAuthoringTools(store)
    current = tools.read_decision(decision_name="Stock").result
    assert current["slug"] == "stock"
    assert current["fileDigest"] == initial["fileDigest"]
    code = "decision stock for items\n  param floor = 20\n  if quantity() < floor then LOW\n  else OK\n"
    labels = {
        "names": {**initial["labels"]["names"], "LOW": "Reorder"},
        "parameters": {"floor": {"label": "Minimum Quantity", "comparison": "lt"}},
        "rules": {"1": "Fewer than {floor} units remain.", "else": "At least {floor} units remain."},
    }
    args = (current["slug"], code, current["models"][0]["path"], labels, current["fileDigest"])
    missing = tools.save_decision(*args)
    assert not missing.success and "description" in missing.error
    assert store.read_files("stock") == current

    description = "Flag items to reorder when stock falls below the minimum."
    revised = tools.save_decision(*args, description=description)
    assert revised.success == 1, revised.error
    saved = store.read_files("stock")
    assert saved["code"] == code
    assert saved["description"] == description
    assert saved["labelsByLocale"] == {"en": labels}
    assert saved["fileDigest"] != initial["fileDigest"]
    for field in ("slug", "name", "created_at", "models", "datasource_ids"):
        assert saved[field] == current[field]
    assert not tools.save_decision(*args, description="Stale edit").success
    assert store.read_files("stock") == saved


def test_resolve_title_requires_one_visible_match(store):
    tools = DecisionAuthoringTools(store)
    tools.start_new_decision("sales", "商品推广", "Retail")
    tools.start_new_decision("others", "商品推广", "Online")
    assert not tools.read_decision(decision_name="推广").success
    assert not tools.read_decision("sales", "商品推广").success
    ambiguous = tools.read_decision(decision_name="商品推广")
    assert not ambiguous.success
    assert "Retail" in ambiguous.error and "Online" in ambiguous.error
    store.scope = SimpleNamespace(allows_file=lambda p: p.parent.name == "sales")
    resolved = tools.read_decision(decision_name="商品推广")
    assert resolved.success and resolved.result["slug"] == "sales"
    store.scope = SimpleNamespace(allows_file=lambda p: False)
    assert not tools.read_decision(decision_name="商品推广").success


def test_title_lookup_recovers_interrupted_rename_before_resolving_duplicates(store):
    initial = create(store)
    manifest = store.root / "decisions/stock/manifest.json"
    journal = store.root / ".datus/decision-stock.txn"
    pending = {**json.loads(manifest.read_text()), "name": "Replenishment"}
    journal.write_text(json.dumps({"manifest.json": json.dumps(pending)}))
    store.create(slug="other", name="Replenishment", description="Other products")

    tools = DecisionAuthoringTools(store)
    result = tools.read_decision(decision_name="Replenishment")
    assert result.success == 0
    assert "Multiple decisions" in result.error
    assert not journal.exists()
    assert store.read_files(initial["slug"])["name"] == "Replenishment"
    assert tools.read_decision(decision_name="Stock").success == 0


def test_validated_labels_match_saved_files_and_manual_reads(store):
    saved = create(store)
    padded = {"names": {" OK ": " Available "}, "parameters": {" floor ": {"label": " Minimum Quantity "}}, "rules": {}}
    tools = DecisionAuthoringTools(store)
    revised = tools.save_decision("stock", saved["code"], saved["models"][0]["path"], padded, saved["fileDigest"])
    assert revised.success == 1, revised.error
    assert revised.result["labels"] == saved["labels"]
    path = store.root / "decisions/stock/labels.json"
    assert json.loads(path.read_text())["labelsByLocale"]["en"] == saved["labels"]
    path.write_text(json.dumps({"defaultLocale": "en", "labelsByLocale": {"en": padded}}))
    assert store.read_files("stock")["labelsByLocale"]["en"] == saved["labels"]


def test_decision_metric_scope_uses_the_bound_snapshot(store):
    from contextlib import nullcontext

    from datus.schemas.agent_models import ScopedContext
    from datus.storage.metric.store import MetricRAG

    path = store.root / "subject/semantic_models/retail/items.yml"
    model = path.read_bytes()
    path.write_bytes(model.replace(b"name: quantity", b"name: other"))
    scope = ScopedContext(metrics="Inventory")
    store.scope = SimpleNamespace(name="analyst", effective=scope, activate=nullcontext)
    store.config.agentic_nodes["analyst"] = {"scoped_context": scope.model_dump()}
    MetricRAG(store.config).upsert_batch(
        [
            {
                "name": "quantity",
                "subject_path": ["Inventory"],
                "semantic_model_name": "inventory",
                "description": "Quantity on hand",
                "yaml_path": str(path),
            }
        ]
    )
    code = "decision stock for items\n  if quantity() < 10 then LOW\n  else OK\n"
    view = decision.describe(store, code, model, "2026-01-01", source_name="retail")
    assert view["decisionName"] == "stock"
    scope.metrics = "Returns"
    store.config.agentic_nodes["analyst"] = {"scoped_context": scope.model_dump()}
    with pytest.raises(ValueError, match="metric scope"):
        decision.describe(store, code, model, "2026-01-01", source_name="retail")
