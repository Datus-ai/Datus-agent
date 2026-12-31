"""Tests for datus.api.services.database_service — datasource management."""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import chain, repeat
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, NoReturn
from unittest.mock import MagicMock, patch

import pytest
import yaml

from datus.api.models.base_models import Result
from datus.api.models.database_models import ListDatabasesInput
from datus.api.models.table_models import (
    SaveSemanticModelInput,
    ValidateSemanticModelData,
    ValidateSemanticModelInput,
)
from datus.api.services import database_service
from datus.api.services.database_service import DatasourceService
from datus.storage.semantic_model.artifact_file import artifact_revision, semantic_artifact_lock
from datus.tools.db_tools.db_manager import DBManager
from datus.tools.func_tool.osi_target_tools import OsiSemanticModelTargetState
from datus.tools.func_tool.semantic_model_editing_tools import SemanticModelEditingTools
from datus.tools.func_tool.semantic_model_filesystem_tools import SemanticModelFilesystemTools


def _service(*, models_root: Path | None = None) -> DatasourceService:
    svc = DatasourceService.__new__(DatasourceService)
    svc.agent_config = SimpleNamespace(
        home="/datus-home",
        current_datasource="warehouse",
        datasource_configs={"warehouse": SimpleNamespace()},
        path_manager=SimpleNamespace(semantic_models_dir=models_root),
    )
    return svc


def _write_model(
    models_root: Path,
    content: str,
    *,
    datasource: str = "warehouse",
    name: str = "orders.yml",
) -> tuple[Path, str]:
    """Create one artifact and return ``(absolute path, API selector)``."""

    target = models_root / datasource / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    return target, f"subject/semantic_models/{datasource}/{name}"


def _osi_yaml(*, metric_name: str = "") -> str:
    metrics = f"\nmetrics:\n  - name: {metric_name}" if metric_name else "\nmetrics: []"
    return f"version: 0.3.0.dev0\nname: orders\ndatasets:\n  - name: orders\n    source: orders{metrics}\n"


def _flat_osi_yaml(*, metric_name: str = "") -> str:
    model = {
        "version": "0.3.0.dev0",
        "name": "orders",
        "datasets": [
            {
                "name": "orders",
                "source": "main.orders",
                "fields": [
                    {
                        "name": "id",
                        "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "id"}]},
                    }
                ],
            }
        ],
    }
    if metric_name:
        model["metrics"] = [
            {
                "name": metric_name,
                "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "COUNT(orders.id)"}]},
            }
        ]
    return yaml.safe_dump(model, sort_keys=False)


class TestFlatSemanticModelApi:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("metric_name", ["", "order_count"])
    async def test_validate_flat_model_with_native_dosi(self, tmp_path, metric_name):
        """A document accepted by Dosi must not be rejected for lacking a wrapper."""
        svc = _service(models_root=tmp_path)
        content = _flat_osi_yaml(metric_name=metric_name)
        target, selector = _write_model(tmp_path, content)

        result = await svc.validate_semantic_model(
            ValidateSemanticModelInput(semantic_model_file=selector, semantic_model_name="orders", yaml=content)
        )

        assert result.success is True
        assert result.data == ValidateSemanticModelData(valid=True, invalid_message=None)
        assert target.read_text() == content

    @pytest.mark.asyncio
    @pytest.mark.parametrize("metric_name", ["", "order_count"])
    async def test_save_flat_model_preserves_format_and_validation_scope(self, tmp_path, metric_name):
        svc = _service(models_root=tmp_path)
        original = _flat_osi_yaml()
        target, selector = _write_model(tmp_path, original)
        content = _flat_osi_yaml(metric_name=metric_name) + "description: Updated model\n"
        svc._full_osi_validation = MagicMock(return_value=(True, {"valid": True, "issues": []}, ""))

        with patch("datus.tools.func_tool.generation_tools.GenerationTools") as tools_cls:
            tools_cls.return_value.sync_osi_to_db.return_value = {"success": True}
            result = await svc.save_semantic_model(
                SaveSemanticModelInput(
                    semantic_model_file=selector,
                    semantic_model_name="orders",
                    yaml=content,
                    expected_revision=artifact_revision(original.encode()),
                )
            )

        assert result.success is True
        assert result.data.status == "synced"
        assert result.data.semantic_model_name == "orders"
        assert result.data.revision == artifact_revision(content.encode())
        assert target.read_text() == content
        svc._full_osi_validation.assert_called_once_with(
            svc.agent_config, semantic_model_name="orders", has_metrics=bool(metric_name)
        )
        tools_cls.return_value.sync_osi_to_db.assert_called_once_with(
            str(target), include_semantic_objects=True, include_metrics=True
        )

    def test_get_flat_model_returns_declared_name_and_revision(self, tmp_path):
        svc = _service(models_root=tmp_path)
        content = _flat_osi_yaml()
        _, selector = _write_model(tmp_path, content)

        result = svc.get_semantic_model(selector)

        assert result.success is True
        assert result.data.semantic_model_name == "orders"
        assert result.data.yaml == content
        assert result.data.revision == artifact_revision(content.encode())

    @pytest.mark.asyncio
    async def test_save_flat_model_rejects_target_name_mismatch_without_writing(self, tmp_path):
        svc = _service(models_root=tmp_path)
        original = _flat_osi_yaml()
        target, selector = _write_model(tmp_path, original)

        result = await svc.save_semantic_model(
            SaveSemanticModelInput(
                semantic_model_file=selector,
                semantic_model_name="another_model",
                yaml=original + "description: Must not be written\n",
            )
        )

        assert result.success is False
        assert result.data.status == "validation_failed"
        assert result.data.yaml_saved is False
        assert "requested target is 'another_model'" in result.errorMessage
        assert target.read_text() == original

    @pytest.mark.asyncio
    async def test_validate_flat_model_preserves_native_validation_errors(self, tmp_path):
        svc = _service(models_root=tmp_path)
        _, selector = _write_model(tmp_path, _flat_osi_yaml())
        content = _flat_osi_yaml(metric_name="order_count").replace("COUNT(orders.id)", "COUNT(missing.id)")

        result = await svc.validate_semantic_model(
            ValidateSemanticModelInput(semantic_model_file=selector, yaml=content)
        )

        assert result.success is True
        assert result.data.valid is False
        assert "missing" in "; ".join(result.data.invalid_message)

    @pytest.mark.asyncio
    async def test_validate_flat_model_rejects_duplicate_keys_in_original_source(self, tmp_path):
        svc = _service(models_root=tmp_path)
        _, selector = _write_model(tmp_path, _flat_osi_yaml())
        content = _flat_osi_yaml() + "name: overwritten_name\n"

        result = await svc.validate_semantic_model(
            ValidateSemanticModelInput(semantic_model_file=selector, yaml=content)
        )

        assert result.success is True
        assert result.data.valid is False
        assert "duplicate" in "; ".join(result.data.invalid_message).lower()

    @pytest.mark.parametrize(
        "content",
        [
            "[]",
            "name: not_a_model",
            "name: \ndatasets: []\n",
            "- {name: first, datasets: []}\n- {name: second, datasets: []}",
            "datasets: []\n",
            "datasets: []",
            "datasets: [",
        ],
    )
    def test_candidate_identity_requires_one_named_model(self, content):
        name, has_metrics, error = DatasourceService._osi_candidate_identity(content)

        assert name is None
        assert has_metrics is False
        assert error


class TestDatasourceServiceInit:
    """Tests for DatasourceService initialization."""

    def test_init_with_real_config(self, real_agent_config):
        """DatasourceService initializes with real agent config."""
        svc = DatasourceService(agent_config=real_agent_config)
        assert isinstance(svc, DatasourceService)
        assert svc.current_db_connector.get_type() == "sqlite"

    def test_init_sets_current_db_name(self, real_agent_config):
        """Init resolves the current database name from the datasource."""
        svc = DatasourceService(agent_config=real_agent_config)
        assert svc.current_db_name == "california_schools"

    def test_init_sets_datasource(self, real_agent_config):
        """Init stores current_datasource from config."""
        svc = DatasourceService(agent_config=real_agent_config)
        assert svc.current_datasource == real_agent_config.current_datasource

    def test_db_manager_created(self, real_agent_config):
        """Init creates DBManager."""
        svc = DatasourceService(agent_config=real_agent_config)
        assert isinstance(svc.db_manager, DBManager)

    def test_init_without_datasource(self, real_agent_config):
        """Init tolerates a config with no datasource selected."""
        real_agent_config.current_datasource = ""

        svc = DatasourceService(agent_config=real_agent_config)

        assert svc.current_datasource == ""


class TestDatabaseServiceGetDatabaseType:
    """Tests for _get_database_type helper."""

    def test_known_database_returns_type(self, real_agent_config):
        """Known database returns its type string."""
        svc = DatasourceService(agent_config=real_agent_config)
        db_type, ds_id = svc._get_database_type("california_schools")
        assert db_type == "sqlite"

    def test_current_db_name_used_as_default(self, real_agent_config):
        """Without database_name arg, uses current_db_name."""
        svc = DatasourceService(agent_config=real_agent_config)
        db_type, ds_id = svc._get_database_type()
        assert db_type == "sqlite"
        assert ds_id == svc.current_db_name


class TestSemanticLayerServiceBranches:
    @pytest.mark.asyncio
    async def test_validate_semantic_model_with_dosi_validator(self, tmp_path):
        svc = _service(models_root=tmp_path)
        _yaml_file, selector = _write_model(tmp_path, _osi_yaml())
        svc._validate_dosi_semantic_yaml = MagicMock(return_value=(False, ["native Dosi validation failed"]))
        request = ValidateSemanticModelInput(
            semantic_model_file=selector,
            yaml=_osi_yaml(),
        )

        result = await svc.validate_semantic_model(request)

        assert result.success is True
        assert result.data == ValidateSemanticModelData(
            valid=False,
            invalid_message=["native Dosi validation failed"],
        )
        svc._validate_dosi_semantic_yaml.assert_called_once_with(request.yaml)

    @pytest.mark.asyncio
    async def test_validate_semantic_model_rejects_unknown_file(self, tmp_path):
        svc = _service(models_root=tmp_path)

        result = await svc.validate_semantic_model(
            ValidateSemanticModelInput(
                semantic_model_file="subject/semantic_models/warehouse/ghost.yml",
                yaml=_osi_yaml(),
            )
        )

        assert result.success is False
        assert result.errorCode == "INVALID_PARAMETERS"
        assert "not found" in result.errorMessage

    @pytest.mark.asyncio
    async def test_save_semantic_model_uses_osi_sync_tool(self, tmp_path):
        svc = _service(models_root=tmp_path)
        yaml_file, selector = _write_model(
            tmp_path,
            "version: 0.3.0.dev0\nname: orders\ndatasets: []\n",
        )
        svc._validate_dosi_semantic_yaml = MagicMock(return_value=(True, []))
        svc._full_osi_validation = MagicMock(return_value=(True, {"valid": True, "issues": []}, ""))
        request = SaveSemanticModelInput(
            semantic_model_file=selector,
            yaml=("version: 0.3.0.dev0\nname: orders\ndatasets:\n  - name: orders\n    source: orders\nmetrics: []\n"),
        )

        with patch("datus.tools.func_tool.generation_tools.GenerationTools") as tools_cls:
            tools_cls.return_value.sync_osi_to_db.return_value = {
                "success": True,
                "semantic_objects": 1,
                "metric_names": [],
            }
            result = await svc.save_semantic_model(request)

        assert result.success is True
        assert yaml_file.read_text(encoding="utf-8") == request.yaml
        assert result.data.status == "synced"
        assert result.data.revision == artifact_revision(request.yaml.encode())
        tools_cls.assert_called_once_with(agent_config=svc.agent_config)
        tools_cls.return_value.sync_osi_to_db.assert_called_once_with(
            str(yaml_file),
            include_semantic_objects=True,
            include_metrics=True,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("wrapped", [False, True])
    async def test_save_upgrades_old_submission_before_hashing(self, tmp_path, wrapped):
        service = _service(models_root=tmp_path)
        target, selector = _write_model(tmp_path, _flat_osi_yaml())
        old = yaml.safe_load(_flat_osi_yaml())
        del old["version"]
        old["datasets"][0]["custom_extensions"] = [{"vendor_name": "ACME", "data": '{"nested":{"k":2}}'}]
        document = {"version": "0.2.0.dev0", **({"semantic_model": [old]} if wrapped else old)}
        request = SaveSemanticModelInput(
            semantic_model_file=selector, yaml="# retain this comment\n" + yaml.safe_dump(document, sort_keys=False)
        )
        service._full_osi_validation = MagicMock(return_value=(True, {"valid": True, "issues": []}, ""))
        with patch("datus.tools.func_tool.generation_tools.GenerationTools") as tools:
            tools.return_value.sync_osi_to_db.return_value = {"success": True}
            result = await service.save_semantic_model(request)
        assert result.success is True, result.errorMessage
        saved = yaml.safe_load(target.read_bytes())
        assert saved["version"] == "0.3.0.dev0"
        assert saved["datasets"][0]["nonportable_extensions"] == [{"vendor_name": "ACME", "data": {"nested": {"k": 2}}}]
        assert "# retain this comment" in target.read_text()
        assert result.data.revision == artifact_revision(target.read_bytes())

    @pytest.mark.asyncio
    async def test_save_semantic_model_rejects_stale_revision(self, tmp_path):
        svc = _service(models_root=tmp_path)
        original = _osi_yaml()
        yaml_file, selector = _write_model(tmp_path, original)

        result = await svc.save_semantic_model(
            SaveSemanticModelInput(
                semantic_model_file=selector,
                yaml=_osi_yaml(metric_name="order_count"),
                expected_revision="sha256:stale",
            )
        )

        assert result.success is False
        assert result.errorCode == "SEMANTIC_MODEL_REVISION_CONFLICT"
        assert result.data.status == "conflict"
        assert result.data.revision == artifact_revision(original.encode())
        assert yaml_file.read_text() == original

    def test_api_save_serializes_against_agent_metric_mutation(self, tmp_path):
        svc = _service(models_root=tmp_path)
        original = _osi_yaml()
        updated = _osi_yaml(metric_name="api_metric")
        yaml_file, selector = _write_model(tmp_path, original)
        svc._validate_dosi_semantic_yaml = MagicMock(return_value=(True, []))

        validation_started = threading.Event()
        release_validation = threading.Event()

        def validate_live_candidate(*_args, **_kwargs):
            validation_started.set()
            assert release_validation.wait(timeout=5)
            return True, {"valid": True, "issues": []}, ""

        svc._full_osi_validation = MagicMock(side_effect=validate_live_candidate)
        target_state = OsiSemanticModelTargetState()
        target_state.select(
            {
                "semantic_model_name": "orders",
                "semantic_model_file": "subject/semantic_models/warehouse/orders.yml",
                "absolute_path": str(yaml_file.resolve()),
                "artifact_sha256": artifact_revision(original.encode()).removeprefix("sha256:"),
            },
            mode="bound",
        )
        agent_tool = SemanticModelFilesystemTools(
            root_path=str(yaml_file.parent),
            current_node="semantic_modeling",
            osi_target_state=target_state,
        )
        agent_lock_attempted = threading.Event()

        @contextmanager
        def observed_agent_lock(path, **kwargs):
            agent_lock_attempted.set()
            with semantic_artifact_lock(path, **kwargs):
                yield

        def mutate_from_agent():
            return SemanticModelEditingTools(agent_tool.workspace).upsert_osi_metrics(
                "orders.yml", '[{"name":"agent_metric"}]'
            )

        with (
            patch(
                "datus.tools.func_tool.semantic_model_editing_tools.semantic_artifact_lock",
                observed_agent_lock,
            ),
            patch("datus.tools.func_tool.generation_tools.GenerationTools") as tools_cls,
        ):
            tools_cls.return_value.sync_osi_to_db.return_value = {"success": True}
            with ThreadPoolExecutor(max_workers=2) as executor:
                api_future = executor.submit(
                    svc._save_semantic_model_sync,
                    SaveSemanticModelInput(
                        semantic_model_file=selector,
                        yaml=updated,
                        expected_revision=artifact_revision(original.encode()),
                    ),
                )
                assert validation_started.wait(timeout=5)
                agent_future = executor.submit(mutate_from_agent)
                assert agent_lock_attempted.wait(timeout=5)
                try:
                    assert not agent_future.done()
                finally:
                    release_validation.set()
                api_result = api_future.result(timeout=5)
                agent_result = agent_future.result(timeout=5)

        assert api_result.success is True
        assert agent_result.success == 0
        assert "changed after selection" in agent_result.error
        assert yaml_file.read_text() == updated

    @pytest.mark.asyncio
    async def test_save_semantic_model_restores_yaml_after_full_validation_failure(self, tmp_path):
        svc = _service(models_root=tmp_path)
        original = _osi_yaml()
        yaml_file, selector = _write_model(tmp_path, original)
        svc._validate_dosi_semantic_yaml = MagicMock(return_value=(True, []))
        svc._full_osi_validation = MagicMock(
            return_value=(False, {"valid": False, "issues": [{"message": "bad metric"}]}, "bad metric")
        )

        result = await svc.save_semantic_model(
            SaveSemanticModelInput(semantic_model_file=selector, yaml=_osi_yaml(metric_name="bad_metric"))
        )

        assert result.success is False
        assert result.errorCode == "SEMANTIC_MODEL_INVALID"
        assert result.data.yaml_saved is False
        assert yaml_file.read_text() == original

    @pytest.mark.asyncio
    async def test_save_semantic_model_restores_yaml_when_full_validation_raises(self, tmp_path):
        svc = _service(models_root=tmp_path)
        original = _osi_yaml()
        yaml_file, selector = _write_model(tmp_path, original)
        svc._validate_dosi_semantic_yaml = MagicMock(return_value=(True, []))
        svc._full_osi_validation = MagicMock(side_effect=RuntimeError("validator unavailable"))

        result = await svc.save_semantic_model(
            SaveSemanticModelInput(semantic_model_file=selector, yaml=_osi_yaml(metric_name="order_count"))
        )

        assert result.success is False
        assert result.errorCode == "INTERNAL_COMMAND_ERROR"
        assert result.data.retryable is True
        assert result.data.yaml_saved is False
        assert yaml_file.read_text() == original

    @pytest.mark.asyncio
    async def test_save_semantic_model_keeps_valid_yaml_when_sync_fails(self, tmp_path):
        svc = _service(models_root=tmp_path)
        yaml_file, selector = _write_model(tmp_path, _osi_yaml())
        svc._validate_dosi_semantic_yaml = MagicMock(return_value=(True, []))
        svc._full_osi_validation = MagicMock(return_value=(True, {"valid": True, "issues": []}, ""))
        updated = _osi_yaml(metric_name="order_count")

        with patch("datus.tools.func_tool.generation_tools.GenerationTools") as tools_cls:
            tools_cls.return_value.sync_osi_to_db.return_value = {"success": False, "error": "storage down"}
            result = await svc.save_semantic_model(SaveSemanticModelInput(semantic_model_file=selector, yaml=updated))

        assert result.success is False
        assert result.errorCode == "SEMANTIC_MODEL_SYNC_FAILED"
        assert result.data.status == "saved_not_synced"
        assert result.data.retryable is True
        assert result.data.revision == artifact_revision(updated.encode())
        assert yaml_file.read_text() == updated

    @pytest.mark.asyncio
    async def test_save_semantic_model_unchanged_yaml_still_repairs_kb(self, tmp_path):
        svc = _service(models_root=tmp_path)
        content = _osi_yaml()
        _yaml_file, selector = _write_model(tmp_path, content)
        svc._validate_dosi_semantic_yaml = MagicMock(return_value=(True, []))
        svc._full_osi_validation = MagicMock(return_value=(True, {"valid": True, "issues": []}, ""))

        with patch("datus.tools.func_tool.generation_tools.GenerationTools") as tools_cls:
            tools_cls.return_value.sync_osi_to_db.return_value = {"success": True}
            result = await svc.save_semantic_model(
                SaveSemanticModelInput(
                    semantic_model_file=selector,
                    yaml=content,
                    expected_revision=artifact_revision(content.encode()),
                )
            )

        assert result.success is True
        tools_cls.return_value.sync_osi_to_db.assert_called_once()


class TestGetSemanticModel:
    """Tests for the file-addressed get_semantic_model."""

    def test_get_semantic_model_returns_stable_file_identity_and_revision(self, tmp_path):
        svc = _service(models_root=tmp_path)
        content = _osi_yaml()
        _yaml_file, selector = _write_model(tmp_path, content)

        result = svc.get_semantic_model(selector)

        assert result.success is True
        assert result.data.yaml == content
        assert result.data.semantic_model_name == "orders"
        assert result.data.semantic_model_file == "subject/semantic_models/warehouse/orders.yml"
        assert result.data.revision == artifact_revision(content.encode())

    def test_get_semantic_model_reaches_a_non_active_datasource(self, tmp_path):
        """Resolution spans the whole tree, not just the first configured datasource."""
        svc = _service(models_root=tmp_path)
        content = _osi_yaml()
        _yaml_file, selector = _write_model(tmp_path, content, datasource="lakehouse")

        result = svc.get_semantic_model(selector)

        assert result.success is True
        assert result.data.semantic_model_file == "subject/semantic_models/lakehouse/orders.yml"

    @pytest.mark.asyncio
    async def test_save_semantic_model_rejects_an_unbound_datasource(self, tmp_path):
        """An on-disk directory does not grant access to an unbound datasource."""
        svc = _service(models_root=tmp_path)
        _yaml_file, selector = _write_model(tmp_path, _osi_yaml(), datasource="lakehouse")

        result = await svc.save_semantic_model(SaveSemanticModelInput(semantic_model_file=selector, yaml=_osi_yaml()))

        assert result.success is False
        assert result.errorCode == "INVALID_PARAMETERS"
        assert "lakehouse" in result.errorMessage
        assert "not configured" in result.errorMessage

    @pytest.mark.asyncio
    async def test_validate_semantic_model_rejects_an_unbound_datasource(self, tmp_path):
        svc = _service(models_root=tmp_path)
        _yaml_file, selector = _write_model(tmp_path, _osi_yaml(), datasource="lakehouse")

        result = await svc.validate_semantic_model(
            ValidateSemanticModelInput(semantic_model_file=selector, yaml=_osi_yaml())
        )

        assert result.success is False
        assert result.errorCode == "INVALID_PARAMETERS"

    def test_get_semantic_model_accepts_a_selector_without_the_subject_prefix(self, tmp_path):
        svc = _service(models_root=tmp_path)
        _yaml_file, _selector = _write_model(tmp_path, _osi_yaml())

        result = svc.get_semantic_model("warehouse/orders.yml")

        assert result.success is True
        assert result.data.semantic_model_file == "subject/semantic_models/warehouse/orders.yml"

    def test_get_semantic_model_rejects_unknown_file(self, tmp_path):
        svc = _service(models_root=tmp_path)

        result = svc.get_semantic_model("subject/semantic_models/warehouse/ghost.yml")

        assert result.success is False
        assert result.errorCode == "INVALID_PARAMETERS"
        assert isinstance(result, Result)

    def test_get_semantic_model_rejects_absolute_path(self, tmp_path):
        svc = _service(models_root=tmp_path)
        yaml_file, _selector = _write_model(tmp_path, _osi_yaml())

        result = svc.get_semantic_model(str(yaml_file))

        assert result.success is False
        assert result.errorCode == "INVALID_PARAMETERS"
        assert "project-relative" in result.errorMessage

    def test_get_semantic_model_rejects_non_yaml_suffix(self, tmp_path):
        svc = _service(models_root=tmp_path)
        (tmp_path / "warehouse").mkdir(parents=True, exist_ok=True)
        (tmp_path / "warehouse" / "orders.txt").write_text("nope")

        result = svc.get_semantic_model("subject/semantic_models/warehouse/orders.txt")

        assert result.success is False
        assert ".yml" in result.errorMessage

    @pytest.mark.asyncio
    async def test_save_semantic_model_rejects_file_escape(self, tmp_path):
        svc = _service(models_root=tmp_path)

        result = await svc.save_semantic_model(
            SaveSemanticModelInput(
                yaml=_osi_yaml(),
                semantic_model_file="../outside.yml",
                semantic_model_name="orders",
            )
        )

        assert result.success is False
        assert result.errorCode == "INVALID_PARAMETERS"
        assert "escapes" in result.errorMessage


class TestListDatabases:
    """Tests for list_databases with real SQLite connection."""

    def test_list_databases_returns_success(self, real_agent_config):
        """list_databases returns success with database info."""
        svc = DatasourceService(agent_config=real_agent_config)
        request = ListDatabasesInput()
        result = svc.list_databases(request)
        assert result.success is True
        assert result.data.total_count == len(result.data.databases)
        assert result.data.total_count >= 1

    def test_list_databases_has_entries(self, real_agent_config):
        """list_databases returns at least one database entry."""
        svc = DatasourceService(agent_config=real_agent_config)
        request = ListDatabasesInput()
        result = svc.list_databases(request)
        assert len(result.data.databases) >= 1

    def test_list_databases_connection_status(self, real_agent_config):
        """Databases are connected."""
        svc = DatasourceService(agent_config=real_agent_config)
        request = ListDatabasesInput()
        result = svc.list_databases(request)
        for db in result.data.databases:
            assert db.connection_status == "connected"

    def test_list_databases_has_tables(self, real_agent_config):
        """Connected databases report table count > 0."""
        svc = DatasourceService(agent_config=real_agent_config)
        request = ListDatabasesInput()
        result = svc.list_databases(request)
        connected_databases = [db for db in result.data.databases if db.connection_status == "connected"]
        assert connected_databases
        assert all(db.tables_count > 0 for db in connected_databases)

    def test_list_databases_with_datasource_filter(self, real_agent_config):
        """list_databases with datasource_id filter."""
        svc = DatasourceService(agent_config=real_agent_config)
        # datasource_id is a datasource name
        request = ListDatabasesInput(datasource_id="california_schools")
        result = svc.list_databases(request)
        assert result.success is True

    def test_list_databases_with_database_name_filter(self, real_agent_config):
        """list_databases with database_name filter narrows results."""
        svc = DatasourceService(agent_config=real_agent_config)
        request = ListDatabasesInput(database_name="main")
        result = svc.list_databases(request)
        assert result.success is True

    def test_list_databases_has_tables_list(self, real_agent_config):
        """list_databases includes tables list in database info."""
        svc = DatasourceService(agent_config=real_agent_config)
        request = ListDatabasesInput()
        result = svc.list_databases(request)
        databases_with_tables = [db for db in result.data.databases if db.objects]
        assert databases_with_tables
        assert all(all(obj.kind == "table" for obj in db.objects) for db in databases_with_tables)

    def test_list_databases_has_type_field(self, real_agent_config):
        """list_databases includes database type."""
        svc = DatasourceService(agent_config=real_agent_config)
        request = ListDatabasesInput()
        result = svc.list_databases(request)
        for db in result.data.databases:
            assert db.type == "sqlite"

    def test_list_databases_has_current_database(self, real_agent_config):
        """list_databases data includes current_database field."""
        svc = DatasourceService(agent_config=real_agent_config)
        request = ListDatabasesInput()
        result = svc.list_databases(request)
        assert result.data.current_database == "california_schools"

    def test_list_databases_stamps_the_datasource(self, real_agent_config):
        """Every row names the datasource it came from.

        A client rendering several bound datasources in one tree cannot file the
        rows without it — and cannot address a table afterwards.
        """
        svc = DatasourceService(agent_config=real_agent_config)
        result = svc.list_databases(ListDatabasesInput())
        assert result.data.current_datasource == real_agent_config.current_datasource
        assert {db.datasource for db in result.data.databases} == {real_agent_config.current_datasource}

    def test_list_databases_rejects_an_unknown_datasource(self, real_agent_config):
        """An undeclared name is an error, not a silent fall-back.

        Falling back to the current datasource would file another warehouse's
        databases under the requested one in the caller's tree.
        """
        svc = DatasourceService(agent_config=real_agent_config)
        result = svc.list_databases(ListDatabasesInput(datasource_id="not_bound"))
        assert result.success is False
        assert "not_bound" in result.errorMessage


class TestPerDatasourceResolution:
    """Table metadata addressed at a datasource other than the current one."""

    def test_connector_for_defaults_to_current(self, real_agent_config):
        svc = DatasourceService(agent_config=real_agent_config)
        connector, database = svc._connector_for()
        assert connector is svc.current_db_connector
        assert database == svc.current_db_name

    def test_connector_for_rejects_unknown_datasource(self, real_agent_config):
        from datus.utils.exceptions import DatusException

        svc = DatasourceService(agent_config=real_agent_config)
        with pytest.raises(DatusException, match="datasource"):
            svc._connector_for("not_bound")

    def test_connector_for_normalizes_an_unreachable_datasource(self, real_agent_config):
        """Declared but unreachable raises DatusException from the db manager.

        Every caller here turns ValueError into a clean error Result, so leaving
        DatusException to escape loses that — and catching DatusException in the
        callers would swallow unrelated ones from deeper in the stack.
        """
        from datus.utils.exceptions import DatusException, ErrorCode

        svc = DatasourceService(agent_config=real_agent_config)
        current = real_agent_config.current_datasource
        real_agent_config.services.datasources["broken"] = real_agent_config.services.datasources[current]

        with patch.object(
            svc.db_manager,
            "first_conn_with_name",
            side_effect=DatusException(ErrorCode.COMMON_UNSUPPORTED, message_args={}),
        ):
            # Re-raised as-is: it is already the structured type the boundary maps.
            with pytest.raises(DatusException):
                svc._connector_for("broken")

        # Nothing unusable was remembered for the next request.
        assert "broken" not in svc._datasource_connectors

    def test_connector_for_rejects_a_null_connector(self, real_agent_config):
        """Symmetric with the current-datasource branch, which already does."""
        svc = DatasourceService(agent_config=real_agent_config)
        current = real_agent_config.current_datasource
        real_agent_config.services.datasources["empty"] = real_agent_config.services.datasources[current]

        from datus.utils.exceptions import DatusException

        with patch.object(svc.db_manager, "first_conn_with_name", return_value=("db", None)):
            with pytest.raises(DatusException, match="no usable connection"):
                svc._connector_for("empty")

        assert "empty" not in svc._datasource_connectors

    def test_connector_for_opens_and_remembers_another_datasource(self, real_agent_config):
        """The happy path for a non-current datasource: opened on first use, then
        reused — DBManager hands back a fresh wrapper per call, and the column
        cache keys off the name rather than the object."""
        svc = DatasourceService(agent_config=real_agent_config)
        current = real_agent_config.current_datasource
        real_agent_config.services.datasources["second"] = real_agent_config.services.datasources[current]
        connector = MagicMock(database_name="")

        with patch.object(svc.db_manager, "first_conn_with_name", return_value=("second_db", connector)) as opened:
            first = svc._connector_for("second")
            again = svc._connector_for("second")

        assert first == (connector, "second_db")
        assert again is first
        assert opened.call_count == 1

    def test_connector_for_rejects_a_current_datasource_with_no_connection(self, real_agent_config):
        from datus.utils.exceptions import DatusException

        svc = DatasourceService(agent_config=real_agent_config)
        svc.current_db_connector = None

        with pytest.raises(DatusException, match="no usable connection"):
            svc._connector_for(real_agent_config.current_datasource)

    def test_connector_for_wraps_an_unstructured_failure(self, real_agent_config):
        """A plain exception from the db manager still reaches the caller as the
        structured database error, so the boundary maps one type, and the
        original message survives inside it."""
        from datus.utils.exceptions import DatusException

        svc = DatasourceService(agent_config=real_agent_config)
        current = real_agent_config.current_datasource
        real_agent_config.services.datasources["second"] = real_agent_config.services.datasources[current]

        with patch.object(svc.db_manager, "first_conn_with_name", side_effect=ValueError("bad uri")):
            with pytest.raises(DatusException, match="bad uri"):
                svc._connector_for("second")

    def test_connector_for_rejects_when_nothing_is_configured(self, real_agent_config):
        svc = DatasourceService(agent_config=real_agent_config)
        svc.current_datasource = ""

        from datus.utils.exceptions import DatusException

        with pytest.raises(DatusException, match="no datasource configured"):
            svc._connector_for(None)

    def test_table_detail_reports_an_unknown_datasource(self, real_agent_config):
        svc = DatasourceService(agent_config=real_agent_config)
        result = svc.get_table_schema("frpm", datasource="not_bound")
        assert result.success is False
        assert "not_bound" in result.errorMessage

    def test_column_cache_is_keyed_by_datasource(self, real_agent_config):
        """Two bound warehouses commonly hold a same-named table.

        Without the datasource in the key, the second one would be served the
        first one's columns from cache — wrong answers, no error anywhere.
        """
        svc = DatasourceService(agent_config=real_agent_config)
        detail = svc.get_table_schema("frpm")
        assert detail.success is True

        current = real_agent_config.current_datasource
        keys = list(svc._columns_cache)
        assert keys and all(key[0] == current for key in keys)

        # A second datasource asking for the same table name must miss.
        # `datasource_configs` is a property that copies, so the registration has
        # to go through `services.datasources` — otherwise `_connector_for`
        # rejects "other" as unknown and this would pass for the wrong reason.
        svc.agent_config.services.datasources["other"] = svc.agent_config.services.datasources[current]
        svc._datasource_connectors["other"] = (svc.current_db_connector, "california_schools")
        assert svc._connector_for("other")[0] is svc.current_db_connector
        assert svc._cached_columns("frpm", "other") is None
        # The current datasource still hits, with the columns it actually cached.
        assert [c.name for c in svc._cached_columns("frpm", current) or []] == [
            c.name for c in detail.data.table.columns
        ]


class _FakeServerConnector:
    """No-schema (server-style) connector that distinguishes its configured
    database from every database reachable on the instance.

    ``get_databases`` mimics ``SHOW DATABASES`` (the whole server); a scoped
    listing must NOT call it when a database is configured.
    """

    dialect = "starrocks"
    catalog_name = "default_catalog"
    connection_string = "mysql+pymysql://u:p@host:9030/benchmark"

    def __init__(self, database_name: str):
        self.database_name = database_name
        self.get_databases_calls = 0

    def test_connection(self) -> bool:  # audit-noqa: zero_assert_test — connector API stub, not a test
        return True

    def get_databases(self, catalog_name: str = "", include_sys: bool = False):
        self.get_databases_calls += 1
        return ["benchmark", "ga4", "olist", "fund_poc"]

    def get_tables(self, catalog_name: str = "", database_name: str = "", schema_name: str = ""):
        return ["t2", "t1"]


@pytest.fixture
def _no_schema_dialect(monkeypatch):
    """Force the server-style (no per-database schema) code path."""
    from datus_db_core import connector_registry

    monkeypatch.setattr(connector_registry, "support_schema", lambda dialect: False)


def test_catalog_lists_and_describes_a_live_sqlite_view(real_agent_config):
    from datus.tools.db_tools.config import SQLiteConfig
    from datus.tools.db_tools.sqlite_connector import SQLiteConnector

    svc = DatasourceService(agent_config=real_agent_config)
    connector = SQLiteConnector(SQLiteConfig(db_path=":memory:"))
    try:
        connector.execute_queries(
            ["CREATE TABLE orders (id INTEGER)", "CREATE VIEW order_ids AS SELECT id FROM orders"]
        )
        with patch.object(svc.db_manager, "get_connections", return_value=connector):
            catalog = svc.list_databases(ListDatabasesInput())
        assert catalog.success is True
        assert {obj.name: obj.kind for row in catalog.data.databases for obj in row.objects} == {
            "orders": "table",
            "order_ids": "view",
        }

        with patch.object(svc, "_connector_for", return_value=(connector, connector.database_name)):
            detail = svc.get_table_schema("order_ids")
        assert detail.success is True
        assert [col.name for col in detail.data.table.columns] == ["id"]
    finally:
        connector.close()
        svc.close()


def test_column_cache_keeps_dotted_schema_and_view_names_distinct(real_agent_config):
    from datus.tools.db_tools.config import DuckDBConfig
    from datus.tools.db_tools.duckdb_connector import DuckdbConnector

    svc = DatasourceService(agent_config=real_agent_config)
    connector = DuckdbConnector(DuckDBConfig(db_path=":memory:", enable_external_access=False))
    try:
        connector.connect()
        connector.connection.execute('CREATE SCHEMA "public"; CREATE SCHEMA "public.sales"')
        connector.connection.execute('CREATE VIEW public."sales.daily" AS SELECT 1 AS total')
        connector.connection.execute('CREATE VIEW "public.sales".daily AS SELECT 2 AS count')
        with patch.object(svc, "_connector_for", return_value=(connector, "memory")):
            first = svc.get_table_schema('memory.public."sales.daily"')
            second = svc.get_table_schema('memory."public.sales".daily')
            assert first.success and second.success
            assert [column.name for column in first.data.table.columns] == ["total"]
            assert [column.name for column in second.data.table.columns] == ["count"]
    finally:
        connector.close()
        svc.close()


def test_catalog_keeps_the_most_specific_kind_per_name():
    connector = SimpleNamespace(
        get_tables=MagicMock(return_value=["orders", "orders_view", "orders_mv"]),
        get_views=MagicMock(return_value=["orders_view", "orders_mv"]),
        get_materialized_views=MagicMock(return_value=["orders_mv"]),
    )
    objects, error = DatasourceService._list_catalog_objects(connector, catalog="lake", database="shop", schema="sales")

    assert [(obj.name, obj.kind) for obj in objects] == [
        ("orders", "table"),
        ("orders_mv", "materialized_view"),
        ("orders_view", "view"),
    ]
    assert error is None
    connector.get_views.assert_called_once_with(catalog_name="lake", database_name="shop", schema_name="sales")


def test_catalog_returns_tables_when_views_fail_to_list():
    connector = SimpleNamespace(
        get_tables=MagicMock(return_value=["orders"]),
        get_views=MagicMock(side_effect=RuntimeError("view listing timed out")),
    )
    objects, error = DatasourceService._list_catalog_objects(connector, catalog="", database="main")
    assert [(obj.name, obj.kind) for obj in objects] == [("orders", "table")]
    assert "view listing timed out" in error


@pytest.mark.parametrize(
    ("failing_method", "kind"),
    [("get_views", "view"), ("get_materialized_views", "materialized_view")],
)
def test_catalog_requests_strict_view_listing_when_supported(failing_method, kind):
    def list_views(*, strict=False, **kwargs):
        if strict:
            raise RuntimeError("view metadata unavailable")
        return []

    connector = SimpleNamespace(
        supports_strict_view_listing=True,
        get_tables=lambda **kwargs: ["orders"],
        get_views=lambda **kwargs: [],
        get_materialized_views=lambda **kwargs: [],
    )
    setattr(connector, failing_method, list_views)

    objects, error = DatasourceService._list_catalog_objects(connector, catalog="lake", database="shop")

    assert [(obj.name, obj.kind) for obj in objects] == [("orders", "table")]
    assert error == f"{kind} catalog could not be read: view metadata unavailable"


class TestGetConnectionInfoScoping:
    """A datasource is a connection profile scoped to its configured database;
    listing must not leak every database on the server."""

    def test_configured_database_is_listed_without_enumerating_server(self, real_agent_config, _no_schema_dialect):
        """With a configured database, only that database is returned and the
        server-wide ``get_databases`` enumeration is never invoked."""
        svc = DatasourceService(agent_config=real_agent_config)
        connector = _FakeServerConnector(database_name="benchmark")

        infos = svc._get_connection_info(connector, "benchmark", ListDatabasesInput())

        assert [i.name for i in infos] == ["benchmark"]
        assert connector.get_databases_calls == 0
        assert infos[0].current is True
        # tables are surfaced (and sorted) for the scoped database
        assert [obj.name for obj in infos[0].objects] == ["t1", "t2"]

    def test_falls_back_to_server_enumeration_when_unconfigured(self, real_agent_config, _no_schema_dialect):
        """Only when no database is configured do we enumerate the server so the
        connection's reachable databases stay browsable."""
        svc = DatasourceService(agent_config=real_agent_config)
        connector = _FakeServerConnector(database_name="")

        infos = svc._get_connection_info(connector, "ds", ListDatabasesInput())

        assert connector.get_databases_calls == 1
        assert [i.name for i in infos] == ["benchmark", "ga4", "olist", "fund_poc"]

    def test_request_database_name_filter_takes_precedence(self, real_agent_config, _no_schema_dialect):
        """An explicit database_name filter wins over the configured database and
        still avoids the server-wide enumeration."""
        svc = DatasourceService(agent_config=real_agent_config)
        connector = _FakeServerConnector(database_name="benchmark")

        infos = svc._get_connection_info(connector, "benchmark", ListDatabasesInput(database_name="ga4"))

        assert [i.name for i in infos] == ["ga4"]
        assert connector.get_databases_calls == 0


class _FakeSchemaConnector:
    """Schema-capable connector whose per-database and per-schema listings can
    each be made to fail independently."""

    dialect = "postgresql"
    catalog_name = None
    connection_string = "postgresql://u:p@host:5432/warehouse"

    def __init__(self, database_name: str, failing_schemas_db: str = "", failing_tables_schema: str = ""):
        self.database_name = database_name
        self._failing_schemas_db = failing_schemas_db
        self._failing_tables_schema = failing_tables_schema

    def get_effective_capabilities(self) -> set[str]:
        return {"database", "schema"}

    def test_connection(self) -> bool:  # audit-noqa: zero_assert_test — connector API stub, not a test
        return True

    def get_databases(self, catalog_name: str = "", include_sys: bool = False) -> list[str]:
        return ["warehouse", "staging"]

    def get_schemas(self, catalog_name: str = "", database_name: str = "", include_sys: bool = False) -> list[str]:
        if database_name == self._failing_schemas_db:
            raise RuntimeError("schema enumeration timed out")
        return ["public", "reporting"]

    def get_tables(self, catalog_name: str = "", database_name: str = "", schema_name: str = "") -> list[str]:
        if schema_name == self._failing_tables_schema:
            raise RuntimeError("table enumeration timed out")
        return ["t2", "t1"]


class TestGetConnectionInfoListingFailure:
    """A reachable database whose objects cannot be listed is not a disconnected one."""

    def test_table_listing_failure_stays_connected_and_reports_the_error(self, real_agent_config, _no_schema_dialect):
        """Reporting ``disconnected`` hid the real cause and contradicted the agent,
        which keeps querying the same database successfully."""
        svc = DatasourceService(agent_config=real_agent_config)
        connector = _FakeServerConnector(database_name="benchmark")

        def _raise(catalog_name: str = "", database_name: str = "", schema_name: str = "") -> NoReturn:
            raise RuntimeError("THRIFT_EAGAIN (timed out)")

        connector.get_tables = _raise

        infos = svc._get_connection_info(connector, "benchmark", ListDatabasesInput())

        assert [i.name for i in infos] == ["benchmark"]
        assert infos[0].connection_status == "connected"
        assert infos[0].schema_name is None
        assert infos[0].objects == []
        assert infos[0].tables_count is None
        assert "THRIFT_EAGAIN" in infos[0].error

    def test_database_enumeration_failure_reports_the_error(self, real_agent_config, _no_schema_dialect):
        """Without a configured database there is nothing left to iterate, so the
        datasource is reported once — connected, with the reason attached."""
        svc = DatasourceService(agent_config=real_agent_config)
        connector = _FakeServerConnector(database_name="")

        def _raise(catalog_name: str = "", include_sys: bool = False) -> NoReturn:
            raise RuntimeError("SHOW DATABASES timed out")

        connector.get_databases = _raise

        infos = svc._get_connection_info(connector, "ds", ListDatabasesInput())

        assert len(infos) == 1
        assert infos[0].connection_status == "connected"
        assert infos[0].schema_name is None
        assert infos[0].objects == []
        assert infos[0].tables_count is None
        assert "SHOW DATABASES timed out" in infos[0].error

    def test_schema_resolution_failure_does_not_abort_sibling_databases(self, real_agent_config):
        """One database that cannot resolve its schemas must not cost the others
        their listing."""
        svc = DatasourceService(agent_config=real_agent_config)
        connector = _FakeSchemaConnector(database_name="", failing_schemas_db="staging")

        infos = svc._get_connection_info(connector, "ds", ListDatabasesInput())

        failed = [i for i in infos if i.name == "staging"]
        assert len(failed) == 1
        assert failed[0].connection_status == "connected"
        assert failed[0].schema_name is None
        assert failed[0].objects == []
        assert failed[0].tables_count is None
        assert "schema enumeration timed out" in failed[0].error

        healthy = [i for i in infos if i.name == "warehouse"]
        assert [i.schema_name for i in healthy] == ["public", "reporting"]
        assert all(i.connection_status == "connected" and i.error is None for i in healthy)
        assert all([obj.name for obj in i.objects] == ["t1", "t2"] and i.tables_count == 2 for i in healthy)

    def test_table_fetch_failure_is_scoped_to_its_schema(self, real_agent_config):
        """A failing schema is reported with its own name; sibling schemas still list."""
        svc = DatasourceService(agent_config=real_agent_config)
        connector = _FakeSchemaConnector(database_name="warehouse", failing_tables_schema="reporting")

        infos = svc._get_connection_info(connector, "ds", ListDatabasesInput())

        assert [i.name for i in infos] == ["warehouse", "warehouse"]
        assert [i.schema_name for i in infos] == ["public", "reporting"]

        assert infos[0].error is None
        assert [obj.name for obj in infos[0].objects] == ["t1", "t2"]
        assert infos[0].tables_count == 2

        assert infos[1].connection_status == "connected"
        assert infos[1].objects == []
        assert infos[1].tables_count is None
        assert "table enumeration timed out" in infos[1].error

    def test_requested_schema_filter_is_honoured_when_its_tables_fail(self, real_agent_config):
        """An explicit schema_name skips resolution, so the filter is what fails."""
        svc = DatasourceService(agent_config=real_agent_config)
        connector = _FakeSchemaConnector(database_name="warehouse", failing_tables_schema="reporting")

        infos = svc._get_connection_info(connector, "ds", ListDatabasesInput(schema_name="reporting"))

        assert len(infos) == 1
        assert infos[0].name == "warehouse"
        assert infos[0].schema_name == "reporting"
        assert infos[0].connection_status == "connected"
        assert infos[0].objects == []
        assert "table enumeration timed out" in infos[0].error

    def test_failed_connection_test_is_still_disconnected(self, real_agent_config, _no_schema_dialect):
        """The disconnected status stays reserved for an unusable connection."""
        svc = DatasourceService(agent_config=real_agent_config)
        connector = _FakeServerConnector(database_name="benchmark")
        connector.test_connection = lambda: False

        infos = svc._get_connection_info(connector, "benchmark", ListDatabasesInput())

        assert infos[0].connection_status == "disconnected"
        assert infos[0].error is None


class TestGetTableSchema:
    """Tests for get_table_schema with real SQLite connection."""

    def test_get_table_schema_returns_columns(self, real_agent_config):
        """get_table_schema returns column info for existing table."""
        svc = DatasourceService(agent_config=real_agent_config)
        result = svc.get_table_schema("schools")
        assert result.success is True
        assert result.data.table.name == "schools"
        assert [col.name for col in result.data.table.columns[:2]] == ["CDSCode", "NCESDist"]

    def test_get_table_schema_column_has_name_and_type(self, real_agent_config):
        """Each column has name and type fields."""
        svc = DatasourceService(agent_config=real_agent_config)
        result = svc.get_table_schema("schools")
        for col in result.data.table.columns:
            assert col.name != ""
            assert col.type != ""

    def test_get_table_schema_uses_connector_nullable_contract(self, real_agent_config):
        svc = DatasourceService(agent_config=real_agent_config)
        svc.current_db_connector.get_schema = MagicMock(
            return_value=[
                {
                    "name": "id",
                    "type": "BIGINT",
                    "nullable": False,
                    "default_value": None,
                    "pk": False,
                }
            ]
        )

        result = svc.get_table_schema("orders")

        assert result.success is True
        assert result.data.table.columns[0].nullable is False

    def test_get_table_schema_nonexistent_table(self, real_agent_config):
        """Nonexistent table returns failure."""
        svc = DatasourceService(agent_config=real_agent_config)
        result = svc.get_table_schema("totally_fake_table_xyz")
        assert result.success is False

    def test_get_table_schema_caches_columns(self, real_agent_config):
        """Second lookup is served from cache without re-hitting the connector."""
        svc = DatasourceService(agent_config=real_agent_config)
        spy = MagicMock(wraps=svc.current_db_connector.get_schema)
        svc.current_db_connector.get_schema = spy

        first = svc.get_table_schema("schools")
        second = svc.get_table_schema("schools")

        assert first.success is True and second.success is True
        assert [c.name for c in second.data.table.columns] == [c.name for c in first.data.table.columns]
        assert spy.call_count == 1


class TestGetTablesColumns:
    """Tests for the batch get_tables_columns (autocomplete prefetch)."""

    def test_returns_columns_for_known_tables(self, real_agent_config):
        svc = DatasourceService(agent_config=real_agent_config)
        result = svc.get_tables_columns(["schools"])
        assert result.success is True
        assert [t.table for t in result.data.tables] == ["schools"]
        col = result.data.tables[0].columns[0]
        assert col.name != "" and col.type != ""
        # Slim shape: no default_value in the prefetch payload.
        assert not hasattr(col, "default_value")

    def test_omits_unresolved_tables(self, real_agent_config):
        """A bad name is skipped rather than failing the whole batch."""
        svc = DatasourceService(agent_config=real_agent_config)
        result = svc.get_tables_columns(["schools", "totally_fake_table_xyz"])
        assert result.success is True
        assert [t.table for t in result.data.tables] == ["schools"]

    def test_populates_shared_cache(self, real_agent_config):
        """Columns fetched by the batch are reused by a later single-table detail."""
        svc = DatasourceService(agent_config=real_agent_config)
        spy = MagicMock(wraps=svc.current_db_connector.get_schema)
        svc.current_db_connector.get_schema = spy

        svc.get_tables_columns(["schools"])
        detail = svc.get_table_schema("schools")

        assert detail.success is True
        assert spy.call_count == 1

    def test_over_limit_returns_validation_error(self, real_agent_config):
        svc = DatasourceService(agent_config=real_agent_config)
        svc.agent_config.api_config = {"max_prefetch_tables": 1}
        result = svc.get_tables_columns(["schools", "frpm"])
        assert result.success is False
        assert result.errorCode == "INVALID_PARAMETERS"

    @pytest.mark.parametrize(
        "limit",
        [
            "not-a-number",
            None,
            0,
            -5,
            float("inf"),  # YAML `.inf` — what an operator writes for "no limit"
            "inf",
            0.5,  # truncates to 0, so falls back for being non-positive
            True,  # YAML `true`/`yes`/`on`; bool is an int subclass, so -> 1
        ],
        ids=["text", "null", "zero", "negative", "inf", "inf-text", "fraction", "yaml-true"],
    )
    def test_a_bad_limit_falls_back_instead_of_breaking(self, real_agent_config, limit):
        """A typo in agent.yml must not take the endpoint down.

        Two tables on purpose: several of these values coerce to a bound of 1,
        which a single-table batch could not tell apart from the real default.
        """
        svc = DatasourceService(agent_config=real_agent_config)
        svc.agent_config.api_config = {"max_prefetch_tables": limit}
        result = svc.get_tables_columns(["schools", "frpm"])
        assert result.success is True
        assert [t.table for t in result.data.tables] == ["schools", "frpm"]

    @pytest.mark.parametrize(
        "budget",
        [float("inf"), "inf", "not-a-number", None, 0, -1],
        ids=["inf", "inf-text", "text", "null", "zero", "negative"],
    )
    def test_a_bad_budget_falls_back_to_a_real_deadline(self, real_agent_config, budget):
        """Infinity is the dangerous one: it passes `> 0` and removes the deadline."""
        svc = DatasourceService(agent_config=real_agent_config)
        svc.agent_config.api_config = {"prefetch_budget_seconds": budget}

        # The default budget is finite, so a clock jump past it stops the batch.
        clock = chain([0.0], repeat(1e9))
        with _fake_monotonic(lambda: next(clock)):
            result = svc.get_tables_columns(["schools"])

        assert result.success is True
        assert result.data.tables == []


@contextmanager
def _fake_monotonic(reading) -> Iterator[None]:
    """Drive database_service's clock without touching the stdlib one.

    The module does ``import time``, so ``database_service.time`` *is* the
    stdlib module — patching ``...database_service.time.monotonic`` swaps it
    process-wide, and every other caller in the window (another thread, a
    library timer) then reads the fake. Rebinding the module-level name instead
    keeps the fake local to this module.
    """
    stand_in = SimpleNamespace(monotonic=reading)
    with patch.object(database_service, "time", stand_in):
        yield


class TestGetTablesColumnsBounds:
    """A prefetch batch must yield to the rest of the service, not compete.

    Columns cost one serial round-trip per table behind the connector lock, so
    an unbounded batch on a slow source holds that lock — and a to_thread
    worker — for minutes, starving interactive metadata reads.
    """

    def test_stops_once_the_budget_is_spent(self, real_agent_config):
        svc = DatasourceService(agent_config=real_agent_config)
        svc.agent_config.api_config = {"prefetch_budget_seconds": 5}
        spy = MagicMock(wraps=svc.current_db_connector.get_schema)
        svc.current_db_connector.get_schema = spy

        # A fake clock rather than a tiny budget: a real one relies on two
        # consecutive monotonic() readings differing, which they do not on a
        # platform whose clock resolution is coarse (~15.6ms on Windows).
        clock = chain([0.0], repeat(1e9))
        with _fake_monotonic(lambda: next(clock)):
            result = svc.get_tables_columns(["schools", "frpm"])

        # An exhausted budget omits tables rather than failing the batch.
        assert result.success is True
        assert result.data.tables == []
        assert spy.call_count == 0

    def test_omitted_tables_stay_fetchable(self, real_agent_config):
        """What a bound leaves out, the client can still ask for one at a time."""
        svc = DatasourceService(agent_config=real_agent_config)
        svc.agent_config.api_config = {"prefetch_budget_seconds": 5}

        clock = chain([0.0], repeat(1e9))
        with _fake_monotonic(lambda: next(clock)):
            assert svc.get_tables_columns(["schools"]).data.tables == []

        detail = svc.get_table_schema("schools")

        assert detail.success is True
        assert detail.data.table.columns

    def test_budget_spent_mid_batch_returns_the_partial_result(self, real_agent_config):
        """The clock runs out after the first table; the second is omitted."""
        svc = DatasourceService(agent_config=real_agent_config)
        svc.agent_config.api_config = {"prefetch_budget_seconds": 5}
        # deadline = 0 + 5; then: first check 1 (under), second check 99 (over).
        # Trailing repeat so an extra reading — another thread, or a future
        # version of the method taking one more — degrades the assertion rather
        # than raising StopIteration from inside the code under test.
        clock = chain([0.0, 1.0], repeat(99.0))
        with _fake_monotonic(lambda: next(clock)):
            result = svc.get_tables_columns(["schools", "frpm"])

        assert result.success is True
        assert [t.table for t in result.data.tables] == ["schools"]

    def test_a_second_batch_does_not_queue_behind_the_first(self, real_agent_config):
        """A batch that cannot take the gate returns instead of pinning a worker."""
        svc = DatasourceService(agent_config=real_agent_config)
        spy = MagicMock(wraps=svc.current_db_connector.get_schema)
        svc.current_db_connector.get_schema = spy

        svc._prefetch_gate_for(real_agent_config.current_datasource).acquire()
        try:
            result = svc.get_tables_columns(["schools"])
        finally:
            svc._prefetch_gate_for(real_agent_config.current_datasource).release()

        assert result.success is True
        assert result.data.tables == []
        assert spy.call_count == 0

    def test_cache_hits_are_served_while_the_gate_is_held(self, real_agent_config):
        """Warm tables cost nothing, so no bound should withhold them."""
        svc = DatasourceService(agent_config=real_agent_config)
        svc.get_tables_columns(["schools"])

        svc._prefetch_gate_for(real_agent_config.current_datasource).acquire()
        try:
            result = svc.get_tables_columns(["schools", "frpm"])
        finally:
            svc._prefetch_gate_for(real_agent_config.current_datasource).release()

        # schools is cached; frpm would need the source, so it is omitted.
        assert [t.table for t in result.data.tables] == ["schools"]
        assert result.data.tables[0].columns

    def test_a_busy_datasource_does_not_gate_another(self, real_agent_config):
        """The gate is per datasource, not per service.

        Each datasource has its own connector and its own cache entries, so a
        prefetch running against one must not withhold another's — on this code
        path a single `list_tables` runs for seconds, and one global gate made
        expanding two datasources' trees queue for no reason.
        """
        svc = DatasourceService(agent_config=real_agent_config)
        current = real_agent_config.current_datasource
        real_agent_config.services.datasources["second"] = real_agent_config.services.datasources[current]

        held = svc._prefetch_gate_for(current)
        held.acquire()
        try:
            other = svc._prefetch_gate_for("second")
            assert other is not held
            assert other.acquire(blocking=False) is True
            other.release()
        finally:
            held.release()

    def test_schema_locks_are_per_datasource(self, real_agent_config):
        """Same reasoning for the connector lock the batch serializes on."""
        svc = DatasourceService(agent_config=real_agent_config)
        current = real_agent_config.current_datasource

        first = svc._schema_lock_for(current)
        assert first is svc._schema_lock_for(current)
        assert first is not svc._schema_lock_for("second")

    def test_locks_tolerate_an_instance_built_without_init(self):
        """The contract the lazy init exists for.

        Parts of this suite build the service via ``__new__`` to skip its heavy
        constructor, and cli_service was broken exactly this way once — the
        accessors have to stand up a dict on first use rather than assume one.
        """
        svc = DatasourceService.__new__(DatasourceService)

        lock = svc._schema_lock_for("prod")
        gate = svc._prefetch_gate_for("prod")

        assert lock is svc._schema_lock_for("prod")
        assert gate is svc._prefetch_gate_for("prod")
        assert lock is not svc._schema_lock_for("lake")

    def test_the_gate_is_released_for_the_next_batch(self, real_agent_config):
        svc = DatasourceService(agent_config=real_agent_config)

        first = svc.get_tables_columns(["schools"])
        second = svc.get_tables_columns(["frpm"])

        assert [t.table for t in first.data.tables] == ["schools"]
        assert [t.table for t in second.data.tables] == ["frpm"]

    def test_the_gate_is_released_when_a_table_blows_up(self, real_agent_config):
        """An exception mid-batch must not leave the gate held forever."""
        svc = DatasourceService(agent_config=real_agent_config)
        with patch.object(svc, "get_table_schema", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError):
                svc.get_tables_columns(["schools"])

        assert svc.get_tables_columns(["schools"]).data.tables


class TestSchemaOnlyDialectCatalog:
    """A dialect whose only namespace is the schema (Oracle) must still list.

    Such a connector reports no database and an empty ``get_databases()`` by
    design, which used to leave ``databases: []`` — the datasource vanished from
    the catalog while its tables were perfectly listable.
    """

    @staticmethod
    def _connector(
        schemas: list[str],
        tables: dict[str, list[str]],
        *,
        default_schema: str = "APP",
        fail_on: str | None = None,
    ) -> MagicMock:
        connector = MagicMock()
        connector.dialect = "oracle"
        connector.connection_string = "oracle+oracledb://user:pw@host:1521/?service_name=FREEPDB1"
        connector.database_name = ""
        connector.schema_name = default_schema
        connector.catalog_name = None
        connector.test_connection.return_value = True
        connector.get_databases.return_value = []
        connector.get_schemas.return_value = schemas

        def _tables(catalog_name: str = "", database_name: str = "", schema_name: str = "") -> list[str]:
            if fail_on and schema_name == fail_on:
                raise RuntimeError("ORA-00942: table or view does not exist")
            return list(tables.get(schema_name, []))

        connector.get_tables.side_effect = _tables
        return connector

    @staticmethod
    @contextmanager
    def _namespaces(*supported: str) -> Iterator[None]:
        with patch(
            "datus.api.services.database_service.supports_namespace",
            side_effect=lambda namespace, **_: namespace in supported,
        ):
            yield

    @pytest.mark.parametrize("other_catalog", [False, True])
    def test_schemas_become_the_catalog_roots(self, real_agent_config, other_catalog):
        svc = DatasourceService(agent_config=real_agent_config)
        connector = self._connector(["APP", "REPORTING"], {"APP": ["ORDERS", "CUSTOMERS"], "REPORTING": ["KPI"]})

        request = ListDatabasesInput()
        if other_catalog:
            connector.dialect = "databricks"
            connector.catalog_name = "main"
            request = ListDatabasesInput(catalog_name="secondary")
            connector.get_tables.side_effect = lambda **scope: [
                f"secondary.{scope['schema_name']}.{table}"
                for table in (["ORDERS", "CUSTOMERS"] if scope["schema_name"] == "APP" else ["KPI"])
            ]
        with self._namespaces("schema"):
            infos = svc._get_connection_info(connector, "warehouse", request)

        assert [i.name for i in infos] == ["APP", "REPORTING"]
        # Already the root — nesting it under itself would print the name twice.
        assert all(i.schema_name is None and i.root_kind == "schema" for i in infos)
        assert [obj.name for obj in infos[0].objects] == ["CUSTOMERS", "ORDERS"]
        assert infos[0].tables_count == 2
        assert [i.current for i in infos] == [not other_catalog, False]
        assert all(i.connection_status == "connected" for i in infos)

    def test_one_unreadable_schema_does_not_hide_the_others(self, real_agent_config):
        svc = DatasourceService(agent_config=real_agent_config)
        connector = self._connector(["APP", "LOCKED"], {"APP": ["ORDERS"]}, fail_on="LOCKED")

        with self._namespaces("schema"):
            infos = svc._get_connection_info(connector, "oracle_ds", ListDatabasesInput())

        assert [i.name for i in infos] == ["APP", "LOCKED"]
        assert [obj.name for obj in infos[0].objects] == ["ORDERS"]
        # Reachable but unlistable: reported with its reason, not as disconnected.
        assert infos[1].connection_status == "connected"
        assert "ORA-00942" in infos[1].error
        assert infos[1].tables_count is None

    def test_a_failing_default_schema_still_reads_as_current(self, real_agent_config):
        """The root is a schema here, so `current` cannot come from database_name."""
        svc = DatasourceService(agent_config=real_agent_config)
        connector = self._connector(["APP", "REPORTING"], {"REPORTING": ["KPI"]}, fail_on="APP")

        with self._namespaces("schema"):
            infos = svc._get_connection_info(connector, "oracle_ds", ListDatabasesInput())

        failed = next(i for i in infos if i.name == "APP")
        assert failed.error
        assert failed.current is True
        assert next(i for i in infos if i.name == "REPORTING").current is False

    def test_unlistable_schemas_report_the_connector_schema_as_current(self, real_agent_config):
        svc = DatasourceService(agent_config=real_agent_config)
        connector = self._connector([], {})
        connector.get_schemas.side_effect = RuntimeError("ORA-01031: insufficient privileges")

        with self._namespaces("schema"):
            infos = svc._get_connection_info(connector, "oracle_ds", ListDatabasesInput())

        assert [(i.name, i.current) for i in infos] == [("APP", True)]
        assert "ORA-01031" in infos[0].error

    def test_requested_schema_narrows_the_listing(self, real_agent_config):
        svc = DatasourceService(agent_config=real_agent_config)
        connector = self._connector(["APP", "REPORTING"], {"REPORTING": ["KPI"]})

        with self._namespaces("schema"):
            infos = svc._get_connection_info(connector, "oracle_ds", ListDatabasesInput(schema_name="REPORTING"))

        assert [i.name for i in infos] == ["REPORTING"]
        connector.get_schemas.assert_not_called()

    def test_dialect_with_a_database_level_keeps_the_nested_shape(self, real_agent_config):
        """Regression: the fallback must not flatten PostgreSQL-shaped catalogs."""
        svc = DatasourceService(agent_config=real_agent_config)
        connector = self._connector(["public"], {"public": ["orders"]}, default_schema="public")
        connector.dialect = "postgresql"
        connector.database_name = "shop"

        with self._namespaces("database", "schema"):
            infos = svc._get_connection_info(connector, "pg_ds", ListDatabasesInput())

        assert [(i.name, i.schema_name) for i in infos] == [("shop", "public")]


@pytest.mark.asyncio
async def test_prepare_rejects_unbound_datasource_without_mutating_file(tmp_path):
    from datus.api.models.table_models import PrepareMetricDefinitionsInput

    target, selector = _write_model(tmp_path, _osi_yaml(), datasource="other")
    before = target.read_bytes()
    result = await _service(models_root=tmp_path).prepare_metric_definitions(
        PrepareMetricDefinitionsInput(semantic_model_file=selector, yaml=_osi_yaml(), changed_metrics=[])
    )
    assert result.success is False
    assert "not configured" in result.errorMessage
    assert target.read_bytes() == before


@pytest.mark.asyncio
async def test_prepare_returns_native_diagnostics_without_writing(tmp_path):
    from datus.api.models.table_models import PrepareMetricDefinitionsInput

    target, selector = _write_model(tmp_path, _osi_yaml())
    before = target.read_bytes()
    result = await _service(models_root=tmp_path).prepare_metric_definitions(
        PrepareMetricDefinitionsInput(
            semantic_model_file=selector, yaml=_osi_yaml(metric_name="bad"), changed_metrics=["bad"]
        )
    )
    assert result.success is True
    assert result.data.valid is False
    assert result.data.patches == []
    (issue,) = result.data.validation["compile_errors"]
    assert (issue["code"], issue["location"]) == ("missing_expression", "metric 'bad'")
    assert target.read_bytes() == before


class TestSemanticModelDatasourceContext:
    @pytest.fixture
    def service(self, tmp_path):
        from datus.configuration.agent_config import AgentConfig

        config = AgentConfig(
            nodes={},
            home=str(tmp_path / "home"),
            project_root=str(tmp_path),
            services={
                "datasources": {
                    "warehouse": {"type": "sqlite", "uri": str(tmp_path / "warehouse.db")},
                    "lakehouse": {"type": "duckdb", "uri": str(tmp_path / "lakehouse.duckdb")},
                }
            },
            skip_init_dirs=True,
        )
        config.current_datasource = "warehouse"
        config.set_runtime_db_context(datasource="warehouse", database="chat_database", schema="chat_schema")
        svc = DatasourceService.__new__(DatasourceService)
        svc.agent_config = config
        return svc

    @pytest.mark.asyncio
    @pytest.mark.parametrize("prefix", ["subject/semantic_models/", ""])
    async def test_prepare_and_validate_bound_non_current_model(self, service, prefix):
        from datus.api.models.table_models import PrepareMetricDefinitionsInput

        model = yaml.safe_load(_flat_osi_yaml(metric_name="order_count"))
        content = yaml.safe_dump({"version": model.pop("version"), **model}, sort_keys=False)
        target, _ = _write_model(service.agent_config.path_manager.semantic_models_dir, content, datasource="lakehouse")
        selector = prefix + "lakehouse/orders.yml"
        prepared = await service.prepare_metric_definitions(
            PrepareMetricDefinitionsInput(semantic_model_file=selector, yaml=content, changed_metrics=["order_count"])
        )
        validated = await service.validate_semantic_model(
            ValidateSemanticModelInput(semantic_model_file=selector, yaml=content)
        )

        assert prepared.success is True
        assert prepared.data.valid is True
        assert validated.success is True
        assert validated.data.valid is True
        assert target.read_text() == content
        assert service.agent_config.current_datasource == "warehouse"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("datasource", ["warehouse", "lakehouse"])
    async def test_save_uses_file_datasource_for_validation_and_sync(self, service, datasource):
        config = service.agent_config
        before_context = config.runtime_db_context()
        original = _flat_osi_yaml()
        content = _flat_osi_yaml(metric_name="order_count")
        target, selector = _write_model(config.path_manager.semantic_models_dir, original, datasource=datasource)
        seen = []

        def validate(scoped, **kwargs):
            seen.append(scoped)
            assert scoped.current_datasource == datasource
            assert scoped.db_type == config.datasource_configs[datasource].type
            assert config.current_datasource == "warehouse"
            assert config.runtime_db_context() == before_context
            assert target.read_text() == content
            return True, {"valid": True}, ""

        service._full_osi_validation = MagicMock(side_effect=validate)
        with patch("datus.tools.func_tool.generation_tools.GenerationTools") as tools_cls:
            tools_cls.return_value.sync_osi_to_db.return_value = {"success": True}
            result = await service.save_semantic_model(
                SaveSemanticModelInput(
                    semantic_model_file=selector, yaml=content, expected_revision=artifact_revision(original.encode())
                )
            )

        assert result.success is True
        assert result.data.status == "synced"
        assert target.read_text() == content
        tools_cls.assert_called_once_with(agent_config=seen[0])
        tools_cls.return_value.sync_osi_to_db.assert_called_once_with(
            str(target), include_semantic_objects=True, include_metrics=True
        )
        assert seen[0].current_datasource == datasource
        assert config.current_datasource == "warehouse"
        assert config.runtime_db_context() == before_context

    @pytest.mark.asyncio
    async def test_failed_non_current_save_restores_file_and_keeps_shared_context(self, service):
        config = service.agent_config
        before_context = config.runtime_db_context()
        original = _flat_osi_yaml()
        target, selector = _write_model(config.path_manager.semantic_models_dir, original, datasource="lakehouse")
        service._full_osi_validation = MagicMock(return_value=(False, {"valid": False}, "invalid target"))
        with patch("datus.tools.func_tool.generation_tools.GenerationTools") as tools_cls:
            result = await service.save_semantic_model(
                SaveSemanticModelInput(semantic_model_file=selector, yaml=original + "description: Edited\n")
            )

        assert result.success is False
        assert result.data.status == "validation_failed"
        assert target.read_text() == original
        tools_cls.assert_not_called()
        scoped = service._full_osi_validation.call_args.args[0]
        assert scoped.current_datasource == "lakehouse"
        assert scoped.runtime_db_context() == {}
        assert config.current_datasource == "warehouse"
        assert config.runtime_db_context() == before_context

    def test_concurrent_saves_keep_each_artifacts_datasource(self, service):
        config = service.agent_config
        original = _flat_osi_yaml()
        content = _flat_osi_yaml(metric_name="order_count")
        targets = [
            _write_model(config.path_manager.semantic_models_dir, original, datasource=datasource)
            for datasource in ("warehouse", "lakehouse")
        ]
        barrier = threading.Barrier(2)

        def validate(scoped, **kwargs):
            datasource = scoped.current_datasource
            barrier.wait(timeout=5)
            assert scoped.current_datasource == datasource
            assert config.current_datasource == "warehouse"
            return True, {"valid": True}, ""

        service._full_osi_validation = MagicMock(side_effect=validate)
        synced = []

        def tools_for_config(*, agent_config):
            def sync(path, **kwargs):
                synced.append((Path(path).parent.name, agent_config.current_datasource))
                return {"success": True}

            return SimpleNamespace(sync_osi_to_db=sync)

        with patch("datus.tools.func_tool.generation_tools.GenerationTools", side_effect=tools_for_config):
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [
                    executor.submit(
                        service._save_semantic_model_sync,
                        SaveSemanticModelInput(semantic_model_file=selector, yaml=content),
                    )
                    for _, selector in targets
                ]
                results = [future.result(timeout=10) for future in futures]

        assert [result.success for result in results] == [True, True]
        assert sorted(synced) == [("lakehouse", "lakehouse"), ("warehouse", "warehouse")]
        assert [target.read_text() for target, _ in targets] == [content, content]
        assert config.current_datasource == "warehouse"


def test_prefetch_retries_locked_startup_once_inside_gate(real_agent_config):
    from datus.utils.exceptions import DatusException, ErrorCode

    svc = DatasourceService(real_agent_config)
    svc.current_db_connector = None
    svc._file_locked = True
    gate = svc._prefetch_gate_for(svc.current_datasource)
    tables = ["schools", "frpm"]
    with patch.object(
        svc.db_manager, "first_conn_with_name", side_effect=DatusException(ErrorCode.DB_FILE_LOCKED)
    ) as open_db:
        with gate:
            assert svc.get_tables_columns(tables).data.tables == []
        open_db.assert_not_called()
        clock = chain([0.0], repeat(1e9))
        with _fake_monotonic(lambda: next(clock)):
            assert svc.get_tables_columns(tables).data.tables == []
        open_db.assert_not_called()
        assert svc.get_tables_columns(tables).data.tables == []
        open_db.assert_called_once_with(svc.current_datasource)
    assert [row.table for row in svc.get_tables_columns(tables).data.tables] == tables


def test_cached_glob_keeps_healthy_files_when_one_reopen_is_locked(tmp_path):
    import duckdb

    from datus.configuration.agent_config import DbConfig
    from datus.utils.exceptions import DatusException, ErrorCode

    for name in ("healthy", "locked"):
        with duckdb.connect(str(tmp_path / f"{name}.duckdb")) as db:
            db.execute("CREATE TABLE items(n INT)")
    config = DbConfig(type="duckdb", path_pattern=str(tmp_path / "*.duckdb"), extra={"close_after_use": True})
    svc = DatasourceService(SimpleNamespace(current_datasource="files", datasource_configs={"files": config}))
    try:
        cached = svc.db_manager.get_connections("files")
        with patch.object(cached["locked"], "test_connection", side_effect=DatusException(ErrorCode.DB_FILE_LOCKED)):
            result = svc.list_databases(ListDatabasesInput(datasource_id="files"))
        assert result.success is True
        assert {row.name: row.connection_status for row in result.data.databases} == {
            "healthy": "connected",
            "locked": "disconnected",
        }
    finally:
        svc.close()


@pytest.mark.parametrize("operation", ["detail", "batch", "list"])
def test_impersonation_refuses_catalog_reads_before_cache_or_driver(real_agent_config, operation):
    svc = DatasourceService(agent_config=real_agent_config)
    datasource = svc.current_datasource
    first = svc.get_table_schema("schools")
    assert first.success is True
    protected = real_agent_config.services.datasources[datasource]
    protected.impersonation_required = True
    connector = svc.current_db_connector
    with (
        patch.object(connector, "get_schema", wraps=connector.get_schema) as get_schema,
        patch.object(connector, "test_connection", wraps=connector.test_connection) as test_connection,
    ):
        if operation == "detail":
            result = svc.get_table_schema("schools")
        elif operation == "batch":
            result = svc.get_tables_columns(["schools"])
        else:
            result = svc.list_databases(ListDatabasesInput(datasource_id=datasource))
    assert result.success is False
    assert "impersonation" in result.errorMessage.lower()
    get_schema.assert_not_called()
    test_connection.assert_not_called()


@pytest.mark.asyncio
async def test_dataset_only_metric_uses_full_validation_and_verbatim_save(tmp_path):
    service = _service(models_root=tmp_path)
    target, selector = _write_model(tmp_path, _flat_osi_yaml())
    candidate = yaml.safe_load(target.read_text())
    candidate["datasets"][0]["metrics"] = [{"name": "total", "expression": {"sql": "COUNT(id)"}}]
    text = "# retain comments\n" + yaml.safe_dump(candidate, sort_keys=False)
    service._full_osi_validation = MagicMock(return_value=(True, {"valid": True}, ""))
    with patch("datus.tools.func_tool.generation_tools.GenerationTools") as tools:
        tools.return_value.sync_osi_to_db.return_value = {"success": True}
        result = await service.save_semantic_model(SaveSemanticModelInput(semantic_model_file=selector, yaml=text))
    assert result.success is True and target.read_text() == text
    assert service._full_osi_validation.call_args.kwargs["has_metrics"] is True


@pytest.mark.asyncio
async def test_authoritative_save_allows_only_unchanged_or_repaired_legacy_names(tmp_path):
    service = _service(models_root=tmp_path)
    old = _flat_osi_yaml(metric_name="orders.count")
    target, selector = _write_model(tmp_path, old)
    service._validate_dosi_semantic_yaml = MagicMock(return_value=(True, []))
    service._full_osi_validation = MagicMock(return_value=(True, {"valid": True}, ""))

    async def save(text):
        return await service.save_semantic_model(SaveSemanticModelInput(semantic_model_file=selector, yaml=text))

    changed = await save(old.replace("COUNT(orders.id)", "SUM(orders.id)"))
    assert changed.success is False and "dot" in changed.errorMessage
    assert target.read_text() == old
    with patch("datus.tools.func_tool.generation_tools.GenerationTools") as tools:
        tools.return_value.sync_osi_to_db.return_value = {"success": True}
        retained = await save(old + "description: New\n")
        assert retained.success is True
        repaired = await save(_flat_osi_yaml(metric_name="count"))
        assert repaired.success is True
        reintroduced = await save(old)
    assert reintroduced.success is False and "dot" in reintroduced.errorMessage
    assert target.read_text() == _flat_osi_yaml(metric_name="count")


@pytest.mark.asyncio
async def test_nested_metric_prepare_and_save_share_rc1_boundary(tmp_path):
    from datus.api.models.table_models import PrepareMetricDefinitionsInput

    service = _service(models_root=tmp_path)
    original = _flat_osi_yaml()
    target, selector = _write_model(tmp_path, original)
    candidate = yaml.safe_load(original)
    metric = {"name": "total", "expression": {"sql": "COUNT(id)"}}
    candidate["datasets"][0]["metrics"] = [metric]

    async def prepare():
        return await service.prepare_metric_definitions(
            PrepareMetricDefinitionsInput(
                semantic_model_file=selector, yaml=yaml.safe_dump(candidate), changed_metrics=["orders.total"]
            )
        )

    prepared = await prepare()
    assert prepared.success is True and prepared.data.valid is True
    metric["nonportable_extensions"] = [{"vendor_name": "DATUS", "data": {"fill_nulls_with": 0}}]
    denied = await prepare()
    assert denied.success is False and "fill_nulls_with" in denied.errorMessage
    rejected = await service.save_semantic_model(
        SaveSemanticModelInput(semantic_model_file=selector, yaml=yaml.safe_dump(candidate))
    )
    assert rejected.success is False and "fill_nulls_with" in rejected.errorMessage
    assert target.read_text() == original


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True])
async def test_prepare_unchanged_dotted_metric_with_legacy_extensions(tmp_path, wrapped):
    from datus.api.models.table_models import PrepareMetricDefinitionsInput
    from datus.tools.semantic_tools.dosi.editing import prepare_metric_definitions

    service = _service(models_root=tmp_path)
    model = yaml.safe_load(_flat_osi_yaml(metric_name="orders.total"))
    model["version"] = "0.2.0.dev0"
    model["metrics"][0]["custom_extensions"] = [{"vendor_name": "DATUS", "data": '{"subject_path":["sales","orders"]}'}]
    expected = dict(model)
    document = {"version": model.pop("version"), "semantic_model": [model]} if wrapped else model
    original = yaml.safe_dump(document, sort_keys=False)
    target, selector = _write_model(tmp_path, original)
    model["description"] = "Updated model"
    candidate = yaml.safe_dump(document, sort_keys=False)
    response = await service.prepare_metric_definitions(
        PrepareMetricDefinitionsInput(semantic_model_file=selector, yaml=candidate, changed_metrics=["orders.total"])
    )
    # Preserve the declaration in place. Dosi 0.2.5 rejects a dotted name at model scope.
    assert response.success and not response.data.valid, response
    assert response.data.validation["issues"][0]["code"] == "invalid_name"
    previous = service._previous_osi_model(target)
    prepared = prepare_metric_definitions(candidate, ["orders.total"], previous=previous)
    assert previous == expected
    assert prepared["valid"] is False, prepared["validation"]
    assert prepared["validation"]["issues"][0]["code"] == "invalid_name"
    assert prepared["patches"] == []
    result = await service.validate_semantic_model(
        ValidateSemanticModelInput(semantic_model_file=selector, semantic_model_name="orders", yaml=candidate)
    )
    assert result.success and not result.data.valid, result
    assert "orders.total" in str(result.data.invalid_message)
    assert target.read_text() == original
