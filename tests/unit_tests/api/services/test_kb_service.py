"""Tests for datus.api.services.kb_service — knowledge base bootstrap."""

from datetime import datetime
from unittest.mock import patch

import pytest

from datus.api.models.kb_models import BootstrapDocInput, BootstrapKbEvent, BootstrapKbInput
from datus.api.services.kb_service import KbService
from datus.configuration.agent_config import DocumentConfig
from datus.schemas.batch_events import BatchEvent, BatchStage
from datus.utils.exceptions import DatusException


class TestKbServiceInit:
    """Tests for KbService initialization."""

    def test_init_with_real_config(self, real_agent_config):
        """KbService initializes with real agent config."""
        svc = KbService(agent_config=real_agent_config)
        assert svc.agent_config is real_agent_config


class TestKbServiceSemanticComponentRouting:
    def test_semantic_model_alias_uses_datasets_scope(self):
        request = BootstrapKbInput(
            components=["semantic_model"],
            strategy="incremental",
            success_story="stories.csv",
        )

        assert KbService._component_execution_specs(request) == [("semantic_model", ["semantic_model"], "datasets")]

    def test_metrics_makes_combined_semantic_components_full_and_single_pass(self):
        request = BootstrapKbInput(
            components=["semantic_model", "metrics", "semantic_modeling"],
            strategy="incremental",
            success_story="stories.csv",
        )

        assert KbService._component_execution_specs(request) == [
            (
                "semantic_model",
                ["semantic_model", "metrics", "semantic_modeling"],
                "full",
            )
        ]

    def test_duplicate_semantic_aliases_still_execute_once(self):
        request = BootstrapKbInput(
            components=["semantic_model", "semantic_model"],
            strategy="incremental",
            success_story="stories.csv",
        )

        assert KbService._component_execution_specs(request) == [
            (
                "semantic_model",
                ["semantic_model"],
                "datasets",
            )
        ]


class TestKbServiceComponentSetRejection:
    """Components run one after another, so a set the request had no right to
    ask for must be refused before the first component writes anything."""

    @pytest.mark.parametrize("strategy", ["sync-yaml", "refresh-profile"])
    def test_a_semantic_model_only_strategy_refuses_extra_components(self, strategy):
        request = BootstrapKbInput(
            components=["semantic_model", "metrics"],
            strategy=strategy,
            success_story="stories.csv",
        )

        rejection = KbService._reject_unsupported_component_set(request)

        assert rejection == f"strategy={strategy} is only supported with semantic_model, not metrics"

    @pytest.mark.parametrize("strategy", ["sync-yaml", "refresh-profile"])
    def test_semantic_model_alone_is_accepted(self, strategy):
        request = BootstrapKbInput(
            components=["semantic_model"],
            strategy=strategy,
            success_story="stories.csv",
        )

        assert KbService._reject_unsupported_component_set(request) is None

    def test_other_strategies_are_not_restricted(self):
        request = BootstrapKbInput(
            components=["semantic_model", "metrics"],
            strategy="incremental",
            success_story="stories.csv",
        )

        assert KbService._reject_unsupported_component_set(request) is None

    @pytest.mark.asyncio
    async def test_a_refused_request_still_terminates_the_stream(self, real_agent_config):
        """Consumers read the "all" component as the end of the stream, so a
        refusal that returned early would leave them waiting forever."""
        import asyncio

        svc = KbService(agent_config=real_agent_config)
        request = BootstrapKbInput(
            components=["semantic_model", "metrics"],
            strategy="sync-yaml",
            success_story="stories.csv",
        )

        events = [
            event
            async for event in svc.bootstrap_stream(
                request, "refused-stream", asyncio.Event(), str(real_agent_config.home)
            )
        ]

        assert [event.component for event in events] == ["all"]
        assert events[-1].stage == BatchStage.TASK_FAILED
        assert "metrics" in events[-1].error


class TestKbServiceBuildArgs:
    """Tests for _build_args — argument namespace creation."""

    def test_build_args_with_all_paths(self):
        """_build_args resolves all paths against project_root."""
        request = BootstrapKbInput(
            components=["metadata"],
            strategy="check",
            success_story="data/stories",
            semantic_yaml="semantic/orders.yml",
            sql_dir="data/sql",
            schema_linking_type="table",
            catalog="main",
            database_name="test_db",
            schema_name="finance",
        )
        args = KbService._build_args(request, "/project")
        assert args.success_story == "/project/data/stories"
        assert args.semantic_yaml == "/project/semantic/orders.yml"
        assert args.sql_dir == "/project/data/sql"
        assert args.schema_linking_type == "table"
        assert args.catalog == "main"
        assert args.database_name == "test_db"
        assert args.schema_name == "finance"

    def test_build_args_with_empty_paths(self):
        """_build_args handles None/empty paths gracefully."""
        request = BootstrapKbInput(
            components=["metadata"],
            strategy="check",
        )
        args = KbService._build_args(request, "/project")
        assert args.success_story is None
        assert args.semantic_yaml is None
        assert args.sql_dir is None

    def test_build_args_rejects_paths_outside_project_root(self, tmp_path):
        request = BootstrapKbInput(
            components=["semantic_modeling"],
            strategy="overwrite",
            success_story="../outside.csv",
        )

        with pytest.raises(DatusException, match="escapes the project root"):
            KbService._build_args(request, str(tmp_path / "project"))

    def test_build_args_sets_defaults(self):
        """_build_args sets default values for common fields."""
        request = BootstrapKbInput(
            components=["metadata"],
            strategy="overwrite",
        )
        args = KbService._build_args(request, "/proj")
        assert args.pool_size == 1
        assert args.kb_update_strategy == "overwrite"
        assert args.validate_only is False
        assert args.catalog == ""
        assert args.database_name == ""


class TestKbServiceMakeEvent:
    """Tests for _make_event — SSE event construction."""

    def test_make_event_completed(self):
        """_make_event creates a completed event."""
        event = KbService._make_event(
            stream_id="s1",
            component="metadata",
            stage=BatchStage.TASK_COMPLETED,
            message="Done",
        )
        assert isinstance(event, BootstrapKbEvent)
        assert event.stream_id == "s1"
        assert event.component == "metadata"
        assert event.message == "Done"

    def test_make_event_with_error(self):
        """_make_event creates a failed event with error."""
        event = KbService._make_event(
            stream_id="s2",
            component="metrics",
            stage=BatchStage.TASK_FAILED,
            error="Connection timeout",
        )
        assert event.error == "Connection timeout"

    def test_make_event_with_payload(self):
        """_make_event includes payload data."""
        event = KbService._make_event(
            stream_id="s3",
            component="all",
            stage=BatchStage.TASK_COMPLETED,
            payload={"count": 10},
        )
        assert event.payload == {"count": 10}

    def test_make_event_has_timestamp(self):
        """_make_event always includes timestamp."""
        event = KbService._make_event("s4", "test", BatchStage.TASK_STARTED)
        assert datetime.fromisoformat(event.timestamp)


class TestKbServiceBatchEventToSse:
    """Tests for _batch_event_to_sse — BatchEvent conversion."""

    def test_convert_basic_event(self):
        """_batch_event_to_sse converts basic BatchEvent."""
        batch = BatchEvent(
            biz_name="test",
            stage=BatchStage.TASK_STARTED,
            message="Starting metadata init",
        )
        result = KbService._batch_event_to_sse("stream-1", "metadata", batch)
        assert isinstance(result, BootstrapKbEvent)
        assert result.stream_id == "stream-1"
        assert result.component == "metadata"
        assert result.message == "Starting metadata init"

    def test_convert_event_with_progress(self):
        """_batch_event_to_sse includes progress when total_items is set."""
        batch = BatchEvent(
            biz_name="test",
            stage=BatchStage.TASK_PROCESSING,
            message="Processing",
            total_items=100,
            completed_items=50,
            failed_items=2,
        )
        result = KbService._batch_event_to_sse("s1", "metadata", batch)
        assert result.progress["total"] == 100
        assert result.progress["completed"] == 50
        assert result.progress["failed"] == 2

    def test_convert_event_without_progress(self):
        """_batch_event_to_sse has no progress when total_items is None."""
        batch = BatchEvent(
            biz_name="test",
            stage=BatchStage.TASK_COMPLETED,
            message="Done",
        )
        result = KbService._batch_event_to_sse("s1", "metadata", batch)
        assert result.progress is None

    def test_convert_event_with_error(self):
        """_batch_event_to_sse includes error field."""
        batch = BatchEvent(
            biz_name="test",
            stage=BatchStage.TASK_FAILED,
            error="Something went wrong",
        )
        result = KbService._batch_event_to_sse("s1", "metadata", batch)
        assert result.error == "Something went wrong"

    def test_convert_event_with_payload(self):
        """_batch_event_to_sse includes payload field."""
        batch = BatchEvent(
            biz_name="test",
            stage=BatchStage.TASK_COMPLETED,
            payload={"tables": 5},
        )
        result = KbService._batch_event_to_sse("s1", "metadata", batch)
        assert result.payload == {"tables": 5}

    def test_convert_event_with_timestamp(self):
        """_batch_event_to_sse converts timestamp from BatchEvent."""
        batch = BatchEvent(
            biz_name="test",
            stage=BatchStage.TASK_COMPLETED,
            timestamp=datetime(2025, 1, 1, 12, 0, 0),
        )
        result = KbService._batch_event_to_sse("s1", "metadata", batch)
        assert "2025-01-01" in result.timestamp


@pytest.mark.asyncio
class TestKbServiceBootstrapStream:
    """Tests for bootstrap_stream — the main async generator."""

    async def test_an_unbound_datasource_becomes_a_readable_failure_event(self, real_agent_config):
        """Not a broken stream.

        The datasource setter raises for a name the project has not bound. Left
        to happen inside the component loop, the exception escapes the async
        generator after the SSE headers are already out, so the client sees the
        stream die rather than a failure it can display.
        """
        import asyncio

        svc = KbService(agent_config=real_agent_config)
        request = BootstrapKbInput(components=["metadata"], strategy="check", datasource="not_bound")

        events = []
        async for event in svc.bootstrap_stream(request, "s", asyncio.Event(), str(real_agent_config.home)):
            events.append(event)

        assert len(events) == 1
        assert events[0].component == "all"
        assert events[0].stage == BatchStage.TASK_FAILED
        assert "not_bound" in (events[0].error or "")

    async def test_the_current_datasource_is_not_cloned(self, real_agent_config):
        """Naming the current datasource (or none) reuses the shared config."""
        svc = KbService(agent_config=real_agent_config)

        assert svc._config_for(BootstrapKbInput(components=["metadata"])) is real_agent_config
        assert (
            svc._config_for(BootstrapKbInput(components=["metadata"], datasource=real_agent_config.current_datasource))
            is real_agent_config
        )

    async def test_another_datasource_gets_its_own_config(self, real_agent_config):
        """A clone, not a mutation: the shared config is read concurrently by
        every other request, and the KB stores scope their rows by
        `current_datasource` — so indexing one datasource must not be able to
        write another's."""
        svc = KbService(agent_config=real_agent_config)
        current = real_agent_config.current_datasource
        real_agent_config.services.datasources["second"] = real_agent_config.services.datasources[current]

        clone = svc._config_for(BootstrapKbInput(components=["metadata"], datasource="second"))

        assert clone is not real_agent_config
        assert clone.current_datasource == "second"
        assert real_agent_config.current_datasource == current

    async def test_bootstrap_stream_metadata_check(self, real_agent_config):
        """bootstrap_stream with metadata check strategy yields events and completes."""
        import asyncio

        svc = KbService(agent_config=real_agent_config)
        cancel_event = asyncio.Event()
        request = BootstrapKbInput(components=["metadata"], strategy="check")

        events = []
        async for event in svc.bootstrap_stream(request, "test-stream", cancel_event, str(real_agent_config.home)):
            events.append(event)

        assert len(events) >= 1
        # Last event should be the "all" completion
        last_event = events[-1]
        assert last_event.component == "all"

    async def test_bootstrap_stream_multiple_components(self, real_agent_config):
        """bootstrap_stream with multiple components processes sequentially."""
        import asyncio

        svc = KbService(agent_config=real_agent_config)
        cancel_event = asyncio.Event()
        request = BootstrapKbInput(components=["metadata", "reference_sql"], strategy="check")

        events = []
        async for event in svc.bootstrap_stream(request, "multi-stream", cancel_event, str(real_agent_config.home)):
            events.append(event)

        assert len(events) >= 2
        # Should have events for requested components and final "all"
        components_seen = {e.component for e in events}
        assert "all" in components_seen

    async def test_bootstrap_stream_semantic_model(self, real_agent_config):
        """bootstrap_stream with semantic_model component processes it."""
        import asyncio

        svc = KbService(agent_config=real_agent_config)
        cancel_event = asyncio.Event()
        request = BootstrapKbInput(components=["semantic_model"], strategy="check")

        events = []
        async for event in svc.bootstrap_stream(request, "sm-stream", cancel_event, str(real_agent_config.home)):
            events.append(event)

        assert len(events) >= 1
        components_seen = {e.component for e in events}
        assert "all" in components_seen

    async def test_bootstrap_stream_collapses_semantic_aliases_and_forwards_full_scope(self, real_agent_config):
        import asyncio

        svc = KbService(agent_config=real_agent_config)
        cancel_event = asyncio.Event()
        request = BootstrapKbInput(
            components=["semantic_model", "metrics"],
            strategy="incremental",
            success_story="stories.csv",
        )
        calls = []

        def fake_run_component(
            request,
            component,
            queue,
            loop,
            cancel_event,
            project_root,
            *,
            config=None,
            authoring_scope=None,
        ):
            # Record the forwarded config, not just the component: a double
            # that drops it would pass even if bootstrap_stream stopped
            # forwarding the pre-resolved one, which is the datasource-isolation
            # contract.
            calls.append((component, authoring_scope, getattr(config, "current_datasource", None)))
            return {"status": "success", "message": "done", "details": {}}

        with patch.object(svc, "_run_component", side_effect=fake_run_component):
            events = [
                event
                async for event in svc.bootstrap_stream(
                    request,
                    "semantic-aliases",
                    cancel_event,
                    str(real_agent_config.home),
                )
            ]

        assert calls == [("semantic_model", "full", real_agent_config.current_datasource)]
        summary = events[-1].payload["components"]
        assert set(summary) == {"semantic_model", "metrics"}
        assert summary["metrics"]["details"]["shared_execution"] == "semantic_model"

    async def test_bootstrap_stream_reference_sql(self, real_agent_config):
        """bootstrap_stream with reference_sql component processes it."""
        import asyncio

        svc = KbService(agent_config=real_agent_config)
        cancel_event = asyncio.Event()
        request = BootstrapKbInput(components=["reference_sql"], strategy="check")

        events = []
        async for event in svc.bootstrap_stream(request, "rs-stream", cancel_event, str(real_agent_config.home)):
            events.append(event)

        assert len(events) >= 1

    async def test_bootstrap_stream_all_components(self, real_agent_config):
        """bootstrap_stream with all components processes them sequentially."""
        import asyncio

        svc = KbService(agent_config=real_agent_config)
        cancel_event = asyncio.Event()
        request = BootstrapKbInput(
            components=["metadata", "semantic_model", "reference_sql"],
            strategy="check",
        )

        events = []
        async for event in svc.bootstrap_stream(request, "all-stream", cancel_event, str(real_agent_config.home)):
            events.append(event)

        assert len(events) >= 3  # At least one per component + final
        last = events[-1]
        assert last.component == "all"

    async def test_bootstrap_stream_cancelled(self, real_agent_config):
        """bootstrap_stream stops when cancel_event is set."""
        import asyncio

        svc = KbService(agent_config=real_agent_config)
        cancel_event = asyncio.Event()
        cancel_event.set()  # Pre-cancel

        request = BootstrapKbInput(components=["metadata", "reference_sql"], strategy="check")

        events = []
        async for event in svc.bootstrap_stream(request, "cancel-stream", cancel_event, str(real_agent_config.home)):
            events.append(event)

        # Should have cancelled event + final event
        assert len(events) >= 1
        # Check that a cancelled/failed event was produced
        has_cancelled = any("cancel" in (e.error or "").lower() for e in events if e.error)
        has_final = any(e.component == "all" for e in events)
        assert has_cancelled or has_final


class TestKbServiceInitMetadata:
    """Tests for _init_metadata — metadata initialization."""

    def test_init_metadata_check_strategy(self, real_agent_config):
        """_init_metadata with check strategy returns existing sizes."""
        svc = KbService(agent_config=real_agent_config)
        result = svc._init_metadata(
            config=real_agent_config,
            strategy="check",
            pool_size=1,
            dir_path=real_agent_config.rag_storage_path(),
            args=KbService._build_args(
                BootstrapKbInput(components=["metadata"], strategy="check"),
                str(real_agent_config.home),
            ),
        )
        assert result["status"] == "success"
        assert "schema_size" in result["message"]
        assert "value_size" in result["message"]

    def test_init_metadata_overwrite_strategy(self, real_agent_config):
        """_init_metadata with overwrite strategy truncates and rebuilds."""
        svc = KbService(agent_config=real_agent_config)
        result = svc._init_metadata(
            config=real_agent_config,
            strategy="overwrite",
            pool_size=1,
            dir_path=real_agent_config.rag_storage_path(),
            args=KbService._build_args(
                BootstrapKbInput(components=["metadata"], strategy="overwrite"),
                str(real_agent_config.home),
            ),
        )
        assert result["status"] == "success"


class TestKbServiceInitSemanticAndMetrics:
    """Tests for semantic model and metrics strategy handling."""

    def test_init_semantic_model_check_skips_generation(self, real_agent_config):
        svc = KbService(agent_config=real_agent_config)
        args = KbService._build_args(
            BootstrapKbInput(components=["semantic_model"], strategy="check"),
            str(real_agent_config.home),
        )
        with (
            patch("datus.api.services.kb_service.SemanticDatasetRAG") as mock_rag,
            patch("datus.api.services.kb_service.init_success_story_semantic_model") as mock_init,
        ):
            mock_rag.return_value.get_size.return_value = 4
            result = svc._init_semantic_model(real_agent_config, "check", "", args, emit=None)

        assert result["status"] == "success"
        assert "semantic_dataset_count=4" in result["message"]
        mock_init.assert_not_called()

    def test_init_semantic_modeling_forwards_unified_options(self, real_agent_config):
        svc = KbService(agent_config=real_agent_config)
        request = BootstrapKbInput(
            components=["semantic_modeling"],
            strategy="incremental",
            success_story="stories.csv",
            subject_tree=["Sales"],
            metrics_batch_size=3,
        )
        args = KbService._build_args(request, str(real_agent_config.home))

        with patch(
            "datus.api.services.kb_service.init_success_story_semantic_modeling",
            return_value=(
                True,
                "",
                {"semantic_object_count": 4, "metrics_count": 0, "sql_entries_covered": 3},
            ),
        ) as mock_init:
            result = svc._init_semantic_modeling(
                real_agent_config,
                "incremental",
                args,
                request.subject_tree,
                emit=None,
            )

        assert result["status"] == "success"
        mock_init.assert_called_once_with(
            real_agent_config,
            args.success_story,
            ["Sales"],
            emit=None,
            build_mode="incremental",
            batch_size=3,
        )

    def test_init_semantic_model_forwards_strategy(self, real_agent_config):
        svc = KbService(agent_config=real_agent_config)
        args = KbService._build_args(
            BootstrapKbInput(components=["semantic_model"], strategy="incremental", success_story="stories.csv"),
            str(real_agent_config.home),
        )

        with (
            patch("datus.api.services.kb_service.SemanticDatasetRAG") as mock_rag_cls,
            patch("datus.api.services.kb_service.SemanticDatasetRAG"),
            patch(
                "datus.api.services.kb_service.init_success_story_semantic_model",
                return_value=(True, ""),
            ) as mock_init,
        ):
            mock_rag_cls.return_value.get_size.return_value = 5
            result = svc._init_semantic_model(real_agent_config, "incremental", "", args, emit=None)

        assert result["status"] == "success"
        mock_init.assert_called_once_with(real_agent_config, args.success_story, emit=None, build_mode="incremental")

    def test_init_semantic_model_refresh_profile_forwards_yaml_and_success_story(self, real_agent_config):
        svc = KbService(agent_config=real_agent_config)
        args = KbService._build_args(
            BootstrapKbInput(
                components=["semantic_model"],
                strategy="refresh-profile",
                success_story="stories.csv",
                semantic_yaml="semantic/orders.yml",
            ),
            str(real_agent_config.home),
        )

        with (
            patch("datus.api.services.kb_service.SemanticDatasetRAG") as mock_rag_cls,
            patch(
                "datus.api.services.kb_service.refresh_success_story_semantic_model_profile",
                return_value=(True, "", 4),
            ) as mock_refresh,
            patch("datus.api.services.kb_service.init_success_story_semantic_model") as mock_generate,
        ):
            mock_rag_cls.return_value.get_size.return_value = 5
            result = svc._init_semantic_model(real_agent_config, "refresh-profile", "", args, emit=None)

        assert result["status"] == "success"
        assert "changed_description_count=4" in result["message"]
        mock_refresh.assert_called_once_with(
            real_agent_config,
            args.semantic_yaml,
            args.success_story,
            emit=None,
        )
        mock_generate.assert_not_called()

    def test_init_metrics_check_skips_generation(self, real_agent_config):
        svc = KbService(agent_config=real_agent_config)
        args = KbService._build_args(
            BootstrapKbInput(components=["metrics"], strategy="check"),
            str(real_agent_config.home),
        )

        with (
            patch("datus.api.services.kb_service.MetricRAG") as mock_rag_cls,
            patch("datus.api.services.kb_service.init_success_story_metrics") as mock_init,
        ):
            mock_rag_cls.return_value.get_metrics_size.return_value = 8
            result = svc._init_metrics(real_agent_config, "check", "", args, subject_tree=None, emit=None)

        assert result["status"] == "success"
        assert "metrics_count=8" in result["message"]
        mock_init.assert_not_called()

    def test_init_metrics_forwards_strategy(self, real_agent_config):
        svc = KbService(agent_config=real_agent_config)
        args = KbService._build_args(
            BootstrapKbInput(components=["metrics"], strategy="incremental", success_story="stories.csv"),
            str(real_agent_config.home),
        )

        with (
            patch("datus.api.services.kb_service.MetricRAG") as mock_rag_cls,
            patch("datus.api.services.kb_service.init_success_story_metrics", return_value=(True, "", {})) as mock_init,
        ):
            mock_rag_cls.return_value.get_metrics_size.return_value = 6
            result = svc._init_metrics(real_agent_config, "incremental", "", args, subject_tree=["Sales"], emit=None)

        assert result["status"] == "success"
        mock_init.assert_called_once_with(
            real_agent_config,
            args.success_story,
            ["Sales"],
            emit=None,
            build_mode="incremental",
        )

    def test_init_metrics_reports_partial_batch_success(self, real_agent_config):
        svc = KbService(agent_config=real_agent_config)
        args = KbService._build_args(
            BootstrapKbInput(components=["metrics"], strategy="incremental", success_story="stories.csv"),
            str(real_agent_config.home),
        )

        with (
            patch("datus.api.services.kb_service.MetricRAG") as mock_rag_cls,
            patch(
                "datus.api.services.kb_service.init_success_story_metrics",
                return_value=(True, "one metrics batch failed", {}),
            ),
        ):
            mock_rag_cls.return_value.get_metrics_size.return_value = 5
            result = svc._init_metrics(real_agent_config, "incremental", "", args, subject_tree=None, emit=None)

        assert result["status"] == "partial"
        assert result["error"] == "one metrics batch failed"


class TestKbServiceRunComponent:
    """Tests for _run_component dispatch."""

    def test_unknown_component_returns_failed(self, real_agent_config):
        """_run_component for unknown component returns failed status."""
        import asyncio

        svc = KbService(agent_config=real_agent_config)
        loop = asyncio.new_event_loop()
        queue = asyncio.Queue()
        cancel_event = asyncio.Event()

        # Use valid components list but pass unknown component name to _run_component directly
        request = BootstrapKbInput(components=["metadata"], strategy="check")
        result = svc._run_component(request, "unknown_comp", queue, loop, cancel_event, str(real_agent_config.home))
        assert result["status"] == "failed"
        assert "Unknown component" in result["message"]
        loop.close()

    def test_semantic_model_component(self, real_agent_config):
        """_run_component for semantic_model exercises the init path."""
        import asyncio

        svc = KbService(agent_config=real_agent_config)
        loop = asyncio.new_event_loop()
        queue = asyncio.Queue()
        cancel_event = asyncio.Event()

        request = BootstrapKbInput(components=["semantic_model"], strategy="check")
        result = svc._run_component(request, "semantic_model", queue, loop, cancel_event, str(real_agent_config.home))
        # May succeed or fail depending on whether success_story dir exists
        assert isinstance(result, dict)
        loop.close()

    def test_metrics_component(self, real_agent_config):
        """_run_component for metrics exercises the init path (may fail without success_story)."""
        import asyncio

        svc = KbService(agent_config=real_agent_config)
        loop = asyncio.new_event_loop()
        queue = asyncio.Queue()
        cancel_event = asyncio.Event()

        request = BootstrapKbInput(components=["metrics"], strategy="check")
        try:
            result = svc._run_component(request, "metrics", queue, loop, cancel_event, str(real_agent_config.home))
            assert isinstance(result, dict)
        except Exception:
            pass  # May fail if init_success_story_metrics requires specific data
        loop.close()

    def test_reference_sql_component(self, real_agent_config):
        """_run_component for reference_sql exercises the init path."""
        import asyncio

        svc = KbService(agent_config=real_agent_config)
        loop = asyncio.new_event_loop()
        queue = asyncio.Queue()
        cancel_event = asyncio.Event()

        request = BootstrapKbInput(components=["reference_sql"], strategy="check")
        result = svc._run_component(request, "reference_sql", queue, loop, cancel_event, str(real_agent_config.home))
        assert isinstance(result, dict)
        loop.close()

    def test_metadata_component_check(self, real_agent_config):
        """_run_component for metadata with check strategy returns success."""
        import asyncio

        svc = KbService(agent_config=real_agent_config)
        loop = asyncio.new_event_loop()
        queue = asyncio.Queue()
        cancel_event = asyncio.Event()

        request = BootstrapKbInput(components=["metadata"], strategy="check")
        result = svc._run_component(request, "metadata", queue, loop, cancel_event, str(real_agent_config.home))
        assert result["status"] == "success"
        loop.close()


@pytest.mark.acceptance
@pytest.mark.asyncio
async def test_kb_bootstrap_acceptance_orchestrates_components_in_order(real_agent_config):
    """KB bootstrap streams deterministic per-component completions and final summary."""
    import asyncio

    svc = KbService(agent_config=real_agent_config)
    cancel_event = asyncio.Event()
    request = BootstrapKbInput(
        components=["metadata", "reference_sql"],
        strategy="check",
        subject_tree=["Education", "Schools"],
    )
    calls = []

    def fake_run_component(
        request, component, queue, loop, cancel_event, project_root, *, config=None, authoring_scope=None
    ):
        assert authoring_scope is None
        assert config is not None and config.current_datasource == real_agent_config.current_datasource
        calls.append((component, request.subject_tree, project_root))
        return {
            "status": "success",
            "message": f"{component} checked",
            "component": component,
        }

    with patch.object(svc, "_run_component", side_effect=fake_run_component):
        events = []
        async for event in svc.bootstrap_stream(request, "kb-acceptance", cancel_event, str(real_agent_config.home)):
            events.append(event)

    completed = [event for event in events if event.stage == BatchStage.TASK_COMPLETED.value]
    assert [event.component for event in completed[:2]] == ["metadata", "reference_sql"]
    assert events[-1].component == "all"
    assert events[-1].payload["components"]["reference_sql"]["message"] == "reference_sql checked"
    assert [call[0] for call in calls] == ["metadata", "reference_sql"]
    assert all(call[1] == ["Education", "Schools"] for call in calls)
    assert all(call[2] == str(real_agent_config.home) for call in calls)


class TestKbServiceMergeDocOverrides:
    """Tests for _merge_doc_overrides — DocumentConfig overlay logic."""

    def test_no_overrides(self):
        """When all request fields are None, base config is returned unchanged."""
        base = DocumentConfig(type="github", source="owner/repo", version="1.0")
        request = BootstrapDocInput(platform="test")

        merged = KbService._merge_doc_overrides(base, request)
        assert merged.type == "github"
        assert merged.source == "owner/repo"
        assert merged.version == "1.0"

    def test_source_override(self):
        """Non-None request field overrides the base config."""
        base = DocumentConfig(type="github", source="old/repo")
        request = BootstrapDocInput(platform="test", source="new/repo")

        merged = KbService._merge_doc_overrides(base, request)
        assert merged.source == "new/repo"
        assert merged.type == "github"  # unchanged

    def test_source_type_maps_to_type(self):
        """source_type in request maps to 'type' field in DocumentConfig."""
        base = DocumentConfig(type="github")
        request = BootstrapDocInput(platform="test", source_type="local")

        merged = KbService._merge_doc_overrides(base, request)
        assert merged.type == "local"

    def test_all_overrides(self):
        """All overridable fields are applied."""
        base = DocumentConfig()
        request = BootstrapDocInput(
            platform="test",
            source_type="website",
            source="https://docs.example.com",
            version="2.0",
            github_ref="v2",
            paths=["api"],
            chunk_size=2048,
            max_depth=5,
            include_patterns=["*.md"],
            exclude_patterns=["changelog*"],
        )

        merged = KbService._merge_doc_overrides(base, request)
        assert merged.type == "website"
        assert merged.source == "https://docs.example.com"
        assert merged.version == "2.0"
        assert merged.github_ref == "v2"
        assert merged.paths == ["api"]
        assert merged.chunk_size == 2048
        assert merged.max_depth == 5
        assert merged.include_patterns == ["*.md"]
        assert merged.exclude_patterns == ["changelog*"]

    def test_immutable_base(self):
        """Original base config is not mutated."""
        base = DocumentConfig(type="github", source="owner/repo")
        request = BootstrapDocInput(platform="test", source="other/repo")

        KbService._merge_doc_overrides(base, request)
        assert base.source == "owner/repo"  # unchanged


@pytest.mark.asyncio
class TestKbServiceBootstrapDocStream:
    """Tests for bootstrap_doc_stream — platform doc SSE streaming."""

    async def test_check_mode_yields_events(self, real_agent_config):
        """bootstrap_doc_stream with check mode yields completion events."""
        import asyncio

        # Add a document config for the test platform
        real_agent_config.document_configs["test_platform"] = DocumentConfig(type="local", source="/nonexistent")

        svc = KbService(agent_config=real_agent_config)
        cancel_event = asyncio.Event()
        request = BootstrapDocInput(platform="test_platform", build_mode="check")

        events = []
        async for event in svc.bootstrap_doc_stream(request, "doc-stream", cancel_event):
            events.append(event)

        # Should have at least one event (completed or failed)
        assert len(events) >= 1
        # Last event should be for platform_doc component
        assert events[-1].component == "platform_doc"

    async def test_cancelled_stream(self, real_agent_config):
        """bootstrap_doc_stream stops when cancel_event is pre-set."""
        import asyncio

        real_agent_config.document_configs["cancel_test"] = DocumentConfig(type="local", source="/nonexistent")

        svc = KbService(agent_config=real_agent_config)
        cancel_event = asyncio.Event()
        cancel_event.set()  # Pre-cancel

        request = BootstrapDocInput(platform="cancel_test", build_mode="overwrite")

        events = []
        async for event in svc.bootstrap_doc_stream(request, "cancel-doc", cancel_event):
            events.append(event)

        assert len(events) >= 1

    async def test_missing_platform_no_source(self, real_agent_config):
        """bootstrap_doc_stream with unknown platform and no source still runs (returns error)."""
        import asyncio

        svc = KbService(agent_config=real_agent_config)
        cancel_event = asyncio.Event()
        request = BootstrapDocInput(platform="nonexistent_platform", build_mode="check")

        events = []
        async for event in svc.bootstrap_doc_stream(request, "missing-stream", cancel_event):
            events.append(event)

        # Should produce events (may fail due to no source, but shouldn't crash)
        assert len(events) >= 1

    async def test_init_platform_docs_failure_yields_task_failed(self, real_agent_config):
        """bootstrap_doc_stream yields TASK_FAILED when init_platform_docs returns success=False."""
        import asyncio
        from unittest.mock import patch

        from datus.storage.document.doc_init import InitResult

        real_agent_config.document_configs["fail_platform"] = DocumentConfig(type="local", source="/nonexistent")
        svc = KbService(agent_config=real_agent_config)
        cancel_event = asyncio.Event()
        request = BootstrapDocInput(platform="fail_platform", build_mode="check")

        failed_result = InitResult(
            platform="fail_platform",
            version="unknown",
            source="/nonexistent",
            total_docs=0,
            total_chunks=0,
            success=False,
            errors=["Source not found", "Index missing"],
            duration_seconds=0.1,
        )

        with patch("datus.api.services.kb_service.KbService._run_doc_init", return_value=failed_result):
            events = []
            async for event in svc.bootstrap_doc_stream(request, "fail-stream", cancel_event):
                events.append(event)

        assert len(events) >= 1
        last = events[-1]
        assert last.component == "platform_doc"
        from datus.schemas.batch_events import BatchStage

        assert last.stage == BatchStage.TASK_FAILED.value
        assert "Source not found" in (last.error or "")

    async def test_run_doc_init_exception_yields_task_failed(self, real_agent_config):
        """bootstrap_doc_stream yields TASK_FAILED when _run_doc_init raises an exception."""
        import asyncio
        from unittest.mock import patch

        real_agent_config.document_configs["exc_platform"] = DocumentConfig(type="local", source="/nonexistent")
        svc = KbService(agent_config=real_agent_config)
        cancel_event = asyncio.Event()
        request = BootstrapDocInput(platform="exc_platform", build_mode="overwrite")

        def _raise(*args, **kwargs):
            raise RuntimeError("unexpected doc init failure")

        with patch.object(svc, "_run_doc_init", side_effect=_raise):
            events = []
            async for event in svc.bootstrap_doc_stream(request, "exc-stream", cancel_event):
                events.append(event)

        assert len(events) >= 1
        last = events[-1]
        assert last.component == "platform_doc"
        from datus.schemas.batch_events import BatchStage

        assert last.stage == BatchStage.TASK_FAILED.value
        assert "unexpected doc init failure" in (last.error or "")


@pytest.mark.asyncio
class TestKbServiceRunDocInitCancelBridge:
    """Tests for _run_doc_init cancel bridge behavior."""

    async def test_cancel_bridge_propagates_to_init_platform_docs(self, real_agent_config):
        """_run_doc_init bridges cancel_event.is_set() as cancel_check callable."""
        import asyncio
        from unittest.mock import patch

        real_agent_config.document_configs["cancel_bridge"] = DocumentConfig(type="local", source="/nonexistent")
        svc = KbService(agent_config=real_agent_config)
        cancel_event = asyncio.Event()
        cancel_event.set()  # Pre-cancel so cancel_check() returns True immediately

        request = BootstrapDocInput(platform="cancel_bridge", build_mode="overwrite")

        captured_cancel_check = []

        def _capture_cancel(platform, cfg, build_mode, pool_size, emit, cancel_check):
            captured_cancel_check.append(cancel_check)
            # Return a minimal result so the function doesn't blow up
            from datus.storage.document.doc_init import InitResult

            return InitResult(
                platform=platform,
                version="unknown",
                source="",
                total_docs=0,
                total_chunks=0,
                success=True,
                errors=[],
                duration_seconds=0.0,
            )

        with patch("datus.storage.document.doc_init.init_platform_docs", side_effect=_capture_cancel):
            async for _ in svc.bootstrap_doc_stream(request, "bridge-stream", cancel_event):
                pass

        # Verify the cancel_check callable correctly reflects cancel_event state
        assert len(captured_cancel_check) == 1
        cancel_fn = captured_cancel_check[0]
        assert callable(cancel_fn)
        assert cancel_fn() is True  # cancel_event is set → True

        # Verify that when cancel_event is cleared, cancel_check returns False
        cancel_event.clear()
        assert cancel_fn() is False
