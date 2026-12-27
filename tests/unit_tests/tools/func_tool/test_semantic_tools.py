"""What the program asks of SemanticTools. The agent's tools are in ``test_dosi_tools``."""

import hashlib
import json
from enum import Enum
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from datus.configuration.agent_config import AgentConfig, DbConfig
from datus.tools.func_tool.base import FuncToolResult, normalize_null
from datus.tools.func_tool.generation_evidence import GenerationEvidence
from datus.tools.func_tool.semantic_tools import SemanticTools, _run_async
from datus.tools.registry.dosi_catalog import DOSI_ONTOLOGY_GROUPS
from datus.tools.semantic_tools.models import QueryResult
from tests.conftest import TEST_DATA_DIR


def _keep(tool, value, **metadata):
    """Keep a result of the metric ``revenue``, and return its id."""
    return tool._cache_query_metrics_result(["revenue"], [{"revenue": value}], metadata, metric_names=["revenue"])


class _Severity(Enum):
    ERROR = "error"


class TestSemanticToolsGenerationEvidence:
    def test_missing_success_key_is_not_success(self):
        evidence = GenerationEvidence()

        evidence.record_validation_result({"result": {"valid": True, "issues": []}})
        evidence.record_metric_dry_run(["revenue"], {"result": {"metadata": {"sql": "SELECT 1"}}})

        assert evidence.validation_passed is False
        assert evidence.metric_sqls == {}

    def test_attr_payload_metadata_is_recorded(self):
        evidence = GenerationEvidence()
        payload = Mock()
        payload.metadata = {"sql": "SELECT 1"}
        result = FuncToolResult(success=1, result=payload)

        evidence.record_metric_dry_run(["revenue"], result)

        assert evidence.metric_sqls == {"revenue": "SELECT 1"}

    def test_single_sql_fallback_not_fanned_out_to_multiple_metrics(self):
        evidence = GenerationEvidence()
        result = FuncToolResult(success=1, result={"metadata": {"sql": "SELECT 1"}})

        evidence.record_metric_dry_run(["revenue", "cost"], result)

        assert evidence.metric_sqls == {"__query_metrics_dry_run__": "SELECT 1"}


class TestNormalizeNull:
    """Tests for normalize_null utility function."""

    @pytest.mark.parametrize(
        "value",
        [None, "null", "None", "NULL", "Null", "NONE", "none", "", "  ", "\t"],
    )
    def test_null_variants_return_none(self, value):
        assert normalize_null(value) is None

    @pytest.mark.parametrize(
        "value, expected",
        [
            ("2024-01-01", "2024-01-01"),
            ("hello", "hello"),
            (42, 42),
            (0, 0),
        ],
    )
    def test_valid_value_passes_through(self, value, expected):
        assert normalize_null(value) == expected


@pytest.fixture
def semantic_tools():
    """Create a SemanticTools instance with mocked dependencies."""
    with (
        patch("datus.tools.func_tool.semantic_tools.MetricRAG"),
    ):
        from datus.tools.func_tool.semantic_tools import SemanticTools

        mock_config = Mock()
        mock_config.active_model.return_value.model = "gpt-4o"
        mock_config.current_datasource = "ns1"
        mock_config.active_plugin_names.return_value = set()
        mock_config.policy_context = {}
        mock_config.runtime_db_context.return_value = {}
        mock_config.current_db_config.return_value = None
        mock_config.path_manager.semantic_model_path.return_value = "/tmp/models"
        tool = SemanticTools(agent_config=mock_config)
        tool.metric_rag.datasource_id = mock_config.current_datasource
        return tool


@pytest.fixture
def mock_runtime(semantic_tools):
    """Set up a mock Dosi runtime on the SemanticTools instance."""
    runtime = Mock()
    semantic_tools._runtime = runtime
    semantic_tools._runtime_context_key = None
    return runtime


@pytest.mark.usefixtures("mock_runtime")
class TestQueryMetrics:
    def test_query_metrics_passes_dosi_parameter_bindings(self, semantic_tools):
        calls = {}

        class _Runtime:
            service_type = "dosi"

            async def query_metrics(self, metrics, params=None, **kwargs):
                calls["metrics"] = metrics
                calls["params"] = params
                return QueryResult(columns=["revenue"], data=[{"revenue": 1}])

        semantic_tools._runtime = _Runtime()
        result = semantic_tools.query_metrics(
            metrics=["revenue"],
            params={"regions": ["APAC", "EMEA"], "threshold": 100},
        )

        assert result.success == 1
        assert calls == {
            "metrics": ["revenue"],
            "params": {"regions": ["APAC", "EMEA"], "threshold": 100},
        }

    def test_query_metrics_full_result_cache_is_bounded(self, semantic_tools):
        semantic_tools.MAX_QUERY_METRICS_RESULT_CACHE_SIZE = 2

        first, second, third = (_keep(semantic_tools, value) for value in (1, 2, 3))

        assert semantic_tools.get_cached_query_metrics_result(first) is None
        assert semantic_tools.get_cached_query_metrics_result(second)["row_count"] == 1
        assert semantic_tools.get_cached_query_metrics_result(third)["row_count"] == 1

    @pytest.mark.parametrize("metrics", [[], ["null", "", None], ""])
    def test_query_metrics_rejects_empty_metrics_before_runtime_call(self, semantic_tools, mock_runtime, metrics):
        """Legacy otherwise raises a cryptic ComputeMetricsNode assertion."""
        result = semantic_tools.query_metrics(metrics=metrics)

        assert result.success == 0
        assert "at least one metric name" in result.error
        mock_runtime.query_metrics.assert_not_called()

    def test_query_metrics_normalizes_string_arguments(self, semantic_tools, mock_runtime):
        """LLM tool calls may send a single string even when the schema says list."""
        query_result = QueryResult(columns=["revenue"], data=[{"revenue": 10}], metadata={})

        with patch("datus.tools.func_tool.semantic_tools._run_async", return_value=query_result):
            result = semantic_tools.query_metrics(
                metrics="revenue",
                dimensions="metric_time",
                order_by="-revenue",
            )

        assert result.success == 1
        mock_runtime.query_metrics.assert_called_once_with(
            metrics=["revenue"],
            dimensions=["metric_time"],
            time_start=None,
            time_end=None,
            time_granularity=None,
            where=None,
            limit=None,
            order_by=["-revenue"],
            dry_run=False,
        )

    @pytest.mark.parametrize("limit", ["", " ", "null", "None"])
    def test_query_metrics_normalizes_null_limit(self, semantic_tools, mock_runtime, limit):
        """LLM null placeholders must not reach runtimes as a present limit."""
        query_result = QueryResult(columns=["revenue"], data=[{"revenue": 10}], metadata={})

        with patch("datus.tools.func_tool.semantic_tools._run_async", return_value=query_result):
            result = semantic_tools.query_metrics(metrics=["revenue"], limit=limit)

        assert result.success == 1
        assert mock_runtime.query_metrics.call_args.kwargs["limit"] is None

    def test_query_metrics_delegates_dimension_validation_to_runtime(self, semantic_tools, mock_runtime):
        """Dimension metadata is advisory; the backend validates the requested query."""
        query_result = QueryResult(
            columns=["supplier_nation", "discount_rate"],
            data=[{"supplier_nation": "CN", "discount_rate": 0.1}],
            metadata={},
        )

        with patch("datus.tools.func_tool.semantic_tools._run_async", return_value=query_result):
            result = semantic_tools.query_metrics(
                metrics=["shipped_revenue", "discount_rate"],
                dimensions=["supplier_nation"],
            )

        assert result.success == 1
        mock_runtime.get_dimensions.assert_not_called()
        mock_runtime.query_metrics.assert_called_once_with(
            metrics=["shipped_revenue", "discount_rate"],
            dimensions=["supplier_nation"],
            time_start=None,
            time_end=None,
            time_granularity=None,
            where=None,
            limit=None,
            order_by=None,
            dry_run=False,
        )

    def test_query_metrics_delegates_time_granularity_validation_to_runtime(self, semantic_tools, mock_runtime):
        """Advertised grains are hints; the runtime validates explicit requests."""
        query_result = QueryResult(
            columns=["order_date__month", "orders"],
            data=[{"order_date__month": "2024-01-01", "orders": 10}],
            metadata={},
        )

        with patch("datus.tools.func_tool.semantic_tools._run_async", return_value=query_result):
            result = semantic_tools.query_metrics(
                metrics=["orders"],
                dimensions=["order_date"],
                time_granularity="month",
            )

        assert result.success == 1
        mock_runtime.get_dimensions.assert_not_called()
        mock_runtime.query_metrics.assert_called_once_with(
            metrics=["orders"],
            dimensions=["order_date"],
            time_start=None,
            time_end=None,
            time_granularity="month",
            where=None,
            limit=None,
            order_by=None,
            dry_run=False,
        )

    def test_query_metrics_runtime_exception(self, semantic_tools):
        """Test query_metrics handles runtime exceptions gracefully."""
        with patch(
            "datus.tools.func_tool.semantic_tools._run_async",
            side_effect=Exception("Connection timeout"),
        ):
            result = semantic_tools.query_metrics(metrics=["revenue"])

        assert result.success == 0
        assert "Connection timeout" in result.error

    def test_query_metrics_dry_run_keeps_the_compiled_sql_body(self, semantic_tools):
        """dry_run exists to return the SQL, and publish evidence hashes it."""
        query_result = QueryResult(columns=["sql"], data=[], metadata={"sql": "SELECT 1", "dry_run": True})

        with patch("datus.tools.func_tool.semantic_tools._run_async", return_value=query_result):
            result = semantic_tools.query_metrics(metrics=["revenue"], dry_run=True)

        assert result.result["metadata"]["sql"] == "SELECT 1"
        assert "sql_sha256" not in result.result["metadata"]

    def test_query_metrics_dry_run_records_compiled_sql(self, semantic_tools):
        evidence = GenerationEvidence()
        semantic_tools.generation_evidence = evidence
        query_result = QueryResult(
            columns=[],
            data=[],
            metadata={"sql": "SELECT SUM(revenue) AS revenue FROM orders"},
        )

        with patch("datus.tools.func_tool.semantic_tools._run_async", return_value=query_result):
            result = semantic_tools.query_metrics(
                metrics=["revenue"],
                dimensions=["customer_segment"],
                time_granularity="month",
                dry_run=True,
            )

        assert result.success == 1
        assert evidence.metric_sqls == {"revenue": "SELECT SUM(revenue) AS revenue FROM orders"}

    def test_query_metrics_non_dry_run_does_not_record_metric_sql(self, semantic_tools):
        evidence = GenerationEvidence()
        semantic_tools.generation_evidence = evidence
        query_result = QueryResult(columns=[], data=[], metadata={"sql": "SELECT 1"})

        with patch("datus.tools.func_tool.semantic_tools._run_async", return_value=query_result):
            result = semantic_tools.query_metrics(metrics=["revenue"], dry_run=False)

        assert result.success == 1
        assert evidence.metric_sqls == {}

    def test_query_metrics_drops_non_serializable_metadata(self, semantic_tools):
        """Test that non-JSON-serializable metadata values are dropped."""

        class FakePlan:
            def __str__(self):
                return "<FakePlan: node1 -> node2>"

        query_result = QueryResult(
            columns=["revenue"],
            data=[{"revenue": 100}],
            metadata={"dataflow_plan": FakePlan(), "sql": "SELECT 1", "count": 42},
        )

        with patch("datus.tools.func_tool.semantic_tools._run_async", return_value=query_result):
            result = semantic_tools.query_metrics(metrics=["revenue"], dry_run=True)

        assert result.success == 1
        meta = result.result["metadata"]
        # A dry run keeps its metadata: non-serializable entries are dropped,
        # serializable ones pass through.
        assert "dataflow_plan" not in meta
        assert meta["sql"] == "SELECT 1"
        assert meta["count"] == 42

    def test_query_metrics_passes_dosi_parameters(self, semantic_tools, mock_runtime):
        """Test that Dosi query parameters reach the runtime."""
        query_result = QueryResult(columns=["x"], data=[{"x": 1}], metadata={})

        with patch("datus.tools.func_tool.semantic_tools._run_async", return_value=query_result):
            result = semantic_tools.query_metrics(
                metrics=["revenue"],
                dimensions=["region"],
                time_start="2024-01-01",
                time_end="2024-02-01",
                time_granularity="day",
                where="region = 'US'",
                limit=100,
                order_by=["-revenue"],
                dry_run=True,
            )

            # Verify runtime.query_metrics was called with correct parameters
            mock_runtime.query_metrics.assert_called_once_with(
                metrics=["revenue"],
                dimensions=["region"],
                time_start="2024-01-01",
                time_end="2024-02-01",
                time_granularity="day",
                where="region = 'US'",
                limit=100,
                order_by=["-revenue"],
                dry_run=True,
            )

            assert result.success == 1
            assert (result.result["columns"], result.result["data"]) == (["x"], [{"x": 1}])

    def test_metric_datasets_maps_names_from_catalog_metadata(self, semantic_tools):
        """The runtime reports which datasets each metric reads."""
        metrics = [
            SimpleNamespace(name="revenue", metadata={"datasets": ["orders"]}),
            SimpleNamespace(name="signups", metadata={"datasets": ["users"]}),
        ]
        semantic_tools._runtime = SimpleNamespace(list_metrics=lambda limit, offset: metrics if offset == 0 else [])
        with patch("datus.tools.func_tool.semantic_tools._run_async", side_effect=lambda coro: coro):
            assert semantic_tools.metric_datasets() == {"revenue": ["orders"], "signups": ["users"]}

    def test_metric_datasets_reads_until_an_empty_page(self, semantic_tools):
        """A truncated read would hide metrics from a policy that scopes by dataset."""
        pages = [
            [SimpleNamespace(name="a", metadata={"datasets": ["orders"]})],
            [SimpleNamespace(name="b", metadata={"datasets": ["users"]})],
            [],
        ]
        offsets = []

        def list_metrics(limit, offset):
            offsets.append(offset)
            return pages[len(offsets) - 1]

        semantic_tools._runtime = SimpleNamespace(list_metrics=list_metrics)
        with patch("datus.tools.func_tool.semantic_tools._run_async", side_effect=lambda coro: coro):
            mapping = semantic_tools.metric_datasets()

        assert offsets == [0, 1, 2]
        assert mapping == {"a": ["orders"], "b": ["users"]}

    def test_metric_datasets_keeps_paging_when_the_runtime_caps_the_page(self, semantic_tools):
        """An runtime may honour offset while returning fewer rows than requested."""
        served = []

        def list_metrics(limit, offset):
            served.append((limit, offset))
            if offset >= 3:
                return []
            return [SimpleNamespace(name=f"m{offset}", metadata={"datasets": ["orders"]})]

        semantic_tools._runtime = SimpleNamespace(list_metrics=list_metrics)
        with patch("datus.tools.func_tool.semantic_tools._run_async", side_effect=lambda coro: coro):
            mapping = semantic_tools.metric_datasets()

        assert [offset for _, offset in served] == [0, 1, 2, 3]
        assert sorted(mapping) == ["m0", "m1", "m2"]

    def test_metric_datasets_gives_up_on_an_runtime_that_ignores_offset(self, semantic_tools):
        """An incomplete map must not look like a complete one."""
        semantic_tools._runtime = SimpleNamespace(
            list_metrics=lambda limit, offset: [SimpleNamespace(name="m", metadata={"datasets": ["orders"]})]
        )
        with (
            patch("datus.tools.func_tool.semantic_tools._run_async", side_effect=lambda coro: coro),
            patch.object(SemanticTools, "_metric_catalog_paging", return_value=(500, 3)),
        ):
            assert semantic_tools.metric_datasets() is None

    def test_metric_datasets_accepts_a_catalog_that_exactly_fills_the_bound(self, semantic_tools):
        """Filling the page bound is not the same as exceeding it."""
        max_pages = 3

        def list_metrics(limit, offset):
            if offset >= max_pages:
                return []
            return [SimpleNamespace(name=f"m{offset}", metadata={"datasets": ["orders"]})]

        semantic_tools._runtime = SimpleNamespace(list_metrics=AsyncMock(side_effect=list_metrics))
        with patch.object(SemanticTools, "_metric_catalog_paging", return_value=(1, max_pages)):
            mapping = semantic_tools.metric_datasets()

        assert sorted(mapping) == ["m0", "m1", "m2"]

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("orders", ["orders"]),
            (["orders", "users"], ["orders", "users"]),
            (["orders", "", "  "], ["orders"]),
            (["orders", None, 1], ["orders"]),
            (None, []),
            (42, []),
        ],
    )
    def test_metric_datasets_normalizes_the_reported_shape(self, semantic_tools, raw, expected):
        """A lone string names one dataset; iterating it would yield characters."""
        metrics = [SimpleNamespace(name="revenue", metadata={"datasets": raw})]
        semantic_tools._runtime = SimpleNamespace(list_metrics=lambda limit, offset: metrics if offset == 0 else [])
        with patch("datus.tools.func_tool.semantic_tools._run_async", side_effect=lambda coro: coro):
            assert semantic_tools.metric_datasets() == {"revenue": expected}

    def test_metric_datasets_keeps_metrics_without_dataset_information(self, semantic_tools):
        """A metric reported without dataset information maps to an empty list."""
        metrics = [SimpleNamespace(name="orphan", metadata={})]
        semantic_tools._runtime = SimpleNamespace(list_metrics=lambda limit, offset: metrics if offset == 0 else [])
        with patch("datus.tools.func_tool.semantic_tools._run_async", side_effect=lambda coro: coro):
            assert semantic_tools.metric_datasets() == {"orphan": []}

    def test_metric_datasets_without_an_runtime_is_none(self, semantic_tools):
        """An unavailable catalog is distinct from a readable empty one."""
        with patch.object(type(semantic_tools), "runtime", property(lambda self: None)):
            assert semantic_tools.metric_datasets() is None

    @pytest.mark.parametrize("reported", [None, ["orders"], "orders"])
    def test_metric_datasets_rejects_a_non_mapping_from_the_accessor(self, semantic_tools, reported):
        """An invalid provider result must not reach the transformer context."""
        semantic_tools._runtime = SimpleNamespace(metric_datasets=lambda: reported, list_metrics=lambda **kwargs: [])
        with patch("datus.tools.func_tool.semantic_tools._run_async", side_effect=lambda coro: coro):
            assert semantic_tools.metric_datasets() is None

    def test_metric_datasets_skips_unnamed_metrics_from_the_accessor(self, semantic_tools):
        """Both read paths drop metrics without a usable name."""
        semantic_tools._runtime = SimpleNamespace(
            metric_datasets=lambda: {None: ["x"], "": ["y"], " revenue ": ["orders"]},
            list_metrics=lambda **kwargs: [],
        )
        with patch("datus.tools.func_tool.semantic_tools._run_async", side_effect=lambda coro: coro):
            assert semantic_tools.metric_datasets() == {"revenue": ["orders"]}

    def test_metric_datasets_prefers_the_runtime_lightweight_accessor(self, semantic_tools):
        """The runtime may skip building a MetricDefinition per metric."""

        def fail_list_metrics(**kwargs):
            raise AssertionError("should not fall back to list_metrics")

        semantic_tools._runtime = SimpleNamespace(
            metric_datasets=lambda: {"revenue": ["orders"]},
            list_metrics=fail_list_metrics,
        )
        with patch("datus.tools.func_tool.semantic_tools._run_async", side_effect=lambda coro: coro):
            assert semantic_tools.metric_datasets() == {"revenue": ["orders"]}


@pytest.fixture
def semantic_tools_with_runtime():
    with (
        patch("datus.tools.func_tool.semantic_tools.MetricRAG"),
    ):
        from datus.tools.func_tool.semantic_tools import SemanticTools

        config = Mock()
        config.active_model.return_value.model = "gpt-4o"
        config.current_datasource = "ns1"
        config.runtime_db_context.return_value = {}
        config.current_db_config.return_value = None
        config.path_manager.semantic_model_path.return_value = "/tmp/models"
        tool = SemanticTools(agent_config=config)
        tool.metric_rag.datasource_id = config.current_datasource
        mock_runtime = Mock()
        tool._runtime = mock_runtime
        return tool, mock_runtime


# ---------------------------------------------------------------------------
# Extended tests
# ---------------------------------------------------------------------------


class TestRunAsync:
    def test_delegates_to_run_async_utility(self):
        mock_coro = Mock()
        with patch("datus.utils.async_utils.run_async", return_value="result") as mock_run:
            result = _run_async(mock_coro)
        mock_run.assert_called_once_with(mock_coro)
        assert result == "result"


class TestRuntimeLoading:
    def test_configured_runtime_load_failure_is_reported_when_tool_runs(self):
        with (
            patch("datus.tools.func_tool.semantic_tools.MetricRAG"),
            patch("datus.tools.func_tool.semantic_tools.DosiRuntime", side_effect=RuntimeError("bad yaml")),
        ):
            config = Mock()
            config.active_model.return_value.model = "gpt-4o"
            config.current_datasource = "ns1"
            config.current_db_config.return_value = None
            config.runtime_db_context.return_value = {}
            config.path_manager.semantic_model_path.return_value = "/tmp/models"
            tool = SemanticTools(agent_config=config)
            result = tool.validate_semantic()
        assert result.success == 0
        assert "bad yaml" in result.error


class TestRuntimeDbContext:
    def test_empty_schema_reaches_the_compiler_without_reusing_configured_defaults(self, semantic_tools):
        semantic_tools.agent_config.current_db_config.return_value = DbConfig(
            type="postgresql", database="analytics", schema="tenant_a"
        )
        semantic_tools.set_runtime_db_context({"database": "analytics", "schema": ""})
        with patch("datus.tools.func_tool.semantic_tools.DosiRuntime") as runtime:
            assert semantic_tools.runtime is runtime.return_value
        assert "schema" not in runtime.call_args.args[0].db_config

    @pytest.mark.parametrize("db_type", ["mysql", "postgresql"])
    @pytest.mark.parametrize("auth", [{"auth_mode": "iam"}, {"secret_ref": "test/database"}])
    def test_runtime_preserves_aurora_profile(self, semantic_tools, db_type, auth):
        db_config = DbConfig.filter_kwargs(
            DbConfig,
            {
                "type": db_type,
                "host": "writer.example",
                "database": "configured_db",
                "aurora": True,
                "aws": {"region": "us-east-1", "profile": "test"},
                "secret_cache_ttl_seconds": 300,
                **auth,
            },
        )
        semantic_tools.agent_config.current_db_config.return_value = db_config
        semantic_tools.set_runtime_db_context({"database": "runtime_db"})

        with patch("datus.tools.func_tool.semantic_tools.DosiRuntime") as runtime:
            assert semantic_tools.runtime is runtime.return_value

        profile = runtime.call_args.args[0].db_config
        assert profile["type"] == db_type
        assert profile["aurora"] is True
        assert profile["aws"] == {"region": "us-east-1", "profile": "test"}
        assert profile["secret_cache_ttl_seconds"] == 300
        assert isinstance(profile["secret_cache_ttl_seconds"], int)
        assert profile["database"] == "runtime_db"
        for key, value in auth.items():
            assert profile[key] == value
        assert db_config.database == "configured_db"

    def test_normalize_runtime_context_handles_empty_and_aliases(self):
        assert SemanticTools._normalize_runtime_db_context(None) == {}
        assert SemanticTools._normalize_runtime_db_context({"database_name": " runtime_db "}) == {
            "database_name": "runtime_db",
            "database": "runtime_db",
        }

    def test_runtime_change_rebuilds_dosi_runtime(self):
        context = {"datasource": "warehouse", "database": "one"}

        with (
            patch("datus.tools.func_tool.semantic_tools.MetricRAG"),
            patch("datus.tools.func_tool.semantic_tools.DosiRuntime") as runtime,
        ):
            config = Mock()
            config.active_model.return_value.model = "gpt-4o"
            config.current_datasource = "warehouse"
            config.current_db_config.return_value = None
            config.path_manager.semantic_model_path.return_value = "/tmp/models"
            tool = SemanticTools(config, runtime_db_context_provider=lambda: context)
            first = tool.runtime
            assert tool.runtime is first
            assert runtime.call_args.args[0].db_config["database"] == "one"
            context["database"] = "two"
            assert tool.runtime is first
            assert runtime.call_count == 2
            assert runtime.call_args.args[0].db_config["database"] == "two"

    def test_selected_model_path_rebuilds_runtime(self, tmp_path):
        selected = {"path": str(tmp_path / "orders.yml")}
        with (
            patch("datus.tools.func_tool.semantic_tools.MetricRAG"),
            patch("datus.tools.func_tool.semantic_tools.DosiRuntime") as runtime,
        ):
            config = Mock()
            config.active_model.return_value.model = "gpt-4o"
            config.current_datasource = "warehouse"
            config.current_db_config.return_value = None
            config.runtime_db_context.return_value = {}
            config.path_manager.semantic_model_path.return_value = str(tmp_path)
            tool = SemanticTools(config, semantic_model_path_provider=lambda: selected["path"])
            first = tool.runtime
            assert runtime.call_args.args[0].semantic_model_path == selected["path"]
            selected["path"] = str(tmp_path / "finance.yml")
            assert tool.runtime is first
            assert runtime.call_count == 2
            assert runtime.call_args.args[0].semantic_model_path == selected["path"]

    def test_runtime_context_provider_failure_returns_empty_context(self):
        with patch("datus.tools.func_tool.semantic_tools.MetricRAG"):
            config = Mock()
            config.active_model.return_value.model = "gpt-4o"
            tool = SemanticTools(config, runtime_db_context_provider=Mock(side_effect=RuntimeError("boom")))
        assert tool._runtime_db_context() == {}

    def test_static_runtime_context_invalidates_cached_runtime(self):
        with patch("datus.tools.func_tool.semantic_tools.MetricRAG"):
            config = Mock()
            config.active_model.return_value.model = "gpt-4o"
            tool = SemanticTools(config)
        tool._runtime = Mock()
        tool.set_runtime_db_context({"database_name": "next"})
        assert tool._runtime is None
        assert tool._runtime_db_context()["database"] == "next"


class TestMetricCatalog:
    @pytest.fixture
    def model_catalog(self, tmp_path):
        """Use the native catalog and a local model without a warehouse or knowledge base."""
        database = tmp_path / "catalog.sqlite"
        database.touch()
        config = AgentConfig(
            nodes={},
            home=str(tmp_path / "home"),
            project_root=str(tmp_path / "project"),
            project_name="list_metrics_tests",
            skip_init_dirs=True,
            services={"datasources": {"window_filters": {"type": "sqlite", "uri": str(database), "default": True}}},
        )
        config.current_datasource = "window_filters"
        model_file = config.path_manager.semantic_model_path(config.current_datasource) / "model.yaml"
        model = TEST_DATA_DIR / "semantic_models" / "window_filters" / "model.yaml"
        model_file.write_bytes(model.read_bytes())
        with patch("datus.tools.func_tool.semantic_tools.MetricRAG"):
            yield SemanticTools(agent_config=config), model_file

    @pytest.mark.parametrize("max_pages", [1, 2])
    def test_metric_datasets_includes_hidden_metrics(self, model_catalog, max_pages):
        tool, model_file = model_catalog
        model_file.write_text("""version: 0.3.0.dev0
name: sales
datasets:
  - name: orders
    source: orders
    fields:
      - name: amount
        expression: {sql: amount}
metrics:
  - name: revenue
    expression: {sql: SUM(orders.amount)}
  - name: internal_count
    expression: {sql: COUNT(orders.amount)}
    extended_metadata: {hidden: true}
""")
        # The last probe must also see hidden metrics when the catalog exceeds the bound.
        with patch.object(tool, "_metric_catalog_paging", return_value=(1, max_pages)):
            expected = {"revenue": ["orders"], "internal_count": ["orders"]} if max_pages == 2 else None
            assert tool.metric_datasets() == expected


def _detail_metric(name, metadata, measures=("m",)):
    metric = Mock()
    metric.name = name
    metric.description = f"{name} description"
    metric.type = metadata.get("base_kind")
    metric.measures = list(measures)
    metric.unit = None
    metric.format = None
    metric.path = None
    metric.metadata = metadata
    return metric


# What Dosi's Engine.metric / Engine.dataset return, trimmed to the keys the
# renderers read.
RETURNING_METRIC = {
    "name": "returning_customers",
    "description": "点击玩家中在对比窗口内又点过活动按钮的人数",
    "kind": "aggregate",
    "expr": "clicking_customers FILTER (WHERE visits.customer_rows_in_compare_window > 0)",
    "datasets": ["visits"],
    "dimension_datasets": [{"name": "visits"}, {"name": "customers", "fields": ["region", "level"]}],
    "compares_across": None,
    "window": None,
    "params": [
        {
            "name": "compare_start",
            "type": "string",
            "default": "19700101",
            "description": "对比窗口的第一天（YYYYMMDD，含）",
            "slots": ["filter.literal"],
            "declared_on": "click_rows_in_compare_window",
        },
        {"name": "k", "type": "int", "default": 7, "allowed": [1, 7, 30]},
        {"name": "days", "type": "int", "default": 3, "min": 1, "max": 30},
    ],
    "required_dimensions": [],
    "requires_time_axis": False,
    "time_granularities": ["day", "week", "month", "quarter", "year"],
}

VISITS_DATASET = {
    "name": "visits",
    "source": "db.fact_visits",
    "description": "活动按钮点击日志",
    "primary_time_dimension": "event_hour",
    "primary_key": ["event_id"],
    "fields": [
        {"name": "tdbank_imp_date", "description": "小时分区"},
        {
            "name": "event_hour",
            "expr": "tdbank_imp_date",
            "reads": ["tdbank_imp_date"],
            "is_time": True,
            "time_format": "%Y%m%d%H",
        },
        {"name": "event_day", "expr": "SUBSTR(tdbank_imp_date,\n  1, 8)", "reads": ["tdbank_imp_date"]},
        {"name": "tier", "expr": "CASE " + "WHEN x > 1 THEN 'a' " * 20 + "END", "reads": ["x"]},
        {"name": "uid", "is_dimension": False},
        {"name": "day_text", "time_format": "%Y%m%d"},
        {
            "name": "customer_spend",
            "description": "玩家付费",
            "expr": "fixed(pay_amount, customer_id)",
            "datasets": ["pay"],
            "time_axis": "pay.pay_date",
        },
    ],
    "relationships": [
        {"to": "customers", "columns": [["customer_id", "customer_id"]], "cardinality": "many_to_one"},
        {
            "name": "visit_amount",
            "to": "pay",
            "columns": [["customer_id", "customer_id"]],
            "cardinality": "many_to_many",
        },
    ],
}


class TestMetricRecord:
    """The structured record metric artifacts and insight snapshots store."""

    def test_keeps_the_description_path_and_dimensions(self, semantic_tools_with_runtime):
        from datus.tools.semantic_tools.models import DimensionInfo

        tool, _ = semantic_tools_with_runtime
        detail = {"name": "revenue", "expr": "SUM(orders.amount)", "measures": ["orders_amount_sum"], "path": ["x"]}
        dimensions = [DimensionInfo(name="orders.region", description="Sales region")]

        with (
            patch("datus.tools.func_tool.semantic_tools._run_async", side_effect=[detail, dimensions]),
            patch.object(tool, "_metric_subject_rows", return_value=[("revenue", ["Sales", "Orders"])]),
        ):
            result = tool.metric_record(name="revenue", path=["Sales", "Orders"])

        assert result.success == 1
        record = result.result
        # The knowledge base owns the path; compiled measure names stay out.
        assert record["path"] == ["Sales", "Orders"]
        assert "measures" not in record
        assert record["expr"] == "SUM(orders.amount)"
        assert record["dimensions"] == [
            {key: value for key, value in dimensions[0].model_dump().items() if value is not None}
        ]

    def test_a_kb_path_failure_leaves_the_path_out(self, semantic_tools_with_runtime):
        tool, _ = semantic_tools_with_runtime

        with (
            patch("datus.tools.func_tool.semantic_tools._run_async", side_effect=[{"name": "revenue"}, []]),
            patch.object(tool, "_metric_subject_rows", side_effect=RuntimeError("kb down")),
        ):
            result = tool.metric_record(name="revenue")

        assert result.result == {"name": "revenue", "dimensions": []}

    def test_a_runtime_failure_is_a_failed_result(self, semantic_tools_with_runtime):
        tool, _ = semantic_tools_with_runtime

        with patch("datus.tools.func_tool.semantic_tools._run_async", side_effect=RuntimeError("engine down")):
            result = tool.metric_record(name="revenue")

        assert result.success == 0
        assert "engine down" in result.error


class TestValidateSemantic:
    @pytest.fixture
    def file_validation_tool(self, tmp_path, semantic_tools):
        from datus.tools.semantic_tools.dosi import DosiConfig, DosiRuntime

        model_file = tmp_path / "model.yaml"
        model_file.write_text("version: 0.2.0.dev0\nname: model\ndatasets: []\n")
        semantic_tools._runtime = DosiRuntime(DosiConfig(semantic_model_path=str(model_file)))
        return semantic_tools

    def test_valid_result(self, semantic_tools_with_runtime):
        tool, mock_runtime = semantic_tools_with_runtime
        evidence = GenerationEvidence()
        tool.generation_evidence = evidence

        mock_validation = Mock()
        mock_validation.valid = True
        mock_validation.issues = []

        with patch("datus.tools.func_tool.semantic_tools._run_async", return_value=mock_validation):
            with patch.object(tool, "_reload_runtime", return_value=True):
                result = tool.validate_semantic()

        assert result.success == 1
        assert result.result["valid"] is True
        assert result.result["issues"] == []
        assert evidence.validation_passed is True

    def test_records_compiled_evidence_without_exposing_descriptions(self, semantic_tools_with_runtime, tmp_path):
        tool, _ = semantic_tools_with_runtime
        artifact = tmp_path / "commerce.yml"
        artifact.write_text("name: commerce\n", encoding="utf-8")
        calls = {}
        evidence = GenerationEvidence()
        tool.generation_evidence = evidence
        tool._semantic_metric_names_provider = lambda: ["revenue"]

        class _Runtime:
            async def validate_semantic(self, scope="all", metric_names=None):
                calls["metric_names"] = metric_names
                return SimpleNamespace(
                    valid=True,
                    issues=[],
                    metadata={
                        "contract_digest": "sha256:" + hashlib.sha256(b"contract").hexdigest(),
                        "artifact_sha256": {
                            str(artifact): "sha256:" + hashlib.sha256(artifact.read_bytes()).hexdigest()
                        },
                        "compiled_metrics": [
                            {
                                "name": "revenue",
                                "kind": "aggregate",
                                "datasets": ["orders"],
                            }
                        ],
                        "compiled_metric_digests": {"revenue": "sha256:" + hashlib.sha256(b"revenue").hexdigest()},
                    },
                )

        tool._runtime = _Runtime()
        with patch.object(tool, "_reload_runtime", return_value=True):
            result = tool.validate_semantic()

        assert result.success == 1
        assert calls["metric_names"] == ["revenue"]
        assert result.result["compiled_metric_count"] == 1
        assert "compiled_metrics" not in result.result
        assert evidence.compiled_validation_passed(artifact, ["revenue"])

    @pytest.mark.parametrize("scope", ["all", "semantic_model"])
    @pytest.mark.parametrize(
        "error",
        [
            "bad config",
            'bad config: unknown version "No metrics present in the model."',
            {"code": "invalid_datus_extension", "message": "No metrics present in the model."},
        ],
        ids=["plain", "quoted-text", "coded-error"],
    )
    def test_invalid_result(self, file_validation_tool, scope, error):
        from datus.tools.semantic_tools.dosi.engine import load_binding

        tool = file_validation_tool
        evidence = GenerationEvidence()
        tool.generation_evidence = evidence
        with patch.object(load_binding(), "validate", return_value={"valid": False, "compile_errors": [error]}):
            result = tool.validate_semantic(scope=scope)

        assert result.success == 0
        assert result.result["valid"] is False
        assert len(result.result["issues"]) == 1
        assert result.result["issues"][0]["severity"] == "error"
        detail = error if isinstance(error, str) else error["message"]
        assert detail in result.result["issues"][0]["message"]
        assert result.result["ignored_issues"] == []
        assert "1 validation errors" in result.error
        assert detail in result.error
        assert evidence.validation_passed is False

    def test_invalid_result_is_compact_for_large_backend_errors(self, file_validation_tool):
        from datus.tools.semantic_tools.dosi.engine import load_binding

        hint = "Check the referenced dataset column."
        native = {
            "valid": False,
            "issues": [{"severity": "warning", "message": "issue 0"}],
            "compile_errors": [
                {
                    "code": "unknown_column",
                    "location": f"metric_{index}",
                    "message": f"issue {index}: " + ("x" * 5000 if index != 2 else "quantity"),
                    "hint": hint,
                }
                for index in range(1, 20)
            ],
        }
        native["compile_errors"][2]["hint"] = "Check the model alias. " * 100
        for index, size in enumerate((550, 595, 596, 597), start=3):
            native["compile_errors"][index].update(
                message="column quantity does not exist",
                hint=f"Check metric {index}. ".ljust(size, "x"),
            )
        with patch.object(load_binding(), "validate", return_value=native):
            result = file_validation_tool.validate_semantic()

        assert result.success == 0
        assert result.result["issue_count"] == 20
        assert len(result.result["issues"]) == 9
        messages = [issue["message"] for issue in result.result["issues"]]
        assert sum(message.count(hint) for message in messages) == 1
        assert "issue 1:" in messages[1] and "[truncated]" in messages[1]
        assert "issue 2: quantity" in messages[2]
        assert "issue 3:" in messages[3] and "Check the model alias." in messages[3]
        for index, message in enumerate(messages[4:8], start=3):
            assert "unknown_column: column quantity does not exist" in message
            assert f"Check metric {index}." in message
        assert all(len(message) <= 600 + len("... [truncated]") for message in messages)
        assert len(json.dumps(result.result, ensure_ascii=False)) < 8_000
        assert "19 validation errors" in result.error
        assert "issue 1" in result.error
        assert "issue 0" not in result.error
        assert "issue 2:" not in result.error
        assert len(result.error) < 200
        assert "additional validation issue" in result.result["issues"][-1]["message"]

    def test_all_scope_keeps_no_metrics_validation_error(self, semantic_tools_with_runtime):
        tool, mock_runtime = semantic_tools_with_runtime
        evidence = GenerationEvidence()
        tool.generation_evidence = evidence

        mock_issue = Mock()
        mock_issue.model_dump.return_value = {
            "severity": "error",
            "message": "No metrics present in the model.",
        }
        mock_validation = Mock()
        mock_validation.valid = False
        mock_validation.issues = [mock_issue]

        with patch("datus.tools.func_tool.semantic_tools._run_async", return_value=mock_validation):
            result = tool.validate_semantic()

        assert result.success == 0
        assert result.result["valid"] is False
        assert result.result["issues"] == [{"severity": "error", "message": "No metrics present in the model."}]
        assert result.result["ignored_issues"] == []
        assert evidence.validation_passed is False

    @pytest.mark.parametrize(
        "issues",
        [
            ["No metrics present in the model."],
            [{"severity": "error", "message": "message='No metrics present in the model.' context=None"}],
            [],
        ],
        ids=["plain", "legacy-metricflow", "unexplained-failure"],
    )
    def test_semantic_model_scope_only_overrides_no_metrics_failure(self, file_validation_tool, issues):
        from datus.tools.semantic_tools.dosi.engine import load_binding

        tool = file_validation_tool
        evidence = GenerationEvidence()
        tool.generation_evidence = evidence

        with patch.object(load_binding(), "validate", return_value={"valid": False, "issues": issues}):
            with patch.object(tool, "_reload_runtime", return_value=True):
                result = tool.validate_semantic(scope="semantic_model")

        has_no_metrics_issue = bool(issues)
        assert result.success == int(has_no_metrics_issue)
        assert result.result["valid"] is has_no_metrics_issue
        assert result.result["issues"] == []
        assert result.result["ignored_issue_count"] == len(issues)
        assert result.result["ignored_issues"] == [
            {"severity": "error", "message": issue} if isinstance(issue, str) else issue for issue in issues
        ]
        assert result.result["scope"] == "semantic_model"
        assert evidence.validation_passed is has_no_metrics_issue

    def test_semantic_model_scope_keeps_real_validation_errors(self, semantic_tools_with_runtime):
        tool, mock_runtime = semantic_tools_with_runtime
        evidence = GenerationEvidence()
        tool.generation_evidence = evidence

        no_metrics_issue = Mock()
        no_metrics_issue.model_dump.return_value = {
            "severity": "error",
            "message": "No metrics present in the model.",
        }
        duplicate_issue = Mock()
        duplicate_issue.model_dump.return_value = {
            "severity": "error",
            "message": "Element ac_code has already been used as Dimension",
        }
        mock_validation = Mock()
        mock_validation.valid = False
        mock_validation.issues = [no_metrics_issue, duplicate_issue]

        with patch("datus.tools.func_tool.semantic_tools._run_async", return_value=mock_validation):
            result = tool.validate_semantic(scope="semantic_model")

        assert result.success == 0
        assert result.result["valid"] is False
        assert result.result["issues"] == [
            {"severity": "error", "message": "Element ac_code has already been used as Dimension"}
        ]
        assert result.result["ignored_issues"] == [{"severity": "error", "message": "No metrics present in the model."}]
        assert "1 validation errors" in result.error
        assert "Element ac_code" in result.error
        assert evidence.validation_passed is False

    def test_semantic_model_scope_treats_enum_severity_as_error(self, semantic_tools_with_runtime):
        tool, mock_runtime = semantic_tools_with_runtime
        evidence = GenerationEvidence()
        tool.generation_evidence = evidence

        mock_issue = Mock()
        mock_issue.model_dump.return_value = {
            "severity": _Severity.ERROR,
            "message": "bad enum severity",
        }
        mock_issue.model_dump.side_effect = lambda mode=None: {
            "severity": _Severity.ERROR.value if mode == "json" else _Severity.ERROR,
            "message": "bad enum severity",
        }
        mock_validation = Mock()
        mock_validation.valid = False
        mock_validation.issues = [mock_issue]

        with patch("datus.tools.func_tool.semantic_tools._run_async", return_value=mock_validation):
            result = tool.validate_semantic(scope="semantic_model")

        assert result.success == 0
        assert result.result["issues"] == [{"severity": "error", "message": "bad enum severity"}]
        assert result.result["ignored_issues"] == []
        assert evidence.validation_passed is False

    def test_invalid_scope_returns_error(self, semantic_tools_with_runtime):
        tool, mock_runtime = semantic_tools_with_runtime

        result = tool.validate_semantic(scope="unknown")

        assert result.success == 0
        assert "scope must be one of" in result.error

    def test_records_target_artifact_validation_evidence(self, semantic_tools_with_runtime, tmp_path):
        tool, _ = semantic_tools_with_runtime
        artifact = tmp_path / "commerce.yml"
        artifact.write_text("name: commerce\n", encoding="utf-8")
        evidence = GenerationEvidence()
        tool.generation_evidence = evidence

        class _Runtime:
            async def validate_semantic(self, scope="all", semantic_model_name=None):
                result = Mock()
                result.valid = True
                result.issues = []
                return result

        tool._runtime = _Runtime()
        with (
            patch.object(tool, "_reload_runtime", return_value=True),
            patch.object(
                tool,
                "_semantic_model_artifact_evidence",
                return_value={
                    "semantic_model_name": "commerce",
                    "semantic_model_file": str(artifact),
                },
            ),
        ):
            result = tool.validate_semantic(
                scope="semantic_model",
                semantic_model_name="commerce",
            )

        assert result.success == 1
        assert evidence.semantic_artifact_validation_passed("commerce", artifact)

    def test_resolves_target_artifact_validation_evidence(self, semantic_tools_with_runtime, tmp_path):
        tool, _ = semantic_tools_with_runtime
        artifact = tmp_path / "commerce.yml"
        artifact.write_text("name: commerce\n", encoding="utf-8")

        with patch(
            "datus.agent.node.semantic_authoring.discover_osi_semantic_models",
            return_value=[
                {
                    "semantic_model_name": "commerce",
                    "absolute_path": str(artifact),
                }
            ],
        ):
            result = tool._semantic_model_artifact_evidence("commerce")

        assert result["semantic_model_name"] == "commerce"
        assert result["semantic_model_file"] == str(artifact.resolve())
        assert len(result["semantic_model_file_sha256"]) == 64

    def test_exception_returns_failure(self, semantic_tools_with_runtime):
        tool, mock_runtime = semantic_tools_with_runtime

        with patch("datus.tools.func_tool.semantic_tools._run_async", side_effect=Exception("runtime crash")):
            result = tool.validate_semantic()

        assert result.success == 0
        assert "runtime crash" in result.error


class TestExtractDbConfig:
    """Tests for _extract_db_config helper method."""

    def test_returns_none_when_datasource_not_found(self, semantic_tools):
        """Should return None when the database config cannot be resolved."""
        semantic_tools.agent_config.current_db_config.side_effect = Exception("missing")
        result = semantic_tools._extract_db_config("missing_ns")
        assert result is None

    def test_hive_keeps_session_configuration_and_vendor_selection(self, semantic_tools):
        profile = Mock()
        profile.to_dict.return_value = {
            "type": "hive",
            "host": "localhost",
            "port": 10000,
            "extra": {
                "server_type": "inceptor",
                "auth": "KERBEROS",
                "kerberos_service_name": "hive",
                "configuration": {"hive.exec.dynamic.partition": "true"},
            },
        }
        semantic_tools.agent_config.current_db_config.return_value = profile
        result = semantic_tools._extract_db_config("warehouse")
        assert result["server_type"] == "inceptor"
        assert result["auth"] == "KERBEROS"
        assert result["kerberos_service_name"] == "hive"
        assert result["configuration"] == {"hive.exec.dynamic.partition": "true"}

    def test_extracts_and_filters_db_config(self, semantic_tools):
        """Preserve native connection values and exclude Agent-only fields."""
        mock_db_config = Mock()
        mock_db_config.to_dict.return_value = {
            "db_type": "mysql",
            "host": "localhost",
            "port": 3306,
            "password": "secret",
            "role": "ANALYST",
            "private_key_file": "/tmp/rsa_key.p8",
            "private_key_file_pwd": 1234,
            "extra": "skip",
            "path_pattern": "skip",
            "catalog": "skip",
        }
        semantic_tools.agent_config.current_db_config.return_value = mock_db_config

        result = semantic_tools._extract_db_config("ns1")

        assert result["db_type"] == "mysql"
        assert result["host"] == "localhost"
        assert result["port"] == 3306
        assert result["role"] == "ANALYST"
        assert result["private_key_file"] == "/tmp/rsa_key.p8"
        assert result["private_key_file_pwd"] == 1234
        assert "extra" not in result
        assert "path_pattern" not in result
        assert result["catalog"] == "skip"

    def test_preserves_hana_tls_options_and_explicit_values(self, semantic_tools):
        """HANA's native executor must receive booleans, including false."""
        db_config = Mock()
        db_config.to_dict.return_value = {
            "type": "hana",
            "port": 39041,
            "encrypt": True,
            "default": True,
            "extra": {
                "encrypt": False,
                "ssl_validate_certificate": False,
                "timeout_seconds": 30,
                "ssl_trust_store": "/tmp/hana-ca.pem",
                "userkey": None,
            },
        }
        semantic_tools.agent_config.current_db_config.return_value = db_config

        result = semantic_tools._extract_db_config("hana")

        assert result == {
            "type": "hana",
            "port": 39041,
            "encrypt": True,
            "ssl_validate_certificate": False,
            "timeout_seconds": 30,
            "ssl_trust_store": "/tmp/hana-ca.pem",
        }


class TestReloadRuntime:
    def test_reload_success(self, semantic_tools_with_runtime):
        tool, _ = semantic_tools_with_runtime
        new_runtime = Mock()
        # After clearing, the property should return a new runtime
        with patch.object(type(tool), "runtime", new_callable=lambda: property(lambda self: new_runtime)):
            result = tool._reload_runtime()
        assert result is True

    def test_reload_runtime_failure_returns_false(self, semantic_tools_with_runtime):
        tool, _ = semantic_tools_with_runtime
        with patch("datus.tools.func_tool.semantic_tools.DosiRuntime", side_effect=RuntimeError("missing model")):
            assert tool._reload_runtime() is False


@pytest.mark.usefixtures("mock_runtime")
class TestQueryMetricsContextFilter:
    """``context_filter`` on the tool surface."""

    def test_context_filter_reaches_the_runtime(self, semantic_tools, mock_runtime):
        query_result = QueryResult(
            columns=["status", "item_rank"],
            data=[{"status": "paid", "item_rank": 1}],
            metadata={},
        )
        with patch("datus.tools.func_tool.semantic_tools._run_async", return_value=query_result):
            result = semantic_tools.query_metrics(
                metrics=["item_rank"],
                dimensions=["status"],
                where="status = 'paid'",
                context_filter="region = 'east'",
            )

        assert result.success == 1
        kwargs = mock_runtime.query_metrics.call_args.kwargs
        assert kwargs["where"] == "status = 'paid'"
        assert kwargs["context_filter"] == "region = 'east'"

    @pytest.mark.parametrize("context_filter", [None, "null", "", "  "])
    def test_an_unset_context_filter_is_not_passed_to_the_runtime(self, semantic_tools, mock_runtime, context_filter):
        query_result = QueryResult(columns=["revenue"], data=[{"revenue": 1}], metadata={})
        with patch("datus.tools.func_tool.semantic_tools._run_async", return_value=query_result):
            result = semantic_tools.query_metrics(metrics=["revenue"], context_filter=context_filter)

        assert result.success == 1
        assert "context_filter" not in mock_runtime.query_metrics.call_args.kwargs


def test_query_metrics_exposes_warehouse_cancellation_diagnostics(semantic_tools, mock_runtime):
    from datus.tools.semantic_tools.exceptions import SemanticCoreException

    info = [{"query_execution_id": "athena-1", "cancellation_requested": True, "cancellation_confirmed": False}]
    mock_runtime.query_metrics.side_effect = SemanticCoreException("warehouse timeout", execution_info=info)
    result = semantic_tools.query_metrics(metrics=["order_count"])
    assert result.success == 0
    assert result.result == {"execution_info": info}


# ── Ontology tools ─────────────────────────────────────────────────


def _ontology_config(tmp_path=None):
    config = Mock()
    config.active_plugin_names.return_value = set()
    config.policy_context = {}
    config.active_model.return_value.model = "gpt-4o"
    config.current_datasource = "flights_db"
    config.current_db_config.return_value = None
    config.runtime_db_context.return_value = {}
    config.path_manager.semantic_model_path.return_value = "/tmp/models/flights_db"
    config.path_manager.ontology_dir = "/tmp/subject/ontology"
    return config


def test_cached_results_are_scoped_to_effective_policy_and_namespace(semantic_tools, monkeypatch):
    bound = SimpleNamespace(snapshot_json='{"version":"tenant-1"}', context_json='{"database":"sales"}')
    monkeypatch.setattr(semantic_tools, "_bind_dosi_read", lambda: bound)
    key = _keep(semantic_tools, 100)
    assert semantic_tools.get_cached_query_metrics_result(key) is not None
    bound.snapshot_json = '{"version":"tenant-2"}'
    assert semantic_tools.get_cached_query_metrics_result(key) is None
    bound.snapshot_json = '{"version":"tenant-1"}'
    bound.context_json = '{"database":"other"}'
    assert semantic_tools.get_cached_query_metrics_result(key) is None


@pytest.fixture
def grouped_tool(semantic_tools, monkeypatch):
    from datus.schemas.agent_models import ScopedContext

    scope = ScopedContext(
        subjects_by_datasource={
            "ns1": [],
            "second": [{"kind": "metric", "path": ["Finance", "revenue"]}],
        },
        legacy_subjects_by_datasource={"ns1": ""},
    )
    config = semantic_tools.agent_config
    config.services.datasources = {"ns1": object(), "second": object()}
    config.sub_agent_config.side_effect = lambda name: {"scoped_context": scope.model_dump()}
    semantic_tools.sub_agent_name = "ask"
    monkeypatch.setattr("datus.tools.func_tool.semantic_tools.MetricRAG", lambda *a, **kw: Mock(_sub_agent_filter=None))
    return semantic_tools, scope


def test_a_kept_result_is_only_for_the_warehouse_identity_that_ran_it(grouped_tool, monkeypatch):
    from datus.configuration.agent_config import DbConfig
    from datus.tools.db_impersonation import db_impersonation_scope

    tool, scope = grouped_tool
    scope.legacy_subjects_by_datasource["second"] = ""
    tool.agent_config.datasource_configs = {
        "second": DbConfig(type="trino", datasource_id="asset", impersonation_required=True)
    }
    runtime = Mock(query_metrics=AsyncMock(return_value=QueryResult(columns=["revenue"], data=[{"revenue": 42}])))
    monkeypatch.setattr(SemanticTools, "_require_runtime", lambda self, _: (runtime, None))

    def decision(user):
        entry = {
            "datasourceId": "asset",
            "datasourceName": "second",
            "dialect": "trino",
            "mode": "user",
            "target": user,
            "status": "resolved",
        }
        return {"version": 1, "datasources": {"asset": entry}}

    tool.set_runtime_db_context({"datasource": "second"})
    with db_impersonation_scope(decision("alice")):
        result = tool.query_metrics(metrics=["revenue"])
        assert result.success == 1, result.error
        key = result.result["result_id"]
        assert tool.get_cached_query_metrics_result(key)["data"] == [{"revenue": 42}]
    for payload in (decision("bob"), None):
        with db_impersonation_scope(payload):
            assert tool.get_cached_query_metrics_result(key) is None
    runtime.query_metrics.assert_awaited_once()


def test_metric_paths_follow_the_turn_datasource(semantic_tools, monkeypatch):
    tool = semantic_tools
    tool.sub_agent_name = "analyst"
    tool.agent_config.sub_agent_config.return_value = {"scoped_context": {"metrics": "Sales.*"}}
    tool.metric_rag.search_all_metrics.return_value = [{"name": "orders", "subject_path": ["Sales", "Primary"]}]
    secondary = Mock()
    secondary.search_all_metrics.return_value = [{"name": "orders", "subject_path": ["Sales", "Secondary"]}]
    reader_factory = Mock(return_value=secondary)
    monkeypatch.setattr("datus.tools.func_tool.semantic_tools.MetricRAG", reader_factory)
    tool.set_runtime_db_context({"datasource": "secondary"})
    assert tool._metric_subject_paths() == {"orders": ["Sales", "Secondary"]}
    reader_factory.assert_called_once_with(tool.agent_config, "analyst", datasource_id="secondary")


def test_cache_uses_execution_scope_without_rebinding(semantic_tools, monkeypatch):
    def unexpected_rebind():
        raise AssertionError("execution already supplied the policy scope")

    monkeypatch.setattr(semantic_tools, "_bind_dosi_read", unexpected_rebind)
    key = _keep(semantic_tools, 100, _policy_scope="execution-scope")
    assert semantic_tools._query_metrics_result_cache[key]["policy_scope"] == "execution-scope"


@pytest.mark.parametrize("failure", ["denied", "namespace"])
def test_cached_results_expire_when_policy_binding_cannot_be_verified(semantic_tools, monkeypatch, failure):
    from datus.utils.exceptions import DatusException, ErrorCode

    key = _keep(semantic_tools, 100, _policy_scope="old")

    def fail_binding():
        if failure == "denied":
            raise DatusException(ErrorCode.POLICY_DENIED, message="required connector unavailable")
        raise ValueError("execution namespace changed")

    monkeypatch.setattr(semantic_tools, "_bind_dosi_read", fail_binding)
    assert semantic_tools.get_cached_query_metrics_result(key) is None


@pytest.mark.parametrize("actual_database", ["selected", "configured_default"])
def test_dosi_policy_metadata_uses_selected_database_and_rejects_mismatch(semantic_tools, monkeypatch, actual_database):
    from datus.configuration.agent_config import DbConfig

    bound = SimpleNamespace(context_json=json.dumps({"database": actual_database, "schema": "sales"}))
    runtime = SimpleNamespace(requires_bound_read=lambda _, *, datasource: True, bind_read=lambda **_: bound)
    monkeypatch.setattr("datus.tools.policy_runtime.PolicyRuntime", lambda _: runtime)
    manager = Mock()
    manager.get_conn.return_value.dialect = "postgres"
    semantic_tools.agent_config.datasource_configs = {"warehouse": DbConfig(type="postgres", schema="public")}
    monkeypatch.setattr("datus.tools.db_tools.db_manager.db_manager_instance", lambda _: manager)
    scoped_configs = []
    scoped_manager = Mock()
    scoped_manager.get_conn.return_value.dialect = "postgres"
    monkeypatch.setattr(
        "datus.tools.db_tools.db_manager.DBManager", lambda configs: scoped_configs.append(configs) or scoped_manager
    )
    monkeypatch.setattr(
        semantic_tools,
        "_runtime_db_context",
        lambda: {"datasource": "warehouse", "database": "selected", "schema": "sales"},
    )
    if actual_database == "selected":
        assert semantic_tools._bind_dosi_read() is bound
    else:
        from datus.utils.exceptions import DatusException

        with pytest.raises(DatusException, match="does not match the policy metadata connection"):
            semantic_tools._bind_dosi_read()
    manager.get_conn.assert_called_once_with("warehouse", "selected")
    scoped_manager.get_conn.assert_called_once_with("warehouse", "selected")
    assert scoped_configs[0]["warehouse"].schema == "sales"
    assert semantic_tools.agent_config.datasource_configs["warehouse"].schema == "public"


def test_dosi_policy_metadata_follows_datasource_switch_with_static_schema(semantic_tools, monkeypatch):
    from datus.configuration.agent_config import DbConfig
    from datus.tools.db_tools.db_manager import DBManager

    configs = {name: DbConfig(type="postgres", host=host) for name, host in [("first", "db-a"), ("second", "db-b")]}
    semantic_tools.agent_config.datasource_configs = configs
    semantic_tools.set_runtime_db_context({"schema": "sales"})
    manager = DBManager(configs)
    monkeypatch.setattr("datus.tools.db_tools.db_manager.db_manager_instance", lambda _: manager)
    monkeypatch.setattr(
        DBManager,
        "_build_conn",
        lambda self, cfg: SimpleNamespace(dialect=cfg.type, host=cfg.host, schema=cfg.schema, close=lambda: None),
    )
    runtime = Mock()
    runtime.requires_bound_read.return_value = True
    runtime.bind_read.return_value = SimpleNamespace(context_json='{"schema": "sales"}')
    monkeypatch.setattr("datus.tools.policy_runtime.PolicyRuntime", lambda _: runtime)

    for source in ("first", "second"):
        semantic_tools.agent_config.current_datasource = source
        semantic_tools._bind_dosi_read()

    assert [
        (call.kwargs["datasource"], call.kwargs["connector"].host, call.kwargs["connector"].schema)
        for call in runtime.bind_read.call_args_list
    ] == [("first", "db-a", "sales"), ("second", "db-b", "sales")]


@pytest.mark.parametrize("selected", ["", "finance"])
def test_databricks_metric_metadata_matches_runtime_schema(semantic_tools, monkeypatch, selected):
    from datus.configuration.agent_config import DbConfig
    from datus.tools.db_tools.db_manager import DBManager

    config = DbConfig(
        type="databricks", catalog="main", schema="analytics", extra={"warehouse_id": "wh", "schema_name": "stale"}
    )
    configs = {"warehouse": config}
    semantic_tools.agent_config.datasource_configs = configs
    manager = DBManager(configs)
    observed = []

    def open_connector(dialect, options):
        assert dialect == "databricks"
        observed.append(options)
        return SimpleNamespace(dialect="databricks", close=lambda: None)

    monkeypatch.setattr("datus.tools.db_tools.db_manager.db_manager_instance", lambda _: manager)
    monkeypatch.setattr(
        semantic_tools,
        "_runtime_db_context",
        lambda: {"datasource": "warehouse", "catalog": "other", "database": "", "schema": selected},
    )
    bound = SimpleNamespace(context_json=json.dumps({"catalog": "other", "schema": selected}))
    runtime = SimpleNamespace(requires_bound_read=lambda *a, **kw: True, bind_read=lambda **kw: bound)
    monkeypatch.setattr("datus.tools.policy_runtime.PolicyRuntime", lambda _: runtime)
    monkeypatch.setattr("datus.tools.db_tools.db_manager.connector_registry.is_registered", lambda dialect: True)
    monkeypatch.setattr("datus.tools.db_tools.db_manager.connector_registry.create_connector", open_connector)
    try:
        assert semantic_tools._bind_dosi_read() is bound
        assert [(c["catalog"], c.get("schema", ""), c.get("schema_name", "")) for c in observed] == [
            ("other", selected, "")
        ]
    finally:
        manager.close()


def test_dosi_policy_uses_trusted_request_context(semantic_tools, monkeypatch):
    from types import MappingProxyType

    monkeypatch.setattr(semantic_tools, "_runtime_db_context", lambda: {"datasource": "native"})
    contexts = []
    runtime = SimpleNamespace(
        requires_bound_read=lambda value, *, datasource: (
            contexts.append((value, datasource)) or datasource == "protected"
        )
    )
    monkeypatch.setattr("datus.tools.policy_runtime.PolicyRuntime", lambda _: runtime)
    semantic_tools.agent_config.policy_context = {"tenant_id": "configured"}
    semantic_tools._policy_context_provider = lambda: MappingProxyType(
        {"tenant_id": "request", "sql_policy": {"version": "v2"}}
    )
    assert semantic_tools._bind_dosi_read() is None
    assert contexts == [({"tenant_id": "request", "sql_policy": {"version": "v2"}}, "native")]


@pytest.mark.parametrize("context", ["invalid", ["tenant_id", 42]])
def test_dosi_policy_rejects_invalid_request_context(semantic_tools, context):
    from datus.utils.exceptions import DatusException

    semantic_tools._policy_context_provider = lambda: context
    with pytest.raises(DatusException, match="Policy context must be a mapping"):
        semantic_tools._bind_dosi_read()


def test_dosi_sqlite_policy_uses_main_namespace_instead_of_file_stem(semantic_tools, monkeypatch):
    bound = SimpleNamespace(context_json=json.dumps({"database": "main", "catalog": None, "schema": None}))
    runtime = SimpleNamespace(requires_bound_read=lambda _, *, datasource: True, bind_read=lambda **_: bound)
    monkeypatch.setattr("datus.tools.policy_runtime.PolicyRuntime", lambda _: runtime)
    connector = SimpleNamespace(dialect="sqlite")
    manager = SimpleNamespace(get_conn=lambda *_: connector)
    monkeypatch.setattr("datus.tools.db_tools.db_manager.db_manager_instance", lambda _: manager)
    monkeypatch.setattr(
        semantic_tools, "_runtime_db_context", lambda: {"datasource": "warehouse", "database": "file_stem"}
    )
    assert semantic_tools._bind_dosi_read() is bound


@pytest.mark.parametrize("schema,allowed", [("MAIN", True), ("main", True), ("sales", False)])
def test_dosi_duckdb_namespace_comparison_uses_live_identifier_rules(semantic_tools, monkeypatch, schema, allowed):
    import duckdb

    from datus.utils.exceptions import DatusException

    bound = SimpleNamespace(context_json=json.dumps({"database": "memory", "schema": "main"}))
    runtime = SimpleNamespace(requires_bound_read=lambda _, *, datasource: True, bind_read=lambda **_: bound)
    monkeypatch.setattr("datus.tools.policy_runtime.PolicyRuntime", lambda _: runtime)
    with duckdb.connect() as db:
        connector = SimpleNamespace(
            dialect="duckdb",
            execute_query=lambda sql, **_: SimpleNamespace(
                success=True, sql_return=db.execute(sql).fetch_arrow_table()
            ),
        )
        manager = SimpleNamespace(get_conn=lambda *_: connector)
        monkeypatch.setattr("datus.tools.db_tools.db_manager.db_manager_instance", lambda _: manager)
        monkeypatch.setattr(
            semantic_tools,
            "_runtime_db_context",
            lambda: {"datasource": "warehouse", "database": "memory", "schema": schema},
        )
        if allowed:
            assert semantic_tools._bind_dosi_read() is bound
        else:
            with pytest.raises(DatusException, match="does not match the policy metadata connection"):
                semantic_tools._bind_dosi_read()


@pytest.mark.parametrize(
    "fields,selected,actual,denied",
    [
        ({"schema"}, {"database": "service", "schema": "Sales"}, {"schema": "Sales"}, None),
        ({"schema"}, {"schema": "", "catalog": "unused"}, {"schema": "Sales"}, None),
        ({"schema"}, {"schema": "Sales"}, {"schema": "sales"}, "schema"),
        ({"schema"}, {"schema": "Sales"}, {}, "schema"),
        ({"catalog", "database"}, {"catalog": "C", "database": "D"}, {"catalog": "c", "database": "D"}, "catalog"),
        ({"database"}, {"database": "D"}, {"database": "other"}, "database"),
    ],
)
def test_dosi_policy_compares_external_adapter_coordinates(
    semantic_tools, monkeypatch, fields, selected, actual, denied
):
    from datus.configuration.agent_config import DbConfig
    from datus.tools.db_tools import connector_registry
    from datus.utils.exceptions import DatusException

    dialect = "external_sql"
    monkeypatch.setitem(connector_registry._capabilities, dialect, fields)
    bound = SimpleNamespace(context_json=json.dumps(actual))
    runtime = SimpleNamespace(requires_bound_read=lambda _, *, datasource: True, bind_read=lambda **_: bound)
    monkeypatch.setattr("datus.tools.policy_runtime.PolicyRuntime", lambda _: runtime)
    manager = Mock()
    manager.get_conn.return_value = SimpleNamespace(dialect=dialect)
    monkeypatch.setattr("datus.tools.db_tools.db_manager.db_manager_instance", lambda _: manager)
    monkeypatch.setattr("datus.tools.db_tools.db_manager.DBManager", lambda _: manager)
    semantic_tools.agent_config.datasource_configs = {"warehouse": DbConfig(type=dialect)}
    semantic_tools.set_runtime_db_context({"datasource": "warehouse", **selected})
    if denied:
        with pytest.raises(DatusException, match=f"Dosi {denied} does not match"):
            semantic_tools._bind_dosi_read()
    else:
        assert semantic_tools._bind_dosi_read() is bound


def test_runtime_connection_keeps_service_database_until_explicitly_cleared(semantic_tools, tmp_path):
    from datus.configuration.agent_config import AgentConfig

    config = AgentConfig(
        nodes={},
        home=str(tmp_path),
        skip_init_dirs=True,
        services={"datasources": {"warehouse": {"type": "external_sql", "service_name": "svc", "default": True}}},
    )
    semantic_tools.agent_config = config
    config.override_by_args(datasource="warehouse", schema="sales")
    assert semantic_tools.runtime_connection_config().db_config["database"] == "svc"
    config.set_runtime_db_context(datasource="warehouse", schema="sales")
    assert semantic_tools.runtime_connection_config().db_config["database"] == "svc"
    config.set_runtime_db_context(datasource="warehouse", database="", schema="sales")
    assert "database" not in semantic_tools.runtime_connection_config().db_config


@pytest.mark.parametrize("case_mode", [0, 1, 2])
def test_dosi_mysql_database_comparison_uses_server_case_mode(semantic_tools, monkeypatch, case_mode):
    from datus.tools.db_tools import connector_registry
    from datus.utils.exceptions import DatusException

    monkeypatch.setitem(connector_registry._capabilities, "mysql", {"database"})
    connector = SimpleNamespace(
        dialect="mysql",
        get_current_context=lambda: {"database_name": "sales"},
        execute_query=lambda *_, **__: SimpleNamespace(
            success=True, sql_return=[{"lower_case_table_names": case_mode}]
        ),
    )
    bound = SimpleNamespace(context_json=json.dumps({"database": "sales"}))
    runtime = SimpleNamespace(requires_bound_read=lambda _, *, datasource: True, bind_read=lambda **_: bound)
    monkeypatch.setattr("datus.tools.policy_runtime.PolicyRuntime", lambda _: runtime)
    manager = SimpleNamespace(get_conn=lambda *_: connector)
    monkeypatch.setattr("datus.tools.db_tools.db_manager.db_manager_instance", lambda _: manager)
    semantic_tools.set_runtime_db_context({"datasource": "warehouse", "database": "SALES"})
    if case_mode:
        assert semantic_tools._bind_dosi_read() is bound
    else:
        with pytest.raises(DatusException, match="Dosi database does not match"):
            semantic_tools._bind_dosi_read()


@pytest.mark.parametrize("service_name", ["FREEPDB1", None])
@pytest.mark.parametrize("actual_database,allowed", [("FREEPDB1", True), ("OTHERPDB", False)])
def test_dosi_oracle_namespace_uses_the_configured_service_target(
    semantic_tools, monkeypatch, service_name, actual_database, allowed
):
    from datus.configuration.agent_config import DbConfig
    from datus.tools.db_tools import connector_registry
    from datus.utils.exceptions import DatusException

    monkeypatch.setitem(connector_registry._capabilities, "oracle", {"schema"})
    database = "legacy_alias" if service_name else "FREEPDB1"
    config = DbConfig(type="oracle", database=database, extra={"service_name": service_name})
    semantic_tools.agent_config.current_db_config.return_value = config
    bound = SimpleNamespace(context_json=json.dumps({"database": actual_database}))
    runtime = SimpleNamespace(requires_bound_read=lambda _, *, datasource: True, bind_read=lambda **_: bound)
    monkeypatch.setattr("datus.tools.policy_runtime.PolicyRuntime", lambda _: runtime)
    connector = SimpleNamespace(dialect="oracle")
    manager = SimpleNamespace(get_conn=lambda *_: connector)
    monkeypatch.setattr("datus.tools.db_tools.db_manager.db_manager_instance", lambda _: manager)
    monkeypatch.setattr(
        semantic_tools,
        "_runtime_db_context",
        lambda: {"datasource": "warehouse", "database": database},
    )
    if allowed:
        assert semantic_tools._bind_dosi_read() is bound
    else:
        # A genuinely different service is still rejected, without relying
        # on identifier metadata to equate two different connection targets.
        with pytest.raises(DatusException, match="Dosi database does not match"):
            semantic_tools._bind_dosi_read()


def test_external_metric_compile_uses_the_single_enforcement_handoff(semantic_tools, monkeypatch):
    runtime = SimpleNamespace(
        compile_for_sql_execution=AsyncMock(
            return_value=QueryResult(
                columns=[],
                data=[],
                metadata={"sql": "SELECT SUM(amount) FROM orders"},
            )
        ),
        query_metrics=AsyncMock(return_value=QueryResult(columns=[], data=[], metadata={"sql": "SELECT protected"})),
    )
    monkeypatch.setattr(semantic_tools, "_require_runtime", lambda _: (runtime, None))
    monkeypatch.setattr(semantic_tools, "_query_execution_context", lambda _: {})
    semantic_tools._warehouse_dry_run_provider = None
    result = semantic_tools.compile_metric_for_sql_execution(metrics=["revenue"], dry_run=True)
    assert result.result["metadata"]["sql"] == "SELECT SUM(amount) FROM orders"
    runtime.compile_for_sql_execution.assert_awaited_once()
    runtime.query_metrics.assert_not_awaited()
    displayed = semantic_tools.query_metrics(metrics=["revenue"], dry_run=True)
    assert displayed.result["metadata"]["sql"] == "SELECT protected"
    with pytest.raises(ValueError, match="compile-only"):
        semantic_tools.compile_metric_for_sql_execution(metrics=["revenue"], dry_run=False)


def _validation_exception(**fields):
    from datus.tools.semantic_tools.dosi.errors import SemanticValidationException
    from datus.tools.semantic_tools.models import SemanticValidationError

    return SemanticValidationException(SemanticValidationError(**fields))


class TestOntologyLoading:
    @staticmethod
    def _layout(tmp_path, *, plain_model: bool):
        """A datasource's model dir (with or without a plain model) and the project ontology dir with an inline mapping."""
        models_dir = tmp_path / "subject" / "semantic_models" / "flights_db"
        ontology_dir = tmp_path / "subject" / "ontology"
        models_dir.mkdir(parents=True)
        ontology_dir.mkdir(parents=True)
        if plain_model:
            (models_dir / "flights.yaml").write_text("version: '0.2.0.dev0'\nname: flights\n")
        (ontology_dir / "flights.mapping.yaml").write_text(
            "version: 0.2.0.dev0\nname: flights_mapping\n"
            "ontology_ref: {name: Flights, document: {version: 0.2.0.dev0, name: Flights, ontology: []}}\n"
            "semantic_model_ref: {name: flights, document: {version: 0.2.0.dev0, name: flights, datasets: []}}\n"
            "concept_mappings: []\n"
        )
        config = _ontology_config()
        config.path_manager.semantic_model_path.return_value = str(models_dir)
        config.path_manager.ontology_dir = ontology_dir
        return config, ontology_dir

    def _runtime_config(self, config, **kwargs):
        with (
            patch("datus.tools.func_tool.semantic_tools.MetricRAG"),
            patch("datus.tools.func_tool.semantic_tools.DosiRuntime") as runtime,
        ):
            tool = SemanticTools(agent_config=config, **kwargs)
            assert tool.runtime is runtime.return_value
            return tool, runtime.call_args.args[0]

    def test_plain_model_datasource_loads_ontology_only_when_enabled(self, tmp_path):
        config, ontology_dir = self._layout(tmp_path, plain_model=True)
        _, plain = self._runtime_config(config)
        _, enabled = self._runtime_config(config, tool_groups=DOSI_ONTOLOGY_GROUPS)
        assert plain.ontology_dir is None
        assert enabled.ontology_dir == str(ontology_dir)

    def test_mapping_only_datasource_loads_its_mappings_for_every_agent(self, tmp_path):
        """Without a plain model the inline mappings are the datasource's only models, for every agent."""
        config, ontology_dir = self._layout(tmp_path, plain_model=False)
        _, plain = self._runtime_config(config)
        assert plain.ontology_dir == str(ontology_dir)


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("context", [{}, {"datasource": "stale", "database": "stale_db"}])
def test_query_metrics_reports_the_captured_resolved_runtime_context(
    semantic_tools, mock_runtime, monkeypatch, dry_run, context
):
    semantic_tools.agent_config.runtime_db_context.return_value = context
    mock_runtime.config = SimpleNamespace(
        datasource="warehouse", db_config={"catalog": "cat", "database": "analytics", "schema": "tenant_a"}
    )
    result = QueryResult(columns=["revenue"], data=[{"revenue": 25}], metadata={"sql": "SELECT 25"})

    def run_query(awaitable):
        semantic_tools.agent_config.runtime_db_context.return_value = {"datasource": "next", "database": "next_db"}
        return result

    monkeypatch.setattr("datus.tools.func_tool.semantic_tools._run_async", run_query)
    response = semantic_tools.query_metrics(metrics=["revenue"], dry_run=dry_run)
    assert response.success == 1, response.error
    assert response.execution_context == {
        "datasource": "warehouse",
        "catalog": "cat",
        "database": "analytics",
        "schema": "tenant_a",
    }
