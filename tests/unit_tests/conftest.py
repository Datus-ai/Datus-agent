# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Shared test fixtures for unit tests.

Design principle: NO mock except LLM.
- Real AgentConfig (from config dict)
- Real SQLite database (in tmp_path)
- Real db_manager_instance (connecting to real SQLite)
- Real Storage/RAG (vector store in tmp_path)
- Real Tools (DBFuncTool, ContextSearchTools, etc.)
- Real PromptManager (using built-in templates)
- Real PathManager

The ONLY allowed mock: LLMBaseModel.create_model -> returns MockLLMModel
"""

import os
import shutil
import sys
from unittest.mock import patch

import pytest

# Clear Langfuse env vars BEFORE any unit test module imports trigger setup_tracing().
# Session-scoped fixtures run too late (after collection), so we use pytest_configure.
# Nightly/integration invocations set DATUS_TEST_LAYER to keep external tracing intact
# even if this conftest is loaded during collection.
_LANGFUSE_ENV_KEYS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST", "LANGFUSE_BASE_URL")
_saved_langfuse_env = {}
_langfuse_env_stripped = False
_EXTERNAL_TRACING_TEST_LAYERS = {"integration", "nightly", "product_e2e", "provider_health", "regression"}


def _external_tracing_cleanup_enabled(test_layer: str | None) -> bool:
    return (test_layer or "").strip().lower() not in _EXTERNAL_TRACING_TEST_LAYERS


def pytest_configure(config):
    global _langfuse_env_stripped
    if not _external_tracing_cleanup_enabled(os.environ.get("DATUS_TEST_LAYER")):
        _langfuse_env_stripped = False
        return

    _langfuse_env_stripped = True
    for key in _LANGFUSE_ENV_KEYS:
        _saved_langfuse_env[key] = os.environ.pop(key, None)


def pytest_unconfigure(config):
    if not _langfuse_env_stripped:
        return

    for key, val in _saved_langfuse_env.items():
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = val


from datus.configuration.agent_config import AgentConfig, NodeConfig  # noqa: E402
from tests.unit_tests.mock_llm_model import MockLLMModel  # noqa: E402


@pytest.fixture
def isolated_logging(monkeypatch):
    """Keep entrypoint logging tests from replacing the test runner's handlers."""
    import logging

    import structlog

    from datus.utils import loggings

    config = structlog.get_config()
    loggers = [logging.getLogger()] + [
        item for item in logging.Logger.manager.loggerDict.values() if isinstance(item, logging.Logger)
    ]
    saved = {item: (list(item.handlers), item.level, item.propagate) for item in loggers}
    handlers = {handler: handler.level for item in loggers for handler in item.handlers}
    # configure_logging closes its previous manager. Preserve the host manager
    # by removing it from the test's scope before configuring a temporary one.
    monkeypatch.setattr(loggings, "_log_manager", None)
    monkeypatch.setattr(loggings, "_log_redact_config", loggings._log_redact_config)
    monkeypatch.setattr(loggings, "_log_timestamper", loggings._log_timestamper)
    monkeypatch.setattr(loggings, "fileno", loggings.fileno)
    try:
        yield
    finally:
        current = [logging.getLogger()] + [
            item for item in logging.Logger.manager.loggerDict.values() if isinstance(item, logging.Logger)
        ]
        for item in current:
            for handler in item.handlers:
                if handler not in handlers:
                    handler.close()
            previous_handlers, level, propagate = saved.get(item, ([], logging.NOTSET, True))
            item.handlers = previous_handlers
            item.setLevel(level)
            item.propagate = propagate
        if loggings._log_manager is not None:
            loggings._log_manager.file_handler.close()
            loggings._log_manager.console_handler.close()
        for handler, level in handlers.items():
            handler.setLevel(level)
        structlog.configure(**config)
        # ``configure_logging`` enables structlog's first-use cache. A logger
        # first used inside one of these tests otherwise keeps the temporary
        # processors after the global config above is restored, so later tests
        # cannot capture its events. Module-level loggers are lazy proxies;
        # removing their instance-level ``bind`` closure makes them resolve the
        # restored configuration on their next use.
        from structlog._config import BoundLoggerLazyProxy

        seen: set[int] = set()
        for module in tuple(sys.modules.values()):
            namespace = getattr(module, "__dict__", None)
            if not isinstance(namespace, dict):
                continue
            for value in tuple(namespace.values()):
                # ``isinstance`` is unsafe here because some SDK lazy proxies
                # implement ``__class__`` by importing optional dependencies.
                # Structlog creates this concrete proxy type, so an exact type
                # check avoids evaluating arbitrary module globals.
                if type(value) is BoundLoggerLazyProxy and id(value) not in seen:
                    seen.add(id(value))
                    vars(value).pop("bind", None)


@pytest.fixture(autouse=True)
def _isolate_project_cwd(monkeypatch, tmp_path):
    """Run every unit test in a per-test isolated working directory.

    Two effects:

    1. ``load_project_override`` (see ``agent_config_loader._apply_project_override``)
       reads ``{cwd}/.datus/config.yml`` unconditionally. On a developer workstation
       that file typically pins ``target:`` to whatever model the human is using,
       which will not be present in the stub ``agent.yml`` fixtures the tests load.
       Without this isolation every test that reaches ``load_agent_config`` crashes
       with ``Unexcepted value of target``.

    2. ``AgentConfig.__init__`` derives ``project_root`` from ``os.getcwd()`` when
       the caller doesn't pass one. Pinning CWD to a fresh tmp dir keeps
       implicit ``{project_root}/subject`` paths, sharded session/data
       directories, and similar from leaking the real repo into a test's
       storage layout.

    The fixture is function-scoped so each test gets its own clean dir and
    monkeypatch restores the original CWD on teardown. ``tests/data`` and
    ``tests/conf`` loaders in this suite already resolve via
    ``Path(__file__).resolve().parents[...]``, so they're unaffected.
    """
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _reset_plugin_registry_cache():
    """Invalidate the process-level plugin class cache around every test.

    ``datus.plugins.registry`` memoizes loaded entry-point classes for the
    process lifetime; tests that monkeypatch ``importlib.metadata.entry_points``
    would otherwise see stale plugins from a previous test.
    """
    from datus.plugins.registry import invalidate_plugin_cache

    invalidate_plugin_cache()
    yield
    invalidate_plugin_cache()


@pytest.fixture(autouse=True, scope="session")
def _disable_langsmith_tracing():
    """Disable LangSmith/LangChain tracing for the unit test session only.

    Scoped to tests/unit_tests/ so integration/nightly/regression suites that
    intentionally exercise real tracing pipelines remain unaffected.
    Overrides any inherited env vars so UT runs never upload traces, even when
    the developer's shell has LANGSMITH_TRACING=true or an API key set.
    """
    if not _external_tracing_cleanup_enabled(os.environ.get("DATUS_TEST_LAYER")):
        yield
        return

    saved = {
        k: os.environ.get(k)
        for k in (
            "LANGCHAIN_API_KEY",
            "LANGSMITH_API_KEY",
            "LANGCHAIN_ENDPOINT",
            "LANGSMITH_ENDPOINT",
            "LANGSMITH_TRACING",
            "LANGCHAIN_TRACING_V2",
            "LANGFUSE_PUBLIC_KEY",
            "LANGFUSE_SECRET_KEY",
            "LANGFUSE_HOST",
            "LANGFUSE_BASE_URL",
        )
    }
    for key in (
        "LANGCHAIN_API_KEY",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_ENDPOINT",
        "LANGSMITH_ENDPOINT",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
        "LANGFUSE_BASE_URL",
    ):
        os.environ.pop(key, None)
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------------------
# Singleton cleanup
# ---------------------------------------------------------------------------


@pytest.fixture
def reset_global_singletons():
    """Clean up global singletons to avoid cross-test pollution.

    autouse=False -- use explicitly when needed.
    """
    from datus.utils.path_manager import reset_path_manager

    reset_path_manager()
    yield

    # Reset db_manager factory (if set)
    from datus.tools.db_tools.db_manager import set_db_manager_factory

    set_db_manager_factory(None)

    # Clean up storage registry
    from datus.storage.registry import clear_storage_registry

    clear_storage_registry()

    # Clear the context-local home used by implicit path-manager callers.
    reset_path_manager()


# ---------------------------------------------------------------------------
# SQLite database setup helper
# ---------------------------------------------------------------------------

CALIFORNIA_SCHOOLS_DB = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "datus",
    "sample_data",
    "california_schools",
    "california_schools.sqlite",
)


def _copy_california_schools_db(dest_path: str) -> None:
    """Copy california_schools.sqlite into the test directory."""
    shutil.copy2(CALIFORNIA_SCHOOLS_DB, dest_path)


# ---------------------------------------------------------------------------
# Real AgentConfig fixture
# ---------------------------------------------------------------------------


def _create_real_agent_config(
    tmp_path,
    db_path: str,
    *,
    read_only_db: bool,
    project_name: str | None = None,
    storage_config: dict | None = None,
) -> AgentConfig:
    """Create a fully real AgentConfig backed by a real SQLite database.

    Includes:
    - home = tmp_path
    - target = "mock"
    - models with a mock OpenAI config
    - datasource "test_ns" with california_schools.sqlite ("california_schools")
    - agentic_nodes config for chat, gen_sql, compare,
      gen_sql_summary, gen_visual_report
    """
    # Create workspace subdirectory for filesystem tools
    os.makedirs(os.path.join(str(tmp_path), "workspace"), exist_ok=True)

    datasource_config = {
        "type": "sqlite",
        "uri": db_path,
        "name": "california_schools",
        "default": True,
    }
    if read_only_db:
        datasource_config["read_only"] = True

    config_kwargs = {
        "home": str(tmp_path),
        "target": "mock",
        "models": {
            "mock": {
                "type": "openai",
                "api_key": "mock-api-key",
                "model": "mock-model",
                "base_url": "http://localhost:0",
            },
        },
        "services": {
            "datasources": {
                "california_schools": datasource_config,
            },
            "bi_platforms": {},
            "schedulers": {},
        },
        "project_root": str(tmp_path / "workspace"),
        "storage": storage_config or {},
        "agentic_nodes": {
            "semantic_modeling": {
                "system_prompt": "semantic_modeling",
                "max_turns": 5,
            },
            "chat": {
                "system_prompt": "chat",
                # No `tools`: a chat node is full-featured by default, which is
                # what the tests below assert. The key used to sit here carrying
                # "db_tools.*,context_search_tools.*", but ChatAgenticNode
                # ignored it entirely, so it described a narrowing that never
                # happened. Now that the node honours the field, leaving the
                # dead value in place would silently strip filesystem, bash,
                # skills and date parsing from every chat node in the suite.
                "max_turns": 5,
            },
            "gen_sql": {
                "system_prompt": "gen_sql",
                "tools": "db_tools.*",
                "max_turns": 5,
            },
            "compare": {
                "system_prompt": "compare",
                "tools": "db_tools.*",
                "max_turns": 5,
            },
            "gen_sql_summary": {
                "system_prompt": "gen_sql_summary",
                "max_turns": 5,
            },
            "gen_visual_report": {
                "system_prompt": "gen_visual_report",
                # Intentionally omit ``tools`` so the fixture exercises the
                # ``BaseVisualArtifactAgenticNode.DEFAULT_TOOLS`` fallback —
                # matches the real-world deployment where users rarely
                # override the runtime tool list for built-in subagents.
                "max_turns": 5,
            },
            "gen_visual_dashboard": {
                "system_prompt": "gen_visual_dashboard",
                # See the comment above on gen_visual_report.
                "max_turns": 5,
            },
            "explore": {
                "system_prompt": "explore",
                "max_turns": 15,
            },
            "gen_table": {
                "system_prompt": "gen_table",
                "tools": "db_tools.*",
                "max_turns": 10,
            },
        },
    }
    if project_name is not None:
        config_kwargs["project_name"] = project_name

    nodes: dict[str, NodeConfig] = {}
    agent_config = AgentConfig(nodes=nodes, **config_kwargs)

    # Set current datasource
    agent_config.current_datasource = "california_schools"
    return agent_config


@pytest.fixture
def agent_storage_config():
    """Use the production default storage configuration unless a suite overrides it."""
    return {}


@pytest.fixture
def agent_project_name():
    """Let AgentConfig derive its normal project name unless a suite overrides it."""
    return None


@pytest.fixture
def real_agent_config(tmp_path, reset_global_singletons, agent_project_name, agent_storage_config):
    """Create a fully real AgentConfig backed by a shared read-only SQLite database."""
    agent_config = _create_real_agent_config(
        tmp_path,
        CALIFORNIA_SCHOOLS_DB,
        read_only_db=True,
        project_name=agent_project_name,
        storage_config=agent_storage_config,
    )

    yield agent_config
    # tmp_path is pytest-managed; storage backends here use
    # ``agent_config.path_manager.data_dir`` which is rooted at tmp_path, so no
    # cwd cleanup is needed.


@pytest.fixture
def mutable_real_agent_config(tmp_path, reset_global_singletons, agent_project_name, agent_storage_config):
    """Create a real AgentConfig with a per-test mutable SQLite database copy."""
    db_path = os.path.join(str(tmp_path), "california_schools.sqlite")
    _copy_california_schools_db(db_path)

    yield _create_real_agent_config(
        tmp_path,
        db_path,
        read_only_db=False,
        project_name=agent_project_name,
        storage_config=agent_storage_config,
    )


# ---------------------------------------------------------------------------
# Mock LLM create_model fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_llm_create():
    """The ONLY allowed mock: patch LLMBaseModel.create_model to return MockLLMModel.

    Returns the MockLLMModel instance so tests can call model.reset(responses=[...])
    to configure LLM responses.
    """
    mock_model = MockLLMModel()
    with patch("datus.models.base.LLMBaseModel.create_model", return_value=mock_model):
        yield mock_model


@pytest.fixture
def datasource_policy(monkeypatch):
    """An optional SQL provider protecting one datasource in a mixed project."""
    from types import SimpleNamespace

    class Provider:
        def validate_context(self, context, *, datasource=None):
            if "sql_policy" in context and not isinstance(context["sql_policy"], dict):
                return SimpleNamespace(allowed=False, reason="Invalid effective SQL policy snapshot")
            if datasource in (None, "protected") and "tenant" not in context:
                return SimpleNamespace(allowed=False, reason="Tenant required")
            return SimpleNamespace(allowed=True)

        def requires_bound_read(self, context, *, datasource=None):
            return datasource in (None, "protected")

        def bind_read(self, *, read_context, policy_context):
            # A required provider failing to bind must stop the read.
            return None

        def before_metric_read(self, **kwargs):
            return SimpleNamespace(allowed=False, reason="Expected native binding")

    factories = {"sql-policy": lambda profile: Provider()}
    monkeypatch.setattr("datus.tools.policy_runtime.collect_plugin_policy_runtime_factories", lambda _: factories)
    return factories
