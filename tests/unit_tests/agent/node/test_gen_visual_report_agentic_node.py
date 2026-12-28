# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Unit tests for ``GenVisualReportAgenticNode``.

Design principle: NO mocks except LLM.

Covers:
* Node initialization wires the expected tools.
* ``ReportFilesystemFuncTool`` replaces the default filesystem tool.
* ``_prepare_artifacts`` registers the artifact tools but leaves the
  report slug unbound — the LLM owns the new/edit decision at runtime.
* End-to-end streaming run: LLM calls validate_render (against a
  pre-seeded dir) and validate_render.
* CLI mode compiles ``index.html`` after a successful validate_render.
* Binding-required failure when the LLM never calls start/bind_report.
* Incomplete-artifact failure when validate_render is never called.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from datus.configuration.node_type import NodeType
from datus.schemas.action_history import ActionHistory, ActionHistoryManager, ActionRole, ActionStatus
from datus.schemas.gen_visual_report_models import GenVisualReportNodeInput
from datus.tools.func_tool import (
    DBFuncTool,
    ReportArtifactTools,
    ReportFilesystemFuncTool,
    SemanticTools,
)
from tests.unit_tests.mock_llm_model import (
    MockToolCall,
    build_tool_then_response,
)


def _make_node(real_agent_config, **overrides):
    from datus.agent.node.gen_visual_report_agentic_node import GenVisualReportAgenticNode

    kwargs = dict(
        node_id="vr_node_test",
        description="Visual report node",
        node_type=NodeType.TYPE_GEN_VISUAL_REPORT,
        agent_config=real_agent_config,
        node_name="gen_visual_report",
    )
    kwargs.update(overrides)
    return GenVisualReportAgenticNode(**kwargs)


_APP_JSX_TEMPLATE = """\
/** @datus-title {title} */
import React from 'react';
import {{ useDatusArtifact }} from '@datus/web-artifact';

export default function App() {{
  const {{ useQuerySql }} = useDatusArtifact();
  const {{ data }} = useQuerySql('{data_ref}');
  return React.createElement('pre', null, JSON.stringify(data?.rows ?? []));
}}
"""


def _seed_render_on_disk(project_root: Path, report_slug: str, *, data_ref: str = "queries/q") -> None:
    """Seed a minimal validated render tree + matching query so renderer-side tests run."""
    report_dir = project_root / "reports" / report_slug
    (report_dir / "queries").mkdir(parents=True, exist_ok=True)
    (report_dir / "render").mkdir(exist_ok=True)
    (report_dir / "render" / "app.jsx").write_text(
        _APP_JSX_TEMPLATE.format(title="stub", data_ref=data_ref),
        encoding="utf-8",
    )
    slug = data_ref.split("/", 1)[-1]
    (report_dir / "queries" / f"{slug}.sql").write_text("SELECT 1", encoding="utf-8")
    (report_dir / "queries" / f"{slug}.json").write_text(
        '{"executed_at":"2026-05-13T00:00:00Z","datasource":"x","row_count":0,'
        '"columns":[{"name":"a","type":"integer"}],"rows":[]}',
        encoding="utf-8",
    )
    # manifest.json is part of the report contract — validate_render rejects
    # the artifact if it's missing.
    (report_dir / "manifest.json").write_text(
        f'{{"slug":"{report_slug}","name":"seeded report","description":"Unit-test seeded report.",'
        '"kind":"report","created_at":"2026-05-13T00:00:00Z"}\n',
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- #
# Initialization                                                              #
# --------------------------------------------------------------------------- #


class TestGenVisualReportInit:
    @pytest.mark.parametrize("tools", ["semantic_tools.*", "semantic_tools.query_metrics"])
    def test_saved_attribution_node_rejects_unselected_metrics(self, real_agent_config, mock_llm_create, tools):
        from datus.agent.node.node_factory import create_interactive_node
        from datus.storage.metric import MetricRAG

        model_dir = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource)
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "sales.yml").write_text("""version: 0.2.0.dev0
name: sales
datasets:
  - name: orders
    source: orders
    fields:
      - name: amount
        expression: {dialects: [{dialect: ANSI_SQL, expression: amount}]}
metrics:
  - name: order_volume
    expression: {dialects: [{dialect: ANSI_SQL, expression: 'COUNT(orders.amount)'}]}
""")
        MetricRAG(real_agent_config).store_batch(
            [
                {"name": name, "semantic_model_name": "sales", "subject_path": ["Sales"], "description": name}
                for name in ("revenue", "order_volume")
            ]
        )
        real_agent_config.agentic_nodes["sales_attribution"] = {
            "node_class": "gen_visual_report",
            "tools": f"{tools}, db_tools.*",
            "scoped_context": {"metrics": "@Metrics Sales.revenue"},
        }
        node = create_interactive_node("sales_attribution", real_agent_config)
        result = node.semantic_tools.query_metrics(metrics=["order_volume"])
        assert result.success == 0
        assert "outside this agent's configured metric scope" in result.error

        node._prepare_artifacts(GenVisualReportNodeInput(user_message="Analyze sales"))
        artifacts = node.report_artifact_tools
        assert artifacts.start_new_report("sales", "Sales", "Sales analysis").success == 1
        for name in ("unknown_metric", "order_volume"):
            saved = artifacts.save_metric_query(
                name="volume",
                query={"metric": {"name": name, "path": ["Sales"]}},
                goal="Measure volume",
                hypothesis="Volume increased",
            )
            assert saved.success == 0
            assert "order_volume" not in saved.error
            assert "outside this agent's configured metric scope" in saved.error

    @pytest.mark.parametrize("kind", ["gen_visual_report", "gen_visual_dashboard"])
    @pytest.mark.parametrize("isolated_output", [False, True])
    def test_strict_filesystem_reads_project_and_current_archive(
        self, real_agent_config, mock_llm_create, tmp_path, kind, isolated_output
    ):
        from datus.agent.node.node_factory import create_interactive_node

        project = Path(real_agent_config.project_root)
        (project / "source.txt").write_text("Published resources")
        workspace = tmp_path / "output"
        workspace.mkdir()
        if isolated_output:
            real_agent_config.artifact_output_root = str(workspace)
        else:
            real_agent_config.agentic_nodes[kind]["workspace_root"] = str(workspace)
        external = tmp_path / "external"
        external.mkdir()
        real_agent_config.filesystem_strict = True
        real_agent_config.filesystem_allowlist = {"allow_read": [str(project)], "allow_write": [str(external)]}
        node = create_interactive_node(kind, real_agent_config)
        old_archive = Path(node.session_manager.session_dir) / node.session_id / "data"
        old_archive.mkdir(parents=True)
        (old_archive / "old.txt").write_text("Original archive")
        node.relocate_session(scope="tenant", session_subdir="parent")
        session_root = Path(node.session_manager.session_dir)
        archive = session_root / node.session_id / "data"
        other = session_root / "other-session" / "data"
        for directory in (archive, other):
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "result.txt").write_text("Archived result")

        files = node.filesystem_func_tool
        project_result = files.grep("Published resources", str(project))
        assert project_result.success == 1, project_result.error
        assert project_result.result["matches"][0]["content"] == "Published resources"
        archive_result = files.glob("*.txt", str(archive))
        assert archive_result.success == 1, archive_result.error
        assert archive_result.result["files"] == [str(archive / "result.txt")]
        assert "Read-only path" in files.write_file(str(archive / "new.txt"), "blocked").error
        for forbidden in (other / "result.txt", old_archive / "old.txt"):
            result = files.read_file(str(forbidden))
            assert result.success == 0
            assert "strict mode" in result.error
        assert files.write_file(str(external / "blocked.txt"), "blocked").success == 0
        non_strict_files = node._make_filesystem_tool(strict=False)
        assert non_strict_files.write_file(str(external / "blocked.txt"), "blocked").success == 0
        assert not (external / "blocked.txt").exists()

        prompt = node._get_session_system_prompt()
        assert f"Current session archive (read-only): `{archive}`" in prompt
        assert f"Project resources (read-only): `{project}`" in prompt
        assert str(old_archive) not in prompt
        assert str(external) not in prompt

    def test_basic_init(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config)
        assert node.get_node_name() == "gen_visual_report"
        assert isinstance(node.db_func_tool, DBFuncTool)
        assert isinstance(node.semantic_tools, SemanticTools)
        assert isinstance(node.filesystem_func_tool, ReportFilesystemFuncTool)
        assert node.report_artifact_tools is None
        assert node._active_report_slug is None

    @pytest.mark.parametrize("db_tools", ["db_tools.*", "db_tools.list_tables, db_tools.execute_sql"])
    def test_tools_include_filesystem_and_db(self, real_agent_config, mock_llm_create, monkeypatch, db_tools):
        from datus.tools.db_tools.sqlite_connector import SQLiteConnector

        monkeypatch.setattr(SQLiteConnector, "supports_query_timeout_override", True)
        real_agent_config.agentic_nodes["gen_visual_report"]["tools"] = db_tools
        node = _make_node(real_agent_config)
        tools = {tool.name: tool for tool in node.tools}
        tool_names = tools.keys()
        # DB tool surface
        assert "list_tables" in tool_names
        assert "timeout" in tools["execute_sql"].params_json_schema["properties"]
        # Filesystem tool surface — write_file is how the LLM authors render/
        assert "read_file" in tool_names
        assert "write_file" in tool_names
        assert "edit_file" in tool_names
        assert "delete_file" in tool_names
        # Pre-execution: artifact tools are not registered yet
        assert "save_query" not in tool_names
        assert "validate_render" not in tool_names

    def test_tool_registry_registers_filesystem_tools(self, real_agent_config, mock_llm_create):
        """Filesystem tools must be declared in the ``filesystem_tools``
        category so ``PermissionHooks._handle_filesystem_zone`` engages and
        ``apply_proxy_tools`` recognises them as excluded via
        ``_FS_DEPENDENT_NODES``.
        """
        node = _make_node(real_agent_config)
        node._populate_tool_registry()
        registry = node.tool_registry.to_dict()
        for name in ("read_file", "write_file", "edit_file", "delete_file"):
            assert registry.get(name) == "filesystem_tools"
        # db_tools and semantic_tools also surface under their own categories.
        assert registry.get("execute_sql") == "db_tools"
        assert "read_query" not in registry
        assert "semantic_tools" in registry.values()

    def test_metric_discovery_tools_exposed_when_metrics_present(self, real_agent_config, mock_llm_create, monkeypatch):
        """When the project has indexed metrics, the visual report node must
        expose ``search_metrics`` to the LLM —
        otherwise the prompt advertises metric-first discovery while the
        tools are silently missing, and the model falls back to deriving
        SQL from raw table DDL. ``ContextSearchTools`` gates these tools
        on ``has_metrics``; patching ``_show_metrics`` to ``True`` is the
        minimal way to simulate a metric-rich project in a unit test and
        also exercises the ``context_search_tools.*`` wildcard expansion
        end-to-end.
        """
        from datus.tools.func_tool.context_search import ContextSearchTools

        monkeypatch.setattr(ContextSearchTools, "_show_metrics", lambda self: True)

        node = _make_node(real_agent_config)
        assert isinstance(node.context_search_tools, ContextSearchTools)
        tool_names = {t.name for t in node.tools}
        # search_metrics proves the metric discovery branch fired.
        # list_subject_tree is force-included whenever any context_search
        # branch fires, so it's a canary for the wildcard wiring itself.
        assert {"search_metrics", "list_subject_tree"}.issubset(tool_names)

    def test_apply_proxy_tools_keeps_filesystem_tools_unwrapped(self, real_agent_config, mock_llm_create):
        """End-to-end check on a real node: ``apply_proxy_tools`` invoked
        with the web-source pattern ``["write_file", "edit_file"]`` must
        leave both filesystem tools un-proxied because
        ``gen_visual_report`` is in ``_FS_DEPENDENT_NODES``.

        Guards against a time-of-check regression: the exclusion only
        fires when ``tool_registry`` is already populated, so this test
        does NOT pre-fill the registry — it relies on
        ``apply_proxy_tools`` triggering ``_populate_tool_registry``
        eagerly.
        """
        from datus.tools.proxy.proxy_tool import apply_proxy_tools

        node = _make_node(real_agent_config)
        # Snapshot the original ``on_invoke_tool`` callable for each fs
        # tool before applying the proxy wrapper.
        before = {t.name: t.on_invoke_tool for t in node.tools if t.name in {"write_file", "edit_file"}}
        assert before, "test setup: expected write_file/edit_file in node.tools"

        apply_proxy_tools(node, ["write_file", "edit_file"])

        after = {t.name: t.on_invoke_tool for t in node.tools if t.name in {"write_file", "edit_file"}}
        for name, original in before.items():
            assert after[name] is original, f"{name} was proxied despite gen_visual_report fs-dependent exclusion"

    def test_vscode_server_filesystem_omits_resolved_search_paths(self, real_agent_config, mock_llm_create, tmp_path):
        from datus.tools.proxy.proxy_tool import apply_proxy_tools

        real_agent_config._client_source = "vscode"
        real_agent_config.artifact_output_root = str(tmp_path / "output")
        Path(real_agent_config.artifact_output_root).mkdir()
        node = _make_node(real_agent_config)
        apply_proxy_tools(node, ["filesystem_tools.*"])
        assert not node.proxied_tool_names & {"glob", "grep"}
        files = node.filesystem_func_tool

        assert files.glob("*.txt").result == {"files": [], "truncated": False}
        assert files.grep("missing").result == {"matches": [], "truncated": False}
        assert files.grep("text", "missing.txt").error == "Path not found: missing.txt"


# --------------------------------------------------------------------------- #
# Pre-execution artifact wiring                                               #
# --------------------------------------------------------------------------- #


class TestPrepareReportArtifacts:
    def test_registers_intent_tools_without_binding(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config)
        user_input = GenVisualReportNodeInput(user_message="北美一季度门店销售分析")
        node.input = user_input

        node._prepare_artifacts(user_input)

        assert isinstance(node.report_artifact_tools, ReportArtifactTools)
        assert node._active_artifact_slug is None
        assert node.report_artifact_tools.report_slug is None
        assert node.report_artifact_tools.mode is None

        tool_names = {t.name for t in node.tools}
        assert "start_new_report" in tool_names
        assert "save_query" in tool_names
        assert "validate_render" in tool_names

        reports_root = Path(real_agent_config.project_root) / "reports"
        # No directories are created until the LLM commits to a slug.
        assert not reports_root.exists() or sorted(p.name for p in reports_root.iterdir()) == []


# --------------------------------------------------------------------------- #
# Execution                                                                   #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_execute_stream_end_to_end(real_agent_config, mock_llm_create):
    """LLM binds an existing report (pre-seeded on disk) and validates the render tree.

    This covers the agentic node's result-extraction + html-compile path
    without needing the mock LLM to author a fresh render tree end-to-end
    (that path is exercised in the artifact-tools tests). Pre-seeding
    ``render/`` + ``queries/`` + ``manifest.json`` and using
    ``validate_render`` keeps the test purely additive over the unit
    coverage.
    """
    project_root = Path(real_agent_config.project_root)
    existing_slug = "e2e_demo"
    _seed_render_on_disk(project_root, existing_slug, data_ref="queries/avg_sat_reading")

    mock_llm_create.reset(
        responses=[
            build_tool_then_response(
                tool_calls=[
                    MockToolCall(name="validate_render", arguments=json.dumps({"report_slug": existing_slug})),
                ],
                content="Report validated.",
            ),
        ]
    )

    node = _make_node(real_agent_config)
    node.input = GenVisualReportNodeInput(
        user_message=f"check {existing_slug}",
        database="california_schools",
    )

    actions = []
    async for action in node.execute_stream(ActionHistoryManager()):
        actions.append(action)

    final = actions[-1]
    assert final.role == ActionRole.ASSISTANT
    assert final.status == ActionStatus.SUCCESS

    result = final.output
    assert isinstance(result, dict)
    assert result["success"] is True
    assert result["report_slug"] == existing_slug
    assert result["app_jsx_path"] == f"reports/{existing_slug}/render/app.jsx"
    assert result["render_file_count"] == 1
    # No save_query in this run — the seed wrote the query file directly.
    assert result["query_count"] == 0

    report_dir = project_root / "reports" / existing_slug
    expected_html_rel = f"reports/{existing_slug}/index.html"
    assert result["html_path"] == expected_html_rel
    assert (report_dir / "index.html").is_file()

    # CLI mode streams a WORKFLOW status message carrying the compiled HTML's
    # absolute path so the user can reopen it after closing the browser tab.
    path_actions = [a for a in actions if a.action_type == "report_html_path"]
    assert len(path_actions) == 1, "expected exactly one report_html_path action in CLI mode"
    path_action = path_actions[0]
    assert path_action.role == ActionRole.WORKFLOW
    abs_html = str((report_dir / "index.html").resolve())
    assert abs_html in path_action.messages
    assert path_action.output["html_path"] == abs_html
    assert path_action.output["url"].startswith("file://")

    # Artifact card fields surface through the result so the SSE artifact
    # event can be built without touching disk a second time.
    assert result["artifact_kind"] == "report"
    assert result["artifact_mode"] == "edit"
    assert result["name"] == "seeded report"
    assert result["description"] == "Unit-test seeded report."
    assert result["created_at"] == "2026-05-13T00:00:00Z"


@pytest.mark.acceptance
@pytest.mark.asyncio
@pytest.mark.timeout(30)
@pytest.mark.parametrize("entrypoint", ["cli", "api", "bi", "workflow", "task"])
async def test_report_entrypoints_produce_readable_report(real_agent_config, mock_llm_create, tmp_path, entrypoint):
    """Existing entrypoints still complete a report with real tools and files."""
    from datus.agent.node.node import Node
    from datus.agent.node.node_factory import create_interactive_node, create_node_input
    from datus.api.models.agent_models import CreateAgentInput
    from datus.api.services.agent_service import AgentService
    from datus.api.services.report_service import ReportService
    from datus.cli.bootstrap_bi_subagents import stream_bi_save_subagents
    from datus.configuration.agent_config_loader import ConfigurationManager, configuration_manager
    from datus.schemas.agent_models import ScopedContext
    from datus.tools.func_tool.sub_agent_task_tool import SubAgentTaskTool
    from datus.utils.sub_agent_manager import SubAgentManager
    from tests.unit_tests.cli.test_chat_commands import _make_chat_commands

    slug = "school_summary"
    config = real_agent_config
    config.permissions_config = config._init_permissions_config({"profile": "auto"})
    mock_llm_create.reset(
        responses=[
            build_tool_then_response(
                tool_calls=[
                    MockToolCall("start_new_report", {"slug": slug, "name": "Schools", "description": "School counts"}),
                    MockToolCall(
                        "save_query",
                        {
                            "name": "school_count",
                            "sql": "SELECT COUNT(*) AS school_count FROM schools",
                            "goal": "Count schools",
                            "hypothesis": "The school table has records",
                            "fallback_reason": "No configured metric counts schools",
                        },
                    ),
                    MockToolCall(
                        "write_file",
                        {
                            "path": f"reports/{slug}/render/app.jsx",
                            "content": _APP_JSX_TEMPLATE.format(title="Schools", data_ref="queries/school_count"),
                        },
                    ),
                    MockToolCall("validate_render", {}),
                ],
                content="The school report is ready.",
            )
        ]
    )
    question = "Create a school count report."
    if entrypoint == "task":
        delegated = await SubAgentTaskTool(agent_config=config).task(
            type="gen_visual_report", prompt=question, description="School count report"
        )
        assert delegated.success == 1, delegated.error
        result = delegated.result
    else:
        name = "gen_visual_report"
        if entrypoint in {"api", "bi"}:
            config_file = tmp_path / "agent.yml"
            config_file.write_text("agent:\n  agentic_nodes: {}\n", encoding="utf-8")
            manager = configuration_manager(str(config_file), reload=True)
            if entrypoint == "api":
                name = "school_report"
                created = await AgentService().create_agent(
                    CreateAgentInput(name=name, type="gen_visual_report"), config
                )
                assert created.success, created.errorMessage
            else:
                name = "school_dashboard_attribution"
                subagents = SubAgentManager(manager, config.current_datasource, config)
                saved = [
                    action
                    async for action in stream_bi_save_subagents(
                        config,
                        sub_agent_name="school_dashboard",
                        description="Schools",
                        scoped_context=ScopedContext(tables="schools"),
                        sub_agent_manager=subagents,
                    )
                ]
                assert saved[-1].status == ActionStatus.SUCCESS
            config.agentic_nodes = ConfigurationManager(str(config_file)).get("agentic_nodes")

        if entrypoint == "cli":
            node = _make_chat_commands(config)._create_new_node(subagent_name=name)
        elif entrypoint == "workflow":
            node = Node.new_instance("school_report", "Schools", NodeType.TYPE_GEN_VISUAL_REPORT, agent_config=config)
        else:
            node = create_interactive_node(name, config)
        node.input = create_node_input(question, node)
        if entrypoint == "workflow":
            node = Node.from_dict(json.loads(json.dumps(node.to_dict())), config)
        actions = [action async for action in node.execute_stream(ActionHistoryManager())]
        assert actions[-1].status == ActionStatus.SUCCESS, mock_llm_create.tool_results
        result = actions[-1].output
        if entrypoint == "workflow":
            restored = Node.from_dict(json.loads(json.dumps(node.to_dict(), default=str)), config)
            result = restored.result.model_dump()

    root = Path(config.project_root)
    assert (root / result["app_jsx_path"]).is_file()
    assert (root / result["html_path"]).is_file()
    assert result["query_count"] == 1
    detail = await ReportService().get_detail(project_files_root=root, report_slug=result["report_slug"])
    assert detail.success, detail.errorMessage
    files = {file.path: file.content for file in detail.data.files}
    assert "render/app.jsx" in files
    assert json.loads(files["queries/school_count.json"])["row_count"] == 1


class TestReportDistResolution:
    """Verify the CLI flag → node_config priority for offline asset overrides."""

    def _make_dist(self, base: Path, name: str) -> Path:
        d = base / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.css").write_text(f"/* {name} css */", encoding="utf-8")
        (d / "index.umd.js").write_text(f"/* {name} js */", encoding="utf-8")
        return d

    def test_cli_override_wins_over_node_config(self, real_agent_config, mock_llm_create, tmp_path):
        node_dist = self._make_dist(tmp_path / "vendors", "from-node-config")
        cli_dist = self._make_dist(tmp_path / "vendors", "from-cli-flag")

        node = _make_node(real_agent_config)
        node.node_config["report_dist"] = str(node_dist)
        real_agent_config.report_dist_cli_override = str(cli_dist)

        report_slug = "priority_check_001"
        _seed_render_on_disk(Path(real_agent_config.project_root), report_slug)
        node._active_artifact_slug = report_slug

        html_rel = node._maybe_compile_html(report_slug)
        assert html_rel == f"reports/{report_slug}/index.html"

        copied_css = Path(real_agent_config.project_root) / "reports" / report_slug / "_assets" / "index.css"
        assert copied_css.read_text(encoding="utf-8") == "/* from-cli-flag css */"

    def test_node_config_used_when_cli_flag_absent(self, real_agent_config, mock_llm_create, tmp_path):
        node_dist = self._make_dist(tmp_path / "vendors", "node-only")

        node = _make_node(real_agent_config)
        node.node_config["report_dist"] = str(node_dist)
        if hasattr(real_agent_config, "report_dist_cli_override"):
            delattr(real_agent_config, "report_dist_cli_override")

        report_slug = "priority_check_002"
        _seed_render_on_disk(Path(real_agent_config.project_root), report_slug)
        node._active_artifact_slug = report_slug

        node._maybe_compile_html(report_slug)
        copied_css = Path(real_agent_config.project_root) / "reports" / report_slug / "_assets" / "index.css"
        assert copied_css.read_text(encoding="utf-8") == "/* node-only css */"


class TestHtmlPathStreamMessage:
    """Verify the compiled-HTML absolute path is surfaced into the action stream."""

    def test_post_validate_hook_emits_path_action_in_cli_mode(self, real_agent_config, mock_llm_create):
        from datus.schemas.gen_visual_report_models import GenVisualReportNodeResult

        node = _make_node(real_agent_config)
        report_slug = "path_msg_cli"
        _seed_render_on_disk(Path(real_agent_config.project_root), report_slug)
        node._active_artifact_slug = report_slug

        result = GenVisualReportNodeResult(success=True)
        action = node._post_validate_hook(report_slug, result)

        assert isinstance(action, ActionHistory)
        assert action.action_type == "report_html_path"
        assert action.role == ActionRole.WORKFLOW
        abs_html = str((Path(real_agent_config.project_root) / "reports" / report_slug / "index.html").resolve())
        assert action.output["html_path"] == abs_html
        assert abs_html in action.messages
        # The relative path is still recorded on the result for SaaS/task consumers.
        assert result.html_path == f"reports/{report_slug}/index.html"

    def test_post_validate_hook_returns_none_in_non_cli_mode(self, real_agent_config, mock_llm_create):
        from datus.schemas.gen_visual_report_models import GenVisualReportNodeResult

        # The API/gateway bootstraps disable the compile switch: SaaS renders
        # reports dynamically server-side and never compiles a standalone HTML.
        real_agent_config.compile_visual_html = False
        node = _make_node(real_agent_config)
        report_slug = "path_msg_saas"
        _seed_render_on_disk(Path(real_agent_config.project_root), report_slug)
        node._active_artifact_slug = report_slug

        result = GenVisualReportNodeResult(success=True)
        action = node._post_validate_hook(report_slug, result)

        assert action is None
        assert result.html_path is None
        assert not (Path(real_agent_config.project_root) / "reports" / report_slug / "index.html").exists()

    def test_filesystem_strict_does_not_skip_cli_compile(self, real_agent_config, mock_llm_create):
        from datus.schemas.gen_visual_report_models import GenVisualReportNodeResult

        # Regression: nightly enables agent.filesystem.strict as a safety
        # switch; that must not be read as an API deployment and silently
        # skip the compile (the report_html_path action disappeared).
        real_agent_config.filesystem_strict = True
        node = _make_node(real_agent_config)
        report_slug = "path_msg_strict_cli"
        _seed_render_on_disk(Path(real_agent_config.project_root), report_slug)
        node._active_artifact_slug = report_slug

        result = GenVisualReportNodeResult(success=True)
        action = node._post_validate_hook(report_slug, result)

        assert action is not None
        assert action.action_type == "report_html_path"
        assert (Path(real_agent_config.project_root) / "reports" / report_slug / "index.html").exists()


class _InlineThread:
    """Synchronous stand-in for ``threading.Thread`` so tests don't need sleeps."""

    def __init__(self, target=None, daemon=False, **kwargs):
        self._target = target
        self.daemon = daemon

    def start(self) -> None:
        if self._target is not None:
            self._target()


class TestAutoOpenInBrowser:
    """Verify ``_maybe_open_in_browser`` gates on ``agent_config.report_auto_open``."""

    def test_opens_browser_when_flag_enabled(self, real_agent_config, mock_llm_create, monkeypatch):
        node = _make_node(real_agent_config)
        real_agent_config.report_auto_open = True
        report_slug = "auto_open_yes"
        _seed_render_on_disk(Path(real_agent_config.project_root), report_slug)
        node._active_artifact_slug = report_slug

        opened = []
        monkeypatch.setattr("threading.Thread", _InlineThread)
        monkeypatch.setattr("webbrowser.open", lambda url, *a, **kw: opened.append(url) or True)

        node._maybe_compile_html(report_slug)

        assert len(opened) == 1, f"expected one webbrowser.open call, got {opened}"
        assert opened[0].startswith("file://")
        assert opened[0].endswith(f"reports/{report_slug}/index.html")

    def test_does_not_open_when_flag_disabled(self, real_agent_config, mock_llm_create, monkeypatch):
        node = _make_node(real_agent_config)
        real_agent_config.report_auto_open = False
        report_slug = "auto_open_no"
        _seed_render_on_disk(Path(real_agent_config.project_root), report_slug)
        node._active_artifact_slug = report_slug

        opened = []
        monkeypatch.setattr("threading.Thread", _InlineThread)
        monkeypatch.setattr("webbrowser.open", lambda url, *a, **kw: opened.append(url) or True)

        node._maybe_compile_html(report_slug)

        assert opened == [], f"webbrowser.open must not be called; got {opened}"

    def test_does_not_open_when_attribute_missing(self, real_agent_config, mock_llm_create, monkeypatch):
        node = _make_node(real_agent_config)
        if hasattr(real_agent_config, "report_auto_open"):
            delattr(real_agent_config, "report_auto_open")
        report_slug = "auto_open_default"
        _seed_render_on_disk(Path(real_agent_config.project_root), report_slug)
        node._active_artifact_slug = report_slug

        opened = []
        monkeypatch.setattr("threading.Thread", _InlineThread)
        monkeypatch.setattr("webbrowser.open", lambda url, *a, **kw: opened.append(url) or True)

        node._maybe_compile_html(report_slug)

        assert opened == []


@pytest.mark.asyncio
async def test_execute_stream_without_binding_and_no_answer_marks_failure(real_agent_config, mock_llm_create):
    """No binding AND no prose answer (the run did nothing) → binding-required failure."""
    from tests.unit_tests.mock_llm_model import build_simple_response

    mock_llm_create.reset(
        responses=[
            build_simple_response(""),
        ]
    )

    node = _make_node(real_agent_config)
    node.input = GenVisualReportNodeInput(user_message="forgetful run")

    actions = []
    async for action in node.execute_stream(ActionHistoryManager()):
        actions.append(action)

    final = actions[-1]
    result = final.output
    assert isinstance(result, dict)
    assert result["success"] is False
    assert result["app_jsx_path"] is None
    assert result["report_slug"] is None
    assert result["query_count"] == 0
    error = result.get("error") or ""
    assert "report_slug" in error
    # When no binding ever happened, the artifact-card fields stay None —
    # the SSE dispatcher then skips the artifact event and falls through
    # to the regular error path.
    assert result["artifact_kind"] == "report"
    assert result["artifact_mode"] is None
    assert result["name"] is None
    assert result["description"] is None
    assert result["created_at"] is None


@pytest.mark.asyncio
async def test_execute_stream_informational_answer_ends_normally(real_agent_config, mock_llm_create):
    """An informational question answered in prose without binding a report
    ends normally instead of surfacing the internal missing-binding error."""
    from tests.unit_tests.mock_llm_model import build_simple_response

    answer = "Earlier you switched the revenue chart to monthly and added a YoY column."
    mock_llm_create.reset(responses=[build_simple_response(answer)])

    node = _make_node(real_agent_config)
    node.input = GenVisualReportNodeInput(user_message="what did I change?")

    actions = []
    async for action in node.execute_stream(ActionHistoryManager()):
        actions.append(action)

    final = actions[-1]
    assert final.status == ActionStatus.SUCCESS
    result = final.output
    assert isinstance(result, dict)
    assert result["success"] is True
    assert not result.get("error")
    assert result["report_slug"] is None
    assert result["app_jsx_path"] is None
    assert result["response"] == answer


@pytest.mark.asyncio
async def test_execute_stream_bound_but_no_validate_marks_failure(real_agent_config, mock_llm_create):
    """LLM writes render files but never calls validate_render → incomplete-artifact failure."""
    mock_llm_create.reset(
        responses=[
            build_tool_then_response(
                tool_calls=[
                    MockToolCall(
                        name="start_new_report",
                        arguments=json.dumps(
                            {
                                "slug": "halfway",
                                "name": "halfway",
                                "description": "Bound but never validated — unit-test fixture.",
                            }
                        ),
                    ),
                    # The write is what makes this a half-finished build rather
                    # than a consultative turn — without it the run is just prose.
                    MockToolCall(
                        name="write_file",
                        arguments=json.dumps(
                            {
                                "path": "reports/halfway/render/app.jsx",
                                "content": (
                                    "import React from 'react';\nexport default function App() { return null; }\n"
                                ),
                            }
                        ),
                    ),
                ],
                content="I wrote the render tree but forgot to finalize.",
            ),
        ]
    )

    node = _make_node(real_agent_config)
    node.input = GenVisualReportNodeInput(user_message="bound-then-quit run")

    actions = []
    async for action in node.execute_stream(ActionHistoryManager()):
        actions.append(action)

    final = actions[-1]
    result = final.output
    assert isinstance(result, dict)
    assert result["success"] is False
    assert result["app_jsx_path"] is None
    assert result["report_slug"] == "halfway"
    assert result["query_count"] == 0
    assert "validate_render never returned success" in (result.get("error") or "")
    # start_new_report ran so mode=new and the manifest fields are populated;
    # the slug exists but the run still counts as failed because
    # validate_render never succeeded.
    assert result["artifact_mode"] == "new"
    assert result["name"] == "halfway"
    assert result["description"] == "Bound but never validated — unit-test fixture."
    assert result["created_at"]  # ISO timestamp written by start_new_report


@pytest.mark.asyncio
async def test_execute_stream_bound_consultative_turn_ends_normally(real_agent_config, mock_llm_create):
    """A read-only consultation on a selected artifact preserves its intent history."""
    project_root = Path(real_agent_config.project_root)
    existing_slug = "consult_demo"
    _seed_render_on_disk(project_root, existing_slug)

    intent = project_root / "reports" / existing_slug / "analysis/intent.md"
    intent.parent.mkdir(exist_ok=True)
    prior_intent = b"Original creation request.\n"
    intent.write_bytes(prior_intent)

    answer = "That section restates the KPI strip. Three options: drop it, merge it, or make it a callout."
    mock_llm_create.reset(
        responses=[
            build_tool_then_response(
                tool_calls=[
                    MockToolCall(
                        name="read_file",
                        arguments=json.dumps({"path": f"reports/{existing_slug}/render/app.jsx"}),
                    ),
                ],
                content=answer,
            ),
        ]
    )

    node = _make_node(real_agent_config)
    node.input = GenVisualReportNodeInput(report_slug=existing_slug, user_message="is this section worth keeping?")

    actions = []
    async for action in node.execute_stream(ActionHistoryManager()):
        actions.append(action)

    final = actions[-1]
    assert final.status == ActionStatus.SUCCESS
    result = final.output
    assert isinstance(result, dict)
    assert result["success"] is True
    assert not result.get("error")
    assert result["app_jsx_path"] is None
    assert result["response"] == answer
    assert intent.read_bytes() == prior_intent


class TestReportDistFromAgentConfig:
    """End-to-end guard for the ``agentic_nodes.gen_visual_report.report_dist`` key.

    Regression: ``_parse_node_config`` copied a fixed ``direct_attributes``
    whitelist out of the yml node section, and ``report_dist`` was not in it,
    so an offline renderer bundle configured in ``agent.yml`` was silently
    dropped and the report fell back to the unpkg CDN. These tests build the
    node from a real ``agent_config`` (not a hand-populated ``node_config``)
    so the whitelist itself is exercised.
    """

    def test_agent_config_report_dist_reaches_node_config(self, real_agent_config, mock_llm_create):
        dist = "/opt/web-artifact-render-dist-2.0.0"
        real_agent_config.agentic_nodes["gen_visual_report"]["report_dist"] = dist

        node = _make_node(real_agent_config)

        assert node.node_config.get("report_dist") == dist

    def test_maybe_compile_html_passes_report_dist_to_renderer(self, real_agent_config, mock_llm_create, monkeypatch):
        dist = "/opt/web-artifact-render-dist-2.0.0"
        real_agent_config.agentic_nodes["gen_visual_report"]["report_dist"] = dist

        node = _make_node(real_agent_config)
        report_slug = "dist_from_yml"
        _seed_render_on_disk(Path(real_agent_config.project_root), report_slug)

        recorded: dict = {}

        def _fake_render_report_html(*, project_root, report_slug, report_dist=None):
            recorded["report_dist"] = report_dist
            return Path(project_root) / "reports" / report_slug / "index.html"

        monkeypatch.setattr(
            "datus.agent.node.visual_artifact.report_html_renderer.render_report_html",
            _fake_render_report_html,
        )

        node._maybe_compile_html(report_slug)

        assert recorded["report_dist"] == Path(dist)


@pytest.mark.asyncio
@pytest.mark.parametrize("revalidate", [False, True])
async def test_mutation_invalidates_previous_render(real_agent_config, mock_llm_create, monkeypatch, revalidate):
    slug = "editable"
    _seed_render_on_disk(Path(real_agent_config.project_root), slug)
    entry = f"reports/{slug}/render/app.jsx"
    calls = [
        MockToolCall("validate_render", {}),
        MockToolCall("write_file", {"path": entry, "content": "export const title = 'Missing default';"}),
    ]
    if revalidate:
        calls.append(MockToolCall("validate_render", {}))
    mock_llm_create.reset(responses=[build_tool_then_response(tool_calls=calls, content="Finished editing.")])
    node = _make_node(real_agent_config)
    node.input = GenVisualReportNodeInput(user_message="Edit the report", report_slug=slug)
    finalized = []
    monkeypatch.setattr(node, "_run_finalize", lambda *args: finalized.append(args) or {})
    actions = [a async for a in node.execute_stream(ActionHistoryManager())]
    assert (Path(real_agent_config.project_root) / entry).read_text() == "export const title = 'Missing default';"
    result = actions[-1].output
    assert result["success"] is False
    assert result["app_jsx_path"] is None
    assert "validate_render" in result["error"]
    assert finalized == []


@pytest.mark.asyncio
async def test_final_result_validates_disk_after_parallel_write_and_validation(real_agent_config, mock_llm_create):
    import asyncio

    from datus.agent.node.stream_run_context import StreamRunContext

    slug = "editable"
    root = Path(real_agent_config.project_root)
    _seed_render_on_disk(root, slug)
    node = _make_node(real_agent_config)
    node.input = GenVisualReportNodeInput(user_message="Edit this report", report_slug=slug)
    node._prepare_artifacts(node.input)
    entry = f"reports/{slug}/render/app.jsx"
    validated = asyncio.Event()

    async def write():
        await validated.wait()
        return await asyncio.to_thread(node.filesystem_func_tool.write_file, entry, "export const title = 'Draft';")

    async def validate():
        result = await asyncio.to_thread(node.artifact_tools.validate_render, slug)
        validated.set()
        return result

    # gather returns results in call order, even though validation saw the old entry.
    results = await asyncio.gather(write(), validate())
    assert [r.success for r in results] == [1, 1]
    manager = ActionHistoryManager()
    for name, result in zip(("write_file", "validate_render"), results):
        manager.add_action(
            ActionHistory(
                action_id=name,
                role=ActionRole.TOOL,
                action_type=name,
                status=ActionStatus.SUCCESS,
                output=result.model_dump(),
            )
        )
    ctx = StreamRunContext(user_input=node.input, action_history_manager=manager)
    final = node._build_success_result(ctx)
    assert final.success is False
    assert "export default" in final.error
    assert final.app_jsx_path is None
    assert ctx.extras["artifact_app_jsx_rel_path"] is None
