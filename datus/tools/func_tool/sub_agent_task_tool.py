# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
SubAgentTaskTool for delegating specialized tasks to AgenticNode instances.

This module provides a tool that enables ChatAgenticNode to delegate tasks
(e.g., SQL generation) to specialized AgenticNode instances (e.g., GenSQLAgenticNode),
giving each subagent full node capabilities: independent session, config-driven
tools, template rendering, and action history.
"""

from __future__ import annotations

import uuid
from contextlib import nullcontext
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional

from agents import Tool
from pydantic_core import to_jsonable_python

from datus.configuration.agent_config import AgentConfig
from datus.configuration.inherited_memory_overrides import inherited_memory
from datus.configuration.node_type import NodeType
from datus.configuration.scoped_context_overrides import effective_subagent
from datus.schemas.action_history import (
    SUBAGENT_COMPLETE_ACTION_TYPE,
    ActionHistory,
    ActionHistoryManager,
    ActionRole,
    ActionStatus,
)
from datus.schemas.agent_models import ScopedContext, SubAgentConfig
from datus.schemas.at_context import apply_at_context
from datus.tools.func_tool.base import FuncToolResult, parse_tool_args, write_back_tool_args
from datus.tools.registry.contracts import definition_from_callable, registered_function_tool, tool_contract
from datus.utils.async_utils import drain_cleanup
from datus.utils.constants import SYS_SUB_AGENTS
from datus.utils.exceptions import DatusException
from datus.utils.loggings import get_logger
from datus.utils.memory_loader import resolve_memory_node
from datus.utils.node_utils import validate_node_class

if TYPE_CHECKING:
    from datus.agent.node.agentic_node import AgenticNode
    from datus.cli.execution_state import InteractionBroker
    from datus.schemas.action_bus import ActionBus
    from datus.schemas.base import BaseInput

logger = get_logger(__name__)

# Mapping from subagent type string to NodeType constants
NODE_CLASS_MAP = {
    "decision_analysis": NodeType.TYPE_DECISION_ANALYSIS,
    "gen_sql": NodeType.TYPE_GEN_SQL,
    "chat": NodeType.TYPE_CHAT,
    "ask_metrics": NodeType.TYPE_ASK_METRICS,
    "ontology_analyst": NodeType.TYPE_ONTOLOGY_ANALYST,
    "gen_visual_report": NodeType.TYPE_GEN_VISUAL_REPORT,
    "gen_visual_dashboard": NodeType.TYPE_GEN_VISUAL_DASHBOARD,
    "semantic": NodeType.TYPE_SEMANTIC,
    "sql_summary": NodeType.TYPE_SQL_SUMMARY,
    "explore": NodeType.TYPE_EXPLORE,
    "gen_table": NodeType.TYPE_GEN_TABLE,
    "gen_job": NodeType.TYPE_GEN_JOB,
    "gen_skill": NodeType.TYPE_GEN_SKILL,
}

# Descriptions for built-in system subagents (used in task tool description for LLM)
BUILTIN_SUBAGENT_DESCRIPTIONS = {
    "gen_sql": (
        "Generate optimized SQL queries. Returns JSON with {sql, response, tokens_used}. "
        "For complex SQL (50+ lines), returns {sql_file_path, sql_preview, response} instead - "
        "pass sql_file_path directly to execute_sql() to execute (no need to read_file() first). "
        "Modifications return sql_diff in unified diff format. "
        "Use for specialist SQL generation, optimization and iterative query changes. "
        "Use when SQL authorship or optimization is the requested deliverable. "
        "Ordinary data questions and execution of complete user-supplied read-only SQL can stay in chat "
        "when its tools are sufficient."
    ),
    "explore": (
        "Read-only exploration of the project's existing data sources, available knowledge indexes, "
        "and workspace files within the agent's configured scope. It has no separate hidden knowledge store, "
        "no semantic-layer metric execution tools (list_metrics, get_metric, query_metrics), "
        "and no built-in tools to run Bash or Python or write files.\n"
        "  Follow explicit workflow and delegation instructions, including those in plan mode and skill workflows. "
        "Use Explore for a focused, bounded investigation across multiple tables, domains, or directories, "
        "or for a fresh read-only lookup after new knowledge has been indexed. "
        "Ordinary data questions and focused lookups can stay in the current agent when its tools are sufficient.\n"
        "  * Schema+Sample: inspect database schemas and sample rows with read-only SQL.\n"
        "    Prompt example: 'Compare orders and refunds columns and sample 10 rows from each to identify join keys.'\n"
        "  * Knowledge: search indexed reference SQL, definitions, domain rules, and semantic objects.\n"
        "    Prompt example: 'Find indexed reference SQL and related definitions for the specified reporting domain. "
        "Report any missing evidence.'\n"
        "  * File: search and read workspace SQL files, documentation, and configuration files.\n"
        "    Prompt example: 'Find refund logic in the reports and models directories and cite the relevant files.'\n"
        "  Returns JSON with {response, tokens_used}."
    ),
    "ask_metrics": (
        "Metric question-answering agent that can be scoped to a business context or published audience. "
        "Use when the user selects this agent or its specific scoped context is needed; "
        "ordinary chat can query metrics and analyze contributions directly. "
        "Use for KPI values, trends, grouped metric results, and metric attribution "
        "when the question can be answered by the semantic layer. Does not fall back "
        "to raw SQL. "
        "Read-only analysis; does not create or change semantic definitions. "
        "Returns JSON with {response, markdown_report, tokens_used}."
    ),
    "ontology_analyst": (
        "Answer data questions over the current datasource's Apache Ossie ontology "
        "(business concepts, their role-named links and closed value sets) through the "
        "semantic layer: metric values, trends and attribution like ask_metrics, plus "
        "record-level answers (list ids, names, statuses of matching records). Use when "
        "this scoped agent is selected or ontology relationship capabilities are needed, such as "
        "which relationship is meant (the airport a flight arrives at vs departs from), "
        "filters on coded status values, or asks for individual records. Does not fall "
        "back to raw SQL. Read-only analysis; does not author ontology or mapping definitions. "
        "Prompt: provide the question directly. "
        "Returns JSON with {response, markdown_report, tokens_used}."
    ),
    "decision_analysis": (
        "Create, revise and preview a saved decision. For edits, delegate the original title and requested "
        "changes directly. The specialist can resolve the exact title via read_decision(decision_name=...). "
        "Pass decision_datasource with the exact project "
        "datasource identifier, including on resume. For trials without subjects, first ask which names to check. "
        "Resolve names via authorized read-only lookups on the bound datasource. Clarify ambiguous matches, "
        "never guess IDs or default to all. Pass verified keys, original date, raw parameters and fileDigest. "
        "Keep fixed time windows literal unless the user explicitly requests adjustable periods."
    ),
    "gen_visual_report": (
        "Produce a visualizable report artifact under "
        "<project_root>/reports/<id>/ (render/*.jsx + saved query snapshots). "
        "The subagent writes a render/ tree of React modules — the entry "
        "render/app.jsx imports siblings like render/kpi-banner.jsx via relative "
        "paths and reads pre-executed query results via useQuery. "
        "Use when the requested deliverable is a persisted visual report with charts/tables "
        "and pre-executed query results. The CLI can export the artifact as HTML. "
        "Interactive filters that must re-query data require an assistant advertising that capability. "
        "When the user wants a report driven by existing or defined metrics / KPIs "
        "(names specific metrics, or asks for it to be based on metrics), "
        "discover it with the semantic-layer tools and save its result with save_metric_query. "
        "Use save_query for justified SQL fallback when no metric fits. "
        "For external dashboard conversion, accept only the bounded report-building phase "
        "after the main agent has followed the conversion workflow. "
        "Prompt: provide the analytical question and any context (time range, scope, "
        "metrics of interest); the agent will discover data, save query snapshots, "
        "write_file the render/*.jsx components, then finalize with validate_render. "
        "Returns JSON with {response, report_slug, app_jsx_path, render_file_count, "
        "html_path, query_count, tokens_used}."
    ),
    "gen_visual_dashboard": (
        "Produce a parameterized visual dashboard artifact under "
        "<project_root>/dashboards/<slug>/ (render/*.jsx + parameterized queries + manifest.json). "
        "At view time useQuery supplies the selected filter values, and the backend executes "
        "the saved metric recipe or Jinja2 SQL template live against the bound datasource. "
        "Use this whenever the user asks for an interactive dashboard with filters "
        "(date range, region, segment, etc.) that should re-query data on demand, "
        "instead of a one-shot pre-baked report. "
        "When the user wants the dashboard driven by existing or defined metrics / KPIs "
        "(names specific metrics, or asks for it to be based on metrics), "
        "discover it with the semantic-layer tools and save a live recipe with save_metric_query_template. "
        "Use save_query_template for justified SQL fallback when no metric fits. "
        "For external dashboard conversion, accept only the bounded visualization phase "
        "after the main agent has followed the conversion workflow. "
        "The subagent picks a fresh slug "
        "via start_new_dashboard (or edits an existing slug directly), "
        "persists each query, writes the render/*.jsx "
        "components, then finalizes with validate_render. "
        "Prompt: provide the dashboard question/topic plus the filter dimensions "
        "the user wants exposed; the agent will discover data, build templates, and "
        "wire them to the JSX filter state. Returns JSON with {response, "
        "dashboard_slug, app_jsx_path, render_file_count, template_count, tokens_used}."
    ),
    "semantic_modeling": (
        "Create or update Dosi semantic datasets, metrics, or both in one coherent run. "
        "Delegate one independent semantic model per task call. Preserve the requested dataset and metric scope "
        "for that model in each call. Pass the exact existing target or a distinct proposed model name for each "
        "requested independent model, even when multiple models share a domain. "
        "Use for explicitly requested definition changes or an authoring phase authorized by the enclosing workflow; "
        "ordinary data questions do not require creating new definitions. "
        "Prefer this owner when a request may need metric prerequisites or spans both artifact kinds. "
        "It always inspects the active datasource's existing semantic models first, reuses the unique suitable "
        "target unless the request explicitly asks for a separate new model with a proposed name, interprets "
        "the supplied SQL and request directly, and validates it before Host reconciliation. "
        "Preserve table names, pasted SQL, or an explicitly named workspace SQL file path in the delegated prompt. "
        "Returns JSON with {response, semantic_models, status, tokens_used}."
    ),
    "gen_sql_summary": (
        "Analyze and summarize SQL queries into reusable knowledge base entries for semantic search. "
        "Use when asked to summarize, document, or index SQL queries for future reference. "
        "A NEW session prompt MUST contain a complete SQL query, optionally with business context. "
        "For follow-up edits, resume the original session and entry using its prior SQL; "
        "the prompt may contain only the requested change and scope reminders. "
        "Returns JSON with {response, sql_summary_file, scope_reference, tokens_used}."
    ),
    "gen_skill": (
        "Create, edit, optimize, or review Datus skills using shared authoring standards. "
        "Inspect relevant context, organize SKILL.md and supporting resources, review content, "
        "and verify findings with available tools. Review-only requests return findings without changing files. "
        "Prompt: describe the requested skill or changes, or provide a skill to review. "
        "Returns JSON with {response, skill_name, skill_path, tokens_used}."
    ),
    "gen_table": (
        "Create database tables with two input modes: "
        "(1) SQL-based: provide a JOIN/SELECT SQL → CTAS to create a wide table for query acceleration. "
        "(2) Natural language: describe the table structure (columns, types, purpose) → generate CREATE TABLE DDL. "
        "Both modes: the agent analyzes the input, proposes a table schema, asks for confirmation, "
        "and executes the DDL. Also owns later requested inserts, updates or schema changes "
        "to the table it delivered: resume the same session, preserve the table, apply and verify "
        "only the requested change instead of creating another table. For Dosi semantic authoring on the new table, "
        "delegate separately to the advertised semantic-definition authoring assistant. "
        "Returns JSON with {response, tokens_used}."
    ),
    "gen_job": (
        "Execute data pipeline jobs — BOTH intra-database ETL AND cross-database migration. "
        "For intra-database ETL: builds a target table from source tables using SQL "
        "(CREATE TABLE AS SELECT, INSERT from SELECT, etc.) within the SAME database. "
        "For cross-database transfer: transfers data between different database engines "
        "(e.g., DuckDB to Greenplum, MySQL to StarRocks, Postgres to ClickHouse). "
        "Handles cross-dialect type mapping, target DDL generation, data transfer via "
        "transfer_query_result, and lightweight post-transfer reconciliation "
        "(tool-reported row count parity plus target-side sanity checks) when source and target differ. "
        "Inspects source and target schemas, generates DDL, writes data, validates results. "
        "Prompt: describe what you want to build or migrate; specify source/target databases "
        "and tables. Returns JSON with {response, tokens_used}."
    ),
}


class SubAgentTaskTool:
    """Delegate specialized tasks to AgenticNode instances within ChatAgenticNode.

    Supports an internal ``gen_sql`` type (always available) and any custom
    subagents declared in ``agent.yml`` under ``agentic_nodes``.

    Each subagent is a real AgenticNode instance (e.g., GenSQLAgenticNode)
    with its own session, tools, and configuration. A fresh node is created
    for every task invocation to ensure fully independent context.
    """

    permission_category: str = "sub_agent_tools"

    def __init__(
        self,
        agent_config: AgentConfig,
        allowed_subagents: Optional[List[str]] = None,
        parent_node_name: Optional[str] = None,
    ):
        self.agent_config = agent_config
        self._allowed_subagents = allowed_subagents
        self._parent_node_name = parent_node_name
        self._visual_parent_input = None
        self._visual_intent_timestamp = ""
        self._action_bus: Optional["ActionBus"] = None
        self._interaction_broker: Optional["InteractionBroker"] = None
        self._parent_node: Optional["AgenticNode"] = None

    def set_action_bus(self, bus: "ActionBus") -> None:
        """Inject the :class:`ActionBus` for forwarding sub-agent actions."""
        self._action_bus = bus

    def set_interaction_broker(self, broker: "InteractionBroker") -> None:
        """Inject the parent's :class:`InteractionBroker` for transparent pass-through.

        When set, sub-agent hooks will use the parent's broker for user interactions.
        This ensures that CLI/Web ``submit()`` calls on ``current_node.interaction_broker``
        correctly resolve sub-agent interaction futures.
        """
        self._interaction_broker = broker

    def set_parent_node(self, node: "AgenticNode") -> None:
        """Store a reference to the parent :class:`AgenticNode`.

        The parent's ``proxy_tool_patterns`` and ``tool_channel`` are read
        lazily in :meth:`_execute_node` so sub-agent tools are automatically
        proxied when the parent has proxy tools configured.
        """
        self._parent_node = node

    # ── public API ──────────────────────────────────────────────────────

    def available_tools(self) -> List[Tool]:
        """Return a single ``task`` FunctionTool with a dynamic description."""
        description = self._build_task_description()
        schema: Dict[str, Any] = {
            "type": "object",
            "properties": {
                "type": {
                    "type": "string",
                    "description": (
                        "Required. Select exactly one subagent name from the Available types "
                        "listed in this tool description. Never omit this argument, even when "
                        "the intended subagent is obvious from context."
                    ),
                },
                "prompt": {
                    "type": "string",
                    "description": (
                        "Task goal, known evidence, exact target, allowed operations, protected items, "
                        "and completion/stop conditions. On resume, send the requested change and scope reminders."
                    ),
                },
                "description": {
                    "type": "string",
                    "description": "A short one-line summary of the task goal (shown in compact display)",
                },
                "decision_datasource": {
                    "type": "string",
                    "description": "For decision_analysis and its aliases. Set the target datasource explicitly when known.",
                },
                "session_id": {
                    "type": "string",
                    "description": (
                        "Optional. Pass back a session_id from a previous task() result to "
                        "CONTINUE the same subagent's conversation with full prior context. "
                        "Use for iterative refinement (e.g. 'rewrite the previous SQL using "
                        "INNER JOIN' or 'narrow the report to the EU region'). Must belong "
                        "to a subagent of the SAME `type`. Omit to start a fresh session."
                    ),
                },
            },
            "required": ["type", "prompt", "description"],
        }
        accepted_args = frozenset(schema["properties"])

        async def _invoke(_tool_ctx, args_str) -> dict:
            args, canonical_json, error = parse_tool_args(
                args_str,
                tool_name="task",
            )
            write_back_tool_args(_tool_ctx, canonical_json)
            if error:
                return FuncToolResult(success=0, error=error).model_dump()
            # ``strict_json_schema=False`` means the provider does not enforce the
            # schema, so a model can emit keys that are not declared here (garbled
            # or hallucinated names, or ``call_id`` which this wrapper supplies).
            # Splatting those into ``task()`` raises TypeError inside the tool
            # invocation, which aborts the entire streaming run instead of failing
            # this one call. Drop them; genuinely missing required arguments are
            # still reported by ``task()`` with a retry hint.
            unexpected = sorted(set(args) - accepted_args)
            if unexpected:
                logger.warning("Ignoring unsupported task() argument(s): %s", ", ".join(unexpected))
                args = {key: value for key, value in args.items() if key in accepted_args}
            # Resolve parent call_id from SDK ToolContext for action linking
            call_id = getattr(_tool_ctx, "tool_call_id", None) if _tool_ctx else None
            result = await self.task(call_id=call_id, **args)
            return result.model_dump()

        return [
            registered_function_tool(
                definition=definition_from_callable(self.task),
                name="task",
                description=description,
                params_json_schema=schema,
                on_invoke_tool=_invoke,
                strict_json_schema=False,
            )
        ]

    @tool_contract(access="restricted", direct_call=False)
    async def task(
        self,
        type: str = "",
        prompt: str = "",
        description: str = "",
        call_id: Optional[str] = None,
        session_id: Optional[str] = None,
        decision_datasource: Optional[str] = None,
    ) -> FuncToolResult:
        """Execute a subagent task of the given *type*.

        When ``session_id`` is provided the subagent resumes that prior session
        from disk so the new ``prompt`` is appended to existing turn history.
        """
        if not type:
            return FuncToolResult(success=0, error=self._missing_parameter_retry("type"))
        if not prompt:
            return FuncToolResult(success=0, error=self._missing_parameter_retry("prompt"))
        # Some models fill an optional string with "" to mean "new session"; as a
        # resume id it fails the format check and burns a turn on the retry.
        if isinstance(session_id, str) and not session_id.strip():
            session_id = None

        try:
            return await self._execute_node(
                type,
                prompt,
                description=description,
                call_id=call_id,
                session_id=session_id,
                decision_datasource=decision_datasource,
            )
        except Exception as e:
            logger.error(f"Task tool execution error (type={type}): {e}")
            return FuncToolResult(success=0, error=f"Task execution failed: {str(e)}")

    def _missing_parameter_retry(self, parameter: str) -> str:
        """Build an actionable retry message for a missing required argument."""
        available = self._get_available_types()
        if not available:
            return (
                f"Missing required parameter: {parameter}. "
                "No subagent types are currently available. "
                "Update the subagent allowlist or agent configuration before retrying."
            )

        available_text = ", ".join(available)
        example_type = "gen_sql" if "gen_sql" in available else available[0]
        return (
            f"Missing required parameter: {parameter}. Retry task() with all required arguments. "
            f"Set `type` to exactly one of these Available types: {available_text}. "
            f'Example: task(type="{example_type}", prompt="<task or question>", '
            'description="<short one-line goal>").'
        )

    # ── node creation ─────────────────────────────────────────────────

    def _nest_session(self, node, parent_session_id: str) -> None:
        """Store the subagent's session under the main session, in the user's scope.

        Path: ``{sessions_dir}/{user_scope}/{parent_session_id}/{subagent_session_id}.db``.
        """
        if not hasattr(node, "relocate_session"):
            node.session_subdir = parent_session_id
            return
        node.relocate_session(scope=getattr(self._parent_node, "scope", None), session_subdir=parent_session_id)

    def _create_node(self, subagent_type: str, session_id: Optional[str] = None):
        """Create a new AgenticNode instance for the given subagent type.

        Both builtin (SYS_SUB_AGENTS) and custom agents propagate
        ``is_subagent=True`` so the child's constructor skips SubAgentTaskTool
        setup entirely — enforcing strict 2-level depth at the source rather
        than stripping tools post-construction.

        ``session_id`` is forwarded to the constructor so resume flows open the
        existing session DB on first turn — no post-construct mutation.
        """
        # Builtin system subagents have non-standard constructors
        from datus.agent.agent_registry import resolve_configurable_agent

        configurable = resolve_configurable_agent(subagent_type, self.agent_config) is not None
        if subagent_type in SYS_SUB_AGENTS and subagent_type != "decision_analysis" and not configurable:
            node = self._create_builtin_node(subagent_type, session_id=session_id)
        else:
            node_type, node_name = self._resolve_node_type(subagent_type)
            node_id = f"task_{subagent_type}_{uuid.uuid4().hex[:8]}"
            description = f"SubAgent task: {subagent_type}"

            from datus.agent.node.node import Node

            node = Node.new_instance(
                node_id=node_id,
                description=description,
                node_type=node_type,
                agent_config=self.agent_config,
                node_name=node_name,
                is_subagent=True,
                session_id=session_id,
                execution_mode=self._resolve_execution_mode(),
            )

        self._inherit_permission_profile(node)
        return node

    def _inherit_permission_profile(self, node: Any) -> None:
        """Run the child under the profile the parent is actually running under.

        A per-request ``permission_mode`` is applied to the top-level node's
        ``PermissionManager`` only — ``AgentConfig`` is shared across
        concurrent requests, so the override deliberately never touches it.
        The child is built from that same shared config, so without this it
        falls back to the server default: a user who asked for ``dangerous``
        gets permission prompts as soon as the work lands in a subagent.

        Workflow children are left alone — they force ``dangerous`` by design
        (see ``AgenticNode._setup_permission_manager``), and copying an
        interactive parent's profile down would narrow that.
        """
        if getattr(node, "execution_mode", None) == "workflow" and node.type not in NodeType.CONFIGURABLE_TYPES:
            return

        parent_manager = getattr(self._parent_node, "permission_manager", None)
        if parent_manager is None:
            return

        from datus.tools.permission.live_profile import LivePermissionProfile
        from datus.tools.permission.profile_override import apply_profile_override

        live_profile = getattr(parent_manager, "live_profile", None)
        if isinstance(live_profile, LivePermissionProfile):
            live_profile.register(getattr(node, "permission_manager", None))
            return

        apply_profile_override(
            getattr(node, "permission_manager", None),
            self.agent_config,
            getattr(parent_manager, "active_profile", None),
            subject=f"subagent node={getattr(node, 'node_id', None)}",
        )

    def _resolve_execution_mode(self) -> Literal["interactive", "workflow"]:
        """Resolve execution_mode from the parent node, defaulting to 'interactive'."""
        if self._parent_node and hasattr(self._parent_node, "execution_mode"):
            mode = self._parent_node.execution_mode
            if mode in ("interactive", "workflow"):
                return mode
        return "interactive"

    def _create_builtin_node(self, subagent_type: str, session_id: Optional[str] = None):
        """Create a builtin system subagent node with its non-standard constructor."""
        if subagent_type == "semantic_modeling":
            from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

            return SemanticModelingAgenticNode(
                agent_config=self.agent_config,
                execution_mode=self._resolve_execution_mode(),
                is_subagent=True,
                session_id=session_id,
            )
        elif subagent_type == "gen_sql_summary":
            from datus.agent.node.sql_summary_agentic_node import SqlSummaryAgenticNode

            return SqlSummaryAgenticNode(
                node_name="gen_sql_summary",
                agent_config=self.agent_config,
                execution_mode=self._resolve_execution_mode(),
                is_subagent=True,
                session_id=session_id,
            )
        elif subagent_type == "gen_sql":
            from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

            return GenSQLAgenticNode(
                node_id=f"task_gen_sql_{uuid.uuid4().hex[:8]}",
                description="SQL generation node for gen_sql",
                node_type="gen_sql",
                input_data=None,
                agent_config=self.agent_config,
                tools=None,
                node_name="gen_sql",
                execution_mode=self._resolve_execution_mode(),
                is_subagent=True,
                session_id=session_id,
            )
        elif subagent_type == "ontology_analyst":
            from datus.agent.node.ontology_analyst_agentic_node import OntologyAnalystAgenticNode

            return OntologyAnalystAgenticNode(
                node_id=f"task_ontology_analyst_{uuid.uuid4().hex[:8]}",
                description="Ontology question-answering node for ontology_analyst",
                node_type="ontology_analyst",
                input_data=None,
                agent_config=self.agent_config,
                tools=None,
                node_name="ontology_analyst",
                execution_mode=self._resolve_execution_mode(),
                is_subagent=True,
                session_id=session_id,
            )
        elif subagent_type == "ask_metrics":
            from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode

            return AskMetricsAgenticNode(
                node_id=f"task_ask_metrics_{uuid.uuid4().hex[:8]}",
                description="Metric question-answering node for ask_metrics",
                node_type="ask_metrics",
                input_data=None,
                agent_config=self.agent_config,
                tools=None,
                node_name="ask_metrics",
                execution_mode=self._resolve_execution_mode(),
                is_subagent=True,
                session_id=session_id,
            )
        elif subagent_type == "gen_visual_report":
            from datus.agent.node.gen_visual_report_agentic_node import GenVisualReportAgenticNode

            return GenVisualReportAgenticNode(
                node_id=f"task_gen_visual_report_{uuid.uuid4().hex[:8]}",
                description="Visual report generation node for gen_visual_report",
                node_type="gen_visual_report",
                input_data=None,
                agent_config=self.agent_config,
                tools=None,
                node_name="gen_visual_report",
                execution_mode=self._resolve_execution_mode(),
                is_subagent=True,
                session_id=session_id,
            )
        elif subagent_type == "gen_visual_dashboard":
            from datus.agent.node.gen_visual_dashboard_agentic_node import GenVisualDashboardAgenticNode

            return GenVisualDashboardAgenticNode(
                node_id=f"task_gen_visual_dashboard_{uuid.uuid4().hex[:8]}",
                description="Visual dashboard generation node for gen_visual_dashboard",
                node_type="gen_visual_dashboard",
                input_data=None,
                agent_config=self.agent_config,
                tools=None,
                node_name="gen_visual_dashboard",
                execution_mode=self._resolve_execution_mode(),
                is_subagent=True,
                session_id=session_id,
            )
        elif subagent_type == "gen_table":
            from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

            return GenTableAgenticNode(
                agent_config=self.agent_config,
                execution_mode=self._resolve_execution_mode(),
                node_id=f"task_gen_table_{uuid.uuid4().hex[:8]}",
                is_subagent=True,
                session_id=session_id,
            )
        elif subagent_type == "gen_job":
            from datus.agent.node.gen_job_agentic_node import GenJobAgenticNode

            return GenJobAgenticNode(
                agent_config=self.agent_config,
                execution_mode=self._resolve_execution_mode(),
                is_subagent=True,
                session_id=session_id,
            )
        elif subagent_type == "gen_skill":
            from datus.agent.node.gen_skill_agentic_node import SkillCreatorAgenticNode

            return SkillCreatorAgenticNode(
                node_id=f"task_gen_skill_{uuid.uuid4().hex[:8]}",
                description="Skill generation node",
                node_type="gen_skill",
                input_data=None,
                agent_config=self.agent_config,
                tools=None,
                node_name="gen_skill",
                execution_mode=self._resolve_execution_mode(),
                is_subagent=True,
                session_id=session_id,
            )
        else:
            raise ValueError(f"Unknown builtin subagent type: {subagent_type}")

    def _resolve_node_type(self, subagent_type: str) -> tuple:
        """Resolve subagent type string to (NodeType, node_name) tuple.

        Returns:
            Tuple of (node_type_constant, node_name_for_config).

        Raises:
            ValueError: If the subagent type is not recognized.
        """
        from datus.agent.agent_registry import resolve_configurable_agent

        if resolve_configurable_agent(subagent_type, self.agent_config) is not None:
            return NodeType.TYPE_CONFIGURABLE, subagent_type
        # Built-in gen_sql type
        if subagent_type == "gen_sql":
            return NodeType.TYPE_GEN_SQL, "gen_sql"

        # Built-in explore type
        if subagent_type == "explore":
            return NodeType.TYPE_EXPLORE, "explore"

        if subagent_type == "ask_metrics":
            return NodeType.TYPE_ASK_METRICS, "ask_metrics"

        if subagent_type == "ontology_analyst":
            return NodeType.TYPE_ONTOLOGY_ANALYST, "ontology_analyst"

        # Built-in gen_visual_report type
        if subagent_type == "gen_visual_report":
            return NodeType.TYPE_GEN_VISUAL_REPORT, "gen_visual_report"

        # Built-in gen_visual_dashboard type
        if subagent_type == "gen_visual_dashboard":
            return NodeType.TYPE_GEN_VISUAL_DASHBOARD, "gen_visual_dashboard"

        # Built-in system subagents (SYS_SUB_AGENTS)
        builtin_type_map = {
            "decision_analysis": (NodeType.TYPE_DECISION_ANALYSIS, "decision_analysis"),
            "semantic_modeling": (NodeType.TYPE_SEMANTIC, "semantic_modeling"),
            "gen_sql_summary": (NodeType.TYPE_SQL_SUMMARY, "gen_sql_summary"),
            "ask_metrics": (NodeType.TYPE_ASK_METRICS, "ask_metrics"),
            "ontology_analyst": (NodeType.TYPE_ONTOLOGY_ANALYST, "ontology_analyst"),
            "gen_table": (NodeType.TYPE_GEN_TABLE, "gen_table"),
            "gen_job": (NodeType.TYPE_GEN_JOB, "gen_job"),
        }
        if subagent_type in builtin_type_map:
            return builtin_type_map[subagent_type]

        # Custom subagent from agent.yml agentic_nodes
        sub_config = self.agent_config.sub_agent_config(subagent_type)
        if not sub_config:
            raise ValueError(f"Unknown subagent type: {subagent_type}")

        if isinstance(sub_config, dict):
            node_class = sub_config.get("node_class") or sub_config.get("type")
        else:
            node_class = getattr(sub_config, "node_class", None) or getattr(sub_config, "type", None)
        validate_node_class(node_class, subagent_type)
        node_type = NODE_CLASS_MAP.get(node_class or "gen_sql", NodeType.TYPE_GEN_SQL)
        return node_type, subagent_type

    # ── broker injection ──────────────────────────────────────────────

    def _inject_broker(self, node, broker: "InteractionBroker") -> None:
        """Inject the parent's InteractionBroker into a sub-agent node and its hooks.

        This replaces the sub-agent's own broker so that INTERACTION actions
        are routed through the parent's broker queue.  The parent's
        ``action_bus.merge(execute_stream, broker.fetch())`` then picks them up
        and the CLI/Web ``submit()`` call on ``current_node.interaction_broker``
        correctly resolves the pending futures.
        """
        node.interaction_broker = broker

        # Update broker reference on ask_user_tool that was already initialised
        # with the node's original (now stale) broker.
        ask_user_tool = getattr(node, "ask_user_tool", None)
        if ask_user_tool is not None and hasattr(ask_user_tool, "_broker"):
            ask_user_tool._broker = broker

        # Update broker references on hooks that were already initialised
        # with the node's original (now stale) broker.
        for attr in ("hooks", "permission_hooks"):
            hooks_obj = getattr(node, attr, None)
            if hooks_obj is None:
                continue
            # Direct hook (e.g. PermissionHooks)
            if hasattr(hooks_obj, "broker"):
                hooks_obj.broker = broker
            # CompositeHooks wrapping multiple hooks
            if hasattr(hooks_obj, "hooks_list"):
                for h in hooks_obj.hooks_list:
                    if hasattr(h, "broker"):
                        h.broker = broker

    def _inherit_pending_input_queue(self, node: "AgenticNode") -> None:
        """Share the parent's pending-input queue with a sub-agent node.

        ``call_model_input_filter`` drains the queue on the node that owns it,
        once per LLM turn. Without this the queue stays with the parent while a
        sub-agent holds the floor, so a mid-run insert — "the chart you just
        wrote throws on render, fix it" — only reaches the model after the
        sub-agent has already returned and delivered its broken artifact.

        The queue is thread-safe and :meth:`PendingInputQueue.drain` empties it,
        so parent and sub-agent holding one shared reference can never
        double-deliver an item; whichever loop reaches its next turn first
        consumes it.

        Two consequences of that "first turn wins" rule, both accepted:

        * Sharing is not scoped to artifact fixes. Any mid-run insert — even one
          aimed at the parent ("stop, try another angle") — is consumed by a
          sub-agent that happens to be holding the floor. Steering the loop that
          is actually running is the intended reading of a mid-run message, and
          the parent still sees the text on its own next turn via the session.
        * With several sub-agents started in one parent turn, which of them
          picks the item up is not deterministic. Still strictly better than the
          old behaviour, where the item always waited out the full round trip.
        """
        parent_queue = getattr(self._parent_node, "pending_input_queue", None)
        if parent_queue is not None:
            node.pending_input_queue = parent_queue

    # ── execution via execute_stream ───────────────────────────────────

    async def _execute_node(
        self,
        subagent_type: str,
        prompt: str,
        description: str = "",
        call_id: Optional[str] = None,
        session_id: Optional[str] = None,
        decision_datasource: Optional[str] = None,
    ) -> FuncToolResult:
        """Execute a subagent by running an AgenticNode's execute_stream."""
        # Validate subagent type against the allowlist to prevent privilege escalation.
        # Normalize the LLM-supplied value first — strip whitespace/newlines and the
        # surrounding quotes some models wrap around string arguments — before
        # comparing against the discoverable allowlist.
        # Admission needs a concrete source even when the caller omitted the optional target.
        allowed_types = self._get_available_types(
            decision_datasource=decision_datasource or self.agent_config.current_datasource or ""
        )
        raw_subagent_type = subagent_type
        normalized = subagent_type.strip().strip("\"'") if isinstance(subagent_type, str) else subagent_type
        if normalized in allowed_types:
            subagent_type = normalized
        else:
            logger.warning(
                "Subagent type rejected: raw=%r normalized=%r parent=%r allowed=%r",
                raw_subagent_type,
                normalized,
                self._parent_node_name,
                allowed_types,
            )
            return FuncToolResult(
                success=0,
                error=(
                    f"Unknown or disallowed subagent type: {raw_subagent_type!r} "
                    f"(normalized {normalized!r}). Available types: {allowed_types}"
                ),
            )

        effective_cfg = self._resolve_effective_sub_agent_config(subagent_type, decision_datasource=decision_datasource)
        inherited_parent = self._resolve_inherited_memory_node(subagent_type)
        inherited_cm = inherited_memory(subagent_type, inherited_parent) if inherited_parent else nullcontext()

        # Validate the session_id format up-front (path-injection defence) so
        # we fail fast before paying the node-construction cost.
        from datus.models.session_manager import SessionManager, extract_agent_from_session_id

        if session_id is not None:
            try:
                SessionManager._validate_session_id(session_id)
            except ValueError as e:
                return FuncToolResult(success=0, error=f"Invalid session_id format: {e}")

        with effective_subagent(subagent_type, effective_cfg), inherited_cm:
            # Resume an existing session when caller provides a session_id of the SAME type.
            # Ownership validation runs *before* node construction so a mismatched
            # session_id never reaches __init__ (where it would trigger an
            # unnecessary ``restore_plan_mode_state`` for the wrong session).
            if session_id is not None:
                actual_owner = extract_agent_from_session_id(session_id)
                if subagent_type in SYS_SUB_AGENTS:
                    expected_owner = subagent_type
                else:
                    _, expected_owner = self._resolve_node_type(subagent_type)
                allowed_owners = {expected_owner}
                if actual_owner not in allowed_owners:
                    return FuncToolResult(
                        success=0,
                        error=(
                            f"session_id {session_id!r} belongs to subagent type {actual_owner!r} "
                            f"but task requested type {subagent_type!r}. Each session is bound "
                            "to one subagent type."
                        ),
                    )

            node = self._create_node(subagent_type, session_id=session_id)
            try:
                # Nest this subagent's session under the launching main session so the
                # parent LLM can later resume by passing back the returned session_id.
                # Path: {sessions_dir}/{user_scope}/{parent_session_id}/{subagent_session_id}.db
                parent_sid = getattr(self._parent_node, "session_id", None)
                if isinstance(parent_sid, str) and parent_sid:
                    try:
                        SessionManager._validate_session_id(parent_sid)
                    except ValueError:
                        logger.warning(
                            "Parent session_id %r failed validation; falling back to flat layout",
                            parent_sid,
                        )
                    else:
                        self._nest_session(node, parent_sid)

                # Verify the .db file actually exists after session_subdir is wired up
                # — session_manager resolves the nested directory layout per
                # ``AgenticNode.session_manager``.
                if session_id is not None and not node.session_manager.session_exists(session_id):
                    return FuncToolResult(
                        success=0,
                        error=(
                            f"session_id {session_id!r} not found on disk under the current "
                            "main session. It may have been cleaned up or never existed."
                        ),
                    )

                # Set input on the node, then refresh DB-backed tools so connector
                # routing follows the inherited physical database as well.
                # Physical coordinates from the parent do not belong to a different source.
                db_ctx = (
                    {}
                    if decision_datasource and decision_datasource != self.agent_config.current_datasource
                    else self._parent_db_context()
                )
                node.input = self._build_node_input(node, prompt, db_ctx=db_ctx)
                if session_id is not None:
                    from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

                    if isinstance(node, GenTableAgenticNode):
                        target_error = node.continuation_target_error()
                        if target_error:
                            return self._convert_to_func_result(
                                {"success": False, "error": target_error, "blocker_code": "table_target_unverified"},
                                session_id=session_id,
                                subagent_type=subagent_type,
                                configurable=False,
                            )
                self._refresh_node_db_tools(node, db_ctx)

                # Inject parent's InteractionBroker so that sub-agent INTERACTION
                # actions are routed through the parent's broker queue.  When injected,
                # we call execute_stream() (not execute_stream_with_interactions()) to
                # avoid dual-consuming the same broker.fetch() stream.
                if self._interaction_broker is not None:
                    self._inject_broker(node, self._interaction_broker)

                self._inherit_pending_input_queue(node)

                # Propagate proxy tool config from parent node so sub-agent tools are
                # also proxied.  Uses the parent's tool_channel so stdin dispatch can
                # resolve futures for both parent and sub-agent tools.
                # Note: apply_proxy_tools internally detects fs-dependent nodes and
                # excludes their filesystem_tools category from proxying.
                if self._parent_node and self._parent_node.proxy_tool_patterns:
                    from datus.tools.proxy.proxy_tool import apply_proxy_tools

                    apply_proxy_tools(
                        node, self._parent_node.proxy_tool_patterns, channel=self._parent_node.tool_channel
                    )

                from datus.tools.proxy.semantic_plan_review import SemanticPlanReviewContext, apply_semantic_plan_review

                review_context = getattr(self._parent_node, "semantic_plan_review_context", None)
                if isinstance(review_context, SemanticPlanReviewContext):
                    apply_semantic_plan_review(node, context=review_context)

                # Iterate the async generator directly (we're already in async context)
                action_history_manager = ActionHistoryManager()
                final_output = None
                terminal_failure = None
                task_label = (description or "").strip() or subagent_type

                # When parent broker is injected, INTERACTION actions flow through the
                # parent's broker.fetch() → parent merge → CLI, so we must NOT consume
                # the sub-agent's own broker (that would dual-consume the injected
                # stream). We still merge the sub-agent's ``action_bus`` though: hook-
                # enqueued actions — notably ``TokenUsageHook``'s per-call
                # ``token_usage`` — are delivered via ``action_bus.put`` and would
                # otherwise never be yielded by the bare ``execute_stream`` (which only
                # surfaces ``_stream_once`` output). Without this merge the parent never
                # sees the sub-agent's token usage and its pinned-header counter stays 0.
                if self._interaction_broker is not None:
                    node.action_bus.reset()
                    stream = node.action_bus.merge(node.execute_stream(action_history_manager))
                else:
                    stream = node.execute_stream_with_interactions(action_history_manager)

                stream_start_time = datetime.now()
                tool_count = 0
                subagent_status = ActionStatus.SUCCESS
                first_user_seen = False

                try:
                    async for action in stream:
                        # Inject _task_description into the first USER action for display
                        if not first_user_seen and action.role == ActionRole.USER:
                            if description:
                                if action.input is None:
                                    action.input = {}
                                if isinstance(action.input, dict):
                                    action.input["_task_description"] = description
                            first_user_seen = True

                        terminal_error = (
                            action.role == ActionRole.ASSISTANT
                            and action.status == ActionStatus.FAILED
                            and getattr(action, "depth", 0) == 0
                        )
                        if terminal_error:
                            output = action.output if isinstance(action.output, dict) else {}
                            detail = output.get("error") or action.messages or "The subagent did not complete the task."
                            terminal_failure = self._task_failure(task_label, detail, output)

                        # Forward sub-action to the ActionBus (real-time CoT streaming)
                        if self._action_bus is not None:
                            # The yielded action is also stored in the child node's
                            # ActionHistoryManager. Keep that root-level history
                            # intact so child-local accounting (for example,
                            # _extract_total_tokens) can still find depth=0 actions.
                            forwarded_action = action.model_copy()
                            if (
                                getattr(node.agent_config, "_client_source", None) == "web"
                                and action.role == ActionRole.TOOL
                                and isinstance(action.input, dict)
                                and "_proxied" not in action.input
                            ):
                                # Preserve the producing node's executor through parent forwarding.
                                forwarded_action.input = {
                                    **action.input,
                                    "_proxied": action.input.get("function_name") in node.proxied_tool_names,
                                }
                            if terminal_error:
                                forwarded_action.output = terminal_failure
                                forwarded_action.input = {
                                    **(action.input if isinstance(action.input, dict) else {}),
                                    "_error_reported_by_task_result": True,
                                }
                            forwarded_action.depth = 1
                            if call_id:
                                forwarded_action.parent_action_id = call_id
                            logger.debug(
                                "SubAgentTaskTool bus.put",
                                action_type=forwarded_action.action_type,
                                role=str(forwarded_action.role),
                                status=str(forwarded_action.status),
                            )
                            self._action_bus.put(forwarded_action)

                        if action.role == ActionRole.TOOL:
                            tool_count += 1

                        if action.status == ActionStatus.FAILED:
                            subagent_status = ActionStatus.FAILED
                            if action.output:
                                final_output = action.output
                        elif action.status == ActionStatus.SUCCESS and action.output:
                            final_output = action.output
                            subagent_status = ActionStatus.SUCCESS
                except Exception as e:
                    # Surface the failure as an envelope (not a re-raise) so the
                    # parent agent can resume the partial subagent session via
                    # the returned session_id — e.g. when MaxTurnsExceeded
                    # interrupts a long workflow mid-task.
                    subagent_status = ActionStatus.FAILED
                    logger.error(
                        "Subagent stream error (type=%s, session_id=%s): %s",
                        subagent_type,
                        getattr(node, "session_id", None),
                        e,
                        exc_info=True,
                    )
                    terminal_failure = self._task_failure(task_label, f"Subagent stream failed: {e}")
                finally:
                    try:
                        await drain_cleanup(stream.aclose(), logger=logger, message="Failed to close subagent stream")
                    finally:
                        if terminal_failure is not None:
                            final_output = terminal_failure
                            subagent_status = ActionStatus.FAILED
                        self._emit_complete_action(
                            subagent_type,
                            call_id,
                            stream_start_time,
                            tool_count,
                            subagent_status,
                            error=terminal_failure["error"] if terminal_failure is not None else None,
                        )
            finally:
                await drain_cleanup(node.aclose(), logger=logger, message="Failed to close subagent node")

        return self._convert_to_func_result(
            final_output,
            session_id=node.session_id,
            subagent_type=subagent_type,
            configurable=node.type in NodeType.CONFIGURABLE_TYPES,
        )

    def _resolve_inherited_memory_node(self, subagent_type: str) -> Optional[str]:
        """Pick the memory node a sub-agent should inherit (read-only inline).

        Every sub-agent (built-in or custom) sees its parent's memory inlined
        read-only — sub-agents never write memory. Returns the parent's resolved
        memory node (``resolve_memory_node`` maps built-in parents to the shared
        ``chat`` memory; custom parents to their own name), or ``None`` when:
        - the child is ``feedback`` — it injects the caller's memory via
          ``override_node_name`` and would otherwise double-render;
        - no parent node is registered.
        """
        if subagent_type == "feedback":
            return None
        if self._parent_node is None:
            return None
        try:
            parent_name = self._parent_node.get_node_name()
        except Exception:
            return None
        if not parent_name:
            return None
        return resolve_memory_node(parent_name)

    def _resolve_effective_sub_agent_config(
        self, subagent_type: str, *, decision_datasource: str | None = None
    ) -> SubAgentConfig:
        """Build an effective SubAgentConfig that inherits parent scoped_context when child has none."""
        parent_sc: Optional[ScopedContext] = None
        parent_cfg = getattr(self._parent_node, "node_config", None)
        if isinstance(parent_cfg, dict):
            raw = parent_cfg.get("scoped_context")
            if isinstance(raw, ScopedContext):
                parent_sc = raw
            elif isinstance(raw, dict):
                parent_sc = ScopedContext.model_validate(raw)

        raw_child = self.agent_config.sub_agent_config(subagent_type)
        child_dict = raw_child if isinstance(raw_child, dict) else {}
        parent_db = getattr(self._parent_node, "db_func_tool", None)
        parent_read_only = (isinstance(parent_cfg, dict) and parent_cfg.get("db_read_only")) or (
            getattr(parent_db, "read_only", False) is True
        )
        from datus.agent.agent_registry import resolve_configurable_agent

        child_class = child_dict.get("node_class") or child_dict.get("type")
        decision = (child_class or subagent_type) == NodeType.TYPE_DECISION_ANALYSIS
        if decision_datasource and not decision:
            raise ValueError("decision_datasource is only valid for decision_analysis.")
        if decision or resolve_configurable_agent(subagent_type, self.agent_config) is not None:
            from datus.agent.node.configurable_scope import DelegatedDecisionConfig, legacy_scope_config

            child_dict = legacy_scope_config(child_dict)
            # Configurable agents already have a static spec. The built-in decision
            # node builds its spec at runtime, so retain its declaration as well.
            if decision and (
                decision_datasource or (parent_sc is not None and child_dict.get("scoped_context") is not None)
            ):
                result = DelegatedDecisionConfig.model_validate(
                    {
                        **child_dict,
                        "declaration": child_dict.get("scoped_context") or {},
                        "scoped_context": parent_sc,
                        "target_datasource": decision_datasource,
                    }
                )
            else:
                result = SubAgentConfig.model_validate(child_dict)
                if parent_sc is not None:
                    result = result.model_copy(update={"scoped_context": parent_sc.model_copy(deep=True)})
        else:
            result = SubAgentConfig.model_validate(child_dict).with_effective_scoped_context(parent_sc)
        if parent_read_only:
            result = result.model_copy(update={"db_read_only": True})
        return result

    @staticmethod
    def _task_failure(task_label: str, detail: str, output: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {
            **(output or {}),
            "success": False,
            "error": f"{task_label} failed. {detail}",
            "task_description": task_label,
        }

    def _emit_complete_action(
        self,
        subagent_type: str,
        call_id: Optional[str],
        stream_start_time: datetime,
        tool_count: int,
        status: ActionStatus,
        *,
        error: Optional[str] = None,
    ) -> None:
        """Emit a ``subagent_complete`` action to signal that a sub-agent has finished."""
        if self._action_bus is None:
            return

        complete = ActionHistory.create_action(
            role=ActionRole.SYSTEM,
            action_type=SUBAGENT_COMPLETE_ACTION_TYPE,
            messages="",
            input_data=None,
            status=status,
        )
        complete.depth = 1
        complete.parent_action_id = call_id
        complete.end_time = datetime.now()
        complete.start_time = stream_start_time
        complete.output = {"subagent_type": subagent_type, "tool_count": tool_count}
        if error:
            complete.output["error"] = error
        self._action_bus.put(complete)

    # ── input building ─────────────────────────────────────────────────

    def _parent_db_context(self) -> Dict[str, Optional[str]]:
        """Physical DB context (database/catalog/schema) the parent node targets.

        A subagent must inherit the parent's *resolved* database rather than fall back to
        the datasource's default. For a multi-database glob (``path_pattern``) datasource
        the default is an arbitrary first-matched file, so an un-inherited subagent would
        silently target the wrong database (e.g. a california_schools task exploring an
        unrelated bird database). Mirrors the parent's ``database`` — a physical database
        name, never the datasource key.
        """
        parent = self._parent_node
        if parent is None:
            return {}
        parent_input = getattr(parent, "input", None)
        requested_db = self._string_attr(parent_input, "database") or ""
        connector = getattr(getattr(parent, "db_func_tool", None), "connector", None)
        from datus.utils.node_utils import resolve_database_name_for_prompt

        resolved_db = resolve_database_name_for_prompt(connector, requested_db)
        if not isinstance(resolved_db, str) or not resolved_db:
            resolved_db = None

        return {
            "database": resolved_db,
            "catalog": self._string_attr(parent_input, "catalog"),
            "db_schema": self._string_attr(parent_input, "db_schema"),
        }

    @staticmethod
    def _string_attr(obj: Any, name: str) -> Optional[str]:
        value = getattr(obj, name, None)
        return value if isinstance(value, str) and value else None

    @staticmethod
    def _apply_db_context(node_input: "BaseInput", ctx: Dict[str, Optional[str]]) -> "BaseInput":
        """Set inherited DB context on a freshly-built subagent input in place.

        Only assigns fields the input model actually declares (``ExploreNodeInput`` carries
        ``database`` alone; gen_sql/ask_metrics also carry ``catalog``/``db_schema``), so a
        sparser input silently skips what it does not support.
        """
        for field, value in ctx.items():
            if value and hasattr(node_input, field):
                setattr(node_input, field, value)
        return node_input

    @staticmethod
    def _refresh_node_db_tools(node: "AgenticNode", ctx: Dict[str, Optional[str]]) -> None:
        """Rebuild DB-backed tool instances after inherited input context is set."""
        node_database = SubAgentTaskTool._string_attr(getattr(node, "input", None), "database")
        if not node_database or not ctx.get("database") or not hasattr(node, "db_func_tool"):
            return
        setup_tools = getattr(node, "setup_tools", None)
        if callable(setup_tools):
            setup_tools()
            ask_user_tool = getattr(node, "ask_user_tool", None)
            tools = getattr(node, "tools", None)
            if ask_user_tool is not None and isinstance(tools, list):
                tool_names = {getattr(tool, "name", "") for tool in tools}
                if "ask_user" not in tool_names:
                    tools.extend(ask_user_tool.available_tools())

    def _build_node_input(self, node, prompt: str, db_ctx: Optional[Dict[str, Optional[str]]] = None):
        """Build the subagent input and attach inherited DB + @-context.

        Delegates type dispatch to :meth:`_build_typed_subagent_input`, then
        threads the parent node's resolved @-context (schemas / metrics /
        reference_sql / external_knowledge) through the single
        :func:`apply_at_context` choke point, so a ``task()``-spawned subagent
        sees the same @Table/@Metric/@Sql references the parent turn carried.
        """
        node_input = self._build_typed_subagent_input(node, prompt, db_ctx=db_ctx)
        from datus.schemas.gen_visual_dashboard_models import GenVisualDashboardNodeInput
        from datus.schemas.gen_visual_report_models import GenVisualReportNodeInput
        from datus.tools.func_tool._visual_artifact_target import selected_visual_slug

        if isinstance(node_input, (GenVisualReportNodeInput, GenVisualDashboardNodeInput)):
            parent_input = getattr(self._parent_node, "input", None)
            original = self._string_attr(parent_input, "user_message")
            if original:
                # A parent can rephrase the task, drop the Studio attachment or retry
                # the child entirely. Preserve the originating turn for edit history.
                if self._visual_parent_input is not parent_input:
                    self._visual_parent_input = parent_input
                    self._visual_intent_timestamp = node_input.intent_timestamp
                node_input.intent_timestamp = self._visual_intent_timestamp
                node_input.intent_message = original
            kind = "report" if isinstance(node_input, GenVisualReportNodeInput) else "dashboard"
            target = selected_visual_slug(parent_input, kind)
            fallback = self._string_attr(parent_input, "artifact_slug")
            if not target and fallback:
                other = "dashboard" if kind == "report" else "report"
                if not selected_visual_slug(parent_input, other):
                    target = fallback
            setattr(node_input, f"{kind}_slug", target)
        at_ctx = self._parent_at_context()
        node_input = apply_at_context(
            node_input,
            schemas=at_ctx.get("schemas"),
            metrics=at_ctx.get("metrics"),
            reference_sql=at_ctx.get("reference_sql"),
            external_knowledge=at_ctx.get("external_knowledge"),
            context_hints=at_ctx.get("context_hints"),
        )
        return node_input

    def _parent_at_context(self) -> Dict[str, Any]:
        """Resolved @-context (schemas/metrics/reference_sql/knowledge) the parent carries.

        Mirrors :meth:`_parent_db_context`: reads the parent node's ``input`` so a
        subagent inherits the same @-references. Empty when there is no parent or
        the parent input declares none.
        """
        parent = self._parent_node
        if parent is None:
            return {}
        parent_input = getattr(parent, "input", None)
        return {
            "schemas": getattr(parent_input, "schemas", None),
            "metrics": getattr(parent_input, "metrics", None),
            "reference_sql": getattr(parent_input, "reference_sql", None),
            "external_knowledge": getattr(parent_input, "external_knowledge", None) or None,
            "context_hints": getattr(parent_input, "context_hints", None),
        }

    def _build_typed_subagent_input(self, node, prompt: str, db_ctx: Optional[Dict[str, Optional[str]]] = None):
        """Build the node-type-specific subagent input (DB context only, no @-context).

        The subagent inherits the parent node's resolved physical ``database`` (and
        ``catalog``/``db_schema`` where supported) via :meth:`_parent_db_context`; without
        this a subagent on a multi-database glob datasource falls back to the arbitrary
        default database and explores the wrong one.
        """
        from datus.agent.node.configurable_agentic_node import ConfigurableAgenticNode
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.schemas.configurable_agentic_node_models import ConfigurableNodeInput
        from datus.schemas.explore_agentic_node_models import ExploreNodeInput
        from datus.schemas.gen_sql_agentic_node_models import GenSQLNodeInput

        db_ctx = db_ctx if db_ctx is not None else self._parent_db_context()

        if isinstance(node, ConfigurableAgenticNode):
            return self._apply_db_context(
                ConfigurableNodeInput(user_message=prompt, database_is_physical=bool(db_ctx.get("database"))),
                db_ctx,
            )

        if isinstance(node, ExploreAgenticNode):
            return self._apply_db_context(ExploreNodeInput(user_message=prompt), db_ctx)

        if isinstance(node, GenSQLAgenticNode):
            return self._apply_db_context(GenSQLNodeInput(user_message=prompt), db_ctx)

        from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode
        from datus.agent.node.ontology_analyst_agentic_node import OntologyAnalystAgenticNode

        if isinstance(node, OntologyAnalystAgenticNode):
            from datus.schemas.ontology_analyst_agentic_node_models import OntologyAnalystNodeInput

            return self._apply_db_context(OntologyAnalystNodeInput(user_message=prompt), db_ctx)

        if isinstance(node, AskMetricsAgenticNode):
            from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeInput

            return self._apply_db_context(AskMetricsNodeInput(user_message=prompt), db_ctx)

        # Built-in system subagent input types
        from datus.agent.node.gen_job_agentic_node import GenJobAgenticNode
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode
        from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
        from datus.agent.node.sql_summary_agentic_node import SqlSummaryAgenticNode

        if isinstance(node, (GenTableAgenticNode, GenJobAgenticNode)):
            from datus.schemas.semantic_agentic_node_models import SemanticNodeInput

            return SemanticNodeInput(
                user_message=prompt,
            )

        if isinstance(node, SemanticModelingAgenticNode):
            from datus.schemas.semantic_agentic_node_models import SemanticNodeInput

            return SemanticNodeInput(
                user_message=prompt,
            )

        if isinstance(node, SqlSummaryAgenticNode):
            from datus.schemas.sql_summary_agentic_node_models import SqlSummaryNodeInput

            return SqlSummaryNodeInput(
                user_message=prompt,
            )

        from datus.agent.node.gen_visual_report_agentic_node import GenVisualReportAgenticNode

        if isinstance(node, GenVisualReportAgenticNode):
            from datus.schemas.gen_visual_report_models import GenVisualReportNodeInput

            return GenVisualReportNodeInput(
                user_message=prompt,
            )

        from datus.agent.node.gen_visual_dashboard_agentic_node import GenVisualDashboardAgenticNode

        if isinstance(node, GenVisualDashboardAgenticNode):
            from datus.schemas.gen_visual_dashboard_models import GenVisualDashboardNodeInput

            return GenVisualDashboardNodeInput(
                user_message=prompt,
            )

        from datus.agent.node.gen_skill_agentic_node import SkillCreatorAgenticNode

        if isinstance(node, SkillCreatorAgenticNode):
            from datus.schemas.gen_skill_agentic_node_models import SkillCreatorNodeInput

            return SkillCreatorNodeInput(user_message=prompt)

        # Generic fallback for other agentic node types
        from datus.schemas.base import BaseInput

        # Try to use the node's type-specific input if available
        try:
            input_cls = NodeType.type_input(node.type, {}, ignore_require_check=True)
            if hasattr(input_cls, "user_message"):
                input_cls.user_message = prompt
            return input_cls
        except Exception as e:
            logger.debug(f"Failed to build type-specific input for {node.type}: {e}")

        return BaseInput()

    # ── result conversion ──────────────────────────────────────────────

    def _convert_to_func_result(
        self,
        output,
        *,
        session_id: Optional[str] = None,
        subagent_type: Optional[str] = None,
        configurable: bool | None = None,
    ) -> FuncToolResult:
        """Convert AgenticNode output to FuncToolResult.

        ``session_id`` is the subagent's session_id; when provided, it is
        injected into every result envelope — successful results carry it
        inline alongside the payload, and failure envelopes carry it under
        ``result`` so the parent LLM can resume the partial session
        (e.g. after a MaxTurnsExceeded interruption) by passing it back
        to a later task() call.
        """

        from datus.agent.agent_registry import resolve_configurable_agent

        if configurable is None:
            configurable = bool(subagent_type and resolve_configurable_agent(subagent_type, self.agent_config))

        def _failure(error_msg: str, output_payload: Optional[Dict[str, Any]] = None) -> FuncToolResult:
            # Carry session_id under `result` so the parent can resume the
            # partial subagent session. ``result`` is None when no session
            # was created (e.g. errors raised before node construction).
            result_payload = {
                key: output_payload[key]
                for key in (
                    "status",
                    "blocker_code",
                    "skip_reason",
                    "response",
                    "semantic_models",
                    "tokens_used",
                    "business_validation",
                    "resumable",
                    "validation",
                    "reconciliation",
                    "task_description",
                    "error_code",
                )
                if output_payload is not None and key in output_payload
            }
            if configurable and output_payload is not None:
                # The SDK stringifies tool results before saving them or sending them
                # to the model. Keep timestamps in the partial trace readable on replay.
                result_payload = to_jsonable_python(output_payload)
            if output_payload is not None and (plan_path := output_payload.get("plan_path")) is not None:
                result_payload["plan_path"] = plan_path
            else:
                result_payload.pop("plan_path", None)
            if session_id:
                result_payload["session_id"] = session_id
            if subagent_type:
                result_payload["type"] = subagent_type
            return FuncToolResult(success=0, error=error_msg, result=result_payload or None)

        if not output or not isinstance(output, dict):
            return _failure("No result from subagent")

        # Check for explicit failure from subagent
        if output.get("success") is False:
            return _failure(
                output.get("error") or output.get("response") or output.get("content", "Subagent failed"),
                output,
            )

        response = output.get("response", "")
        tokens = output.get("tokens_used", 0)

        def _wrap(d: Dict[str, Any]) -> FuncToolResult:
            if session_id:
                d["session_id"] = session_id
            if subagent_type:
                d["type"] = subagent_type
            return FuncToolResult(result=d)

        if configurable:
            return _wrap(dict(output))

        # File-based SQL result: sql_file_path present
        sql_file_path = output.get("sql_file_path")
        if sql_file_path:
            result_dict: Dict[str, Any] = {
                "sql_file_path": sql_file_path,
                "sql_preview": output.get("sql_preview", ""),
                "response": response,
                "tokens_used": tokens,
            }
            sql_diff = output.get("sql_diff")
            if sql_diff:
                result_dict["sql_diff"] = sql_diff
            return _wrap(result_dict)

        # Inline SQL result: has 'sql' key
        sql = output.get("sql")
        if sql is not None:
            return _wrap(
                {
                    "sql": sql,
                    "response": response,
                    "tokens_used": tokens,
                }
            )

        # Semantic model result: has 'semantic_models' key
        semantic_models = output.get("semantic_models")
        if semantic_models is not None:
            result_dict = {
                "response": response,
                "semantic_models": semantic_models,
                "tokens_used": tokens,
            }
            result_dict.update(
                {
                    key: output[key]
                    for key in (
                        "status",
                        "blocker_code",
                        "skip_reason",
                        "business_validation",
                        "plan_path",
                        "validation",
                        "reconciliation",
                    )
                    if output.get(key) is not None
                }
            )
            return _wrap(result_dict)

        # SQL summary result: has 'sql_summary_file' key
        sql_summary_file = output.get("sql_summary_file")
        if sql_summary_file is not None:
            return _wrap(
                {
                    "response": response,
                    "sql_summary_file": sql_summary_file,
                    "scope_reference": output.get("scope_reference"),
                    "tokens_used": tokens,
                }
            )

        if "markdown_report" in output:
            return _wrap(
                {
                    "response": response,
                    "markdown_report": output.get("markdown_report", response),
                    "tokens_used": tokens,
                }
            )

        # Skill creator result: has 'skill_path' key
        skill_path = output.get("skill_path")
        if skill_path is not None:
            return _wrap(
                {
                    "response": response,
                    "skill_name": output.get("skill_name", ""),
                    "skill_path": skill_path,
                    "tokens_used": tokens,
                }
            )

        if "report_slug" in output:
            result = {"response": response, "tokens_used": tokens}
            for key in (
                "report_slug",
                "app_jsx_path",
                "render_file_count",
                "html_path",
                "query_count",
                "artifact_kind",
                "artifact_mode",
                "name",
                "description",
                "created_at",
                "finalize_warnings",
                "finalize_error",
            ):
                if key in output:
                    result[key] = output[key]
            return _wrap(result)

        # Visual dashboard results carry the documented fields
        # (``dashboard_slug``, ``app_jsx_path``, ``render_file_count``,
        # ``template_count``) flat at the top level. Without this branch
        # the conversion falls through to the generic envelope and drops
        # everything the parent LLM was told (via
        # ``BUILTIN_SUBAGENT_DESCRIPTIONS["gen_visual_dashboard"]``) to
        # expect. Match on the slug key's presence rather than tool name
        # so the branch also fires for legitimate model_dump output
        # where ``dashboard_slug`` is None (run failed before binding) —
        # preserving the explicit None is more honest than silently
        # collapsing into the generic envelope.
        if "dashboard_slug" in output:
            return _wrap(
                {
                    "response": response,
                    "dashboard_slug": output.get("dashboard_slug"),
                    "app_jsx_path": output.get("app_jsx_path"),
                    "render_file_count": output.get("render_file_count", 0),
                    "template_count": output.get("template_count", 0),
                    "tokens_used": tokens,
                }
            )

        # Feedback result: has 'items_saved' key
        items_saved = output.get("items_saved")
        if items_saved is not None:
            return _wrap(
                {
                    "response": response,
                    "items_saved": items_saved,
                    "storage_summary": output.get("storage_summary"),
                    "tokens_used": tokens,
                }
            )

        # Generic format
        return _wrap(
            {
                "response": response or output.get("content", ""),
                "tokens_used": tokens,
            }
        )

    # ── description builder ────────────────────────────────────────────

    def _build_task_description(self) -> str:
        """Describe available delegates without overriding the parent agent's role."""
        from datus.agent.agent_registry import resolve_configurable_agent

        available = self._get_available_types()

        lines = [
            "Required call contract:",
            "- Every task tool call MUST include `type`, `prompt`, and `description`.",
            "- `type` MUST be exactly one name from the Available types below. Never omit it, "
            "even when the intended subagent is obvious from context.",
            '- Call format: task(type="<available type>", prompt="<task or question>", '
            'description="<short one-line goal>")',
            "",
            "Follow your own system prompt's delegation principles. Match a bounded task to the current "
            "capability descriptions below, including when an existing name resolves to a plugin implementation. "
            "The name alone does not define capabilities. "
            "Do not assume other types are available or delegate back to yourself. "
            "Pass the goal, known evidence, exact target, allowed operations, protected items and stop conditions.",
            "",
            "Available types:",
        ]

        builtin_gen_sql = False
        for t in available:
            try:
                definition = resolve_configurable_agent(t, self.agent_config)
            except (DatusException, ValueError):
                logger.warning("Skipping unavailable task delegate %r", t)
                continue
            if definition is not None:
                lines.append(f"- {t}: {definition.spec.description}")
                continue
            if t in BUILTIN_SUBAGENT_DESCRIPTIONS:
                lines.append(f"- {t}: {BUILTIN_SUBAGENT_DESCRIPTIONS[t]}")
                builtin_gen_sql |= t == "gen_sql"
            else:
                sub_raw = self.agent_config.sub_agent_config(t)
                desc = ""
                if isinstance(sub_raw, dict):
                    desc = sub_raw.get("agent_description", "") or ""
                    if (sub_raw.get("node_class") or sub_raw.get("type")) == NodeType.TYPE_DECISION_ANALYSIS:
                        sources = self._decision_alias_sources(SubAgentConfig.model_validate(sub_raw).scoped_context)
                        desc = f"{desc} Set decision_datasource to one of {', '.join(sorted(sources))}.".strip()
                elif hasattr(sub_raw, "agent_description"):
                    desc = getattr(sub_raw, "agent_description", "") or ""
                lines.append(f"- {t}: {desc}" if desc else f"- {t}")

        lines.extend(
            [
                "",
                "Guidelines:",
                "- Start with one focused task; split independent necessary subtasks only when needed.",
                "- Each task() result — successful OR failed — includes a 'session_id' once the "
                "subagent has started running. On success the id sits at top level of 'result'; "
                "on failure (including MaxTurnsExceeded mid-run) it sits at 'result.session_id' "
                "alongside the error. To CONTINUE refining a prior answer or to RESUME a "
                "partial run with full prior context (its previous SQL, schema discoveries, "
                "reasoning), pass that session_id back as the task's 'session_id' argument and "
                "put the diff/clarification and relevant scope reminders in 'prompt'. "
                "The session_id MUST be reused with the SAME 'type'.",
                "- Match a continuation to the specific subtask and target, not merely the latest session ID. "
                "Resume a failed session to repair that run; if another session delivered the target, "
                "continue the successful session instead.",
            ]
        )
        if builtin_gen_sql:
            lines.extend(
                [
                    "- Iterate-on-gen_sql example:",
                    '    Turn 1: task(type="gen_sql", prompt="Top 10 customers by revenue last quarter",',
                    '              description="customer revenue ranking")',
                    '          → returns {sql, response, tokens_used, session_id: "gen_sql_session_ab12cd34"}',
                    '    Turn 2: task(type="gen_sql", session_id="gen_sql_session_ab12cd34",',
                    "              prompt=\"Exclude internal test accounts (account_type='test') and group",
                    '                      monthly instead of the quarterly total",',
                    '              description="refine: exclude tests, monthly granularity")',
                ]
            )

        return "\n".join(lines)

    def _get_available_types(self, *, decision_datasource: str | None = None) -> List[str]:
        """Discover available subagent types, filtered by allowed_subagents and excluding self.

        Without a target, advertise decision aliases across the caller's authorized sources.
        In explicit list mode, unknown types are filtered out with a warning so
        that a misconfigured ``subagents: "foo, bar"`` surfaces as a log message
        instead of a cryptic ``_create_node`` failure at runtime.
        """
        discoverable = self._discover_all_types(decision_datasource=decision_datasource)
        if self._allowed_subagents is not None:
            # Explicit list mode: filter against the discoverable universe,
            # warn on unknown names, and exclude self.
            result: List[str] = []
            for t in self._allowed_subagents:
                if t == self._parent_node_name:
                    continue
                if t not in discoverable:
                    logger.warning(
                        f"Subagent type '{t}' in allowed_subagents is not a known type "
                        f"(parent={self._parent_node_name}); skipping. "
                        f"Known types: {sorted(discoverable)}"
                    )
                    continue
                result.append(t)
            return result

        # Wildcard mode (*): all discovered types, excluding self.
        return [t for t in discoverable if t != self._parent_node_name]

    def _current_datasource_has_ontology(self) -> bool:
        """Whether a mapping under ``subject/ontology/`` binds a model of the current datasource."""
        path_manager = getattr(self.agent_config, "path_manager", None)
        datasource = getattr(self.agent_config, "current_datasource", None)
        if path_manager is None or not isinstance(datasource, str) or not datasource:
            return False
        try:
            from datus.tools.semantic_tools.dosi.engine import datasource_has_ontology

            return datasource_has_ontology(
                str(path_manager.semantic_models_dir / datasource), str(path_manager.ontology_dir)
            )
        except Exception as e:  # noqa: BLE001 - discovery must not break the task tool
            logger.debug(f"Ontology discovery failed for {datasource!r}: {e}")
            return False

    def _decision_alias_sources(self, child: ScopedContext | None) -> set[str]:
        """Limit advertised sources to the project and both sides of the delegation."""
        if child and not child.is_empty and not child.datasource and child.tables_by_datasource is None:
            return set()
        sources = set(self.agent_config.services.datasources)
        parent = getattr(self._parent_node, "node_config", None)
        caller = ScopedContext.model_validate(parent.get("scoped_context") or {}) if isinstance(parent, dict) else None
        for scope in (caller, child):
            if scope is None:
                continue
            if scope.tables_by_datasource is not None:
                sources.intersection_update(scope.tables_by_datasource)
            elif scope.datasource:
                sources.intersection_update([scope.datasource])
        return sources

    def _discover_all_types(self, *, decision_datasource: str | None = None) -> List[str]:
        """Return every subagent type that can currently be instantiated.

        'feedback' is a top-level AgenticNode (invoked directly by the CLI/API),
        not a delegatable subagent, so it is excluded here even though it lives
        in SYS_SUB_AGENTS (which only guards reserved system names).
        """
        types = ["explore"]
        from datus.agent.agent_registry import is_configurable_entry, list_configurable_agents

        configurable = list_configurable_agents(self.agent_config)
        from datus.utils.constants import HIDDEN_SYS_SUB_AGENTS

        builtin_types = set(SYS_SUB_AGENTS - HIDDEN_SYS_SUB_AGENTS)
        if not self._current_datasource_has_ontology():
            # Offered only where it can run: without an ontology it refuses.
            builtin_types.discard("ontology_analyst")
        node_configs = getattr(self.agent_config, "agentic_nodes", None) or {}
        types.extend(sorted(name for name in builtin_types if not is_configurable_entry(node_configs.get(name))))

        if self.agent_config and hasattr(self.agent_config, "agentic_nodes"):
            current_datasource = self.agent_config.current_datasource

            for name, config in self.agent_config.agentic_nodes.items():
                if is_configurable_entry(config):
                    continue
                if name in ("chat", "explore", "feedback") or name in SYS_SUB_AGENTS:
                    continue

                # Only decision aliases can target a source other than the current one.
                try:
                    sub_config = SubAgentConfig.model_validate(config)
                    node_class = sub_config.node_class or (config.get("type") if isinstance(config, dict) else None)
                    if node_class == NodeType.TYPE_DECISION_ANALYSIS:
                        scope = sub_config.scoped_context
                        if decision_datasource is None:
                            if not self._decision_alias_sources(scope):
                                continue
                        elif sub_config.has_scoped_context():
                            if not sub_config.is_in_datasource(decision_datasource):
                                continue
                        elif scope and scope.datasource and decision_datasource != scope.datasource:
                            continue
                    elif sub_config.has_scoped_context() and not sub_config.is_in_datasource(current_datasource):
                        continue
                except Exception as e:
                    logger.debug(f"Skipping invalid subagent config '{name}': {e}")
                    continue

                types.append(name)

        return list(dict.fromkeys([*types, *configurable]))
