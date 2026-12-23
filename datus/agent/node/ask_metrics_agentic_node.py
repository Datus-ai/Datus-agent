# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""AskMetricsAgenticNode for fast metric-based question answering."""

from __future__ import annotations

import inspect
import json
from copy import copy
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Dict, List, Literal, Optional

from datus.tools.registry.contracts import tool_contract

if TYPE_CHECKING:
    from datus.agent.workflow import Workflow

from agents import Tool

from datus.agent.node.agentic_node import AgenticNode
from datus.agent.node.stream_run_context import StreamRunContext
from datus.configuration.agent_config import AgentConfig
from datus.schemas.action_history import ActionRole, ActionStatus
from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeInput, AskMetricsNodeResult
from datus.schemas.database_context import DatabaseExecutionContext, resolve_execution_context
from datus.storage.rag_scope import subject_datasources
from datus.tools.func_tool import (
    ContextSearchTools,
    DateParsingTools,
    DBFuncTool,
    FilesystemFuncTool,
    PlatformDocSearchTool,
    trans_to_function_tool,
)
from datus.tools.func_tool.base import FuncToolResult
from datus.tools.func_tool.reference_template_tools import ReferenceTemplateTools
from datus.tools.func_tool.semantic_tools import SemanticTools
from datus.tools.registry.subagent_policy import ASK_METRICS_DEFAULT_TOOLS
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.loggings import get_logger
from datus.utils.query_result_text import parse_query_result_text

logger = get_logger(__name__)


class AskMetricsAgenticNode(AgenticNode):
    """Fast metric QA node backed by existing semantic metrics."""

    ALLOW_BASH_TOOL: ClassVar[bool] = False
    ALLOW_WEB_TOOLS: ClassVar[bool] = False
    ALLOW_MEMORY_TOOLS: ClassVar[bool] = False
    ALLOW_ASK_USER_TOOL: ClassVar[bool] = True
    ALLOW_PLAN_MODE: ClassVar[bool] = False

    NODE_NAME = "ask_metrics"
    HIDE_SINGLE_DATASOURCE = True
    result_class = AskMetricsNodeResult
    SUBJECT_TREE_PROMPT_LIMIT = 100
    #: Tool calls whose successful result can become the node's final structured answer.
    RESULT_ACTION_TYPES = ("query_metrics",)
    #: Prompt template used when the configured one is missing; None disables the fallback.
    FALLBACK_PROMPT_TEMPLATE: Optional[str] = "ask_metrics_system"
    DEFAULT_TOOLS = ASK_METRICS_DEFAULT_TOOLS

    def __init__(
        self,
        node_id: str,
        description: str,
        node_type: str,
        input_data: Optional[AskMetricsNodeInput] = None,
        agent_config: Optional[AgentConfig] = None,
        tools: Optional[List[Tool]] = None,
        node_name: Optional[str] = None,
        execution_mode: Literal["interactive", "workflow"] = "interactive",
        scope: Optional[str] = None,
        is_subagent: bool = False,
        session_id: Optional[str] = None,
    ):
        self.execution_mode = execution_mode
        self.configured_node_name = node_name
        self.max_turns = 100
        if agent_config and hasattr(agent_config, "agentic_nodes") and node_name in agent_config.agentic_nodes:
            agentic_node_config = agent_config.agentic_nodes[node_name]
            if isinstance(agentic_node_config, dict):
                self.max_turns = agentic_node_config.get("max_turns", self.max_turns)

        self.semantic_tools: Optional[SemanticTools] = None
        self.context_search_tools: Optional[ContextSearchTools] = None
        self.db_func_tool: Optional[DBFuncTool] = None
        self.reference_template_tools: Optional[ReferenceTemplateTools] = None
        self.date_parsing_tools: Optional[DateParsingTools] = None
        self.filesystem_func_tool: Optional[FilesystemFuncTool] = None
        self._platform_doc_tool: Optional[PlatformDocSearchTool] = None
        self.subject_tree: Dict[str, Any] = {}
        self.subject_tree_metric_entries: List[Dict[str, Any]] = []
        self.subject_tree_mode: str = "none"
        self.subject_tree_prompt: str = ""
        self._selected_final_metric_result_id: Optional[str] = None
        self.startup_error: Optional[str] = None

        super().__init__(
            node_id=node_id,
            description=description,
            node_type=node_type,
            input_data=input_data,
            agent_config=agent_config,
            tools=tools or [],
            mcp_servers={},
            scope=scope,
            is_subagent=is_subagent,
            session_id=session_id,
        )

        # AskMetrics defaults to metric QA tools; explicitly configured custom
        # agents can still opt into additional function-tool categories.
        self.bash_tool = None
        self.ask_user_tool = None
        self.sub_agent_task_tool = None
        self.require_final_result_selection = self._resolve_bool_config("require_final_result_selection", False)
        self.subject_tree_prompt_limit = self._resolve_subject_tree_prompt_limit()
        self.setup_tools()
        self._populate_tool_registry()

        logger.debug("AskMetricsAgenticNode tools: %s", [tool.name for tool in self.tools])

    def get_node_name(self) -> str:
        return self.configured_node_name or self.NODE_NAME

    def _resolve_subject_tree_prompt_limit(self) -> int:
        raw_limit = self.node_config.get("subject_tree_prompt_limit", self.SUBJECT_TREE_PROMPT_LIMIT)
        try:
            limit = int(raw_limit)
        except (TypeError, ValueError):
            logger.warning(
                "Invalid ask_metrics subject_tree_prompt_limit=%r; using default %s",
                raw_limit,
                self.SUBJECT_TREE_PROMPT_LIMIT,
            )
            return self.SUBJECT_TREE_PROMPT_LIMIT

        if isinstance(raw_limit, bool) or limit <= 0:
            logger.warning(
                "Invalid ask_metrics subject_tree_prompt_limit=%r; using default %s",
                raw_limit,
                self.SUBJECT_TREE_PROMPT_LIMIT,
            )
            return self.SUBJECT_TREE_PROMPT_LIMIT
        return limit

    def _resolve_bool_config(self, key: str, default: bool = False) -> bool:
        raw_value = self.node_config.get(key, default)
        if isinstance(raw_value, bool):
            return raw_value
        if isinstance(raw_value, str):
            normalized = raw_value.strip().lower()
            if normalized in {"true", "1", "yes", "y", "on"}:
                return True
            if normalized in {"false", "0", "no", "n", "off", ""}:
                return False
        if raw_value in (0, 1):
            return bool(raw_value)
        logger.warning("Invalid ask_metrics %s=%r; using default %s", key, raw_value, default)
        return default

    def setup_tools(self) -> None:
        if not self.agent_config:
            return

        self._retire_db_func_tool(self.db_func_tool, getattr(self.reference_template_tools, "db_func_tool", None))
        self.tools = []
        self._tool_transformers_applied = False
        self.startup_error = None
        self._metric_target, self._metric_sources, self._metric_scope = self._metric_context()
        self.db_func_tool = None
        self.reference_template_tools = None
        self.semantic_tools = None
        self.context_search_tools = None
        if self._metric_target not in self._metric_sources:
            self._set_subject_tree_prompt({}, [])
            return
        sub_agent_name = self.get_node_name()
        tool_patterns = self._configured_tool_patterns()

        # KB readers bind to the configured default at construction. A turn can
        # pin a different connection without changing the session default.
        metric_config = self.agent_config
        if self._metric_target != metric_config.current_datasource:
            metric_config = copy(metric_config)
            metric_config.current_datasource = self._metric_target

        try:
            self.context_search_tools = ContextSearchTools(metric_config, sub_agent_name=sub_agent_name)
            self._prepare_subject_tree_context()
        except Exception as exc:  # noqa: BLE001
            message = self._record_context_search_degraded(exc)
            logger.warning("AskMetrics context search unavailable: %s", message)
            self.context_search_tools = None
            self._set_subject_tree_prompt({}, [])

        try:
            self.semantic_tools = SemanticTools(
                agent_config=metric_config,
                sub_agent_name=sub_agent_name,
                runtime_db_context_provider=self._semantic_runtime_db_context,
                **self._semantic_tools_kwargs(),
            )
        except Exception as exc:  # noqa: BLE001
            self.startup_error = f"Dosi runtime unavailable: {exc}"
            logger.warning("AskMetrics Dosi runtime setup failed: %s", exc)
            return

        for pattern in tool_patterns:
            self._setup_tool_pattern(pattern)
        if self.require_final_result_selection:
            self._append_tool(trans_to_function_tool(self.select_final_metric_result))

    def _semantic_tools_kwargs(self) -> Dict[str, Any]:
        """Extra ``SemanticTools`` arguments a specialised metric agent needs."""
        return {}

    def _configured_tool_patterns(self) -> List[str]:
        config_value = self.node_config.get("tools")
        if not config_value:
            return list(self.DEFAULT_TOOLS)
        if isinstance(config_value, str):
            items = config_value.split(",")
        elif isinstance(config_value, (list, tuple)):
            items = config_value
        else:
            logger.warning("Invalid ask_metrics tools config %r; using default tools", config_value)
            return list(self.DEFAULT_TOOLS)
        patterns = [str(item).strip() for item in items if str(item).strip()]
        return patterns or list(self.DEFAULT_TOOLS)

    def _resolve_turn_context(self, user_input: Any) -> tuple[DatabaseExecutionContext, bool]:
        """Metric targets are authorized by subject scope, independently of SQL tools."""
        return resolve_execution_context(
            self.agent_config, user_input, requested_datasource=getattr(user_input, "datasource", None)
        )

    def _make_db_tool(self) -> DBFuncTool:
        context, _ = self._resolve_turn_context(self.input)
        return DBFuncTool(
            filesystem_root=self._resolve_workspace_root(),
            agent_config=self.agent_config,
            default_datasource=context.datasource
            if context.datasource != self.agent_config.current_datasource
            else None,
            default_database=context.database,
            sub_agent_name=self.get_node_name(),
        )

    def _setup_tool_pattern(self, pattern: str) -> None:
        try:
            if "." not in pattern:
                category, method_name = pattern, "*"
            else:
                category, method_name = pattern.split(".", 1)

            if method_name in {"", "*"}:
                self._setup_tool_category(category)
            else:
                self._setup_specific_tool_method(category, method_name)
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to setup ask_metrics tool pattern %r: %s", pattern, exc)

    def _setup_tool_category(self, category: str) -> None:
        if category == "context_search_tools":
            self._add_available_context_tools()
            return

        tool_instance = self._ensure_tool_instance(category)
        if not tool_instance:
            logger.warning("Ignoring unsupported ask_metrics tool category: %s", category)
            return
        self._add_available_tools(tool_instance)

    def _setup_specific_tool_method(self, category: str, method_name: str) -> None:
        if category == "context_search_tools" and method_name == "list_subject_tree":
            self._add_subject_tree_tool()
            return
        if (
            category == "context_search_tools"
            and method_name == "search_semantic_objects"
            and not getattr(self.context_search_tools, "has_semantic_objects", False)
        ):
            # No dataset or field synced to search: the tool would only cost
            # the agent a call.
            return

        tool_instance = self._ensure_tool_instance(category)
        if not tool_instance:
            logger.warning("Ignoring unsupported ask_metrics tool category: %s", category)
            return
        if not hasattr(tool_instance, method_name):
            logger.warning("Ignoring unsupported ask_metrics tool: %s.%s", category, method_name)
            return

        method = getattr(tool_instance, method_name)
        if category == "db_tools" and callable(getattr(tool_instance, "to_function_tool", None)):
            tool = tool_instance.to_function_tool(method)
        elif category in {"semantic_tools", "context_search_tools"}:
            tool = self._metric_tool(method)
        else:
            tool = trans_to_function_tool(method)
        self._append_tool(tool)

    def _ensure_tool_instance(self, category: str) -> Optional[Any]:
        sub_agent_name = self.get_node_name()
        if category == "context_search_tools":
            return self.context_search_tools
        if category == "semantic_tools":
            return self.semantic_tools
        if category == "db_tools":
            if not self.db_func_tool:
                self.db_func_tool = self._make_db_tool()
            return self.db_func_tool
        if category == "reference_template_tools":
            if not self.reference_template_tools:
                db_tool = self.db_func_tool
                if not db_tool:
                    try:
                        db_tool = self._make_db_tool()
                        self.db_func_tool = db_tool
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Reference template tools will run without db_tools: %s", exc)
                self.reference_template_tools = ReferenceTemplateTools(
                    self.agent_config,
                    sub_agent_name=sub_agent_name,
                    db_func_tool=db_tool,
                    bound_datasource=self._metric_target,
                )
            return self.reference_template_tools
        if category == "date_parsing_tools":
            if not self.date_parsing_tools:
                self.date_parsing_tools = DateParsingTools(self.agent_config, self.model)
            return self.date_parsing_tools
        if category == "filesystem_tools":
            if not self.filesystem_func_tool:
                self.filesystem_func_tool = self._make_filesystem_tool()
            return self.filesystem_func_tool
        if category == "platform_doc_tools":
            if not self._platform_doc_tool:
                self._platform_doc_tool = PlatformDocSearchTool(self.agent_config)
            return self._platform_doc_tool
        return None

    def _add_available_tools(self, tool_instance: Any) -> None:
        available_tools = getattr(tool_instance, "available_tools", None)
        if not callable(available_tools):
            return
        tools = (
            available_tools(tool_factory=self._metric_tool)
            if tool_instance is self.semantic_tools
            else available_tools()
        )
        for tool in tools:
            self._append_tool(tool)

    def _add_available_context_tools(self) -> None:
        if not self.context_search_tools:
            return
        available_tools = getattr(self.context_search_tools, "available_tools", None)
        if not callable(available_tools):
            return
        for tool in available_tools(tool_factory=self._metric_tool):
            if getattr(tool, "name", "") == "list_subject_tree":
                self._add_subject_tree_tool()
            else:
                self._append_tool(tool)

    def _metric_context(self) -> tuple[str, list[str], dict | None]:
        context, pinned = self._resolve_turn_context(self.input)
        target = context.datasource
        # An untrusted workflow selection cannot grant itself access when no groups are configured.
        default = target if pinned else self.agent_config.current_datasource
        sources, config = subject_datasources(self.agent_config, self.get_node_name(), default)
        scope = config.model_dump(include={"scoped_context", "scoped_kb_path"}) if config else None
        return target, sorted(sources.intersection(self.agent_config.services.datasources)), scope

    def _refresh_turn_tools(self, ctx: Optional[StreamRunContext]) -> None:
        if self._metric_context() == (self._metric_target, self._metric_sources, self._metric_scope):
            return
        self.setup_tools()
        self._check_startup()
        self._populate_tool_registry()
        if self.proxy_tool_patterns:
            from datus.tools.proxy.proxy_tool import apply_proxy_tools

            apply_proxy_tools(self, self.proxy_tool_patterns, channel=getattr(self, "_proxy_tool_channel", None))

    def _metric_tool(self, method: Callable) -> Tool:
        if "datasource" not in inspect.signature(method).parameters:
            return trans_to_function_tool(method)
        if self.HIDE_SINGLE_DATASOURCE and len(self._metric_sources) <= 1:
            return trans_to_function_tool(method, excluded_params={"datasource"})
        tool = trans_to_function_tool(method)
        properties = tool.params_json_schema["properties"]
        source = properties["datasource"]
        source["description"] = "Allowed connection name, or null for the current connection."
        if "offset" in properties:
            source["description"] += " Use the original source for pagination."
        for option in source["anyOf"]:
            if option.get("type") == "string":
                option["enum"] = self._metric_sources
        return tool

    def _add_subject_tree_tool(self) -> None:
        # Even a complete startup catalog covers only the current datasource.
        if self.context_search_tools and (self.subject_tree_mode == "partial" or len(self._metric_sources) > 1):
            self._append_tool(self._metric_tool(self.list_subject_tree))

    def _append_tool(self, tool: Optional[Tool]) -> None:
        if not tool:
            return
        tool_name = getattr(tool, "name", "")
        if tool_name and any(getattr(existing, "name", "") == tool_name for existing in self.tools):
            return
        self.tools.append(tool)

    def _prepare_subject_tree_context(self) -> None:
        if not self.context_search_tools:
            self._set_subject_tree_prompt({}, [])
            return

        result = self.context_search_tools._metric_subject_tree()
        if not isinstance(result, FuncToolResult) or result.success == 0 or not isinstance(result.result, dict):
            logger.warning("AskMetrics subject tree unavailable: %s", getattr(result, "error", None))
            self._set_subject_tree_prompt({}, [])
            return

        metric_entries = self._extract_subject_tree_metric_entries(result.result)
        self._set_subject_tree_prompt(result.result, metric_entries)

    def _set_subject_tree_prompt(self, tree: Dict[str, Any], metric_entries: List[Dict[str, Any]]) -> None:
        self.subject_tree = tree
        self.subject_tree_metric_entries = metric_entries
        count = len(metric_entries)
        if count == 0:
            self.subject_tree_mode = "none"
            self.subject_tree_prompt = ""
        elif count <= self.subject_tree_prompt_limit:
            self.subject_tree_mode = "full"
            self.subject_tree_prompt = json.dumps(metric_entries, ensure_ascii=False, indent=2, default=str)
        else:
            self.subject_tree_mode = "partial"
            excerpt = {
                "shown_entries": metric_entries[: self.subject_tree_prompt_limit],
                "total_entries": count,
            }
            self.subject_tree_prompt = json.dumps(excerpt, ensure_ascii=False, indent=2, default=str)

    @classmethod
    def _extract_subject_tree_metric_entries(cls, tree: Dict[str, Any]) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []

        def _walk(node: Any, path: List[str]) -> None:
            if not isinstance(node, dict):
                return

            metrics = node.get("metrics")
            if isinstance(metrics, list) and metrics:
                entries.append({"path": path, "metrics": metrics})

            for key, value in node.items():
                if key in {"metrics", "reference_sql", "knowledge", "reference_template"}:
                    continue
                if isinstance(value, dict):
                    _walk(value, [*path, str(key)])

        _walk(tree, [])
        return entries

    @tool_contract(access="read", direct_call=True, category="context_search_tools")
    def list_subject_tree(self, datasource: Optional[str] = None) -> FuncToolResult:
        """
        List metric subject entries for an allowed datasource (defaults to the current one).

        Returns only subject paths and metric names. Non-metric subject-tree
        content such as reference SQL, external knowledge, and templates is
        intentionally omitted from this subagent surface.
        """
        entries = self.subject_tree_metric_entries
        target, sources, scope = self._metric_context()
        if (datasource or target) not in sources:
            return FuncToolResult(success=0, error=f"Datasource '{datasource or target}' is outside the subject scope.")
        if self.context_search_tools is None:
            return FuncToolResult(success=0, error="Metric subject tree is unavailable.")
        if datasource or target != self._metric_target or scope != self._metric_scope:
            tree = self.context_search_tools._metric_subject_tree(datasource=datasource or target)
            if not tree.success:
                return tree
            entries = self._extract_subject_tree_metric_entries(tree.result)
        return FuncToolResult(result={"entries": entries, "total_entries": len(entries)})

    @tool_contract(access="session", direct_call=False, category="tools")
    def select_final_metric_result(self, result_id: str) -> FuncToolResult:
        """
        Select the query_metrics result that should be stored as the final structured result.

        This tool is only exposed when require_final_result_selection is enabled.
        The result_id must be returned by a successful query_metrics call.
        """
        result_id = str(result_id or "").strip()
        if not result_id:
            return FuncToolResult(success=0, error="result_id is required")
        if (
            self.semantic_tools
            and hasattr(self.semantic_tools, "get_cached_query_metrics_result")
            and self.semantic_tools.get_cached_query_metrics_result(result_id, use_query_datasource=True) is None
        ):
            return FuncToolResult(success=0, error=f"Unknown query_metrics result_id: {result_id}")

        self._selected_final_metric_result_id = result_id
        return FuncToolResult(result={"result_id": result_id})

    @staticmethod
    def _normalize_string_list(value: Optional[List[str]]) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            values = [value]
        elif isinstance(value, (list, tuple)):
            values = list(value)
        else:
            return []
        return [str(item).strip() for item in values if str(item).strip()]

    async def _before_stream(self, ctx: StreamRunContext) -> None:
        target, sources, scope = self._metric_context()
        if target not in sources:
            raise DatusException(
                ErrorCode.COMMON_CONFIG_ERROR, message=f"Datasource '{target}' is outside the subject scope."
            )
        # A changed context is checked after _refresh_turn_tools rebuilds its readers.
        if (target, sources, scope) == (self._metric_target, self._metric_sources, self._metric_scope):
            self._check_startup()

    def _check_startup(self) -> None:
        if self.startup_error:
            raise DatusException(
                code=ErrorCode.COMMON_CONFIG_ERROR,
                message_args={"config_error": f"{self.get_node_name()} is unavailable: {self.startup_error}"},
            )

    def _runtime_context_current_date(self) -> str:
        """Honor the per-input ``reference_date`` in the frozen runtime context."""
        from datus.utils.time_utils import get_default_current_date

        input_ref_date = getattr(self.input, "reference_date", None) if self.input else None
        return get_default_current_date(input_ref_date)

    def _system_prompt_snapshot_meta(self, prompt_version: Optional[str]) -> Dict[str, str]:
        import hashlib

        meta = super()._system_prompt_snapshot_meta(prompt_version)
        catalog = json.dumps([self._metric_sources, self.subject_tree_prompt], ensure_ascii=False)
        meta["metric_catalog_sha256"] = hashlib.sha256(catalog.encode()).hexdigest()
        return meta

    def _get_system_prompt(self, prompt_version: Optional[str] = None) -> str:
        context: Dict[str, Any] = {
            "agent_config": self.agent_config,
            "rules": self.node_config.get("rules", []),
            "agent_description": self.node_config.get("agent_description", ""),
            "subject_tree_mode": self.subject_tree_mode,
            "metric_datasources": self._metric_sources,
            "subject_tree_count": len(self.subject_tree_metric_entries),
            "subject_tree_prompt": self.subject_tree_prompt,
            "subject_tree_prompt_limit": self.subject_tree_prompt_limit,
            "require_final_result_selection": self.require_final_result_selection,
            # The prompt names only the tools this node mounts.
            "tool_names": [getattr(tool, "name", "") for tool in self.tools or []],
            **self._extra_prompt_context(),
        }

        if self.agent_config:
            from datus.utils.node_utils import build_datasource_prompt_context

            context.update(build_datasource_prompt_context(self.agent_config))
            context["datasource"] = self._metric_target
            context["db_name"] = self._metric_target

        version_value = prompt_version if prompt_version not in (None, "") else self.node_config.get("prompt_version")
        version = None if version_value in (None, "") else str(version_value)
        system_prompt_name = self.node_config.get("system_prompt") or self.get_node_name()
        template_name = f"{system_prompt_name}_system"

        from datus.prompts.prompt_manager import get_prompt_manager

        pm = get_prompt_manager(agent_config=self.agent_config)
        try:
            base_prompt = pm.render_template(template_name=template_name, version=version, **context)
        except FileNotFoundError:
            if not self.FALLBACK_PROMPT_TEMPLATE or template_name == self.FALLBACK_PROMPT_TEMPLATE:
                raise
            logger.warning(
                "Template %r missing, falling back to %s",
                system_prompt_name,
                self.FALLBACK_PROMPT_TEMPLATE,
            )
            base_prompt = pm.render_template(template_name=self.FALLBACK_PROMPT_TEMPLATE, version=version, **context)
        return self._finalize_system_prompt(base_prompt)

    def _extra_prompt_context(self) -> Dict[str, Any]:
        """Template variables a specialised metric agent adds to the shared context."""
        return {}

    def _build_success_result(self, ctx: StreamRunContext) -> AskMetricsNodeResult:
        response_content = ctx.response_content
        if not response_content and ctx.last_successful_output:
            response_content = (
                ctx.last_successful_output.get("content", "")
                or ctx.last_successful_output.get("text", "")
                or ctx.last_successful_output.get("response", "")
                or str(ctx.last_successful_output)
            )

        all_actions = ctx.get_run_actions()
        tokens_used = self._extract_total_tokens(all_actions)
        tool_calls = [a for a in all_actions if a.role == ActionRole.TOOL and a.status == ActionStatus.SUCCESS]
        if not isinstance(response_content, str):
            response_content = str(response_content) if response_content else ""

        return self.result_class(
            success=True,
            response=response_content,
            markdown_report=response_content,
            tokens_used=int(tokens_used),
            action_history=[a.model_dump() for a in all_actions],
            execution_stats={
                "total_actions": len(all_actions),
                "tool_calls_count": len(tool_calls),
                "tools_used": sorted({a.action_type for a in tool_calls}),
                "total_tokens": int(tokens_used),
            },
        )

    @staticmethod
    def _query_action_arguments(action: Dict[str, Any]) -> Dict[str, Any]:
        raw_arguments = (action.get("input") or {}).get("arguments")
        if isinstance(raw_arguments, dict):
            return raw_arguments
        if isinstance(raw_arguments, str) and raw_arguments.strip():
            try:
                parsed = json.loads(raw_arguments)
            except json.JSONDecodeError:
                return {}
            return parsed if isinstance(parsed, dict) else {}
        return {}

    @staticmethod
    def _query_result_payload(action: Dict[str, Any]) -> Any:
        """The ``result`` of a successful tool action: the text of an executed
        query, the dict of a selection; None for a failed one."""
        output = action.get("output", {})
        if not isinstance(output, dict):
            return None
        raw_output = output.get("raw_output", output)
        if not isinstance(raw_output, dict) or not raw_output.get("success"):
            return None
        return raw_output.get("result")

    @staticmethod
    def _query_result_id(result: Any) -> Optional[str]:
        if isinstance(result, dict):
            result_id = result.get("result_id")
        else:
            parsed = parse_query_result_text(result)
            result_id = parsed.result_id if parsed else None
        if isinstance(result_id, str) and result_id.strip():
            return result_id.strip()
        return None

    @classmethod
    def _select_last_query_metrics_action(cls, actions: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        selected: Optional[Dict[str, Any]] = None

        for action in actions:
            if not isinstance(action, dict):
                continue
            if action.get("action_type") not in cls.RESULT_ACTION_TYPES:
                continue
            if action.get("status") != "success":
                continue
            parsed = parse_query_result_text(cls._query_result_payload(action))
            if parsed is None or not parsed.columns:
                continue
            selected = action

        return selected

    @classmethod
    def _selected_final_result_id_from_actions(cls, actions: List[Dict[str, Any]]) -> Optional[str]:
        selected_result_id: Optional[str] = None
        for action in actions:
            if not isinstance(action, dict):
                continue
            if action.get("action_type") != "select_final_metric_result":
                continue
            if action.get("status") != "success":
                continue
            result_id = cls._query_result_id(cls._query_result_payload(action))
            if result_id:
                selected_result_id = result_id
        return selected_result_id

    @classmethod
    def _select_query_metrics_action_by_result_id(
        cls,
        actions: List[Dict[str, Any]],
        result_id: str,
    ) -> Optional[Dict[str, Any]]:
        for action in actions:
            if not isinstance(action, dict):
                continue
            if action.get("action_type") not in cls.RESULT_ACTION_TYPES or action.get("status") != "success":
                continue
            if cls._query_result_id(cls._query_result_payload(action)) == result_id:
                return action
        return None

    def update_context(self, workflow: "Workflow") -> Dict:
        """Extract the selected query_metrics result into sql_context for OutputNode."""
        actions = getattr(self.result, "action_history", None) or []
        require_selection = getattr(self, "require_final_result_selection", False)
        require_selection = require_selection if isinstance(require_selection, bool) else False
        cached_result = None

        if require_selection:
            selected_result_id = self._selected_final_result_id_from_actions(actions)
            if not selected_result_id:
                selected_result_id = getattr(self, "_selected_final_metric_result_id", None)
            if not selected_result_id:
                logger.warning("ask_metrics requires select_final_metric_result, but no final result was selected")
                return {"success": False, "message": "final query_metrics result was not selected"}
            action = self._select_query_metrics_action_by_result_id(actions, selected_result_id)
            if not action:
                # A selected result can belong to an earlier invocation. Keep
                # its trace out of this result and recheck cache authorization.
                if self.semantic_tools and hasattr(self.semantic_tools, "get_cached_query_metrics_result"):
                    cached_result = self.semantic_tools.get_cached_query_metrics_result(
                        selected_result_id, use_query_datasource=True
                    )
                if not isinstance(cached_result, dict) or not cached_result.get("csv"):
                    logger.warning("Selected query_metrics result_id was not found: %s", selected_result_id)
                    return {
                        "success": False,
                        "message": f"selected query_metrics result not found: {selected_result_id}",
                    }
        else:
            action = self._select_last_query_metrics_action(actions)

        parsed = parse_query_result_text(self._query_result_payload(action)) if action else None
        if (parsed is not None and parsed.columns) or cached_result is not None:
            # The full result the text previews; the preview itself only when
            # the cache no longer holds it.
            if (
                cached_result is None
                and parsed is not None
                and parsed.result_id
                and self.semantic_tools
                and hasattr(self.semantic_tools, "get_cached_query_metrics_result")
            ):
                cached_result = self.semantic_tools.get_cached_query_metrics_result(
                    parsed.result_id, use_query_datasource=True
                )
                if cached_result is None and hasattr(self.semantic_tools, "can_use_query_metrics_preview"):
                    if not self.semantic_tools.can_use_query_metrics_preview(
                        parsed.result_id, use_query_datasource=True
                    ):
                        return {"success": False, "message": "query_metrics result policy scope cannot be verified"}
            sql_query = ""
            if isinstance(cached_result, dict) and cached_result.get("csv"):
                sql_return = cached_result["csv"]
                row_count = cached_result.get("row_count", parsed.row_count if parsed is not None else 0)
                column_count = len(cached_result.get("columns") or []) if parsed is None else len(parsed.columns)
                # The result text leaves the compiled SQL out; the cache keeps it.
                sql_query = str((cached_result.get("metadata") or {}).get("sql") or "")
            else:
                sql_return = parsed.csv
                row_count = parsed.row_count
                column_count = len(parsed.columns)

            from datus.schemas.node_models import SQLContext

            workflow.context.sql_contexts.append(
                SQLContext(sql_query=sql_query, sql_return=sql_return, row_count=row_count)
            )
            logger.info("Captured query_metrics result: %d columns, %d rows", column_count, row_count)
            return {"success": True, "message": "query_metrics result captured"}

        return super().update_context(workflow)
