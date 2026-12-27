# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Common execution for user definitions and dependency-free private runtimes."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager
from copy import deepcopy
from functools import wraps
from pathlib import Path
from typing import Any, ClassVar, Literal
from uuid import uuid4

from agents import FunctionTool
from agents.tool_context import ToolContext

from datus.agent.agent_registry import ResolvedAgentDefinition, resolve_configurable_agent
from datus.agent.node.agentic_node import AgenticNode
from datus.agent.node.configurable_scope import ConfigurableScope, ScopedAgentFilesystem, ScopedSemanticFilesystem
from datus.agent.node.configurable_tools import ConfigurableToolSet, build_mcp_servers
from datus.agent.node.semantic_modeling_agentic_node import (
    SemanticModelingResultRetryPolicy,
    is_generated_modeling_response,
)
from datus.agent.node.stream_run_context import StreamRunContext
from datus.agent.semantic_authoring_draft import SemanticAuthoringDraft
from datus.agent.semantic_authoring_session import (
    AUTHORING_MUTATION_TOOL_IDS,
    AUTHORING_TOOL_NAMES,
    SEMANTIC_DELIVERY_TOOL,
    SEMANTIC_DELIVERY_TOOL_ID,
    PluginDraftState,
    SemanticAuthoringSession,
    missing_semantic_target_guidance,
    requests_semantic_authoring,
)
from datus.configuration.agent_config import AgentConfig
from datus.plugins.agent_tools import bind_plugin_tools
from datus.plugins.agents import RuntimePreparation
from datus.plugins.registry import collect_plugin_agents, resolve_agent_runtime_factory
from datus.plugins.semantic_authoring import SemanticAuthoringHost
from datus.schemas.action_history import ActionHistory
from datus.schemas.configurable_agentic_node_models import ConfigurableNodeInput, ConfigurableNodeResult
from datus.tools.db_tools.async_workers import DATABASE_CLEANUP
from datus.tools.func_tool.base import parse_tool_args, write_back_tool_args
from datus.tools.func_tool.semantic_plan_file_tools import (
    SEMANTIC_PLAN_CANCELLED,
    SEMANTIC_PLAN_CANCELLED_OUTCOME,
    SemanticPlanFileTools,
    SemanticPlanOutcome,
)
from datus.tools.permission.permission_config import PermissionLevel
from datus.tools.permission.permission_hooks import CompositeHooks
from datus.tools.registry.contracts import tool_definition
from datus.tools.registry.tool_registry import ToolRegistry
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.loggings import get_logger

logger = get_logger(__name__)
_RUNTIME_CLOSE_TIMEOUT = 5.0
_SEMANTIC_DRAFT_CLEANUPS: set[asyncio.Future] = set()


async def _await_result(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


async def _create_semantic_draft(scope: ConfigurableScope) -> SemanticAuthoringDraft:
    """Wait for file locks off-loop and dispose of drafts abandoned by cancellation."""
    task = asyncio.create_task(asyncio.to_thread(SemanticAuthoringDraft, scope))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # A running thread cannot be cancelled. It still owns its eventual
        # TemporaryDirectory, but must never attach it to the cancelled turn.
        def close_abandoned(completed: asyncio.Task) -> None:
            try:
                draft = completed.result()

                def close() -> None:
                    try:
                        draft.close()
                    except BaseException:
                        logger.exception("Failed to construct or close an abandoned semantic draft")

                # Submit immediately rather than awaiting disk cleanup on the
                # event loop. Keep the future alive until the worker finishes.
                cleanup = asyncio.get_running_loop().run_in_executor(None, close)
                _SEMANTIC_DRAFT_CLEANUPS.add(cleanup)
                cleanup.add_done_callback(_SEMANTIC_DRAFT_CLEANUPS.discard)
            except BaseException:
                logger.exception("Failed to construct or close an abandoned semantic draft")

        task.add_done_callback(close_abandoned)
        raise


class _ScopeHooks(CompositeHooks):
    """Run before permission hooks, which may themselves read SQL file arguments."""

    def __init__(self, node: ConfigurableAgenticNode, hooks: Any):
        super().__init__([hooks])
        self.node = node

    async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
        identities = {item.name: tool_definition(item).tool_id for item in self.node._native_tools}
        identity = identities.get(tool.name)
        if identity is not None or tool.name == "load_skill":
            args, canonical, error = parse_tool_args(context.tool_arguments, tool_name=tool.name)
            write_back_tool_args(context, canonical)
            if error:
                context._datus_configurable_argument_error = error
                return
            if identity is not None:
                self.node.execution_scope.require_tool_scope(identity, args)
        await super().on_tool_start(context, agent, tool)


class AgentRuntimeHost:
    """A small capability facade; plugins receive neither node nor AgentConfig.

    Publisher code is trusted Python, not a sandbox. The facade is the supported
    contract for doing project I/O with the same permissions as model tool calls.
    """

    def __init__(
        self,
        invoke: Callable[[str, dict[str, Any]], Awaitable[Any]],
        scoped_context: Callable[[], dict[str, Any]],
        semantic_authoring: SemanticAuthoringHost,
    ):
        self._invoke = invoke
        self._scoped_context = scoped_context
        self.semantic_authoring = semantic_authoring

    @property
    def scoped_context(self) -> dict[str, Any]:
        return self._scoped_context()

    async def call_tool(self, tool_id: str, arguments: dict[str, Any]) -> Any:
        """Invoke an explicitly selected native tool through the host's permission gate."""
        return await self._invoke(tool_id, arguments)


class ConfigurableAgenticNode(AgenticNode):
    """One standard AgenticNode loop, with optional per-instance business state."""

    ALLOW_BASH_TOOL: ClassVar[bool] = False
    ALLOW_WEB_TOOLS: ClassVar[bool] = False
    ALLOW_MEMORY_TOOLS: ClassVar[bool] = False
    ALLOW_ASK_USER_TOOL: ClassVar[bool] = False
    ALLOW_PLAN_MODE: ClassVar[bool] = True

    result_class = ConfigurableNodeResult
    tool_set_class = ConfigurableToolSet

    def __init__(
        self,
        node_id: str,
        description: str,
        node_type: str = "configurable",
        input_data: ConfigurableNodeInput | None = None,
        agent_config: AgentConfig | None = None,
        tools: list[FunctionTool] | None = None,
        node_name: str | None = None,
        execution_mode: Literal["interactive", "workflow"] = "interactive",
        scope: str | None = None,
        is_subagent: bool = False,
        session_id: str | None = None,
        *,
        definition: ResolvedAgentDefinition | None = None,
    ) -> None:
        self.configured_node_name = node_name or node_id
        self.definition = definition or resolve_configurable_agent(self.configured_node_name, agent_config)
        if self.definition is None:
            raise DatusException(ErrorCode.COMMON_CONFIG_ERROR, message="Configurable agent definition was not found.")
        if tools:
            raise DatusException(ErrorCode.COMMON_CONFIG_ERROR, message="Select configurable tools through AgentSpec.")
        self.spec = self.definition.spec
        self._uses_semantic_authoring = requests_semantic_authoring(self.spec.tools)
        self._semantic_authoring_session: SemanticAuthoringSession | None = None
        self.semantic_plan_file_tool: SemanticPlanFileTools | None = None
        self._pending_plan_outcomes: dict[str, SemanticPlanOutcome] = {}
        self._semantic_draft: SemanticAuthoringDraft | None = None
        self._semantic_draft_creating = False
        self._semantic_draft_completed = False
        self.execution_scope = ConfigurableScope(self.spec, agent_config)
        self.execution_mode = execution_mode
        self.max_turns = 100
        self._runtime = None
        self._runtime_initialized = False
        self._runtime_closed = False
        self._prepared = RuntimePreparation()
        self._native_tools: list[FunctionTool] = []
        self._native_scope_identity: tuple[str, str] | None = None
        self._active_skills: list[str] = []
        self._turn_context: dict[str, Any] = {}
        self.db_func_tool = None
        self.context_search_tools = None
        self.semantic_tools = None
        self.filesystem_func_tool = None
        super().__init__(
            node_id,
            description,
            node_type,
            input_data,
            self.execution_scope.config,
            tools=[],
            scope=scope,
            is_subagent=is_subagent,
            session_id=session_id,
        )
        self._tool_set = self.tool_set_class(self)
        self._host = AgentRuntimeHost(
            self._call_host_tool,
            lambda: self.execution_scope.effective.model_dump(mode="json", exclude_none=True),
            SemanticAuthoringHost(self._call_semantic_authoring),
        )
        self.metadata["agent_name"] = self.get_node_name()

    def get_node_name(self) -> str:
        return self.configured_node_name

    def get_node_class_name(self) -> str:
        return "configurable"

    @property
    def defer_model_output(self) -> bool:
        plugin = self.definition.plugin
        return (
            self.spec.output.format == "json"
            or self._uses_semantic_authoring
            or bool(plugin and plugin.runtime_factory)
        )

    def _parse_node_config(self, agent_config: AgentConfig | None, node_name: str) -> dict[str, Any]:
        config = super()._parse_node_config(agent_config, node_name)
        config.update(system_prompt=self.get_node_class_name(), tools="", mcp="", skills=",".join(self.spec.skills))
        config["workspace_root"] = str(self.execution_scope.root)
        return config

    def _setup_mcp_servers(self) -> dict[str, Any]:
        return {}

    def _setup_bash_tool(self) -> None:
        # There is no implicit business tool set on this node.
        return None

    def _setup_skill_manager(self) -> None:
        if not self.spec.skills and not self._uses_semantic_authoring:
            return
        from datus.tools.skill_tools.skill_config import SkillConfig
        from datus.tools.skill_tools.skill_manager import SkillManager

        config = self.agent_config.skills_config or SkillConfig.from_dict({}, agent_config=self.agent_config)
        config = config.model_copy(deep=True)
        config.directories = [
            str(Path(directory).expanduser())
            if Path(directory).expanduser().is_absolute()
            else str(self.execution_scope.root / directory)
            for directory in config.directories
        ]
        self.skill_manager = SkillManager(
            config=config,
            permission_manager=self.permission_manager,
            agent_config=self.agent_config,
            config_mutable=self._resolve_config_mutable(),
        )

    def _ensure_lazy_tools_mounted(self) -> None:
        # Every model-visible capability is assembled once in prepare_turn.
        return None

    def _prepare_turn_tools(self, ctx: StreamRunContext | None = None) -> None:
        # The staged runtime owns tool assembly and semantic draft transitions.
        return None

    def _system_prompt_template_name(self) -> str:
        return f"{self.get_node_class_name()}_system"

    def _get_required_skills(self) -> list[str]:
        return ["dosi-semantic-authoring"] if self._uses_semantic_authoring else []

    def _required_skill_agent(self, skill_name: str) -> str:
        if self._uses_semantic_authoring and skill_name == "dosi-semantic-authoring":
            return "semantic_modeling"
        return super()._required_skill_agent(skill_name)

    def _render_required_skill_content(self, skill_name: str, content: str) -> str:
        from datus.agent.node.semantic_authoring import prepare_authoring_references, render_required_authoring_skill

        if not self._uses_semantic_authoring:
            return super()._render_required_skill_content(skill_name, content)
        data_dir = self._resolve_session_data_dir()
        if not data_dir:
            raise DatusException(ErrorCode.STORAGE_FAILED, message="Session data directory is unavailable")
        reference_dir = prepare_authoring_references(Path(data_dir) / "semantic_authoring")
        skill = self.skill_manager.get_skill(skill_name)
        self.execution_scope.host_read_roots += (reference_dir, skill.location.resolve())
        return render_required_authoring_skill(
            skill_name,
            super()._render_required_skill_content(skill_name, content),
            include_osi_core=True,
            reference_dir=reference_dir,
        )

    def _get_database_skill_candidates(self) -> list[str]:
        if self._uses_semantic_authoring:
            return super()._get_database_skill_candidates()
        return []

    def _make_filesystem_tool(self, **kwargs: Any) -> ScopedAgentFilesystem:
        return super()._make_filesystem_tool(
            tool_cls=ScopedAgentFilesystem,
            execution_scope=self.execution_scope,
            strict=True,
            **kwargs,
        )

    def _finalize_system_prompt(self, base_prompt: str, memory_node_name_override: str | None = None) -> str:
        # Business project files, memory and unrelated plugin context are not
        # read implicitly. Skill metadata is controlled by the selected names.
        prompt = self._inject_runtime_context(base_prompt)
        if self._uses_semantic_authoring:
            prompt = self._inject_required_skills(prompt)
        if self._active_skills:
            prompt += "\n\n" + self._get_available_skills_context()
        return self._inject_response_language(prompt)

    def _system_prompt_snapshot_meta(self, prompt_version: str | None) -> dict[str, str]:
        meta = super()._system_prompt_snapshot_meta(prompt_version)
        value = {
            "spec": self.spec.model_dump(mode="json"),
            "preparation": self._prepared.model_dump(exclude={"tool_bindings"}, mode="json"),
            "instructions_file": self._publisher_instructions(),
            "skills": [
                self.skill_manager.format_skill_content(
                    name,
                    self.skill_manager.registry.load_skill_content(name) or "",
                )
                for name in self._active_skills
            ],
        }
        if self._uses_semantic_authoring:
            from datus.agent.node.semantic_authoring import authoring_prompt_snapshot_meta

            meta["allow_conversational_response"] = str(self.execution_mode != "workflow")
            meta.update(authoring_prompt_snapshot_meta(self.agent_config, "semantic_modeling"))
        meta["agent_definition_sha256"] = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        return meta

    def _publisher_instructions(self) -> str:
        plugin = self.definition.plugin
        if plugin is None or plugin.instructions_file is None:
            return ""
        root = plugin.package_dir.resolve()
        path = (root / plugin.instructions_file).resolve()
        if not path.is_relative_to(root):
            raise DatusException(ErrorCode.COMMON_CONFIG_ERROR, message="Plugin instruction file escaped its package.")
        return path.read_text(encoding="utf-8")

    async def _prepare_runtime_turn(self) -> RuntimePreparation:
        prepare = getattr(self._runtime, "prepare_turn", None)
        prepared = await _await_result(prepare(deepcopy(self._turn_context))) if prepare else None
        return RuntimePreparation.model_validate(prepared or {})

    async def _before_stream(self, ctx: StreamRunContext) -> None:
        if self._runtime_closed:
            raise RuntimeError("This agent instance has been closed")
        self.result = None
        plugin = self.definition.plugin
        if (
            self._runtime_initialized
            and plugin is not None
            and collect_plugin_agents(self.agent_config, plugin.spec.name).get(plugin.spec.name) != plugin
        ):
            raise ValueError(f"Plugin agent {plugin.spec.name!r} is no longer enabled with this definition")
        self._sync_plan_mode_state(ctx.user_input, tools_prepared=False)
        self.execution_scope.host_read_roots = ()
        if self.skill_manager is not None:
            self.skill_manager.loaded_skill_roots.clear()
        try:
            if self._semantic_authoring_session is not None:
                await self._semantic_authoring_session.semantic_plan_file_tool.finish_review_commits()
        finally:
            if (draft := self._semantic_draft) is not None:
                session = self._semantic_authoring_session
                try:
                    self._rollback_authoring()
                    if session is not None:
                        session.semantic_plan_file_tool.retry_pending_outcome()
                    draft.close()
                    self._semantic_draft = None
                    self._semantic_authoring_session = None
                    self._native_scope_identity = None
                finally:
                    await self._retire_database_tools(authoring_session=session)
        self._semantic_draft_completed = False
        if (session := self._semantic_authoring_session) is not None:
            if self._semantic_draft is None and session.osi_target_state.artifact_snapshot_path:
                if session._reconciled_sha256:
                    self._record_plan_outcome(session, completed=True)
                else:
                    try:
                        self._rollback_authoring()
                    finally:
                        if session.osi_target_state.artifact_snapshot_path:
                            raise RuntimeError(
                                "Could not restore the semantic model snapshot before starting a new turn."
                            )
            session.begin_turn()
        elif self.semantic_plan_file_tool is not None:
            self.semantic_plan_file_tool.reset_turn()
        self.definition.validate_runtime_config()
        self.execution_scope.prepare(None, ctx.user_input)
        await self._refresh_native_tools()
        self.tools = list(self._native_tools)
        self._tool_transformers_applied = False
        self.permission_hooks = None
        self._filter_permission_denied_tools()
        self._apply_semantic_plan_review()
        if not self._runtime_initialized:
            if plugin and plugin.runtime_factory:
                factory = resolve_agent_runtime_factory(plugin, self.agent_config)
                self._runtime = await _await_result(factory(deepcopy(self.definition.runtime_config or {}), self._host))
                if self._runtime is None:
                    raise TypeError("create_runtime must return a runtime object")
            self._runtime_initialized = True
        self._turn_context = {
            "execution_mode": self.execution_mode,
            "agent_name": self.get_node_name(),
            "session_id": self.session_id,
            "input": ctx.user_input.model_dump(mode="json"),
            "scoped_context": self._host.scoped_context,
        }
        self._prepared = await self._prepare_runtime_turn()
        # Reject non-serializable context before opening a model request.
        json.dumps(self._prepared.context)
        previous_scope = self.execution_scope.effective
        self.execution_scope.prepare(self._prepared.scoped_context, ctx.user_input)
        if self._semantic_draft is not None and self.execution_scope.effective != previous_scope:
            session = self._semantic_authoring_session
            if session is not None:
                if session.osi_target_state.selected is not None:
                    raise ValueError("A publisher must narrow the scope before selecting a semantic target")
                await session.semantic_plan_file_tool.finish_review_commits()
            self._semantic_draft.close()
            self._semantic_draft = await _create_semantic_draft(self.execution_scope)
        await self._refresh_native_tools()
        self._turn_context["scoped_context"] = self._host.scoped_context
        self._turn_context["context"] = dict(self._prepared.context)
        skills = self.spec.skills if self._prepared.skills is None else self._prepared.skills
        if not set(skills).issubset(self.spec.skills):
            raise ValueError("Prepared skills exceed the static declaration")
        available = (
            {
                item.name
                for item in self.skill_manager.get_available_skills(
                    self.get_node_name(), node_class=self.get_node_class_name()
                )
            }
            if self.skill_manager
            else set()
        )
        self._active_skills = [name for name in skills if name in available]
        if any(self.skill_manager is None or self.skill_manager.get_skill(name) is None for name in skills):
            raise ValueError("Selected skills must be installed in this project")
        self.node_config["skills"] = ",".join(self._active_skills)
        self.tools = list(self._native_tools)
        if self._active_skills and self.skill_func_tool:
            tool = self.skill_func_tool.available_tools()[0]
            invoke = tool.on_invoke_tool

            async def load_selected(context, arguments):
                args, canonical, error = parse_tool_args(arguments, tool_name="load_skill")
                write_back_tool_args(context, canonical)
                error = getattr(context, "_datus_configurable_argument_error", None) or error
                if error:
                    return {"success": 0, "error": error, "result": None}
                name = args.get("skill_name")
                if name not in self._active_skills:
                    return {"success": 0, "error": "Skill is outside this agent's selection", "result": None}
                result = await invoke(context, canonical)
                root = self.skill_manager.get_skill(name).location.resolve()
                if root in self.skill_manager.loaded_skill_roots and root not in self.execution_scope.host_read_roots:
                    self.execution_scope.host_read_roots += (root,)
                return result

            tool.on_invoke_tool = load_selected
            tool.__datus_tool_local_only__ = True
            self.tools.append(tool)
        plugin = self.definition.plugin
        declarations = plugin.tool_definitions if plugin else []
        write_ids = {tool.tool_id for tool in declarations if tool.access == "write"}
        bindings = {
            identity: self._guard_plugin_write(callback) if identity in write_ids else callback
            for identity, callback in self._prepared.tool_bindings.items()
        }
        self.tools.extend(bind_plugin_tools(declarations, bindings))
        if ctx.user_input.plan_mode:
            self._register_plan_mode_tools()
        names = [tool.name for tool in self.tools]
        if len(names) != len(set(names)):
            raise ValueError("Native and plugin tools must have distinct model-visible names")
        selections = self.spec.mcp if self._prepared.mcp is None else self._prepared.mcp
        declared = {item.connection_ref: set(item.tools) for item in self.spec.mcp}
        if any(not set(item.tools).issubset(declared.get(item.connection_ref, set())) for item in selections):
            raise ValueError("Prepared MCP tools exceed the static declaration")
        node_name = self.get_node_name()
        inherited = getattr(self.agent_config, "_inherit_project_mcp_for", ())
        if self._prepared.mcp is None and not self.spec.mcp and node_name in inherited:
            # Project connections keep their existing filters and call authorization.
            self.mcp_servers = {
                name: server
                for name in self.agent_config.services.mcp_servers
                if (server := self._setup_mcp_server_from_config(name)) is not None
            }
        else:
            self.mcp_servers = build_mcp_servers(
                self.agent_config, selections, permission_manager=self.permission_manager, node_name=node_name
            )
        self.permission_hooks = None
        self._tool_transformers_applied = False
        self._filter_permission_denied_tools()
        if self.proxy_tool_patterns:
            from datus.tools.proxy.proxy_tool import apply_proxy_tools

            apply_proxy_tools(self, self.proxy_tool_patterns, channel=getattr(self, "_proxy_tool_channel", None))
        self._apply_semantic_plan_review()
        self._ensure_tool_transformers()
        self._sync_plan_mode_state(ctx.user_input)

    def _apply_semantic_plan_review(self) -> None:
        from datus.tools.proxy.semantic_plan_review import SemanticPlanReviewContext, apply_semantic_plan_review

        context = getattr(self, "semantic_plan_review_context", None)
        if isinstance(context, SemanticPlanReviewContext):
            apply_semantic_plan_review(self, context=context)

    @property
    def _semantic_turn_cancelled(self) -> bool:
        writer = getattr(self, "semantic_plan_file_tool", None)
        return writer is not None and writer.turn_cancelled

    def _require_open_semantic_turn(self) -> None:
        if self._semantic_turn_cancelled:
            raise PermissionError(SEMANTIC_PLAN_CANCELLED)

    def _guard_plugin_write(self, callback: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(callback)
        def guarded(**arguments: Any) -> Any:
            self._require_open_semantic_turn()
            return callback(**arguments)

        return guarded

    async def cancel_semantic_authoring(self) -> None:
        session = self._semantic_authoring_session
        if session is not None:
            session.discard_cancelled_delivery()
        await self.semantic_plan_file_tool.finish_review_commits()
        draft = self._semantic_draft
        rollback_failed = True
        try:
            await asyncio.to_thread(self._rollback_authoring)
            rollback_failed = False
        finally:
            if draft is not None and not draft.published:
                draft.close()
            if self._runtime is not None:
                try:
                    await self._close_runtime(raise_on_timeout=not rollback_failed)
                finally:
                    self._runtime = None
                    self._runtime_initialized = False

    async def _refresh_native_tools(self) -> None:
        """Rebind data/RAG tools when the effective scope changes between turns."""
        self.node_config["scoped_context"] = self.execution_scope.effective.model_dump(exclude_none=True)
        identity = (
            self.execution_scope.effective.model_dump_json(),
            json.dumps(self.agent_config.runtime_db_context(), sort_keys=True),
        )
        if identity != self._native_scope_identity:
            self._native_scope_identity = None
            self._native_tools = []
            self.tools = []
            if self._semantic_authoring_session is not None:
                self._rollback_authoring()
                self._semantic_authoring_session.semantic_plan_file_tool.retry_pending_outcome()
            await self._retire_database_tools()
            self._semantic_authoring_session = None
            self.semantic_plan_file_tool = None
            self.context_search_tools = None
            self.semantic_tools = None
            self.filesystem_func_tool = None
            self._tool_set = self.tool_set_class(self)
            self._native_tools = await self._tool_set.refresh(self.spec.tools)
            self._native_scope_identity = identity
        elif self._tool_set is not None:
            # The engine's tools follow the models of the project, which may have changed.
            self._native_tools = await self._tool_set.refresh(self.spec.tools)

    async def _retire_database_tools(self, *, authoring_session: SemanticAuthoringSession | None = None) -> None:
        semantic_db = getattr(authoring_session or self._semantic_authoring_session, "db_func_tool", None)
        tools = {tool for tool in (self.db_func_tool, semantic_db) if tool is not None}
        self.db_func_tool = None
        jobs = [DATABASE_CLEANUP.submit(tool.close) for tool in tools]
        await asyncio.gather(*(self._wait_for_database_release(job) for job in jobs))

    def _populate_tool_registry(self) -> None:
        # Every mounted tool has its own verified contract. Discovery of
        # unrelated tool groups must not assign a fallback permission family.
        registry = ToolRegistry()
        for tool in self.tools or []:
            if isinstance(tool, FunctionTool):
                registry.register_tools(tool_definition(tool).category, [tool])
        self.tool_registry = registry

    def _ensure_permission_hooks(self) -> None:
        super()._ensure_permission_hooks()
        if self.permission_hooks is not None:
            self.permission_hooks.sql_file_allowed = self.execution_scope.allows_file

    async def _authorize_host_tool(self, identity: str, arguments: dict[str, Any]) -> tuple[FunctionTool, ToolContext]:
        self._filter_permission_denied_tools()
        self._ensure_tool_transformers()
        tool = next((item for item in self.tools if tool_definition(item).tool_id == identity), None)
        if tool is None or identity not in {tool_definition(item).tool_id for item in self._native_tools}:
            raise PermissionError(f"Host tool {identity!r} is not in this agent's permitted native selection")
        self.execution_scope.require_tool_scope(identity, arguments)
        self._ensure_permission_hooks()
        context = ToolContext(
            context=None,
            tool_name=tool.name,
            tool_call_id=f"runtime_{uuid4().hex}",
            tool_arguments=json.dumps(arguments),
        )
        if self.permission_hooks:
            await self.permission_hooks.on_tool_start(context, None, tool)
        return tool, context

    async def _call_host_tool(self, identity: str, arguments: dict[str, Any]) -> Any:
        tool, context = await self._authorize_host_tool(identity, arguments)
        value = await tool.on_invoke_tool(context, context.tool_arguments)
        if isinstance(value, str):
            try:
                return json.loads(value)
            except ValueError:
                pass
        return value

    def _get_semantic_authoring_session(self) -> SemanticAuthoringSession:
        if not self._uses_semantic_authoring:
            raise PermissionError("Select semantic authoring tools before using this host capability")
        if self._semantic_authoring_session is None:
            draft = self._semantic_draft
            session = SemanticAuthoringSession(
                draft.config if draft is not None and not draft.published else self.agent_config,
                node_name=self.get_node_name(),
                path_allowed=self._allows_authoring_path,
                missing_target_guidance=self._target_selection_guidance,
                plugin_draft_state=self._plugin_draft_state,
                host_has_net_changes=self._has_net_semantic_changes,
            )
            # Plans are reviewed project artifacts, separate from business drafts.
            session.semantic_plan_file_tool = SemanticPlanFileTools(
                project_root=self.agent_config.project_root,
                path_allowed=self.execution_scope.allows_file,
                target_state=session.osi_target_state,
                chat_identity=lambda: (self.scope, self.session_subdir or self.session_id),
                resolve_target=lambda path, name: self._get_semantic_authoring_session().resolve_plan_target(
                    path, name
                ),
                model_path_allowed=self._allows_authoring_path,
                model_live_path=draft.live_path if draft is not None else None,
                pending_outcomes=self._pending_plan_outcomes,
            )
            self._semantic_authoring_session = session
            session.setup(
                filesystem_factory=self._make_semantic_filesystem,
                runtime_db_context=self._semantic_runtime_db_context,
                filesystem_root=str(self.execution_scope.root),
                database_config=self.agent_config,
                artifact_live_path=draft.live_path if draft is not None else None,
            )
        return self._semantic_authoring_session

    def _make_semantic_filesystem(self, **kwargs: Any) -> Any:
        session = self._semantic_authoring_session
        return super()._make_filesystem_tool(
            tool_cls=ScopedSemanticFilesystem,
            plan_files=session.semantic_plan_file_tool,
            reference_scope=(
                self.execution_scope
                if self._semantic_draft is not None and not self._semantic_draft.published
                else None
            ),
            execution_scope=(
                self._semantic_draft.filesystem_scope
                if self._semantic_draft is not None and not self._semantic_draft.published
                else self.execution_scope
            ),
            root_path=str(self._authoring_root()),
            strict=True,
            osi_target_state=session.osi_target_state,
            generation_evidence=session.generation_evidence,
            path_allowlist_provider=self._resolve_filesystem_allowlist,
            **kwargs,
        )

    def _authoring_root(self) -> Path:
        draft = self._semantic_draft
        return draft.root if draft is not None and not draft.published else self.execution_scope.root

    def _allows_authoring_path(self, path: Path) -> bool:
        draft = self._semantic_draft
        return self.execution_scope.allows_file(draft.live_path(path) if draft is not None else path)

    def _rollback_authoring(self) -> None:
        session = self._semantic_authoring_session
        draft = self._semantic_draft
        if session is None or (draft is not None and draft.kb_sync_pending):
            return
        if session._reconciled_sha256:
            self._record_plan_outcome(session, completed=True)
            return
        if draft is not None and draft.published:
            draft.rollback()
            state = session.osi_target_state
            if state.artifact_snapshot_path:
                original = state.artifact_snapshot_content if state.artifact_snapshot_existed else None
                state.record_artifact_rollback(original)
        else:
            session.rollback()
            if draft is None and session.osi_target_state.artifact_snapshot_path:
                return
        self._record_plan_outcome(session, completed=False)

    def _record_plan_outcome(self, session: SemanticAuthoringSession, *, completed: bool) -> None:
        try:
            session.semantic_plan_file_tool.record_outcome(completed=completed)
        except Exception as exc:
            logger.warning("Could not record semantic plan outcome: %s", exc)

    async def _begin_semantic_draft(self) -> dict[str, Any]:
        if self.definition.plugin is None:
            raise PermissionError("Isolated business drafts require an installed publisher runtime")
        if self._semantic_draft is not None or self._semantic_draft_creating:
            raise RuntimeError("A semantic draft is already active for this turn")
        current = self._semantic_authoring_session
        if current is not None and current.osi_target_state.selected is not None:
            raise RuntimeError("Begin the draft before selecting or modifying a semantic target")
        self._semantic_draft_creating = True
        try:
            await self._retire_database_tools()
            self._require_open_semantic_turn()
            self._semantic_authoring_session = None
            self._semantic_draft = await _create_semantic_draft(self.execution_scope)
        finally:
            self._semantic_draft_creating = False
        self._native_scope_identity = None
        await self._refresh_native_tools()
        self.tools = list(self._native_tools)
        self.permission_hooks = None
        self._tool_transformers_applied = False
        self._filter_permission_denied_tools()
        self._apply_semantic_plan_review()
        from datus.prompts.prompt_manager import get_prompt_manager
        from datus.utils.node_utils import build_datasource_prompt_context

        self._ensure_tool_transformers()
        context = build_datasource_prompt_context(self.agent_config)
        context.update(
            native_tools=", ".join(tool.name for tool in self.tools),
            mcp_tools=", ".join(f"{item.connection_ref}.{name}" for item in self.spec.mcp for name in item.tools)
            or "None",
            allow_conversational_response=self.execution_mode != "workflow",
            authoring_scope="full",
            semantic_model_dir=f"subject/semantic_models/{self.agent_config.current_datasource}",
            knowledge_base_dir="subject",
            kind_subdir=f"subject/semantic_models/{self.agent_config.current_datasource}",
            current_datasource=self.agent_config.current_datasource,
            has_ask_user_tool=any(tool.name == "ask_user" for tool in self.tools),
            has_semantic_delivery_tool=SEMANTIC_DELIVERY_TOOL in self._visible_tool_names(),
            semantic_delivery_required=self._semantic_delivery_selected(),
        )
        instructions = get_prompt_manager(agent_config=self.agent_config).render_template(
            "semantic_modeling_system",
            agent_config=self.agent_config,
            **context,
        )
        return {**self._semantic_draft.snapshot(), "instructions": instructions}

    async def _publish_semantic_draft(self, arguments: dict[str, Any]) -> dict[str, Any]:
        draft = self._semantic_draft
        if draft is None:
            raise RuntimeError("Begin an isolated draft before publishing a bundle")
        session = self._get_semantic_authoring_session()
        await session.semantic_plan_file_tool.finish_review_commits(close=False)
        self._require_open_semantic_turn()
        snapshot = session.snapshot()
        receipt = draft.publish(
            arguments.get("files", {}), snapshot["semantic_model_file"], arguments["expected_revision"]
        )
        old_path = session.osi_target_state.selected_path
        live_path = str(draft.live_path(old_path))
        state, evidence = session.osi_target_state, session.generation_evidence
        # All evidence refers to identical published bytes, never to a new model.
        evidence.rebase_artifact(old_path, live_path)
        state.selected["absolute_path"] = live_path
        state.artifact_snapshot_path = live_path
        original = draft.baseline.get(snapshot["semantic_model_file"])
        state.artifact_snapshot_content = original if original is not None else b""
        state.artifact_snapshot_existed = original is not None
        await self._retire_database_tools()
        new_session = SemanticAuthoringSession(
            self.agent_config,
            node_name=self.get_node_name(),
            target_state=state,
            generation_evidence=evidence,
            path_allowed=self._allows_authoring_path,
            missing_target_guidance=self._target_selection_guidance,
            plugin_draft_state=self._plugin_draft_state,
            host_has_net_changes=self._has_net_semantic_changes,
        )
        new_session.semantic_plan_file_tool = session.semantic_plan_file_tool
        self._semantic_authoring_session = new_session
        new_session.setup(
            filesystem_factory=self._make_semantic_filesystem,
            runtime_db_context=self._semantic_runtime_db_context,
            filesystem_root=str(self.execution_scope.root),
        )
        native_ids = {tool_definition(tool).tool_id for tool in self._native_tools}
        contributed = [tool for tool in self.tools if tool_definition(tool).tool_id not in native_ids]
        self._tool_set = self.tool_set_class(self)
        self._native_tools = self._tool_set.select(self.spec.tools)
        self.tools = [*self._native_tools, *contributed]
        self.permission_hooks = None
        self._tool_transformers_applied = False
        self._filter_permission_denied_tools()
        self._apply_semantic_plan_review()
        self._ensure_tool_transformers()
        return receipt

    def _tool_ids_allowed_by_profile(self, selected: list[str]) -> set[str]:
        manager = self.permission_manager
        if manager is None:
            return set(selected)
        allowed = {PermissionLevel.ALLOW}
        if self.execution_mode != "workflow":
            allowed.add(PermissionLevel.ASK)
        node_name = self.get_node_name()
        return {
            identity
            for identity in selected
            if manager.check_permission(*identity.split(".", 1), node_name=node_name) in allowed
        }

    def _target_selection_guidance(self) -> str:
        native_ids = {tool_definition(tool).tool_id for tool in self._native_tools}
        selected = [identity for tool in self.tools if (identity := tool_definition(tool).tool_id) in native_ids]
        return missing_semantic_target_guidance(self._tool_ids_allowed_by_profile(selected))

    async def _call_semantic_authoring(self, operation: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._runtime_closed or not self._uses_semantic_authoring:
            raise PermissionError("Semantic authoring is not available on this agent")
        write = operation in {"prepare_artifact", "reconcile_artifact", "complete", "publish"}
        if write or operation == "begin_draft":
            self._require_open_semantic_turn()
        native_ids = {tool_definition(tool).tool_id for tool in self._native_tools}
        selected = [tool_definition(tool).tool_id for tool in self.tools if tool_definition(tool).tool_id in native_ids]
        candidates = (
            [identity for identity in selected if identity in AUTHORING_MUTATION_TOOL_IDS]
            if write
            else [
                identity
                for identity in selected
                if identity.split(".", 1)[-1] in AUTHORING_TOOL_NAMES or identity == "semantic_tools.validate"
            ]
        )
        if not candidates:
            raise PermissionError(
                "Semantic authoring requires an explicitly selected permitted mutation tool"
                if write
                else "Semantic authoring requires an explicitly selected permitted semantic tool"
            )
        if operation == "begin_draft":
            await self._authorize_host_tool(candidates[0], {})
            return await self._begin_semantic_draft()
        session = self._get_semantic_authoring_session()
        if operation == "state":
            await self._authorize_host_tool(candidates[0], {})
            return {
                "selected": session.osi_target_state.selected is not None,
                "changed": session._target_was_mutated(),
                "net_changed": self._has_net_semantic_changes(),
                "pending_kb_reconcile": session.has_pending_kb_reconcile(),
                **session.delivery_state(),
            }
        selector = (arguments or {}).get("semantic_model_file", "") if operation == "snapshot" else ""
        path = (
            str(session.osi_target_tools.canonical_path(selector))
            if selector
            else session.osi_target_state.selected_path
        )
        if not path:
            raise RuntimeError(self._target_selection_guidance())
        if not self._allows_authoring_path(Path(path)):
            raise PermissionError("Semantic model is outside scoped_context.project_files")
        live_path = str(self._semantic_draft.live_path(path)) if self._semantic_draft is not None else path
        await self._authorize_host_tool(candidates[0], {"path": live_path})
        with self.execution_scope.activate():
            if write:
                self._require_open_semantic_turn()
            if operation == "inspect_bundle":
                if self._semantic_draft is None:
                    raise RuntimeError("Begin an isolated draft before inspecting a bundle")
                args = arguments or {}
                return self._semantic_draft.inspect(
                    args.get("files", {}),
                    args["mapping_file"],
                    args.get("inspection", "validate"),
                    args.get("arguments"),
                )
            if operation == "publish":
                return await self._publish_semantic_draft(arguments or {})
            if (
                operation == "reconcile_artifact"
                and self._semantic_draft is not None
                and not self._semantic_draft.published
            ):
                raise RuntimeError("Publish the validated bundle before KB reconciliation")
            try:
                value = session.snapshot(selector) if operation == "snapshot" else getattr(session, operation)()
            except Exception as exc:
                if operation == "reconcile_artifact" and self._semantic_draft is not None and session.kb_sync_attempted:
                    self._semantic_draft.kb_sync_pending = True
                    return {
                        "success": False,
                        "code": "kb_sync_failed",
                        "files_retained": True,
                        "error": str(exc),
                        "semantic_models": [session.osi_target_state.selected["semantic_model_file"]],
                    }
                raise
            if operation == "complete":
                if self._semantic_draft is not None:
                    self._semantic_draft_completed = True
                self._record_plan_outcome(session, completed=True)
            return value

    @asynccontextmanager
    async def _authoring_guard(self):
        if self._uses_semantic_authoring:
            from datus.agent.node.semantic_authoring import semantic_authoring_guard

            async with semantic_authoring_guard(
                self.agent_config, datasources=self.execution_scope.declared_datasources
            ):
                yield
        else:
            yield

    async def execute_stream(self, action_history_manager=None):
        async with self._authoring_guard():
            completed = False
            try:
                async with aclosing(super().execute_stream(action_history_manager)) as parent:
                    async for action in parent:
                        yield action
                completed = self.result is not None and self.result.success
            finally:
                session = self._semantic_authoring_session
                if session is not None:
                    try:
                        await session.semantic_plan_file_tool.finish_review_commits()
                    finally:
                        if not completed:
                            self._rollback_authoring()
                        elif self._semantic_draft is None or not self._semantic_draft.kb_sync_pending:
                            self._record_plan_outcome(session, completed=bool(session._reconciled_sha256))

    def _compose_hooks(self, extra: Any = None) -> Any:
        return _ScopeHooks(self, super()._compose_hooks(extra))

    def _build_template_context(self, ctx: StreamRunContext) -> dict[str, str]:
        delivery_mounted = self._semantic_delivery_selected() and SEMANTIC_DELIVERY_TOOL in self._visible_tool_names()
        return {
            "instructions": "\n\n".join(filter(None, [self.spec.instructions, self._publisher_instructions()])),
            "runtime_instructions": self._prepared.instructions,
            "runtime_context": json.dumps(self._prepared.context, ensure_ascii=False),
            "scoped_context": json.dumps(self._host.scoped_context, ensure_ascii=False),
            "output_format": "markdown" if delivery_mounted else self.spec.output.format,
            "output_instructions": self.spec.output.instructions,
        }

    def _has_net_semantic_changes(self) -> bool:
        session = self._semantic_authoring_session
        if session is None:
            return False
        if self._semantic_draft is not None:
            return not self._semantic_draft.published and self._semantic_draft.has_net_changes(
                session.osi_target_state.selected_path
            )
        return session.has_net_changes()

    def _plugin_draft_state(self) -> PluginDraftState | None:
        provider = getattr(self._runtime, "draft_state", None)
        return provider() if callable(provider) else None

    def _semantic_delivery_selected(self) -> bool:
        return any(tool_definition(tool).tool_id == SEMANTIC_DELIVERY_TOOL_ID for tool in self._native_tools)

    def _get_retry_policy(self):
        if self._semantic_delivery_selected() and SEMANTIC_DELIVERY_TOOL in self._visible_tool_names():
            return SemanticModelingResultRetryPolicy(self._needs_delivery_confirmation)
        return super()._get_retry_policy()

    def _needs_delivery_confirmation(self, ctx: StreamRunContext) -> bool:
        session = self._get_semantic_authoring_session()
        return session.delivery_submission is None and session.has_delivery_work()

    def _stream_stop_requested(self) -> bool:
        session = self._semantic_authoring_session
        return session is not None and session.repeat_limit_failure is not None

    def _build_success_result(self, ctx: StreamRunContext) -> ConfigurableNodeResult:
        content = ctx.response_content
        response = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        tokens_used = self._extract_total_tokens(ctx.get_run_actions())
        if self._semantic_turn_cancelled:
            error = self.semantic_plan_file_tool.cancel_error
            session = self._semantic_authoring_session
            if (
                not error
                and session is not None
                and session.osi_target_state.artifact_snapshot_path
                and not session._reconciled_sha256
            ):
                error = "Could not restore the semantic model snapshot after cancelling the plan."
            return ConfigurableNodeResult(
                success=error is None,
                response=SEMANTIC_PLAN_CANCELLED_OUTCOME if error is None else error,
                error=error,
                tokens_used=tokens_used,
            )
        if self._stream_stop_requested():
            outcome = self._get_semantic_authoring_session().repeat_failure_outcome(self.execution_mode)
            return ConfigurableNodeResult(**outcome, tokens_used=tokens_used)
        plan_path = self.semantic_plan_file_tool.saved_plan_path if self.semantic_plan_file_tool is not None else None
        # Use the native selection so filtering a denied tool cannot enable text delivery.
        if self._semantic_delivery_selected():
            session = self._get_semantic_authoring_session()
            delivery = session.delivery_submission
            if delivery is not None:
                if delivery["status"] == "generated" and not session.has_delivery_work():
                    raise RuntimeError(
                        "status='generated' requires semantic draft changes or pending KB reconciliation."
                    )
                # The submitted result supersedes any incomplete provider prose.
                ctx.last_successful_output = delivery
                return ConfigurableNodeResult(
                    success=delivery["status"] != "blocked",
                    error=delivery["output"] if delivery["status"] == "blocked" else None,
                    response=delivery["output"],
                    data=delivery,
                    tokens_used=tokens_used,
                    plan_path=plan_path,
                    status=delivery["status"],
                    blocker_code=delivery["blocker_code"],
                    skip_reason=delivery["skip_reason"],
                )
            if session.has_delivery_work():
                error = "Draft changes were not published."
            elif self.execution_mode == "workflow":
                error = "No valid semantic delivery was submitted for this turn."
            elif plan_path:
                response = response if response.strip() else "Saved the semantic model plan."
                error = None
            elif not response.strip():
                error = "The model returned an empty response."
            else:
                error = None
            if error:
                response = "\n\n".join(filter(None, [response, error]))
            return ConfigurableNodeResult(
                success=error is None, error=error, response=response, tokens_used=tokens_used, plan_path=plan_path
            )
        return ConfigurableNodeResult(
            success=True,
            response=response,
            data=json.loads(response) if self.spec.output.format == "json" else None,
            tokens_used=tokens_used,
            plan_path=plan_path,
        )

    async def _stream_post_build(
        self, ctx: StreamRunContext, result: ConfigurableNodeResult
    ) -> AsyncGenerator[ActionHistory, None]:
        if self._semantic_turn_cancelled or self._stream_stop_requested():
            return
        formal_delivery = self._semantic_delivery_selected()
        if formal_delivery and self._get_semantic_authoring_session().delivery_submission is None:
            # An opted-in runtime must never interpret unsubmitted prose as permission to publish.
            if getattr(result, "status", None) is not None:
                raise RuntimeError("The semantic delivery expired before finalization.")
            return
        finalize = getattr(self._runtime, "finalize", None)
        if finalize:
            updated = await _await_result(finalize(result.model_dump(mode="json"), deepcopy(self._turn_context)))
            if updated is not None:
                if not isinstance(updated, dict):
                    raise TypeError("finalize must return a result mapping or None")
                original = result.model_dump()
                if formal_delivery and original.get("status") == "blocked":
                    updated = {
                        **updated,
                        **{field: original[field] for field in ("success", "status", "error", "blocker_code")},
                    }
                merged = ConfigurableNodeResult.model_validate({**original, **updated})
                # Keep the same object the base stream serializes after this hook.
                result.__dict__.update(merged.__dict__)
                result.__pydantic_extra__ = merged.__pydantic_extra__
        if not result.success:
            return
        if self._semantic_draft is not None and self._semantic_draft.published:
            if not self._semantic_draft_completed:
                raise RuntimeError("Complete the published semantic bundle before returning success")
            return

        session = self._semantic_authoring_session
        if session is None:
            return
        state = session.osi_target_state
        kb_delivery = session.has_pending_kb_reconcile() and (
            getattr(result, "status", None) == "generated"
            or (
                not formal_delivery
                and self._runtime is None
                and is_generated_modeling_response(result.response, self.execution_mode)
            )
        )
        net_changes = session.has_delivery_work() if formal_delivery else self._has_net_semantic_changes()
        if not net_changes and not kb_delivery:
            if state.artifact_snapshot_path:
                # The edits already restored the baseline. Release the snapshot
                # and mutation markers without rewriting the file on close.
                original = state.artifact_snapshot_content if state.artifact_snapshot_existed else None
                state.record_artifact_rollback(original)
            return

        if self._runtime is None:
            await self._call_semantic_authoring("reconcile_artifact")
            completed = await self._call_semantic_authoring("complete")
            result.__pydantic_extra__ = {
                **(result.__pydantic_extra__ or {}),
                "semantic_models": [completed["semantic_model_file"]],
                "business_validation": completed["business_validation"],
            }
        elif state.artifact_snapshot_path or not session._reconciled_sha256:
            raise RuntimeError("Complete semantic authoring through the host before returning success")
        if False:  # pragma: no cover - async generator protocol
            yield

    async def _close_runtime(self, *, raise_on_timeout: bool = False) -> None:
        close = getattr(self._runtime, "close", None)
        if close:
            deadline = asyncio.timeout(_RUNTIME_CLOSE_TIMEOUT)
            try:
                async with deadline:
                    await _await_result(close())
            except TimeoutError:
                if not deadline.expired():
                    raise
                timed_out = True
            else:
                timed_out = deadline.expired()
            if timed_out:
                name = self.get_node_name()
                logger.warning("Plugin runtime close timed out for %s", name)
                if raise_on_timeout:
                    raise TimeoutError(f"Plugin runtime close timed out for {name}")

    async def aclose(self) -> None:
        try:
            if not self._runtime_closed:
                self._runtime_closed = True
                await self._close_runtime()
        finally:
            try:
                try:
                    if self._semantic_authoring_session is not None:
                        await self._semantic_authoring_session.semantic_plan_file_tool.finish_review_commits()
                finally:
                    self._rollback_authoring()
                    if self._semantic_authoring_session is not None:
                        self._semantic_authoring_session.semantic_plan_file_tool.retry_pending_outcome()
                    if self._semantic_draft is not None:
                        self._semantic_draft.close()
            finally:
                try:
                    await self._retire_database_tools()
                finally:
                    await super().aclose()
