# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Unified Dosi semantic-model and metric authoring node."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncGenerator
from contextlib import aclosing
from functools import partial
from typing import Any, Callable, Final, List, Literal, Optional, get_args

from datus.agent.node.agentic_node import AgenticNode
from datus.agent.node.retry_policy import NoRetryPolicy
from datus.agent.node.semantic_authoring_agentic_node import SemanticAuthoringAgenticNode
from datus.agent.node.stream_run_context import StreamRunContext
from datus.agent.semantic_authoring_session import SEMANTIC_DELIVERY_TOOL, SemanticBlockerCode
from datus.agent.semantic_checkpoint import SemanticCheckpoints
from datus.configuration.agent_config import AgentConfig
from datus.schemas.action_history import ActionHistory, ActionHistoryManager
from datus.schemas.semantic_agentic_node_models import SemanticModelingNodeResult, SemanticNodeInput
from datus.tools.func_tool.base import FuncToolResult
from datus.tools.func_tool.semantic_plan_file_tools import SEMANTIC_PLAN_CANCELLED_OUTCOME
from datus.tools.permission.permission_config import PermissionLevel
from datus.tools.registry.contracts import tool_contract, tool_definition
from datus.utils.async_utils import drain_to_thread
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.loggings import get_logger

logger = get_logger(__name__)

_SUPPORTED_SEMANTIC_MODELING_STATUSES: Final[frozenset[str]] = frozenset({"generated", "skipped", "blocked"})
_SUPPORTED_SEMANTIC_MODELING_BLOCKERS: Final = get_args(SemanticBlockerCode)
_BLOCKER_DIAGNOSTIC_KEY: Final = "semantic_modeling_blocker_diagnostic"
_SEMANTIC_MODELING_RESULT_RETRY_PROMPT: Final[str] = (
    "Review the current turn and its tool results. Return one JSON object with status, blocker_code, "
    "skip_reason, and output.\n"
    "Use status generated only when the requested authoring work is complete and validated. "
    "Use status skipped only with skip_reason no_semantic_change. Use status blocked only for unresolved "
    f"model target issues. Allowed blocker codes: {', '.join(_SUPPORTED_SEMANTIC_MODELING_BLOCKERS)}. "
    "Set unused blocker_code and skip_reason fields to null.\n"
    "You may use the available tools first if more work or verification is needed. "
    "For a compilation or tool validation error, use its diagnostic to repair and validate the affected objects. "
    "If the issue remains, describe the affected objects and the validation error in output. "
    "Do not invent a target blocker or claim the work succeeded."
)


def _parse_semantic_modeling_response(content: Any, execution_mode: str) -> dict:
    """Recognize only a complete, standalone modeling result."""
    payload = content
    if isinstance(content, str):
        if execution_mode == "workflow":
            # Batch callers historically accepted a fenced standalone object.
            fenced = re.fullmatch(r"```(?:json)?\s*\n(.*)\n```", content.strip(), re.DOTALL)
            if fenced:
                content = fenced.group(1)
        try:
            payload = json.loads(content)
        except ValueError:
            payload = None
    return payload if isinstance(payload, dict) else {}


def _outcome_validation_error(payload: dict) -> str | None:
    status = payload.get("status")
    blocker_code = payload.get("blocker_code")
    skip_reason = payload.get("skip_reason")
    if not isinstance(status, str) or status not in _SUPPORTED_SEMANTIC_MODELING_STATUSES:
        return "semantic_modeling must return a supported status."
    output = payload.get("output")
    if (
        payload.keys() - {"status", "blocker_code", "skip_reason", "output"}
        or not isinstance(output, str)
        or not output.strip()
    ):
        return "semantic_modeling requires a result envelope with a non-empty text output and supported fields."
    if status == "blocked" and blocker_code not in _SUPPORTED_SEMANTIC_MODELING_BLOCKERS:
        return "status='blocked' requires a supported semantic-model blocker_code."
    if blocker_code is not None and status != "blocked":
        return "blocker_code is only valid when status='blocked'."
    if status == "skipped" and skip_reason != "no_semantic_change":
        return "status='skipped' requires skip_reason='no_semantic_change'."
    if skip_reason is not None and status != "skipped":
        return "skip_reason is only valid when status='skipped'."
    return None


def is_generated_modeling_response(content: str, execution_mode: str) -> bool:
    payload = _parse_semantic_modeling_response(content, execution_mode)
    return payload.get("status") == "generated" and _outcome_validation_error(payload) is None


class SemanticModelingResultRetryPolicy(NoRetryPolicy):
    """Ask once in the current session for the model's delivery decision."""

    max_attempts: int = 2

    def __init__(self, needs_confirmation: Callable[[StreamRunContext], bool], *, delivery_available: bool = True):
        self.needs_confirmation = needs_confirmation
        self.delivery_available = delivery_available

    def reset(self, ctx: StreamRunContext) -> None:
        ctx.response_content = ""
        ctx.last_successful_output = None

    def should_retry(self, ctx: StreamRunContext) -> bool:
        return "turn_limit" not in ctx.extras and ctx.attempt < self.max_attempts and self.needs_confirmation(ctx)

    def next_prompt(self, ctx: StreamRunContext) -> str:
        if not self.delivery_available:
            return "Reply to the user in natural Markdown only."
        return (
            "Confirm the outcome of this turn. If the outcome is ready for formal delivery, call "
            "submit_semantic_delivery for the current draft. If you are intentionally deferring publication "
            "or need clarification, reply in natural Markdown with the reason or question."
        )


class _LegacySemanticModelingRetryPolicy(NoRetryPolicy):
    """Keep the text outcome contract for callers without the delivery tool."""

    max_attempts: int = 2

    def __init__(self, node: "SemanticModelingAgenticNode"):
        self.node = node

    def reset(self, ctx: StreamRunContext) -> None:
        ctx.response_content = ""
        ctx.last_successful_output = None

    def should_retry(self, ctx: StreamRunContext) -> bool:
        if "turn_limit" in ctx.extras or self.node.semantic_plan_file_tool.turn_cancelled:
            return False
        response_content = ctx.response_content
        payload = _parse_semantic_modeling_response(response_content, self.node.execution_mode)
        status = payload.get("status")
        blocker_code = payload.get("blocker_code")
        if self.node.execution_mode != "workflow":
            if isinstance(response_content, str) and not response_content.strip():
                return self.node._needs_blank_response_retry(ctx)
            if not self.node.authoring_session.has_net_changes() or status in ("blocked", "skipped"):
                return False
        if status == "blocked" and blocker_code not in _SUPPORTED_SEMANTIC_MODELING_BLOCKERS:
            diagnostic = ": ".join(
                part.strip() for part in (blocker_code, payload.get("output")) if isinstance(part, str) and part.strip()
            )
            if diagnostic:
                ctx.extras.setdefault(_BLOCKER_DIAGNOSTIC_KEY, diagnostic)
        return _outcome_validation_error(payload) is not None

    def next_prompt(self, ctx: StreamRunContext) -> str:
        if diagnostic := ctx.extras.get(_BLOCKER_DIAGNOSTIC_KEY):
            return f"{_SEMANTIC_MODELING_RESULT_RETRY_PROMPT}\n\nPrevious outcome diagnostic:\n{diagnostic}"
        return _SEMANTIC_MODELING_RESULT_RETRY_PROMPT


class SemanticModelingAgenticNode(SemanticAuthoringAgenticNode):
    """Author Dosi datasets, metrics, or both against one selected model."""

    defer_model_output = True
    NODE_NAME = "semantic_modeling"
    INCLUDE_OSI_CORE_SPEC = True
    result_class = SemanticModelingNodeResult

    def __init__(
        self,
        agent_config: AgentConfig,
        execution_mode: Literal["interactive", "workflow"] = "interactive",
        scope: Optional[str] = None,
        authoring_scope: Literal["datasets", "full"] = "full",
        is_subagent: bool = False,
        session_id: Optional[str] = None,
    ):
        if authoring_scope not in {"datasets", "full"}:
            raise DatusException(
                ErrorCode.COMMON_UNSUPPORTED,
                message_args={"your_value": authoring_scope, "field_name": "authoring_scope"},
            )
        self.authoring_scope = authoring_scope
        super().__init__(
            agent_config=agent_config,
            execution_mode=execution_mode,
            scope=scope,
            is_subagent=is_subagent,
            session_id=session_id,
        )

    def setup_tools(self):
        """Compose shared authoring capabilities and the node's interactive channel."""
        from datus.agent.semantic_authoring_session import SemanticAuthoringSession

        self.authoring_session = SemanticAuthoringSession(
            self.agent_config,
            node_name=self.NODE_NAME,
            authoring_scope=self.authoring_scope,
            target_state=self.osi_target_state,
            generation_evidence=self.generation_evidence,
            missing_target_guidance=self._target_selection_guidance,
            chat_identity=lambda: (self.scope, self.session_subdir or self.session_id),
        )
        self.authoring_session.setup(
            filesystem_factory=partial(
                self._make_filesystem_tool, plan_files=self.authoring_session.semantic_plan_file_tool
            ),
            runtime_db_context=self._semantic_runtime_db_context,
            filesystem_root=self._resolve_workspace_root(),
        )
        for name in (
            "osi_target_tools",
            "db_func_tool",
            "semantic_tools",
            "generation_tools",
            "filesystem_func_tool",
            "semantic_model_workspace",
            "semantic_model_editing_tools",
            "semantic_plan_file_tool",
            "semantic_verification_tools",
        ):
            setattr(self, name, getattr(self.authoring_session, name))
        self.tools = self.authoring_session.available_tools()
        if self.execution_mode == "interactive":
            self._setup_ask_user_tool()
        logger.info("Setup %s tools for %s: %s", len(self.tools), self.NODE_NAME, [tool.name for tool in self.tools])

    async def _before_stream(self, ctx: StreamRunContext) -> None:
        if self.osi_target_state.artifact_snapshot_path and not self.authoring_session._reconciled_sha256:
            try:
                self.authoring_session.rollback()
            finally:
                if self.osi_target_state.artifact_snapshot_path:
                    raise RuntimeError("Could not restore the semantic model snapshot before starting a new turn.")
        await super()._before_stream(ctx)
        self.checkpoints = SemanticCheckpoints(self.authoring_session, self.session_id, self.scope, self.session_subdir)
        self.authoring_session.allow_validation_resume = self._can_auto_restore_draft()
        self.authoring_session.resume_target = self.checkpoints.restore
        self._draft_notice = self.checkpoints.notice()

    def _can_auto_restore_draft(self) -> bool:
        """Read-only validation can restore a draft only when all scoped edits are preapproved."""
        manager = self.permission_manager
        if manager is None:
            return True
        tools = ["upsert_osi_datasets"]
        if self.authoring_scope != "datasets":
            tools.append("upsert_osi_metrics")
        return all(
            manager.check_permission("semantic_tools", tool, node_name=self.get_node_name()) == PermissionLevel.ALLOW
            for tool in tools
        )

    async def _stream_once(self, ctx: StreamRunContext) -> AsyncGenerator[ActionHistory, None]:
        try:
            async with aclosing(super()._stream_once(ctx)) as stream:
                async for action in stream:
                    yield action
        except DatusException as exc:
            if exc.code != ErrorCode.MODEL_MAX_TURNS_EXCEEDED:
                raise
        else:
            if (ctx.last_successful_output or {}).get("stop_reason") != "max_turns":
                return
        session = self.authoring_session
        if self.semantic_plan_file_tool.turn_cancelled or session.repeat_limit_failure:
            return
        if not self._delivery_denied() and session.delivery_submission is not None:
            ctx.last_successful_output = session.delivery_submission
            return
        ctx.extras["turn_limit"] = await drain_to_thread(self.checkpoints.interrupt)
        # This terminal message is host-authored, independent of partial provider output.
        ctx.last_successful_output = None

    async def cancel_semantic_authoring(self) -> None:
        self.authoring_session.discard_cancelled_delivery()
        await self.semantic_plan_file_tool.finish_review_commits()
        await asyncio.to_thread(self.authoring_session.rollback)
        if self.semantic_plan_file_tool.turn_cancelled and hasattr(self, "checkpoints"):
            self.checkpoints.clear(cancelled=True)

    async def execute_stream(
        self, action_history_manager: Optional[ActionHistoryManager] = None
    ) -> AsyncGenerator[ActionHistory, None]:
        try:
            async with aclosing(super().execute_stream(action_history_manager)) as parent:
                async for action in parent:
                    yield action
        finally:
            try:
                await self.semantic_plan_file_tool.finish_review_commits()
            finally:
                # A successful finalization has already recorded and cleared its proposal.
                self._record_plan_outcome(completed=False)

    def _record_plan_outcome(self, *, completed: bool) -> str | None:
        try:
            self.semantic_plan_file_tool.record_outcome(completed=completed)
        except Exception as exc:
            # Planning metadata is ancillary to the already validated model.
            logger.warning("Could not record semantic plan outcome: %s", exc)
            return str(exc)
        return None

    @tool_contract(access="read", direct_call=True, category="semantic_tools")
    def list_existing_osi_semantic_models(self) -> FuncToolResult:
        """Discover authorized OSI model files when the target is unknown."""
        return self.authoring_session.list_existing_osi_semantic_models()

    @tool_contract(access="restricted", direct_call=True, category="semantic_tools")
    def plan_osi_semantic_model_target(
        self,
        semantic_model_name: str = "",
        business_domain: str = "",
        fact_tables: Optional[List[str]] = None,
        dimension_tables: Optional[List[str]] = None,
    ) -> FuncToolResult:
        """Select a reused or new target for a legacy authoring workflow.

        Success selects the target for this run; continue authoring without calling bind.

        Args:
            semantic_model_name: Exact existing name to reuse/repair, or the new model name.
            business_domain: Business domain used to find a suitable existing model.
            fact_tables: Physical fact tables needed by the requested outputs.
            dimension_tables: Physical dimension tables needed by the requested outputs.
        """
        return self.authoring_session.plan_osi_semantic_model_target(
            semantic_model_name=semantic_model_name,
            business_domain=business_domain,
            fact_tables=fact_tables,
            dimension_tables=dimension_tables,
        )

    @tool_contract(access="write", direct_call=False, category="semantic_tools")
    def bind_osi_semantic_model_target(
        self,
        semantic_model_file: str = "",
        semantic_model_name: str = "",
    ) -> FuncToolResult:
        """Select an existing target for a legacy authoring workflow.

        Args:
            semantic_model_file: Exact existing model path. Supply this or semantic_model_name.
            semantic_model_name: Exact existing name; when both selectors are supplied they must agree.
        """
        return self.authoring_session.bind_osi_semantic_model_target(
            semantic_model_file=semantic_model_file, semantic_model_name=semantic_model_name
        )

    def _target_selection_guidance(self, *, for_mutation: bool = False) -> str:
        from datus.agent.semantic_authoring_session import missing_semantic_target_guidance

        tools = [tool for tool in self.tools if tool_definition(tool).category == "semantic_tools"]
        if self.permission_manager is not None:
            tools = self.permission_manager.filter_available_tools(tools, self.get_node_name(), "semantic_tools")
        return missing_semantic_target_guidance(
            {tool_definition(tool).tool_id for tool in tools}, for_mutation=for_mutation
        )

    def _build_enhanced_message(
        self,
        user_input: SemanticNodeInput,
        extra_enhanced_parts: Optional[List[str]] = None,
    ) -> str:
        """Pass explicit target hints to the model."""
        parts = list(extra_enhanced_parts or [])
        if notice := getattr(self, "_draft_notice", ""):
            parts.append(notice)
        if self.authoring_scope == "datasets":
            parts.append(
                "## Authoring Scope\n"
                "This run is datasets-only. Create or update datasets, fields, relationships, and model metadata "
                "as needed. Do not create, update, or delete metrics. Existing metric definitions must remain "
                "semantically unchanged."
            )
        else:
            parts.append(
                "## Authoring Scope\n"
                "This run has full scope. Create or update datasets, fields, relationships, model metadata, and "
                "metrics as required by the request."
            )
        parts.append(self._target_selection_guidance(for_mutation=True))
        semantic_model_name = str(getattr(user_input, "semantic_model_name", "") or "").strip()
        semantic_model_file = str(getattr(user_input, "semantic_model_file", "") or "").strip()
        if semantic_model_name or semantic_model_file:
            hints = ["## Semantic Model Selection Hint for This Turn"]
            if semantic_model_file:
                hints.append(f"- Requested semantic model file: `{semantic_model_file}`")
            if semantic_model_name:
                hints.append(f"- Requested semantic model name: `{semantic_model_name}`")
            hints.append("Use the exact existing file path, or discover the path if only a model name is known.")
            parts.append("\n".join(hints))
        return AgenticNode._build_enhanced_message(self, user_input, parts)

    def _system_prompt_snapshot_meta(self, prompt_version: Optional[str]) -> dict[str, str]:
        meta = super()._system_prompt_snapshot_meta(prompt_version)
        meta["authoring_scope"] = self.authoring_scope
        return meta

    def _prepare_template_context(self, user_input: SemanticNodeInput) -> dict:
        context = super()._prepare_template_context(user_input)
        context["allow_conversational_response"] = self.execution_mode != "workflow"
        context["authoring_scope"] = self.authoring_scope
        delivery_denied = self._delivery_denied()
        context["has_semantic_delivery_tool"] = (
            SEMANTIC_DELIVERY_TOOL in self._visible_tool_names() and not delivery_denied
        )
        context["semantic_delivery_required"] = delivery_denied
        return context

    def _get_retry_policy(self) -> NoRetryPolicy:
        if self._delivery_denied():
            if self.execution_mode == "workflow":
                return NoRetryPolicy()
            return SemanticModelingResultRetryPolicy(self._needs_blank_response_retry, delivery_available=False)
        if SEMANTIC_DELIVERY_TOOL not in self._visible_tool_names():
            return _LegacySemanticModelingRetryPolicy(self)
        return SemanticModelingResultRetryPolicy(self._needs_delivery_confirmation)

    def _delivery_denied(self) -> bool:
        manager = self.permission_manager
        return (
            manager is not None
            and manager.check_permission("semantic_tools", SEMANTIC_DELIVERY_TOOL, node_name=self.get_node_name())
            == PermissionLevel.DENY
        )

    def _needs_blank_response_retry(self, ctx: StreamRunContext) -> bool:
        return (
            not self.semantic_plan_file_tool.turn_cancelled
            and isinstance(ctx.response_content, str)
            and not ctx.response_content.strip()
            and (self.semantic_plan_file_tool.saved_plan_path is None or self.authoring_session.has_delivery_work())
        )

    def _needs_delivery_confirmation(self, ctx: StreamRunContext) -> bool:
        session = self.authoring_session
        return (
            not self.semantic_plan_file_tool.turn_cancelled
            and session.delivery_submission is None
            and (
                self.execution_mode == "workflow"
                or session.has_net_changes()
                or session.has_pending_kb_reconcile()
                or self._needs_blank_response_retry(ctx)
            )
        )

    def _stream_stop_requested(self) -> bool:
        return self.authoring_session.repeat_limit_failure is not None

    def _build_success_result(self, ctx: StreamRunContext) -> SemanticModelingNodeResult:
        """Validate and reconcile the selected artifact after the LLM tool stream."""
        if self.semantic_plan_file_tool.turn_cancelled:
            if hasattr(self, "checkpoints"):
                self.checkpoints.clear(cancelled=True)
            error = self.semantic_plan_file_tool.cancel_error
            if not error and self.osi_target_state.artifact_snapshot_path:
                error = "Could not restore the semantic model snapshot after cancelling the plan."
            return SemanticModelingNodeResult(
                success=error is None,
                response=SEMANTIC_PLAN_CANCELLED_OUTCOME if error is None else error,
                error=error,
                tokens_used=self._extract_total_tokens(ctx.get_run_actions()),
            )
        if outcome := self.authoring_session.repeat_failure_outcome(self.execution_mode):
            return SemanticModelingNodeResult(**outcome, tokens_used=self._extract_total_tokens(ctx.get_run_actions()))
        if "turn_limit" in ctx.extras:
            message, resumable = ctx.extras["turn_limit"]
            return SemanticModelingNodeResult(
                success=False,
                response=message,
                error=message,
                resumable=resumable,
                tokens_used=self._extract_total_tokens(ctx.get_run_actions()),
            )
        response_content = ctx.response_content
        if isinstance(response_content, str) and not response_content.strip():
            response_content = ""

        delivery_denied = self._delivery_denied()
        delivery_contract = delivery_denied or SEMANTIC_DELIVERY_TOOL in self._visible_tool_names()
        submission = None if delivery_denied else self.authoring_session.delivery_submission
        if submission is not None:
            # The validated submission supplies the answer independently of any
            # trailing provider text, which may have hit a turn or token limit.
            ctx.last_successful_output = submission
            payload = submission
        elif delivery_contract:
            payload = {}
        else:
            payload = _parse_semantic_modeling_response(response_content, self.execution_mode)
        status = payload.get("status")
        interactive = self.execution_mode != "workflow"
        invalid = None if submission is not None else _outcome_validation_error(payload)
        tokens_used = self._extract_total_tokens(ctx.get_run_actions()) if interactive else 0
        net_changes = self.authoring_session.has_net_changes()
        changed = net_changes if interactive else self.authoring_session.has_delivery_work()
        delivery_target = self.osi_target_state.selected is not None and (
            net_changes or self.authoring_session.has_pending_kb_reconcile()
        )
        plan_path = self.semantic_plan_file_tool.saved_plan_path
        if interactive and plan_path and not response_content and not self.authoring_session.has_delivery_work():
            response_content = "Saved the semantic model plan."
        if (
            submission is None
            and interactive
            and response_content
            and ((not changed and invalid) or (status == "generated" and not delivery_target))
        ):
            return SemanticModelingNodeResult(
                success=True,
                response=response_content if isinstance(response_content, str) else json.dumps(response_content),
                tokens_used=tokens_used,
                semantic_models=[],
                plan_path=plan_path,
            )
        if interactive and changed and (invalid or status != "generated"):
            progress = payload.get("output") or response_content or "No final response was received."
            error = f"Semantic model changes were not published. {progress}"
            return SemanticModelingNodeResult(success=False, response=error, error=error, tokens_used=tokens_used)
        if invalid and delivery_contract:
            error = "No valid semantic delivery was submitted for this turn."
            return SemanticModelingNodeResult(
                success=False,
                response=response_content if isinstance(response_content, str) and response_content else error,
                error=error,
                tokens_used=tokens_used,
            )
        if invalid:
            if diagnostic := ctx.extras.get(_BLOCKER_DIAGNOSTIC_KEY):
                raise DatusException(ErrorCode.COMMON_VALIDATION_FAILED, message=diagnostic)
            raise RuntimeError(invalid)

        response_content = payload["output"]
        self._enforce_authoring_scope()

        semantic_model_files: List[str] = []
        if status == "blocked":
            if changed:
                raise RuntimeError("semantic_modeling cannot return status='blocked' after changing the target.")
        elif status == "skipped":
            if changed:
                raise RuntimeError("semantic_modeling cannot return status='skipped' after changing the target.")
        else:
            if not delivery_target:
                raise RuntimeError(
                    "status='generated' requires a changed semantic target or pending KB reconciliation."
                )
            finalized = self._finalize_selected_osi_artifact()
            if hasattr(self, "checkpoints"):
                self.checkpoints.clear()
            if not self.osi_target_state.artifact_deleted:
                semantic_model_files = [finalized]
            if plan_error := self._record_plan_outcome(completed=True):
                response_content += (
                    f"\n\nThe model was saved, but its plan outcome could not be recorded: {plan_error}."
                )

        return SemanticModelingNodeResult(
            success=status != "blocked",
            error=response_content if status == "blocked" else None,
            response=response_content,
            semantic_models=semantic_model_files,
            plan_path=plan_path,
            tokens_used=int(tokens_used),
            status=status,
            blocker_code=payload.get("blocker_code"),
            skip_reason=payload.get("skip_reason"),
            business_validation=[]
            if self.osi_target_state.artifact_deleted
            else self.generation_evidence.business_verification_summary(self.osi_target_state.selected_path or ""),
        )

    def _target_was_mutated(self) -> bool:
        return self.authoring_session._target_was_mutated()

    def _enforce_authoring_scope(self) -> None:
        """Reject and roll back metric mutations made during a datasets-only run."""
        return self.authoring_session._enforce_authoring_scope()

    def _selected_osi_artifact(self) -> tuple[str, str, str]:
        return self.authoring_session._selected_osi_artifact()

    def _finalize_selected_osi_artifact(self) -> str:
        """Validate and reconcile with the same host-owned session used by plugins."""
        self.authoring_session.semantic_tools = self.semantic_tools
        return self.authoring_session.finalize()
