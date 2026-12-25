"""Web-only plan review; the server owns both the proposal and its mutation."""

import asyncio
from dataclasses import dataclass, field
from typing import Any

from agents import FunctionTool

from datus.schemas.action_history import TOOL_PREVIEW_ACTION_TYPE, ActionHistory, ActionRole, ActionStatus
from datus.tools.func_tool.base import FuncToolResult, parse_tool_args
from datus.tools.func_tool.semantic_plan_file_tools import SEMANTIC_PLAN_CANCELLED
from datus.tools.proxy.tool_result_channel import DEFAULT_RESULT_TIMEOUT, ToolResultChannel
from datus.tools.registry.contracts import clone_registered_tool

PLAN_WRITER = "write_semantic_model_plan_file"


@dataclass
class SemanticPlanReviewContext:
    channel: ToolResultChannel
    proxied_tool_names: set[str]
    previews: dict[str, dict[str, Any]] = field(default_factory=dict)
    previous_proposals: dict[str, str] = field(default_factory=dict)
    decisions: dict[str, dict[str, Any]] = field(default_factory=dict)


def _cancel_cleanup_failure(error: str) -> dict[str, Any]:
    return FuncToolResult(
        success=0,
        error=error,
        result={
            "review_status": "cancelled",
            "cleanup_failed": True,
            "next_action": "Cancellation cleanup failed. Inform the user and do not write further edits.",
        },
    ).model_dump()


def apply_semantic_plan_review(node: Any, *, context: SemanticPlanReviewContext | None = None) -> None:
    """Use the existing tool-result channel for Accept/Cancel, never for content.

    Called only by the web chat adapter in normal mode. CLI, VS Code and
    auto/dangerous executions retain their ordinary tool/permission path.
    """
    # Even a parent without a writer must expose its delegated reviews through
    # the parent session's HTTP routes and SSE converter. Descendants inherit
    # this context, including through intermediate nodes without a writer.
    if context is None:
        context = SemanticPlanReviewContext(node.tool_channel, node.proxied_tool_names)
    node.semantic_plan_review_context = context
    previews = context.previews
    node.tool_review_previews = previews

    writer = getattr(node, "semantic_plan_file_tool", None)
    if writer is None:
        return

    async def invoke(tool_ctx, args_str):
        if cancel_error := writer.cancel_error:
            return _cancel_cleanup_failure(cancel_error)

        args, _, error = parse_tool_args(args_str, tool_name=PLAN_WRITER)
        required = {"model_name", "plan_json"}
        if error or not required <= args.keys() or args.keys() - required - {"semantic_model_file"}:
            return FuncToolResult(
                success=0, error=error or "Expected model_name and plan_json, with optional semantic_model_file"
            ).model_dump()

        prepared = await asyncio.to_thread(writer.prepare, **args)
        if isinstance(prepared, FuncToolResult):
            return prepared.model_dump()

        call_id = tool_ctx.tool_call_id
        preview = prepared.preview()
        previous = context.previous_proposals.get(prepared.path)
        if previous is not None:
            preview["previousText"] = previous
        context.previous_proposals[prepared.path] = prepared.new_text
        previews[call_id] = preview
        try:
            node.action_bus.put(
                ActionHistory(
                    action_id=call_id,
                    action_type=TOOL_PREVIEW_ACTION_TYPE,
                    role=ActionRole.TOOL,
                    status=ActionStatus.PROCESSING,
                    input={"function_name": PLAN_WRITER, "arguments": args},
                    output={"preview": preview},
                )
            )
            try:
                decision = await context.channel.wait_for(call_id, timeout=DEFAULT_RESULT_TIMEOUT)
            except (TimeoutError, RuntimeError):
                return FuncToolResult(
                    success=0,
                    error="Plan review expired or was stopped; no plan was written.",
                    result={"review_status": "expired"},
                ).model_dump()
            review = decision.get("result") if isinstance(decision, dict) else None
            status = review.get("review_status") if isinstance(review, dict) else None
            if status == "cancelled" and decision.get("success") == 0:
                if not writer.turn_cancelled:
                    writer.cancel_turn()
                    discard = getattr(node, "cancel_semantic_authoring", None)
                    if discard is not None:
                        try:
                            await discard()
                        except Exception as exc:
                            writer.record_cancel_error(f"Cancellation cleanup failed: {str(exc) or type(exc).__name__}")
                if cancel_error := writer.cancel_error:
                    return _cancel_cleanup_failure(cancel_error)
                return FuncToolResult(
                    result={
                        "review_status": "cancelled",
                        "next_action": (
                            f"{SEMANTIC_PLAN_CANCELLED} Do not call any more tools, including submit_semantic_delivery. "
                            "Acknowledge the cancellation in plain text and finish."
                        ),
                    }
                ).model_dump()
            if status == "changes_requested" and decision.get("success") == 0:
                feedback = review.get("feedback")
                if not isinstance(feedback, str) or not feedback.strip() or len(feedback) > 4000:
                    return FuncToolResult(
                        success=0, error="Review feedback must contain 1-4000 characters"
                    ).model_dump()
                return FuncToolResult(
                    result={
                        "review_status": "changes_requested",
                        "feedback": feedback.strip(),
                        "next_action": "Revise the plan to address this feedback and submit it with this tool for review. Do not author the model before the revised plan is accepted.",
                    }
                ).model_dump()
            if status not in (None, "accepted") or not isinstance(decision, dict) or decision.get("success") != 1:
                return FuncToolResult(
                    success=0,
                    error="User cancelled the plan proposal. Do not author the model or retry unchanged. Wait for feedback, then submit a revised plan with this tool.",
                ).model_dump()

            result = await writer.commit_review(prepared)
            if result.success:
                result.result["review_status"] = "accepted"
            return result.model_dump()
        finally:
            previews.pop(call_id, None)

    for index, tool in enumerate(node.tools):
        if isinstance(tool, FunctionTool) and tool.name == PLAN_WRITER:
            node.tools[index] = clone_registered_tool(
                tool,
                on_invoke_tool=invoke,
            )
            # Mark the SSE call for web review; PermissionHooks still checks
            # server-side plan writes. Mutate the shared set rather than replace it.
            node.proxied_tool_names.add(PLAN_WRITER)
            context.proxied_tool_names.add(PLAN_WRITER)
            break
