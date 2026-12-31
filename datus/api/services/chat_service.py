"""
Stateless chat service — thin proxy over ChatTaskManager.

Each request assembles configuration and delegates to ChatTaskManager
for the actual agentic loop execution. Session management methods
read from disk each time (no in-memory state).
"""

import asyncio
import json
import os
import sqlite3
import uuid
from collections import Counter
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional

from datus.agent.node.chat_agentic_node import ChatAgenticNode
from datus.api.models.base_models import Result
from datus.api.models.cli_models import (
    AtContextData,
    ChatHistoryData,
    ChatSessionData,
    ChatSessionItemInfo,
    CompactSessionData,
    CompactSessionInput,
    IMessageContent,
    RenameSessionInput,
    SSEErrorData,
    SSEEvent,
    SSEMessagePayload,
    StreamChatInput,
)
from datus.api.services.action_sse_converter import (
    _STRUCTURED_RESPONSE_NODES,
    action_to_sse_event,
    answered_ask_user_to_sse_event,
)
from datus.api.services.chat_extensions import ChatToolBinder
from datus.api.services.chat_task_manager import (
    TurnEndCallback,
    _is_visible_assistant_response,
    _remember_assistant_message,
    _should_include_final_response,
    _should_skip_duplicate_assistant_message,
)
from datus.api.services.session_title_service import opening_question
from datus.api.services.turn_stats import resolve_subagent
from datus.configuration.agent_config import AgentConfig
from datus.models.history_archive import TASK_CHILD_UNAVAILABLE, HistoryArchiveReadError, task_child_session_id
from datus.models.session_manager import (
    SESSION_DISPLAY_NAME_KEY,
    SessionManager,
    extract_agent_from_session_id,
)
from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus
from datus.utils.artifact_output import session_user_scope
from datus.utils.async_utils import drain_cleanup
from datus.utils.config_utils import coerce_positive_int
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.loggings import get_logger
from datus.utils.message_utils import merge_assistant_response
from datus.utils.session_read_timing import read_stage
from datus.utils.time_utils import now_utc_iso

logger = get_logger(__name__)

# Session-list pagination bounds. Overridable via the ``api`` section of
# agent.yml (``api.default_session_page_size`` / ``api.max_session_page_size``),
# mirroring ``api.max_prefetch_tables``. Both are finite so that the default
# request path — clients that omit ``limit`` entirely — stays bounded.
_DEFAULT_SESSION_PAGE_SIZE = 50
_DEFAULT_MAX_SESSION_PAGE_SIZE = 200


def _is_ask_user_call(action: ActionHistory) -> bool:
    input_data = action.input if isinstance(action.input, dict) else {}
    return (
        action.role == ActionRole.TOOL
        and action.status == ActionStatus.PROCESSING
        and input_data.get("function_name") == "ask_user"
    )


def _is_task_result(action: ActionHistory) -> bool:
    input_data = action.input if isinstance(action.input, dict) else {}
    return (
        action.role == ActionRole.TOOL
        and action.status != ActionStatus.PROCESSING
        and input_data.get("function_name") == "task"
    )


def _is_safe_session_id(session_id: str) -> bool:
    try:
        SessionManager._validate_session_id(session_id)
    except ValueError:
        return False
    # The validator allows dots; ``..`` as a directory name would leave the user's scope.
    return ".." not in session_id


def _load_subagent_runs(
    session_dir: str, sub_session_id: str, *, skip: int = 0, count: Optional[int] = None
) -> List[List[ActionHistory]]:
    """A subagent session's stored actions, one list per prompt it received."""
    # SessionManager() creates its directory, so check for the file before building one.
    if not os.path.isfile(os.path.join(session_dir, f"{sub_session_id}.db")):
        return []
    try:
        manager = SessionManager(session_dir=session_dir)
        bounds = {}
        if count is not None:
            from datus.api.services.history_pagination import subagent_run_window

            window = subagent_run_window(manager, sub_session_id, skip, count)
            if window is None:
                return []
            bounds = {"min_id": window[0], "max_id": window[1]}
        raw_messages = manager.get_session_messages(sub_session_id, include_archive=True, **bounds)
    except HistoryArchiveReadError:
        raise
    except Exception as e:
        logger.warning(f"Failed to read subagent session {sub_session_id} for history: {e}")
        return []

    # The prompt itself is already on the task card.
    runs: List[List[ActionHistory]] = []
    for msg in raw_messages:
        if msg.get("role") == "user":
            runs.append([])
        elif msg.get("role") == "assistant":
            if not runs:
                runs.append([])
            runs[-1].extend(msg.get("actions") or [])
    return runs


def _subagent_run_actions(
    session_dir: str,
    call_id: str,
    sub_session_id: str | None,
    runs_cache: Dict[str, List[List[ActionHistory]]],
    agent_config: Any = None,
    node_responses: Optional[Dict[str, dict]] = None,
) -> List[ActionHistory]:
    """The steps one ``task`` call's subagent ran, stamped as depth-1 children of the call.

    ``session_dir`` is where ``SubAgentTaskTool`` nests subagent sessions for this main
    session, inside the user's scope. A resumed session holds several runs, and each
    ``task`` result takes the next one; ``runs_cache`` reads each session once per request.
    """
    if not sub_session_id:
        return []
    if sub_session_id not in runs_cache:
        runs_cache[sub_session_id] = _load_subagent_runs(session_dir, sub_session_id)
    runs = runs_cache[sub_session_id]
    if not runs:
        return []

    actions = runs.pop(0)
    response_context = _history_response_context(agent_config, sub_session_id, SessionManager(session_dir=session_dir))
    for action in actions:
        action.depth = max(action.depth, 1)
        action.parent_action_id = action.parent_action_id or call_id
        if action.role == ActionRole.ASSISTANT and response_context:
            action.input = {**response_context, **(action.input if isinstance(action.input, dict) else {})}
    saved = (node_responses or {}).get(call_id)
    saved_text = saved.get("raw_output") if saved else None
    if saved and isinstance(saved_text, str):
        saved_text = saved_text.strip()
        for action in reversed(actions):
            output = action.output if isinstance(action.output, dict) else {}
            raw_output = output.get("raw_output")
            data = action.input if isinstance(action.input, dict) else {}
            blocks = data.get("_response_text_blocks")
            if not isinstance(blocks, list):
                blocks = [raw_output] if isinstance(raw_output, str) else []
            content = merge_assistant_response(blocks, saved_text, saved["content"])
            if content is not None:
                action.input = {
                    **data,
                    "_node_class": saved["node_class"],
                    "_response_content": saved["content"] if saved.get("deferred") else content,
                }
                break
    return actions


@lru_cache(maxsize=1)
def _builtin_chat_prompt_signatures() -> tuple[tuple[str, str, str], ...]:
    """Static prefixes and output contracts of shipped historical chat templates."""
    signatures = []
    for version, marker in (
        ("0.9", "## Output Format\n"),
        ("1.1", "Output format: Return a JSON object"),
        ("1.2", "Output format: Respond directly in markdown"),
        ("1.3", "Output format: Respond directly in markdown"),
    ):
        try:
            template = (
                files("datus.prompts")
                .joinpath("prompt_templates", f"chat_system_{version}.j2")
                .read_text(encoding="utf-8")
            )
            prefix = template.split("{", 1)[0].rstrip()
            contract = template[template.index(marker) :].strip()
        except (OSError, ValueError):
            continue
        signatures.append((prefix, contract, version))
    return tuple(sorted(signatures, key=lambda item: len(item[0]), reverse=True))


def _history_response_context(agent_config: Any, session_id: str, manager: SessionManager) -> Dict[str, Any]:
    """Recover host-owned node and prompt identity for SDK history rows."""
    snapshot = manager.load_system_prompt_snapshot(session_id) or {}
    name = snapshot.get("node_name") or extract_agent_from_session_id(session_id)
    node_class = name
    if name != "chat" and name not in _STRUCTURED_RESPONSE_NODES:
        nodes = getattr(agent_config, "agentic_nodes", None) or {}
        node_class = resolve_subagent(agent_config, name)[0] if name in nodes else None
    if not node_class:
        return {}
    context = {"_node_class": node_class}
    if node_class == "chat":
        template_name = snapshot.get("system_prompt_template")
        version = snapshot.get("prompt_version")
        prompt = snapshot.get("prompt")
        if template_name in (None, "chat_system") and isinstance(prompt, str):
            # Older snapshots recorded the agent version even when the node
            # rendered another version. Recover from immutable saved bytes,
            # never from current configuration or the model's JSON fields.
            for prefix, contract, historical_version in _builtin_chat_prompt_signatures():
                if prompt.startswith(prefix):
                    if contract in prompt:
                        template_name, version = "chat_system", historical_version
                    break
        context.update(
            _system_prompt_template=template_name,
            _prompt_version=version,
        )
    return context


def _actions_to_payloads(
    messages: List[ActionHistory],
    event_id: int,
    expand_subagent: Optional[Callable[[str, ActionHistory], List[ActionHistory]]] = None,
    id_prefix: Optional[str] = None,
    response_context: Optional[dict] = None,
) -> tuple[List[SSEMessagePayload], int]:
    """Convert one stored assistant group into history payloads.

    ``expand_subagent`` returns the steps a ``task`` call's subagent ran; they go
    out flat, right before the task result, in the order the live stream sends them.
    """
    sse_messages: List[SSEMessagePayload] = []
    assistant_response_seen = False
    tool_result_seen = False
    # Maps fingerprint -> owning message_id; the helpers below
    # need the owner to tell a legitimate UPDATE from a repeat.
    seen_assistant_message_fingerprints: dict[str, str] = {}
    tool_results = {
        a.action_id.removeprefix("complete_"): a
        for a in messages
        if a.role == ActionRole.TOOL and a.status != ActionStatus.PROCESSING
    }
    replayed_ask_user_ids: set[str] = set()
    for action_index, action in enumerate(messages):
        if isinstance(action.input, dict) and action.input.get("_response_content") == []:
            continue
        if action.role == ActionRole.ASSISTANT and response_context:
            data = action.input if isinstance(action.input, dict) else {}
            action = action.model_copy(update={"input": {**response_context, **data}})
        if action.role == ActionRole.TOOL and action.status != ActionStatus.PROCESSING:
            if action.action_id.removeprefix("complete_") in replayed_ask_user_ids:
                # Folded into the card, but it still counts as a tool result.
                tool_result_seen = True
                continue
        if expand_subagent and _is_task_result(action):
            call_id = action.action_id.removeprefix("complete_")
            sub_payloads, event_id = _actions_to_payloads(
                expand_subagent(call_id, action),
                event_id,
                id_prefix=f"{id_prefix}:{call_id}" if id_prefix else None,
            )
            sse_messages.extend(sub_payloads)
        sse_event = None
        message_id = (
            str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL, f"{id_prefix}:{action_index}:{action.action_id}:{action.role}:{action.status}"
                )
            )
            if id_prefix
            else str(uuid.uuid4())
        )
        if _is_ask_user_call(action) and action.action_id in tool_results:
            sse_event = answered_ask_user_to_sse_event(action, tool_results[action.action_id], event_id, message_id)
            if sse_event:
                replayed_ask_user_ids.add(action.action_id)
        if sse_event is None:
            include_final_response = _should_include_final_response(action, assistant_response_seen)
            sse_event = action_to_sse_event(
                action,
                event_id,
                message_id,
                include_user_message=True,
                include_final_response=include_final_response,
            )
        if sse_event:
            if _should_skip_duplicate_assistant_message(
                action,
                sse_event,
                seen_assistant_message_fingerprints,
            ):
                continue
            sse_messages.append(sse_event.data.payload)
            event_id += 1
            _remember_assistant_message(sse_event, seen_assistant_message_fingerprints)
            if _is_visible_assistant_response(action, sse_event, tool_result_seen=tool_result_seen):
                assistant_response_seen = True
            if action.role == ActionRole.TOOL and action.status != ActionStatus.PROCESSING:
                tool_result_seen = True
    return sse_messages, event_id


class ChatService:
    """Thin service that delegates chat execution to ChatTaskManager.

    Owned by DatusService. Session management methods read from disk.
    """

    def __init__(self, agent_config: AgentConfig, task_manager=None, project_id: Optional[str] = None) -> None:
        self.agent_config = agent_config
        self._task_manager = task_manager

        # Session directory: {home}/sessions — must match agent's path_manager.sessions_dir
        self._session_dir = self.agent_config.session_dir

    # ------------------------------------------------------------------
    # Streaming chat (thin proxy)
    # ------------------------------------------------------------------

    async def stream_chat(
        self,
        request: StreamChatInput,
        sub_agent_id: Optional[str] = None,
        user_id: Optional[str] = None,
        policy_context: Optional[Dict[str, Any]] = None,
        stats_context: Optional[Dict[str, Any]] = None,
        on_turn_end: Optional[TurnEndCallback] = None,
        *,
        tool_binder: ChatToolBinder | None = None,
    ) -> AsyncGenerator[SSEEvent, None]:
        """Start a background chat task and yield SSE events."""
        task_manager = self._task_manager
        try:
            task = await task_manager.start_chat(
                self.agent_config,
                request,
                sub_agent_id=sub_agent_id,
                user_id=user_id,
                policy_context=policy_context,
                stats_context=stats_context,
                on_turn_end=on_turn_end,
                title_question=opening_question(request),
                **({"tool_binder": tool_binder} if tool_binder is not None else {}),
            )
        except (ValueError, DatusException) as e:
            error_code = e.code.name if isinstance(e, DatusException) else ErrorCode.COMMON_VALIDATION_FAILED.name
            yield SSEEvent(
                id=1,
                event="error",
                data=SSEErrorData(error=str(e), error_type=error_code, session_id=request.session_id),
                timestamp=now_utc_iso(),
            )
            return
        async for event in task_manager.consume_events(task):
            yield event

    # ------------------------------------------------------------------
    # Session management (stateless — reads from disk each time)
    # ------------------------------------------------------------------

    def session_exists(self, session_id: str, user_id: Optional[str] = None) -> bool:
        """Check if a session exists on disk."""
        session_mgr = SessionManager(
            session_dir=self._session_dir, scope=session_user_scope(self.agent_config, user_id)
        )
        return session_mgr.session_exists(session_id)

    def list_sessions(
        self,
        user_id: Optional[str] = None,
        subagent_id: Optional[str] = None,
        offset: int = 0,
        limit: Optional[int] = None,
    ) -> Result[ChatSessionData]:
        """List chat sessions from disk, optionally filtered by agent.

        When ``subagent_id`` is ``None`` every session for *user_id* is
        returned. When set, only sessions whose id prefix encodes that agent
        are returned; the sentinel ``"chat"`` selects the default chat agent
        (including legacy prefix-less sessions).

        ``offset``/``limit`` are applied *before* the per-session enrichment
        below: only the requested page pays the per-file ``get_session_info``
        cost (an individual sqlite open), so cost no longer scales with the
        user's total lifetime session count. Ordering ids by file mtime here
        (via a streaming ``stat`` pass) is a proxy for the
        final ``last_updated``-based sort applied to the enriched page below;
        the two can disagree at page boundaries in rare cases, which is an
        accepted tradeoff for avoiding an eager full-directory sqlite scan.

        The page size is always finite. ``limit=None`` (the caller omitted it)
        means "server default", not "unbounded" — otherwise the default request
        path would still open every session file and re-trigger the very
        timeouts pagination was added to prevent. An explicitly requested
        ``limit`` is clamped down to ``api.max_session_page_size`` rather than
        rejected, so an over-large page still returns a valid first page, and a
        non-positive one falls back to the default; ``total_count`` reports the
        unpaginated total for callers to page through. Both bounds come from
        the ``api`` section of agent.yml.

        Note that only the *sqlite enrichment* is page-bounded. Listing the
        directory and stat-ing each matching file for the mtime sort still costs one
        ``stat`` per matching session, so that pass scales with the total; it is orders
        of magnitude cheaper than the per-file sqlite open it replaces.
        """
        try:
            api_config = getattr(self.agent_config, "api_config", {}) or {}
            max_page_size = coerce_positive_int(api_config.get("max_session_page_size"), _DEFAULT_MAX_SESSION_PAGE_SIZE)
            default_page_size = min(
                coerce_positive_int(api_config.get("default_session_page_size"), _DEFAULT_SESSION_PAGE_SIZE),
                max_page_size,
            )
            # A non-positive ``limit`` is treated as unspecified rather than
            # passed through: the route pins ``ge=1``, but a direct caller
            # passing -1 would otherwise slice ``all_ids[offset:-1]`` and
            # enrich nearly every session — the exact cost this bounds.
            page_size = min(coerce_positive_int(limit, default_page_size), max_page_size)
            # Likewise the route pins ``ge=0``; clamp again for non-HTTP callers,
            # since a negative offset would silently slice from the tail.
            offset = max(offset, 0)

            session_mgr = SessionManager(
                session_dir=self._session_dir, scope=session_user_scope(self.agent_config, user_id)
            )
            read_stage("directory")
            page_ids, total_count = session_mgr.list_session_page(
                offset=offset, limit=page_size, subagent_id=subagent_id
            )

            sessions = []
            for sid in page_ids:
                try:
                    read_stage("stat")
                    info = session_mgr.get_session_info(sid, summary_only=True)
                    read_stage("assemble")
                    if not info.get("exists", False):
                        continue
                    created_at = info.get("created_at") or ""
                    last_updated = info.get("updated_at") or info.get("file_modified_iso") or created_at
                    sessions.append(
                        ChatSessionItemInfo(
                            user_query=info.get("first_user_message"),
                            display_name=info.get("display_name"),
                            session_id=sid,
                            created_at=created_at,
                            last_updated=last_updated,
                            total_turns=info.get("message_count", 0),
                            token_count=info.get("total_tokens", 0),
                            last_sql_queries=[],
                            is_active=bool(self._task_manager and self._task_manager.is_session_busy(sid, user_id)),
                        )
                    )
                except Exception as e:
                    logger.warning(f"Failed to read session {sid}: {e}")

            sessions.sort(key=lambda x: x.last_updated or x.created_at, reverse=True)
            return Result[ChatSessionData](
                success=True,
                data=ChatSessionData(
                    sessions=sessions,
                    total_count=total_count,
                ),
            )

        except Exception as e:
            logger.error(f"Failed to list sessions: {e}")
            return Result[ChatSessionData](success=False, errorCode="SESSION_LIST_ERROR", errorMessage=str(e))

    def rename_session(
        self, session_id: str, body: RenameSessionInput, user_id: Optional[str] = None
    ) -> Result[RenameSessionInput]:
        try:
            manager = SessionManager(
                session_dir=self._session_dir, scope=session_user_scope(self.agent_config, user_id)
            )
            if not manager.rename_session(session_id, body.display_name):
                return Result(success=False, errorCode="SESSION_NOT_FOUND", errorMessage="Session not found")
            return Result(success=True, data=body)
        except Exception:
            logger.exception("Failed to rename session %s", session_id)
            return Result(success=False, errorCode="SESSION_RENAME_ERROR", errorMessage="Unable to rename session")

    def delete_session(self, session_id: str, user_id: Optional[str] = None) -> Result[ChatSessionData]:
        """Delete a session from disk."""
        try:
            session_mgr = SessionManager(
                session_dir=self._session_dir, scope=session_user_scope(self.agent_config, user_id)
            )
            if session_mgr.session_exists(session_id):
                session_mgr.delete_session(session_id)

            return Result[ChatSessionData](
                success=True,
                data=ChatSessionData(
                    session_id=session_id,
                    created_at="",
                    last_updated=now_utc_iso(),
                    total_turns=0,
                    token_count=0,
                    last_sql_queries=[],
                    is_active=False,
                ),
            )
        except Exception as e:
            logger.error(f"Failed to delete session {session_id}: {e}")
            return Result[ChatSessionData](success=False, errorCode="SESSION_DELETE_ERROR", errorMessage=str(e))

    async def compact_session(
        self, request: CompactSessionInput, user_id: Optional[str] = None
    ) -> Result[CompactSessionData]:
        """Compact a session by loading it into a temporary node and running compaction."""
        session_id = request.session_id
        registry = self._task_manager
        if registry is not None and not registry.try_begin_compaction(session_id, user_id):
            return Result[CompactSessionData](success=False, errorCode="SESSION_BUSY", errorMessage="Session is busy")

        node = None
        rewritten = False
        try:
            manager = SessionManager(
                session_dir=self._session_dir, scope=session_user_scope(self.agent_config, user_id)
            )
            if not await asyncio.to_thread(manager.get_max_message_id, session_id):
                return Result[CompactSessionData](
                    success=False, errorCode="SESSION_EMPTY", errorMessage="No messages to compact"
                )

            # Create a temporary ChatAgenticNode to load the session
            node = ChatAgenticNode(
                node_id=session_id,
                description="Temporary node for compaction",
                node_type="chat",
                input_data=None,
                agent_config=self.agent_config,
                tools=None,
                scope=user_id,
                session_id=session_id,
            )

            # Load the existing SQLite session so _session is populated
            node._get_or_create_session()

            # The public ``compact`` API replaces the legacy ``_manual_compact``
            # entrypoint. Pass ``mode="major"`` because the API surface is the
            # equivalent of an explicit ``/compact`` invocation — it always
            # wants the LLM summarization path, never the rule-based minor
            # archive pass (which runs autonomously inside the agent loop).
            result = await node.compact(mode="major", reason="api_request")

            if not result.get("success", False):
                return Result[CompactSessionData](
                    success=True,
                    data=CompactSessionData(session_id=session_id, success=False, error="Compact failed"),
                )

            rewritten = True
            return Result[CompactSessionData](
                success=True,
                data=CompactSessionData(session_id=session_id, success=True),
            )

        except Exception as e:
            logger.error(f"Failed to compact session {session_id}: {e}")
            return Result[CompactSessionData](success=False, errorCode="SESSION_COMPACT_ERROR", errorMessage=str(e))

        finally:
            try:
                if node is not None:
                    await drain_cleanup(node.aclose(), logger=logger, message="Failed to close compaction node")
            finally:
                if registry is not None:
                    # A shielded rewrite can commit before compact() propagates cancellation.
                    committed = rewritten or getattr(node, "_session_rewritten_this_turn", False)
                    registry.end_compaction(session_id, rewritten=committed)

    def get_history(
        self,
        session_id: str,
        user_id: Optional[str] = None,
        *,
        window: Optional[tuple[int, int]] = None,
        read_conn: sqlite3.Connection | None = None,
    ) -> Result[ChatHistoryData]:
        """Get chat history messages for a session."""
        try:
            # Use SessionManager to get messages from SQLite
            session_manager = SessionManager(
                session_dir=self._session_dir, scope=session_user_scope(self.agent_config, user_id)
            )
            bounds = {"min_id": window[0], "max_id": window[1]} if window else {}
            read_stage("messages_sql")
            raw_messages = session_manager.get_session_messages(
                session_id, include_archive=True, read_conn=read_conn, **bounds
            )
            read_stage("display")
            tool_results = session_manager.get_tool_result_contents(session_id, read_conn=read_conn, **bounds)
            tool_calls = session_manager.get_tool_call_contents(session_id, read_conn=read_conn, **bounds)
            node_responses = session_manager.get_node_response_contents(session_id, read_conn=read_conn, **bounds)
            read_stage("metadata")
            response_context = _history_response_context(self.agent_config, session_id, session_manager)

            display_name = session_manager.load_session_meta(session_id, SESSION_DISPLAY_NAME_KEY, read_conn=read_conn)
            if not raw_messages:
                return Result[ChatHistoryData](success=True, data=ChatHistoryData(display_name=display_name))

            read_stage("render")
            sse_messages: List[SSEMessagePayload] = []
            event_id = 0
            # Subagent sessions nest under this one, in the user's scope. Only that
            # directory is read: the flat pre-fix layout is shared by every user.
            subagent_dir = (
                os.path.join(session_manager.session_dir, session_id) if _is_safe_session_id(session_id) else None
            )
            subagent_runs: Dict[str, List[List[ActionHistory]]] = {}
            child_sessions: dict[int, str] = {}
            if subagent_dir:
                archive_dir = Path(session_manager.session_dir).resolve() / session_id / "data"
                task_results = (
                    action for msg in raw_messages for action in msg.get("actions", []) if _is_task_result(action)
                )
                for action in task_results:
                    child_id = action._indexed_child_session_id or task_child_session_id(
                        action.output, archive_dir=archive_dir
                    )
                    if child_id == TASK_CHILD_UNAVAILABLE:
                        # Its run could belong to any of the child sessions seen later.
                        break
                    if child_id:
                        # Providers can reuse a call ID in another turn.
                        child_sessions[id(action)] = child_id
            if window and child_sessions and subagent_dir:
                from datus.api.services.history_pagination import subagent_run_offsets

                offsets = subagent_run_offsets(session_manager, session_id, window[0], read_conn=read_conn)
                if offsets is None:
                    child_sessions.clear()
                else:
                    for child_id, count in Counter(child_sessions.values()).items():
                        subagent_runs[child_id] = _load_subagent_runs(
                            subagent_dir, child_id, skip=offsets.get(child_id, 0), count=count
                        )
            pending_review_messages: List[SSEMessagePayload] = []

            for idx, msg in enumerate(raw_messages):
                stable_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{session_id}:{msg.get('source_id', idx)}"))
                role = msg.get("role", "")
                if role == "user":
                    # Interrupted tool calls have no SDK row and are anchored to
                    # the user turn. Replay them after that turn's saved actions.
                    sse_messages.extend(pending_review_messages)
                    event_id += len(pending_review_messages)
                    pending_review_messages = []
                    content = msg.get("content", "")
                    if content:
                        at_ctx_raw = msg.get("at_context")
                        at_context = None
                        if isinstance(at_ctx_raw, dict):
                            at_context = AtContextData(
                                table_paths=at_ctx_raw.get("table_paths") or [],
                                metric_paths=at_ctx_raw.get("metric_paths") or [],
                                sql_paths=at_ctx_raw.get("sql_paths") or [],
                                knowledge_paths=at_ctx_raw.get("knowledge_paths") or [],
                            )
                        # A manual-execution record renders as readable Markdown
                        # so the raw sentinel never reaches web clients.
                        from datus.cli.manual_exec import exec_to_markdown

                        content = exec_to_markdown(content)
                        parts = msg.get("message_contents") or []
                        user_parts = [
                            part for part in parts if part.get("type") not in ("call-tool", "call-tool-result")
                        ]
                        interrupted_reviews = [
                            part for part in parts if part.get("type") in ("call-tool", "call-tool-result")
                        ]
                        sse_messages.append(
                            SSEMessagePayload(
                                message_id=stable_id if window else str(uuid.uuid4()),
                                role="user",
                                content=[IMessageContent(**part) for part in user_parts]
                                if user_parts
                                else [IMessageContent(type="markdown", payload={"content": content})],
                                at_context=at_context,
                            )
                        )
                        event_id += 1
                        for part in interrupted_reviews:
                            pending_review_messages.append(
                                SSEMessagePayload(
                                    message_id=str(
                                        uuid.uuid5(uuid.NAMESPACE_URL, f"{stable_id}:{len(pending_review_messages)}")
                                    )
                                    if window
                                    else str(uuid.uuid4()),
                                    role="assistant",
                                    content=[IMessageContent(**part)],
                                )
                            )
                elif role == "assistant":
                    if "actions" in msg:
                        payloads, event_id = _actions_to_payloads(
                            msg["actions"],
                            event_id,
                            id_prefix=f"{session_id}:{msg.get('source_id', idx)}" if window else None,
                            expand_subagent=(
                                (
                                    lambda call_id, result_action: _subagent_run_actions(
                                        subagent_dir,
                                        call_id,
                                        child_sessions.get(id(result_action)),
                                        subagent_runs,
                                        self.agent_config,
                                        node_responses,
                                    )
                                )
                                if subagent_dir
                                else None
                            ),
                            response_context=response_context,
                        )
                        sse_messages.extend(payloads)
                    elif msg.get("content"):
                        sse_messages.append(
                            SSEMessagePayload(
                                message_id=stable_id if window else str(uuid.uuid4()),
                                role="assistant",
                                content=[IMessageContent(type="markdown", payload={"content": msg["content"]})],
                            )
                        )
                        event_id += 1

            sse_messages.extend(pending_review_messages)

            # Restore the canonical streamed result, including its duration,
            # after conversion so expanded Subagent results are restored too.
            for message in sse_messages:
                for part in message.content:
                    if part.type == "call-tool":
                        saved_call = tool_calls.get(part.payload.get("callToolId"))
                        if saved_call is not None:
                            part.payload.update(saved_call)
                    if part.type == "call-tool-result":
                        saved = tool_results.get(part.payload.get("callToolId"))
                        if saved is not None:
                            part.payload = saved

            logger.info(
                "chat.history_loaded",
                session_id=session_id,
                stored_messages=len(raw_messages),
                returned_messages=len(sse_messages),
            )
            from datus.schemas.database_context import EXECUTION_CONTEXT_META_KEY, DatabaseExecutionContext

            read_stage("metadata")
            raw_context = session_manager.load_session_meta(session_id, EXECUTION_CONTEXT_META_KEY, read_conn=read_conn)
            context = None
            if raw_context:
                try:
                    saved = DatabaseExecutionContext.from_mapping(json.loads(raw_context))
                    context = saved.to_dict()
                    source = self.agent_config.datasource_configs.get(saved.datasource)
                    if getattr(source, "type", None) == "databricks":
                        context["schema"] = saved.schema
                except (ValueError, TypeError, AttributeError):
                    logger.warning("Ignoring malformed execution context for session %s", session_id)
            return Result[ChatHistoryData](
                success=True,
                data=ChatHistoryData(
                    messages=sse_messages,
                    execution_context=context,
                    display_name=display_name,
                ),
            )

        except HistoryArchiveReadError as exc:
            logger.warning("Failed to read chat history archive: %s", exc.__cause__ or exc)
            raise
        except Exception as e:
            logger.error(f"Failed to get history for session {session_id}: {e}")
            return Result[ChatHistoryData](
                success=False,
                errorCode="SESSION_HISTORY_ERROR",
                errorMessage=f"Failed to get session history: {str(e)}",
            )
