"""
Chat Task Manager — decouples the agentic loop into background asyncio.Tasks.

The agentic loop runs in a background Task, writing SSE events to a buffer.
SSE endpoints consume events from the buffer via ``consume_events``.
Disconnecting a client does **not** cancel the background computation;
the client can reconnect and resume from where it left off.
"""

import asyncio
import copy
import json
import os
import re
import time
import uuid
from contextlib import ExitStack
from datetime import datetime
from functools import lru_cache
from typing import Any, AsyncGenerator, Callable, Dict, List, Literal, Optional

from pydantic import ValidationError

from datus.agent.node.agentic_node import AgenticNode
from datus.api.hooks.turn_stats_hooks import TurnStatsEvent, get_turn_stats_hook
from datus.api.models.cli_models import (
    IMessageContent,
    SSEDataType,
    SSEEndData,
    SSEErrorData,
    SSEEvent,
    SSEFinalAnswerData,
    SSEMessageData,
    SSEMessagePayload,
    SSEPingData,
    SSESessionData,
    SSETitleData,
    SSEUsageData,
    StreamChatInput,
)
from datus.api.models.message_contents import PreparedChatMessage
from datus.api.services.action_sse_converter import (
    _build_response_content,
    _build_structured_response_content,
    _response_node_class,
    _response_protocol,
    action_to_sse_event,
)
from datus.api.services.background_drain import track_background_task
from datus.api.services.chat_extensions import ChatNodeFactory, ChatToolBinder
from datus.api.services.semantic_model_diff import SemanticModelSnapshot, semantic_model_paths
from datus.api.services.session_title_service import generate_session_title
from datus.api.services.turn_stats import TurnStatsCollector, resolve_subagent
from datus.cli.autocomplete import AtReferenceCompleter
from datus.cli.execution_state import PendingInputQueue
from datus.configuration.agent_config import AgentConfig
from datus.schemas.action_history import ActionHistory, ActionHistoryManager, ActionRole, ActionStatus
from datus.schemas.agent_models import SubjectSelection
from datus.schemas.at_context import AtContextInput
from datus.schemas.node_models import Metric, ReferenceSql, TableSchema
from datus.storage.scoped_filter import legacy_subject_allows_hint
from datus.tools.proxy.proxy_tool import apply_proxy_tools
from datus.utils.artifact_output import session_user_scope
from datus.utils.catalog_scope import catalog_scope_matches, catalog_scope_tokens
from datus.utils.loggings import get_logger
from datus.utils.path_manager import set_current_path_manager
from datus.utils.sql_utils import parse_table_name_parts
from datus.utils.time_utils import now_utc_iso
from datus.utils.trace_context import (
    build_chat_trace_context,
    resolve_trace_identity,
    trace_context,
)


def _release_stamp() -> Optional[str]:
    """Build identity for the running agent.

    ``DATUS_RELEASE`` wins so a deployment can stamp the image tag it actually
    rolled out; the package version is the fallback for anything that runs
    outside a container.
    """
    release = os.environ.get("DATUS_RELEASE")
    if release and release.strip():
        return release.strip()
    try:
        from datus import __version__

        return str(__version__).strip() or None
    except Exception:  # noqa: BLE001 - never fail a chat turn over a version lookup
        return None


logger = get_logger(__name__)


def _subagent_name(agent_config: AgentConfig, name_or_id: Optional[str]) -> Optional[str]:
    if not name_or_id:
        return None
    for name, entry in (agent_config.agentic_nodes or {}).items():
        entry_id = entry.get("id") if isinstance(entry, dict) else getattr(entry, "id", None)
        if name == name_or_id or entry_id == name_or_id:
            return name
    return None


def _subagent_scope(agent_config: AgentConfig, name_or_id: Optional[str]) -> dict | None:
    name = _subagent_name(agent_config, name_or_id)
    if name is None:
        return None
    config = agent_config.sub_agent_config(name)
    scope = config.get("scoped_context") if isinstance(config, dict) else getattr(config, "scoped_context", None)
    if isinstance(scope, dict):
        return scope
    return scope.model_dump() if hasattr(scope, "model_dump") else {}


def _subagent_datasource(agent_config: AgentConfig, name_or_id: Optional[str]) -> Optional[str]:
    scope = _subagent_scope(agent_config, name_or_id) or {}
    datasource = scope.get("datasource")
    return datasource if isinstance(datasource, str) and datasource else None


def _subject_hint_filter(
    agent_config: AgentConfig, sub_agent_name: Optional[str], field: Literal["metrics", "sqls"]
) -> Callable[[List[str], str], bool]:
    scope = _subagent_scope(agent_config, sub_agent_name) or {}
    grouped = scope.get("subjects_by_datasource")
    datasource = agent_config.current_datasource
    if grouped is not None and datasource not in grouped:
        return lambda *_: False
    legacy = scope.get(field) if grouped is None else (scope.get("legacy_subjects_by_datasource") or {}).get(datasource)
    if (grouped is None and not legacy) or (grouped is not None and legacy == ""):
        return lambda *_: True
    kind = "metric" if field == "metrics" else "reference_sql"
    selections = []
    raw_selections = (grouped or {}).get(datasource)
    if isinstance(raw_selections, list):
        for raw in raw_selections:
            try:
                selection = SubjectSelection.model_validate(raw)
            except ValidationError:
                continue
            if selection.kind == kind:
                selections.append(selection)

    @lru_cache(maxsize=None)
    def subject_matcher() -> Optional[Callable[[List[str], bool], List[int]]]:
        from datus.storage.registry import get_subject_tree_store

        try:
            tree = get_subject_tree_store(project=agent_config.project_name, datasource_id=datasource)
            return tree.snapshot_matcher()
        except Exception as exc:
            logger.debug("Unable to load the subject tree for legacy reference hints: %s", exc)
            return None

    def match(parts: List[str], descendant: bool) -> Optional[List[int]]:
        matcher = subject_matcher()
        return matcher(parts, descendant) if matcher is not None else None

    def permits(subject_path: List[str], name: str) -> bool:
        for item in selections:
            path = item.path
            if item.include_descendants:
                if subject_path[: len(path)] == path:
                    return True
            elif [*subject_path, name] == path:
                return True
        return bool(legacy) and legacy_subject_allows_hint(
            legacy, field=field, subject_path=subject_path, name=name, match=match
        )

    return permits


def _scoped_table_paths(
    agent_config: AgentConfig, name_or_id: Optional[str], paths: list[str] | None
) -> list[str] | None:
    if not paths:
        return paths
    scope = _subagent_scope(agent_config, name_or_id)
    if scope is None:
        return paths

    datasource = agent_config.current_datasource
    bound = scope.get("datasource") or datasource
    if scope.get("tables_by_datasource") is None and datasource != bound:
        return []

    dialect = str(agent_config.db_type or "")
    patterns = [parse_table_name_parts(token, dialect) for token in catalog_scope_tokens(scope, datasource)]
    visible = []
    for path in paths:
        try:
            coordinates = parse_table_name_parts(path, dialect)
        except ValueError:
            continue
        if any(catalog_scope_matches(coordinates, pattern) for pattern in patterns):
            visible.append(path)
    return visible


HEARTBEAT_INTERVAL = 10  # seconds

# Max run-boundary auto-continuations per task, bounding a client that keeps
# POSTing /chat/insert from running one task indefinitely.
_MAX_INSERT_CONTINUATIONS = 20


def is_thinking_only_content(content_items) -> bool:
    """Return True if all content items are thinking chunks (i.e. a delta message).

    Used by both the SSE coalescing logic and the bridge outbound conversion
    to avoid duplicating the detection heuristic.
    """
    return bool(content_items) and all(getattr(item, "type", "") == "thinking" for item in content_items)


def _is_thinking_delta(event: SSEEvent) -> bool:
    """Return True if *event* is a thinking delta (consecutive-mergeable)."""
    if event.event != "message":
        return False
    data = event.data
    if not isinstance(data, SSEMessageData):
        return False
    if data.type not in (SSEDataType.CREATE_MESSAGE, SSEDataType.APPEND_MESSAGE):
        return False
    return is_thinking_only_content(data.payload.content)


def _delta_message_id(event: SSEEvent) -> str:
    """Extract the message_id from a thinking-delta event.

    Callers must ensure *event* passes ``_is_thinking_delta`` first.
    """
    data = event.data
    if isinstance(data, SSEMessageData):
        return data.payload.message_id
    return ""


def _has_visible_content(event: SSEEvent) -> bool:
    if event.event != "message" or not isinstance(event.data, SSEMessageData):
        return False
    return any(bool(getattr(item, "payload", {}).get("content")) for item in event.data.payload.content)


def _assistant_content_fingerprint(event: SSEEvent) -> str:
    if event.event != "message" or not isinstance(event.data, SSEMessageData):
        return ""
    if event.data.payload.role != "assistant":
        return ""
    parts = []
    for item in event.data.payload.content:
        if item.type not in {"markdown", "thinking", "code"}:
            continue
        payload = getattr(item, "payload", {}) or {}
        content = payload.get("content")
        if content and payload.get("kind") != "compact_summary":
            parts.append(str(content).strip())
    if not parts:
        return ""
    # Equal text in two delegated tasks (or in a child and its parent) is
    # independent content. Only suppress repeats inside the producing scope.
    payload = event.data.payload
    scope = (payload.depth, payload.parent_action_id)
    return f"{scope!r}:" + "\n".join(parts)


def _should_skip_duplicate_assistant_message(
    action,
    event: SSEEvent,
    seen_fingerprints: dict[str, str],
) -> bool:
    """Return True when this event repeats text already sent this turn.

    ``seen_fingerprints`` maps rendered text -> the message_id that first
    carried it, because UPDATE has to be judged differently from CREATE:

    * CREATE re-stating known text is always a duplicate.
    * UPDATE re-stating it is a duplicate only under a *different* message_id.
      An UPDATE on the id that already owns the text is the legitimate
      overwrite path (streamed thinking deltas replaced by the finished
      response, ``finalize_progress`` stepping one bubble through its stages).
      Structured result updates also have to replace their JSON stream, even
      when an earlier attempt already displayed the same readable summary.

    Judging UPDATE at all is the point: one assistant turn carrying text plus N
    parallel tool calls opens N ``thinking_stream_*`` messages that each stream
    the same prose and each close with an UPDATE. Skipping UPDATE entirely —
    which this did — let all N through, and a mission thread rendered the same
    paragraph four times in a row.
    """
    if action.role != ActionRole.ASSISTANT or action.status != ActionStatus.SUCCESS:
        return False
    if action.action_type == "thinking_delta":
        return False
    if event.event != "message" or not isinstance(event.data, SSEMessageData):
        return False
    if event.data.type not in (SSEDataType.CREATE_MESSAGE, SSEDataType.UPDATE_MESSAGE):
        return False

    fingerprint = _assistant_content_fingerprint(event)
    if not fingerprint:
        return False

    owner = seen_fingerprints.get(fingerprint)
    if owner is None:
        return False
    if event.data.type == SSEDataType.UPDATE_MESSAGE:
        if owner == event.data.payload.message_id:
            return False
        output = action.output if isinstance(getattr(action, "output", None), dict) else {}
        raw = output.get("response") or output.get("content") or output.get("raw_output")
        return (
            not _is_resolved_sql_file_response(action)
            and _build_structured_response_content(raw, _response_protocol(action)) is None
        )
    return True


def _remember_assistant_message(event: SSEEvent, seen_fingerprints: dict[str, str]) -> None:
    fingerprint = _assistant_content_fingerprint(event)
    if not fingerprint:
        return
    # First writer wins — it is the one whose UPDATEs stay legitimate.
    seen_fingerprints.setdefault(fingerprint, _message_id_of(event))


def _message_id_of(event: SSEEvent) -> str:
    data = event.data
    return data.payload.message_id if isinstance(data, SSEMessageData) else ""


def _collect_answer(blocks: dict[str, str], action: ActionHistory) -> None:
    """Accumulate only the last uninterrupted, top-level reply.

    Observe actions before UI de-duplication. Provider final_response replaces
    incremental blocks. Node wrappers can contain fallback tool summaries, so
    only trust deferred results or SQL the host resolved from a file.
    """
    if action.depth != 0:
        return
    kind = action.action_type
    if isinstance(action.input, dict) and action.input.get("_response_retry"):
        blocks.clear()
    if action.role in (ActionRole.USER, ActionRole.TOOL, ActionRole.INTERACTION) or kind == "retry_notification":
        blocks.clear()
        return
    if action.role != ActionRole.ASSISTANT or action.status != ActionStatus.SUCCESS:
        return
    output = action.output if isinstance(action.output, dict) else {}
    deferred = isinstance(action.input, dict) and action.input.get("_defer_model_output") is True
    if deferred:
        if not kind.endswith("_response") or kind == "final_response":
            return
    elif kind == "response":
        if output.get("is_thinking") is not False:
            return
    elif kind != "final_response" and not _is_resolved_sql_file_response(action):
        return
    # Only incremental provider responses append. Authoritative results replace
    # earlier prose, including a provisional SQL file reference.
    if kind != "response":
        blocks.clear()
    # A host can recover the full SQL file despite truncated provider prose.
    incomplete = output.get("incomplete")
    if incomplete and not _is_resolved_sql_file_response(action):
        return
    parts = []
    for part in _build_response_content(action):
        content = part.payload.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        if part.type == "markdown" and not incomplete:
            parts.append(content)
        elif part.type == "code" and part.payload.get("codeType") == "sql":
            # A SQL literal or comment may itself contain a Markdown fence.
            longest = max((len(run) for run in re.findall(r"`+", content)), default=0)
            fence = "`" * max(3, longest + 1)
            parts.append(f"{fence}sql\n{content}\n{fence}")
    text = "\n\n".join(parts)
    if text.strip():
        blocks[action.action_id] = text


def _is_turn_error_action(action) -> bool:
    """Recognize top-level terminal failures, including failed node result wrappers."""
    return (
        action.role == ActionRole.ASSISTANT
        and (action.action_type == "error" or action.action_type.endswith("_response"))
        and action.status == ActionStatus.FAILED
        and getattr(action, "depth", 0) == 0
    )


def _turn_error_message(action) -> str:
    output = action.output if isinstance(action.output, dict) else {}
    return str(output.get("error") or action.messages or "Unknown error")


def _should_include_final_response(action, assistant_response_sent: bool) -> bool:
    """Return True for top-level wrapper responses that should be rendered.

    Sub-agent actions are forwarded with ``depth > 0``. Their own
    ``*_response`` wrappers must stay inside the tool/sub-agent transcript and
    must not become the top-level assistant bubble.
    """
    return (
        action.role == ActionRole.ASSISTANT
        and action.status == ActionStatus.SUCCESS
        and getattr(action, "depth", 0) == 0
        and bool(action.action_type)
        and action.action_type.endswith("_response")
        and not assistant_response_sent
    )


def _is_resolved_sql_file_response(action: ActionHistory) -> bool:
    output = action.output if isinstance(getattr(action, "output", None), dict) else {}
    sql = output.get("sql")
    return (
        action.action_type.endswith("_response")
        and _response_node_class(action) == "gen_sql"
        and bool(output.get("sql_file_path"))
        and isinstance(sql, str)
        and bool(sql.strip())
    )


def _is_visible_assistant_response(action, event: SSEEvent, *, tool_result_seen: bool) -> bool:
    """Return True when an action already emitted user-visible assistant text.

    Model providers do not agree on whether final text appears as ``response``,
    ``message`` or a completed thinking chunk. For web de-duping we care about
    the observable SSE message: after a tool result, any visible assistant text
    means the wrapper ``chat_response`` would duplicate it.
    """
    if action.role != ActionRole.ASSISTANT or action.status != ActionStatus.SUCCESS:
        return False
    if getattr(action, "depth", 0) > 0:
        return False
    if (
        not action.action_type
        or action.action_type in ("thinking_delta", "compact_summary")
        or action.action_type.endswith("_response")
    ):
        return False
    if not _has_visible_content(event):
        return False
    output = action.output if isinstance(action.output, dict) else {}
    return tool_result_seen or output.get("is_thinking") is not True


def _coalesce_deltas(events: list[SSEEvent]) -> list[SSEEvent]:
    """Merge consecutive thinking-delta events **for the same message** into single events.

    Non-delta events pass through unchanged and break any ongoing run of deltas.
    A change in ``message_id`` between adjacent deltas also breaks the run so
    that deltas from different logical messages are never merged together.
    """
    if not events:
        return []

    result: list[SSEEvent] = []
    run_start: int | None = None  # index of first delta in the current run
    run_msg_id: str = ""  # message_id of the current run

    for i, ev in enumerate(events):
        if _is_thinking_delta(ev):
            msg_id = _delta_message_id(ev)
            if run_start is None:
                run_start = i
                run_msg_id = msg_id
            elif msg_id != run_msg_id:
                # Different message — flush the current run and start a new one
                result.append(_merge_delta_run(events[run_start:i]))
                run_start = i
                run_msg_id = msg_id
        else:
            # Flush any accumulated delta run before emitting this non-delta
            if run_start is not None:
                result.append(_merge_delta_run(events[run_start:i]))
                run_start = None
            result.append(ev)

    # Flush trailing delta run
    if run_start is not None:
        result.append(_merge_delta_run(events[run_start:]))

    return result


def _merge_delta_run(run: list[SSEEvent]) -> SSEEvent:
    """Merge a non-empty run of thinking-delta events into a single event."""
    if len(run) == 1:
        return run[0]

    first = run[0]
    # Concatenate the text from content[0].payload["content"] of each event
    parts: list[str] = []
    for ev in run:
        data = ev.data
        if not isinstance(data, SSEMessageData):  # guaranteed by caller; guard for safety
            continue
        for item in data.payload.content:
            parts.append(item.payload.get("content", ""))

    merged_content_items = copy.deepcopy(first.data.payload.content)  # type: ignore[union-attr]
    # Replace the first item's text with the concatenated text
    if merged_content_items:
        merged_content_items[0].payload["content"] = "".join(parts)
        # Keep only one content item for the merged event
        merged_content_items = merged_content_items[:1]

    merged_payload = copy.deepcopy(first.data.payload)  # type: ignore[union-attr]
    merged_payload.content = merged_content_items
    merged_data = SSEMessageData(type=first.data.type, payload=merged_payload)  # type: ignore[union-attr]

    return SSEEvent(
        id=first.id,
        event=first.event,
        data=merged_data,
        timestamp=first.timestamp,
    )


async def _wait_for_delta_batch(task: "ChatTask", cursor: int, message_id: str, deadline: float) -> None:
    """With the task condition held, wait for deltas belonging to the active message."""
    first = task.events[cursor]
    if task.status != "running" or not _is_thinking_delta(first) or _delta_message_id(first) != message_id:
        return

    checked = cursor + 1

    def batch_is_ready() -> bool:
        nonlocal checked
        if task.status != "running":
            return True
        while checked < len(task.events):
            event = task.events[checked]
            if not _is_thinking_delta(event) or _delta_message_id(event) != message_id:
                return True
            checked += 1
        return False

    try:
        async with asyncio.timeout_at(deadline):
            await task.condition.wait_for(batch_is_ready)
    except TimeoutError:
        pass


def _fill_database_context(
    agent_config: Optional[AgentConfig],
    catalog: Optional[str] = None,
    database: Optional[str] = None,
    schema: Optional[str] = None,
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Resolve API database context without changing the active datasource."""
    config = None
    if agent_config is not None:
        try:
            config = agent_config.current_db_config()
        except Exception:
            config = None

    def first_string(*values):
        for value in values:
            if isinstance(value, str) and value:
                return value
        return None

    return (
        first_string(catalog, getattr(config, "catalog", None)),
        first_string(database, getattr(config, "database", None)),
        first_string(schema, getattr(config, "schema", None)),
    )


class ChatTask:
    """Represents a single running agentic loop."""

    def __init__(self, session_id: str, asyncio_task: asyncio.Task, user_id: Optional[str] = None):
        self.session_id = session_id
        self.user_id = user_id
        self.run_id = uuid.uuid4().hex
        self.live_permission_profile = None
        self.asyncio_task = asyncio_task
        self.node: Optional[AgenticNode] = None
        self.events: list[SSEEvent] = []
        self.status: str = "running"  # running | completed | error | cancelled
        self.condition = asyncio.Condition()
        self.created_at = datetime.now()
        self.completed_at: Optional[float] = None
        self.llm_session_id: Optional[str] = None
        self.replay_bytes = 0
        self.error: Optional[str] = None
        self.consumer_offset: int = 0
        # Created up-front — before the node exists — so ``POST /chat/insert``
        # can enqueue during node startup (node creation is an ``await
        # to_thread`` that can take hundreds of ms). ``_run_loop`` points the
        # node at this same instance, so the filter drains these on turn one.
        self.pending_input_queue: PendingInputQueue = PendingInputQueue()
        self.message_contents: Dict[str, dict] = {}
        self.tool_result_contents: Dict[str, dict] = {}
        self.content_events: Dict[str, str] = {}
        # None means initialization has not captured a safe history boundary.
        self.previous_message_id: Optional[int] = None
        # Whether ``/chat/insert`` may still enqueue. ``_run_loop`` flips this
        # off once it stops draining (final drain empty), so inserts arriving
        # during the run's tail (persist / usage / end events) get
        # SESSION_NOT_RUNNING and the client falls back to a fresh turn, rather
        # than enqueueing with nothing left to drain them.
        self.accepting_inserts: bool = True
        # Host data captured at turn start (``TurnStatsHook.capture_context``)
        # and handed back with the turn's call statistics once it ends.
        self.stats_context: Dict[str, Any] = {}
        # Settles the turn with the host (billing) once it is over — completed,
        # failed or cancelled. Set by the route; see TurnEndCallback.
        self.on_turn_end: Optional[TurnEndCallback] = None
        self.title_question = ""
        self.turn_id: Optional[str] = None
        # Guards on_turn_end to exactly once per turn (see _settle_turn).
        self.settled: bool = False
        # ``SSEEndData`` of a completed turn; the usage the host is billed for.
        self.end_usage: Optional[Dict[str, Any]] = None

    def register_message_contents(self, text: str, parts: list) -> PreparedChatMessage:
        content_id = uuid.uuid4().hex
        self.message_contents[content_id] = {"text": str(text), "parts": parts, "persist": True}
        return PreparedChatMessage(text, content_id)

    def restore_message_contents(self, text: str, action_id: str, content_id: Optional[str] = None):
        content_id = content_id or self.content_events.get(action_id) or getattr(text, "content_id", None)
        if content_id is None:
            claimed = set(self.content_events.values())
            content_id = next(
                (
                    key
                    for key, record in self.message_contents.items()
                    if key not in claimed and record.get("text") == text
                ),
                None,
            )
        if content_id in self.message_contents:
            self.content_events[action_id] = content_id
            return self.message_contents[content_id]["parts"]
        return None


#: ``(usage, error, status, turn_id)``: the turn's SSEEndData-shaped usage, the
#: error text of a failed turn, ``completed`` | ``error`` | ``cancelled``, and the
#: task's own per-turn id.
TurnEndCallback = Callable[[Dict[str, Any], Optional[str], str, str], None]


def _usage_kwargs(turn_usage: Any) -> Dict[str, Any]:
    """``SSEEndData`` token fields from a node ``TokenUsage``; empty for ``None``."""
    if not turn_usage:
        return {}
    return {
        "requests": turn_usage.requests,
        "input_tokens": turn_usage.input_tokens,
        "output_tokens": turn_usage.output_tokens,
        "total_tokens": turn_usage.total_tokens,
        "cached_tokens": turn_usage.cached_tokens,
        "cache_write_tokens": turn_usage.cache_write_tokens,
        "session_total_tokens": turn_usage.session_total_tokens,
        "context_length": turn_usage.context_length,
    }


# Agents the system runs on the user's behalf (a reaction triggers ``feedback``);
# their turns are not a user choosing to chat with that subagent.
_SYSTEM_TRIGGERED_AGENTS = frozenset({"feedback"})

COMPLETED_TASK_TTL = 300  # seconds to keep completed tasks for resume

# Web clients run a FULL server-side bash (all commands allowed), confined by
# the strict OS sandbox rather than a command whitelist — see ``start_chat``.
WEB_BASH_ALLOWED_PATTERNS = ["*"]


class ChatTaskManager:
    """Per-project manager for active chat tasks.

    Owned by DatusService — one instance per cached project.
    """

    def __init__(
        self,
        default_source: Optional[str] = None,
        default_interactive: bool = True,
        stream_thinking: bool = False,
        *,
        node_factory: Optional[ChatNodeFactory] = None,
        completed_task_ttl: float = COMPLETED_TASK_TTL,
        max_completed_tasks: Optional[int] = None,
        max_completed_bytes: Optional[int] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create a project task registry with optional trusted node dispatch."""
        self._node_factory = node_factory
        if completed_task_ttl < 0 or any(
            limit is not None and limit < 0 for limit in (max_completed_tasks, max_completed_bytes)
        ):
            raise ValueError("Completed-task TTL and replay limits must be non-negative")
        self._tasks: Dict[str, ChatTask] = {}
        self._compacting: dict[str, Optional[str]] = {}
        self._completed_tasks: Dict[str, ChatTask] = {}
        self._default_source = default_source
        self._default_interactive = default_interactive
        self._stream_thinking = stream_thinking
        self._completed_task_ttl = completed_task_ttl
        self._max_completed_tasks = max_completed_tasks
        self._max_completed_bytes = max_completed_bytes
        self._clock = clock
        self._expiry_handle: Optional[asyncio.TimerHandle] = None
        self._closed = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def start_chat(
        self,
        agent_config: AgentConfig,
        request: StreamChatInput,
        sub_agent_id: Optional[str] = None,
        user_id: Optional[str] = None,
        policy_context: Optional[Dict[str, Any]] = None,
        stats_context: Optional[Dict[str, Any]] = None,
        on_turn_end: Optional["TurnEndCallback"] = None,
        *,
        tool_binder: ChatToolBinder | None = None,
        title_question: str = "",
    ) -> ChatTask:
        """Create a background task for the agentic loop.
            :param sub_agent_id: builtin name or custom sub-agent DB ID
            :param stats_context: host data returned with the turn's call statistics
            :param on_turn_end: called once the turn is over, however it ended,
                with ``(usage, error, status, turn_id)`` — see :meth:`_settle_turn`
        Raises ``ValueError`` if a task is already running for the session.
        """
        if self._closed:
            raise RuntimeError("ChatTaskManager is shut down")
        # Snapshot caller-owned configuration before waiting for a previous turn.
        agent_config = copy.deepcopy(agent_config)
        agent_config.policy_context = dict(policy_context or {})
        prior_task = self._tasks.get(request.session_id) if request.session_id else None
        if prior_task is not None and prior_task.status != "running" and prior_task.asyncio_task is not None:
            # A terminal SSE frame can be consumed before native cleanup ends.
            # Wait before loading metadata or admitting the next turn; cancelling
            # this waiter must not cancel the preceding turn's cleanup.
            await asyncio.shield(asyncio.gather(prior_task.asyncio_task, return_exceptions=True))
            if self._closed:
                raise RuntimeError("ChatTaskManager is shut down")
        # API surface has no interactive broker to confirm EXTERNAL file
        # access, so force filesystem strict mode — every node constructed
        # below reads this flag via AgenticNode._resolve_filesystem_strict().
        agent_config.filesystem_strict = True
        # API responses render dashboards/reports dynamically server-side
        # (e.g. /dashboard/detail); never compile the CLI's standalone HTML.
        agent_config.compile_visual_html = False
        # Multi-tenant API surface: the AgentConfig may be supplied by an
        # AuthProvider and the agent must never modify configuration. Hides
        # ``requires_mutable_config`` setup skills and switches the plugin
        # prompt preamble to read-only wording. Set on the per-request clone
        # only — the shared config keeps its default.
        agent_config.config_mutable = False
        # vscode owns its own local shell: the daemon must not offer a
        # server-side BashTool at all. web has no shell of its own; it runs a
        # FULL server-side bash (all commands allowed) confined by the strict
        # OS sandbox instead of a command whitelist. Strict gives
        # kernel-enforced file isolation (workspace + tmp + explicit allowlist
        # only, ``~/.datus`` blocked) plus a minimized child environment that
        # hides process-wide secrets — a far stronger boundary than the old
        # ``datus*``-prefix soft whitelist. Fail-closed: if no OS sandbox
        # mechanism is available (e.g. a Linux host without bubblewrap) the
        # tool rejects every command rather than run it unconfined. An
        # agent.yml ``bash.enabled: false`` still wins: this never re-enables a
        # disabled tool. ``project_root`` is intentionally left untouched — web
        # keeps its configured root, and the read-only
        # ``AgentConfig.project_root`` property already falls back to the launch
        # CWD when no root was supplied, so an empty project_root naturally
        # resolves to the current directory.
        effective_source = request.source or self._default_source
        if effective_source == "vscode":
            agent_config.bash_tool_enabled = False
        elif effective_source == "web":
            agent_config.bash_allowed_patterns = WEB_BASH_ALLOWED_PATTERNS
            agent_config.bash_sandbox.enabled = True
            agent_config.bash_sandbox.mode = "strict"
        # Stash the resolved source on the cloned config so downstream nodes
        # can adapt prompt-side hints to the front-end (e.g. vscode renders
        # the literal "." for the SQL files root because the IDE owns its own
        # workspace path).
        agent_config._client_source = effective_source
        # Who dispatched this run. Read by ``_setup_task_result_tool`` to decide
        # whether the agent gets a way to declare a structured outcome. Stashed
        # on the cloned config, like _client_source, so concurrent requests on
        # the same project do not see each other's origin.
        agent_config._request_origin = getattr(request, "origin", None)
        # Per-request response language override. Empty / None keeps the
        # yaml-level ``agent.language`` default intact.
        agent_config._request_language = request.language
        if request.language:
            agent_config.language = request.language
        if request.model:
            provider, _, model_id = request.model.partition("/")
            if not model_id:
                raise ValueError(f"Invalid model format '{request.model}': expected 'provider/model_id'")
            if provider == "custom":
                agent_config.set_active_custom(model_id, persist=False)
            else:
                agent_config.set_active_provider_model(provider, model_id, persist=False)
        from datus.schemas.database_context import EXECUTION_CONTEXT_META_KEY, DatabaseExecutionContext

        previous = {}
        if request.session_id:
            raw_context = await asyncio.to_thread(
                lambda: self._session_manager(agent_config, user_id).load_session_meta(
                    request.session_id, EXECUTION_CONTEXT_META_KEY
                )
            )
            if raw_context:
                try:
                    previous = DatabaseExecutionContext.from_mapping(json.loads(raw_context)).to_dict()
                except (ValueError, TypeError, AttributeError):
                    logger.warning("Ignoring malformed execution context for session %s", request.session_id)
        datasource = request.datasource or previous.get("datasource") or agent_config.current_datasource
        # A directly addressed subagent owns its execution target. UI selections
        # and sessions created before a rebind can still name another datasource.
        # Drop that target's children together rather than applying them to the
        # bound warehouse. Unscoped agents keep normal per-turn selection.
        bound_datasource = _subagent_datasource(agent_config, sub_agent_id)
        if bound_datasource:
            scope = _subagent_scope(agent_config, sub_agent_id) or {}
            grouped = scope.get("subjects_by_datasource")
            target = next(
                (
                    candidate
                    for candidate in (request.datasource, previous.get("datasource"))
                    if grouped is not None and candidate in grouped and candidate in agent_config.services.datasources
                ),
                bound_datasource,
            )
            if datasource != target:
                request.catalog = request.database = request.db_schema = None
            datasource = target
            request.datasource = target
        if datasource:
            if datasource not in agent_config.services.datasources:
                raise ValueError(f"Datasource {datasource!r} is not bound to this project; select a valid datasource")
            agent_config.current_datasource = datasource
        # None means omitted; an empty string explicitly clears that level.
        # A changed parent invalidates inherited children and defaults belonging
        # to another parent. Never splice a new catalog onto an old db/schema.
        defaults = agent_config.current_db_config() if datasource else None
        default_database = ""
        if defaults is not None:
            default_database = (
                await asyncio.to_thread(agent_config.default_database_name, datasource)
                if defaults.path_pattern
                else agent_config.default_database_name(datasource)
            )
        inherit = previous.get("datasource") == datasource
        use_defaults = True
        resolved = []
        for field, supplied in (
            ("catalog", request.catalog),
            ("database", request.database),
            ("schema", request.db_schema),
        ):
            default = default_database if field == "database" else getattr(defaults, field, None) or ""
            value = supplied
            if value is None:
                value = previous.get(field, "") if inherit else default if use_defaults else ""
            resolved.append(value)
            inherit = inherit and value == previous.get(field, "")
            use_defaults = use_defaults and value == default
            if (
                field == "catalog"
                and defaults
                and defaults.type == "databricks"
                and previous.get("datasource") == datasource
            ):
                use_defaults = use_defaults and value == previous.get("catalog", "")
        request.catalog, request.database, request.db_schema = resolved
        agent_config.set_runtime_db_context(
            datasource=datasource, catalog=request.catalog, database=request.database, schema=request.db_schema
        )
        agent_name = sub_agent_id or "chat"
        safe_name = agent_name.replace(" ", "_")
        session_id = request.session_id or f"{safe_name}_session_{str(uuid.uuid4())[:8]}"
        request.session_id = session_id

        # Metadata resolution above can overlap application shutdown.
        if self._closed:
            raise RuntimeError("ChatTaskManager is shut down")
        if session_id in self._tasks or session_id in self._compacting:
            raise ValueError(f"A task is already running for session {session_id}")

        # Placeholder — asyncio_task set immediately after
        task = ChatTask(session_id=session_id, asyncio_task=None, user_id=user_id)  # type: ignore[arg-type]
        task.register_message_contents(
            request.message,
            [part.model_dump(mode="json") for part in request.messages]
            if request.messages is not None
            else [{"type": "markdown", "payload": {"content": request.message}}],
        )
        task.stats_context = dict(stats_context or {})
        task.on_turn_end = on_turn_end
        task.title_question = title_question
        task.turn_id = uuid.uuid4().hex
        self._tasks[session_id] = task

        asyncio_task = asyncio.create_task(
            self._run_loop(
                task,
                agent_config,
                request,
                sub_agent_id=sub_agent_id,
                user_id=user_id,
                **({"tool_binder": tool_binder} if tool_binder is not None else {}),
            )
        )
        task.asyncio_task = asyncio_task
        # A task cancelled before its first step never enters _run_loop, so its
        # ``finally`` never settles it or releases the session. Cover that here.
        asyncio_task.add_done_callback(lambda _done: self._finish_unstarted(task))
        return task

    def _finish_unstarted(self, task: ChatTask) -> None:
        """Settle and release a task whose ``_run_loop`` never ran; else a no-op."""
        if task.settled:
            return
        if task.status == "running":
            task.status = "cancelled"
        if self._tasks.get(task.session_id) is task:
            self._tasks.pop(task.session_id, None)
        self._settle_turn(task, None)

    async def stop_task(self, session_id: str) -> bool:
        """Stop a running task by interrupting its node."""
        task = self._tasks.get(session_id)
        if not task:
            return False

        if task.node:
            try:
                task.node.interrupt_controller.interrupt()
                logger.info(f"Interrupted running task: {session_id}")
            except Exception as e:
                logger.error(f"Failed to interrupt task {session_id}: {e}")

        if task.asyncio_task and not task.asyncio_task.done():
            task.asyncio_task.cancel()
            logger.info(f"Cancelled asyncio task: {session_id}")
            return True

        return False

    def try_begin_compaction(self, session_id: str, user_id: Optional[str]) -> bool:
        """Reserve on the same event loop and registry as start_chat, without yielding."""
        if self._closed or session_id in self._tasks or session_id in self._compacting:
            return False
        self._compacting[session_id] = user_id
        return True

    def end_compaction(self, session_id: str, *, rewritten: bool) -> None:
        owner = self._compacting.pop(session_id)
        # Reopening immediately calls /resume after /history/page. A buffered
        # pre-rewrite end event would resurrect the invalidated measurement.
        previous = self._completed_tasks.get(session_id)
        if rewritten and previous is not None and previous.user_id == owner:
            self._completed_tasks.pop(session_id)

    def has_active_tasks(self) -> bool:
        """Return True if any task is still running."""
        return bool(self._compacting) or any(
            t.status == "running" or (t.asyncio_task is not None and not t.asyncio_task.done())
            for t in self._tasks.values()
        )

    def is_session_busy(self, session_id: str, user_id: Optional[str]) -> bool:
        """Include terminal tasks until their final writes have drained."""
        task = self._tasks.get(session_id)
        if session_id in self._compacting:
            return self._compacting[session_id] == user_id
        return task is not None and task.user_id == user_id

    def get_task(self, session_id: str) -> Optional[ChatTask]:
        self._purge_expired_completed()
        return self._tasks.get(session_id) or self._completed_tasks.get(session_id)

    async def consume_events(
        self, task: ChatTask, start_from: Optional[int] = None, *, delta_batch_interval: float = 0.0
    ) -> AsyncGenerator[SSEEvent, None]:
        """Yield events from *task*'s buffer.

        If *start_from* is ``None``, resume from the last recorded
        ``consumer_offset`` — but back up by one event so the client
        can safely re-process the last event it may not have fully handled.
        Opted-in consumers can wait briefly for more deltas after emitting
        one, but message boundaries and task completion flush immediately.
        """
        if start_from is not None:
            cursor = start_from
        else:
            cursor = max(task.consumer_offset - 1, 0)

        loop = asyncio.get_running_loop()
        batch_message_id: str | None = None
        next_delta_at = 0.0
        while True:
            ping_event = None
            async with task.condition:
                while cursor >= len(task.events) and task.status == "running":
                    try:
                        await asyncio.wait_for(task.condition.wait(), timeout=HEARTBEAT_INTERVAL)
                    except asyncio.TimeoutError:
                        if cursor >= len(task.events) and task.status == "running":
                            ping_event = SSEEvent(
                                id=-1,
                                event="ping",
                                data=SSEPingData(),
                                timestamp=now_utc_iso(),
                            )
                            break  # exit inner loop so ping can be yielded
                if batch_message_id is not None and cursor < len(task.events) and loop.time() < next_delta_at:
                    await _wait_for_delta_batch(task, cursor, batch_message_id, next_delta_at)
                new_events = task.events[cursor:]
                is_done = task.status != "running"

            # Yield outside the lock to avoid blocking producers
            if ping_event is not None:
                yield ping_event

            coalesced = _coalesce_deltas(new_events)
            for event in coalesced:
                if delta_batch_interval:
                    message_id = _delta_message_id(event) if _is_thinking_delta(event) else None
                    if message_id is not None and _has_visible_content(event):
                        batch_message_id = message_id
                        next_delta_at = loop.time() + delta_batch_interval
                    elif message_id != batch_message_id:
                        batch_message_id = None
                yield event
            cursor += len(new_events)
            task.consumer_offset = cursor

            if is_done and cursor >= len(task.events):
                break

    async def wait_all_tasks(self) -> None:
        """Wait for all running tasks to finish without cancelling them."""
        pending = [t.asyncio_task for t in self._tasks.values() if t.asyncio_task and not t.asyncio_task.done()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def shutdown(self) -> None:
        """Cancel every running task (called at application shutdown)."""
        self._closed = True
        if self._expiry_handle is not None:
            self._expiry_handle.cancel()
            self._expiry_handle = None
        for task in list(self._tasks.values()):
            if task.asyncio_task and not task.asyncio_task.done():
                task.asyncio_task.cancel()
        pending = [t.asyncio_task for t in self._tasks.values() if t.asyncio_task and not t.asyncio_task.done()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._tasks.clear()
        self._completed_tasks.clear()
        # Finishing tasks may have scheduled an expiry while shutdown drained them.
        if self._expiry_handle is not None:
            self._expiry_handle.cancel()
            self._expiry_handle = None

    # ------------------------------------------------------------------
    # Background loop (full agentic loop implementation)
    # ------------------------------------------------------------------

    async def _run_loop(
        self,
        task: ChatTask,
        agent_config: AgentConfig,
        request: StreamChatInput,
        sub_agent_id: Optional[str] = None,
        user_id: Optional[str] = None,
        *,
        tool_binder: ChatToolBinder | None = None,
    ) -> None:
        """Execute the full agentic loop, pushing SSE events to the task buffer."""
        session_id = task.session_id
        event_id = 0
        trace_stack = ExitStack()

        # Pin the path manager into this task's context. Required when the caller
        # dispatched us from a thread that never inherited AgentConfig's ContextVar
        # (e.g. gateway bridge dispatching from an IM SDK worker thread via
        # ``asyncio.run_coroutine_threadsafe``); otherwise downstream stores fall
        # back to ``get_path_manager()`` and get an empty project_name.
        set_current_path_manager(agent_config.path_manager)

        turn_started_at = datetime.now()
        turn_id = task.turn_id or uuid.uuid4().hex
        task.turn_id = turn_id
        # Chatting with a subagent directly makes it the depth-0 node, so its
        # own tool calls are the subagent's, not the main agent's.
        top_level_caller = "subagent" if sub_agent_id and sub_agent_id != "chat" else "main"
        turn_stats = TurnStatsCollector(
            lambda name: resolve_subagent(agent_config, name), top_level_caller=top_level_caller
        )
        # Only tally when a host listens; a collector bug stops the tally, never the turn.
        collect_turn_stats = get_turn_stats_hook() is not None
        # Latest cumulative usage the node reported mid-turn. The node drops its
        # own snapshot when its stream closes, which on a cancel or a crash is
        # before this method's ``finally`` runs — so keep a copy to bill from.
        last_usage = None
        semantic_snapshot = None
        semantic_paths: set[str] = set()
        semantic_diff_task: Optional[asyncio.Task[None]] = None

        title_task: asyncio.Task[str | None] | None = None
        persisted = asyncio.Event()

        async def emit_ready_title() -> None:
            # The action loop is the sole event-id allocator. Never let a
            # background model race a message or append after the terminal frame.
            nonlocal event_id, title_task
            if title_task is None or not title_task.done():
                return
            finished, title_task = title_task, None
            if finished.cancelled() or not (title := finished.result()):
                return
            await self._push_event(
                task, SSEEvent(id=event_id, event="title", data=SSETitleData(session_id=session_id, title=title))
            )
            event_id += 1

        async def publish_semantic_diff() -> None:
            """Compare settled YAML snapshots and append a live-only SSE message."""
            nonlocal event_id
            try:
                changes = await asyncio.to_thread(semantic_snapshot.changes, semantic_paths)
                if not changes:
                    return
                # Buffered for SSE resume only. Never add this to the node's action
                # history or task.message_contents: opening history must not replay it.
                await self._push_event(
                    task,
                    SSEEvent(
                        id=event_id,
                        event="message",
                        data=SSEMessageData(
                            type=SSEDataType.CREATE_MESSAGE,
                            payload=SSEMessagePayload(
                                message_id=f"semantic-model-diff:{turn_id}",
                                role="assistant",
                                content=[
                                    IMessageContent(
                                        type="semantic-model-diff",
                                        payload={"turnId": turn_id, "files": changes},
                                    )
                                ],
                            ),
                        ),
                        timestamp=now_utc_iso(),
                    ),
                )
                event_id += 1
            except Exception:
                logger.warning("Failed to emit semantic model diff for session %s", session_id, exc_info=True)

        async def emit_semantic_diff(*, finish_on_cancel: bool = False) -> None:
            """Reuse one publisher and drain it despite cancellation during terminal cleanup."""
            nonlocal semantic_diff_task
            if semantic_snapshot is None or not semantic_paths:
                return
            if semantic_diff_task is None:
                semantic_diff_task = asyncio.create_task(publish_semantic_diff())

            while True:
                try:
                    await asyncio.shield(semantic_diff_task)
                    return
                except asyncio.CancelledError:
                    if not finish_on_cancel:
                        raise
                    if semantic_diff_task.cancelled():
                        logger.warning("Semantic model diff publisher was cancelled for session %s", session_id)
                        return

        try:
            start_time = datetime.now()
            if (request.source or self._default_source) == "web":
                semantic_snapshot = await asyncio.to_thread(SemanticModelSnapshot.capture, agent_config.project_root)

            # Snapshot the turn counter BEFORE the run so the @-context persist
            # below only fires when this run actually adds a new user turn.
            pre_turn_number = await asyncio.to_thread(self._max_user_turn_number, agent_config, session_id, user_id)

            # 1. Create node.
            #    Runs in thread pool because setup_tools() triggers synchronous
            #    operations (psycopg ConnectionPool creation, PG DDL for table
            #    creation via get_storage()) that would freeze the event loop.
            interactive_enabled = request.interactive if request.interactive is not None else self._default_interactive

            def _init_node():
                # Feedback runs triggered with a source_session_id pre-copy the
                # source conversation into a fresh feedback session file BEFORE
                # node construction. The node then opens that cloned id directly
                # — no post-construction mutation needed.
                feedback_session_id: Optional[str] = None
                if sub_agent_id == "feedback" and request.source_session_id:
                    from datus.models.session_manager import SessionManager
                    from datus.utils.path_manager import get_path_manager

                    base_dir = getattr(agent_config, "session_dir", None) or str(
                        get_path_manager(agent_config=agent_config).sessions_dir
                    )
                    sm = SessionManager(session_dir=base_dir, scope=session_user_scope(agent_config, user_id))
                    feedback_session_id = sm.copy_session(request.source_session_id, "feedback")

                return self._create_node(
                    agent_config,
                    subagent_id=sub_agent_id,
                    node_id=session_id,
                    user_id=user_id,
                    interactive=interactive_enabled,
                    session_id=feedback_session_id,
                )

            async def _init_owned_node():
                node = await asyncio.to_thread(_init_node)
                task.node = node
                if tool_binder is not None and sub_agent_id is None and interactive_enabled:
                    from datus.agent.node.chat_agentic_node import ChatAgenticNode

                    if type(node) is ChatAgenticNode and not node._is_subagent:

                        def _bind_host_tools():
                            node.install_host_tools(tool_binder(node))

                        await asyncio.to_thread(_bind_host_tools)
                return node

            initialization = asyncio.create_task(_init_owned_node())
            try:
                node = await asyncio.shield(initialization)
            except asyncio.CancelledError:
                # Worker-thread initialization cannot be stopped by cancelling
                # its awaiter. Finish it before releasing the node.
                async def finish_initialization():
                    await asyncio.gather(initialization, return_exceptions=True)

                await self._drain_cleanup(finish_initialization())
                raise
            # Each request owns its node, including any continuation passes.
            # An omitted request limit must preserve the configured node limit.
            if "max_turns" in request.model_fields_set:
                node.max_turns = request.max_turns
            task.llm_session_id = node.session_id
            task.previous_message_id = await asyncio.to_thread(
                self._max_message_id, agent_config, node.session_id, user_id
            )
            # Enable mid-run insert (steering): point the node at the
            # task-scoped queue that ``start_chat`` created before the node
            # existed, so messages POSTed to ``/chat/insert`` during node
            # startup are preserved. The model layer's
            # ``call_model_input_filter`` — wired ONLY when the queue is
            # non-None — injects queued messages at the next LLM turn boundary.
            # Without this the API path silently drops mid-run messages (the
            # CLI wires its own queue in chat_commands).
            node.pending_input_queue = task.pending_input_queue
            trace_stack.enter_context(
                trace_context(
                    build_chat_trace_context(
                        session_id=session_id,
                        llm_session_id=node.session_id,
                        node_name=node.get_node_name() if hasattr(node, "get_node_name") else None,
                        subagent_id=sub_agent_id,
                        user_id=user_id,
                        datasource=agent_config.current_datasource,
                        source_session_id=request.source_session_id,
                        source=request.source or self._default_source,
                        model=request.model,
                        agent_home=agent_config.home,
                        identity=resolve_trace_identity(),
                        max_turns=getattr(node, "max_turns", None),
                        release=_release_stamp(),
                    ),
                    replace=True,
                )
            )

            # Per-request permission profile override. We deliberately do
            # NOT mutate ``agent_config.active_profile_name`` here because
            # the AgentConfig instance is shared across concurrent SaaS
            # users; rewriting it on one request would leak the new profile
            # to every other in-flight or future request. Instead we
            # switch the freshly created node's PermissionManager in
            # place — it is scoped to this request only.
            self._apply_permission_mode_override(node, agent_config, request.permission_mode)
            from datus.tools.permission.live_profile import LivePermissionProfile

            permission_manager = getattr(node, "permission_manager", None)
            if permission_manager is not None:
                task.live_permission_profile = LivePermissionProfile(agent_config, permission_manager.active_profile)
                task.live_permission_profile.register(permission_manager)

            await self._push_event(
                task,
                SSEEvent(
                    id=event_id,
                    event="session",
                    data=SSESessionData(
                        run_id=task.run_id,
                        session_id=session_id,
                        llm_session_id=node.session_id,
                        execution_context=agent_config.runtime_db_context(),
                    ),
                    timestamp=now_utc_iso(),
                ),
            )
            event_id += 1
            event_id = await self._push_degraded_capability_warnings(task, node, event_id)

            # 3. Resolve @-references. Run in a worker thread (like node
            # creation): the metric/reference-sql stores use blocking psycopg
            # connections that must not be driven from the event-loop thread —
            # doing so corrupts the pooled connection ("the connection is lost").
            at_tables, at_metrics, at_sqls, at_hints = await asyncio.to_thread(
                self._resolve_at_context,
                agent_config,
                _scoped_table_paths(agent_config, sub_agent_id, request.table_paths),
                request.metric_paths,
                request.sql_paths,
                request.knowledge_paths,
                sub_agent_name=_subagent_name(agent_config, sub_agent_id),
            )

            # 4. Build typed input and assign to node
            node_input = self._create_node_input(
                user_message=request.message,
                current_node=node,
                at_tables=at_tables,
                at_metrics=at_metrics,
                at_sqls=at_sqls,
                at_hints=at_hints,
                catalog=request.catalog,
                database=request.database,
                db_schema=request.db_schema,
                plan_mode=request.plan_mode or False,
                source_session_id=request.source_session_id,
                artifact_slug=request.artifact_slug,
            )
            node.input = node_input

            # 5. Replace filesystem tools with proxy if applicable.
            # ``apply_proxy_tools`` consults ``_FS_DEPENDENT_NODES`` and the
            # node's ``tool_registry`` to leave filesystem tools un-proxied
            # for nodes that author server-side artifacts (e.g.
            # ``gen_visual_report`` writing ``render/*.jsx``). No isinstance
            # guard is needed here.
            effective_source = request.source or self._default_source
            if effective_source == "vscode":
                # VSCode edits the user's *local* filesystem — the client is
                # always the executor, whatever the permission profile.
                apply_proxy_tools(node, ["filesystem_tools.*"])
            elif effective_source == "web":
                # The active profile (not request.permission_mode) is checked
                # because a failed ``switch_profile`` silently keeps the
                # node's original profile — proxying must follow what will
                # actually gate execution.
                active_profile = getattr(getattr(node, "permission_manager", None), "active_profile", None)
                if active_profile in ("auto", "dangerous"):
                    # These profiles ALLOW workspace writes without asking and
                    # the web client skips its confirmation UI for them, so a
                    # browser round-trip buys nothing and only adds failure
                    # modes (hidden/closed tab, dropped SSE → the proxy-result
                    # wait timing out after 600s). Run filesystem tools
                    # server-side. The empty set reaches the SSE converter so
                    # call-tool frames carry ``proxied: false`` and the client
                    # knows not to execute them itself.
                    # Mutate in place like ``apply_proxy_tools`` does —
                    # PermissionHooks may hold a shared reference to the set.
                    existing_proxied = getattr(node, "proxied_tool_names", None)
                    if isinstance(existing_proxied, set):
                        existing_proxied.clear()
                    else:
                        node.proxied_tool_names = set()
                    logger.info(
                        "Filesystem tools run server-side for session=%s (profile=%s)", session_id, active_profile
                    )
                else:
                    apply_proxy_tools(node, ["write_file", "edit_file", "delete_file"])
                    from datus.tools.proxy.semantic_plan_review import apply_semantic_plan_review

                    apply_semantic_plan_review(node)
            elif effective_source:
                logger.warning("Unsupported source '%s'; skipping proxy shortcut", effective_source)

            if task.title_question and pre_turn_number == 0 and task.previous_message_id == 0:
                title_task = asyncio.create_task(
                    generate_session_title(
                        agent_config,
                        self._session_manager(agent_config, user_id),
                        node.session_id,
                        task.title_question,
                        persisted,
                    ),
                    name=f"session-title:{session_id}",
                )
                track_background_task(title_task)

            # 6. Execute streaming
            action_history = ActionHistoryManager()
            action_count = 0
            # action_id is globally unique, so delta de-dup can safely span passes.
            seen_delta_action_ids: set[str] = set()
            # The node catches its own failures and ends the pass with an
            # ``error`` action instead of raising, so the ``except`` below never
            # sees them. Remember the main agent's so the turn still settles
            # as ``error`` for the host hooks.
            answer_blocks: dict[str, str] = {}
            turn_error: Optional[str] = None

            async def _run_pass() -> None:
                nonlocal event_id, action_count, collect_turn_stats, last_usage, turn_error
                answer_blocks.clear()
                turn_error = None  # a continuation pass that succeeds clears it
                # Per-run render state — reset each pass. A continuation pass is a
                # fresh turn, so its reply must not be dropped as a duplicate of an
                # earlier pass ("re-run it" is a common steering ask) nor suppressed
                # by a stale assistant_response_sent carried over between passes.
                assistant_response_sent = False
                tool_result_seen = False
                seen_assistant_message_fingerprints: dict[str, str] = {}
                pending_delta_ids: dict[tuple[int, Optional[str]], str] = {}
                response_sources: dict[tuple[int, Optional[str]], tuple[str, str]] = {}
                deferred_sources: dict[tuple[int, Optional[str]], tuple[str, str]] = {}
                async for action in node.execute_stream_with_interactions(action_history):
                    if title_task is not None:
                        await emit_ready_title()
                    action_count += 1
                    if semantic_snapshot is not None:
                        semantic_paths.update(semantic_model_paths(action, semantic_snapshot.project_root))
                    if request.include_final_answer:
                        _collect_answer(answer_blocks, action)
                    if _is_turn_error_action(action):
                        turn_error = _turn_error_message(action)
                    running = getattr(node, "running_turn_usage", None)
                    if running is not None:
                        last_usage = running
                    if collect_turn_stats:
                        try:
                            turn_stats.observe(action)
                        except Exception:
                            collect_turn_stats = False
                            logger.warning(
                                "Turn stats collection failed for session %s; skipping the rest of this turn",
                                session_id,
                                exc_info=True,
                            )

                    # Convert action to SSE
                    # Per-request stream_response overrides the server-level --stream flag
                    effective_stream = (
                        request.stream_response if request.stream_response is not None else self._stream_thinking
                    )

                    is_first_delta = True
                    message_id = action.action_id
                    scope = (action.depth, action.parent_action_id)
                    if action.action_type == "thinking_delta":
                        is_first_delta = action.action_id not in seen_delta_action_ids
                        seen_delta_action_ids.add(action.action_id)
                        if effective_stream:
                            pending_delta_ids[scope] = action.action_id
                    elif action.action_type == "response":
                        pending_id = pending_delta_ids.pop(scope, None)
                        if pending_id and action.action_id not in seen_delta_action_ids:
                            output = action.output if isinstance(action.output, dict) else {}
                            raw = output.get("response") or output.get("content") or output.get("raw_output")
                            if _build_structured_response_content(raw, _response_protocol(action)) is not None:
                                # Some provider fallback completions mint a fresh
                                # action id. Replace this producer's JSON stream
                                # instead of leaving it above a new summary bubble.
                                message_id = pending_id

                    provenance = action.input if isinstance(action.input, dict) else {}
                    if (
                        provenance.get("_defer_model_output") is True
                        and action.role == ActionRole.ASSISTANT
                        and action.status == ActionStatus.SUCCESS
                        and action.action_type in ("message", "response", "final_response")
                    ):
                        output = action.output if isinstance(action.output, dict) else {}
                        raw = output.get("response") or output.get("content") or output.get("raw_output")
                        if isinstance(raw, str) and raw:
                            deferred_sources[scope] = (message_id, raw)
                            # Hide each provisional row on replay. The host result replaces the
                            # final matching row, including after a recovery attempt.
                            self._record_node_response(task, action, (message_id, raw), [], deferred=True)

                    source = response_sources.get(scope)
                    is_resolved_sql_update = bool(source and _is_resolved_sql_file_response(action))
                    if is_resolved_sql_update:
                        message_id = source[0]
                        # Only a confirmed file resolution replaces the rendered
                        # result. Deliverable wrappers can retain a raw aggregate.
                        self._record_node_response(task, action, source, _build_response_content(action))

                    # finalize_progress actions reuse the same id across stages
                    # so the SSE wire emits CREATE then UPDATE_MESSAGE; we mark
                    # everything past the first emission as an update.
                    is_finalize_progress_update = False
                    if action.action_type == "finalize_progress":
                        is_finalize_progress_update = action.action_id in seen_delta_action_ids
                        seen_delta_action_ids.add(action.action_id)

                    is_update = (
                        is_resolved_sql_update
                        or is_finalize_progress_update
                        or (
                            effective_stream
                            and action.action_type == "response"
                            and isinstance(action.output, dict)
                            and message_id in seen_delta_action_ids
                        )
                    )

                    sse = action_to_sse_event(
                        action,
                        event_id,
                        message_id,
                        stream_thinking=effective_stream,
                        is_first_delta=is_first_delta,
                        is_update=bool(is_update),
                        include_final_response=is_resolved_sql_update
                        or _should_include_final_response(action, assistant_response_sent),
                        proxied_tool_names=getattr(node, "proxied_tool_names", None),
                        # A fast prepare can beat the original tool-start frame.
                        # Include its snapshot there too so UPDATE-before-CREATE
                        # delivery never strands a pending confirmation.
                        tool_previews=getattr(node, "tool_review_previews", None),
                    )
                    if sse:
                        # Per-LLM-call usage event: the converter has no access
                        # to the service-level session ids, so we stamp them
                        # here before fan-out. Skip the assistant-message dedup
                        # path entirely since usage carries no rendered text.
                        if sse.event == "usage" and isinstance(sse.data, SSEUsageData):
                            sse.data.session_id = session_id
                            # Only main-agent usage (depth==0) belongs to this
                            # node's LLM session. Sub-agent usage (depth>0) keeps the
                            # sub-agent session id stamped by the converter so the
                            # consumer can attribute it to the right session instead
                            # of mislabelling it as the parent's.
                            if sse.data.depth == 0:
                                sse.data.llm_session_id = node.session_id
                            await self._push_event(task, sse)
                            event_id += 1
                            continue
                        if _should_skip_duplicate_assistant_message(
                            action,
                            sse,
                            seen_assistant_message_fingerprints,
                        ):
                            continue
                        if (
                            sse.event == "message"
                            and getattr(getattr(sse.data, "payload", None), "role", None) == "user"
                        ):
                            original = task.restore_message_contents(
                                action.messages, action.action_id, (action.input or {}).get("message_content_id")
                            )
                            if original is not None:
                                sse.data.payload.content = [IMessageContent(**part) for part in original]
                        if scope in deferred_sources and (
                            action.action_type == "error"
                            or (action.action_type.endswith("_response") and action.action_type != "final_response")
                        ):
                            self._record_node_response(
                                task, action, deferred_sources.pop(scope), sse.data.payload.content, deferred=True
                            )
                        await self._push_event(task, sse)
                        event_id += 1
                        _remember_assistant_message(sse, seen_assistant_message_fingerprints)
                        if (
                            action.role == ActionRole.ASSISTANT
                            and action.status == ActionStatus.SUCCESS
                            and action.action_type == "response"
                            and _response_protocol(action) is not None
                        ):
                            output = action.output if isinstance(action.output, dict) else {}
                            raw = output.get("response") or output.get("content") or output.get("raw_output")
                            if (
                                isinstance(raw, str)
                                and _build_structured_response_content(raw, _response_protocol(action)) is not None
                            ):
                                response_sources[scope] = (message_id, raw)
                                self._record_node_response(task, action, (message_id, raw), sse.data.payload.content)
                            elif isinstance(raw, str) and raw.lstrip().startswith(
                                ("{", "[", "```json", "```\n{", "```\n[")
                            ):
                                # A rejected JSON result must not inherit an older
                                # display. Plain sibling prose can follow a result.
                                response_sources.pop(scope, None)
                        if _is_visible_assistant_response(action, sse, tool_result_seen=tool_result_seen):
                            assistant_response_sent = True
                        if action.role == ActionRole.TOOL and action.status != ActionStatus.PROCESSING:
                            tool_result_seen = True

            # Mid-run insert (steering) auto-continuation: a message queued
            # AFTER the final LLM turn is never seen by the SDK's
            # call_model_input_filter (no further turn boundary fires), so after
            # each run drain any residue and continue with a fresh turn. Mirrors
            # the CLI's execute_chat_command loop and prevents silently dropping
            # late mid-run messages. Messages queued mid-turn are injected in-run
            # by the filter and never reach here.
            continuations = 0
            while True:
                await _run_pass()
                residual = self._drain_pending_for_continuation(node)
                if not residual:
                    # Close the accept window, then drain once more. An insert
                    # that landed during this run's tail must not be stranded;
                    # after the window closes /chat/insert returns
                    # SESSION_NOT_RUNNING and the client re-sends as a new turn.
                    task.accepting_inserts = False
                    residual = self._drain_pending_for_continuation(node)
                    if not residual:
                        break
                    task.accepting_inserts = True

                continuations += 1
                if continuations > _MAX_INSERT_CONTINUATIONS:
                    # Defensive bound: a client that inserts without pause could
                    # otherwise keep one task running forever. The previous
                    # pass did not answer the accepted input still in the queue.
                    task.accepting_inserts = False
                    logger.warning(
                        "Mid-run insert continuation cap (%d) hit for session %s; dropping %d residual message(s)",
                        _MAX_INSERT_CONTINUATIONS,
                        session_id,
                        len(residual),
                    )
                    turn_error = f"Continuation limit reached. {len(residual)} queued message(s) were not processed."
                    await self._push_event(
                        task,
                        SSEEvent(
                            id=event_id,
                            event="error",
                            data=SSEErrorData(
                                error=turn_error,
                                error_type="UNPROCESSED_INPUT",
                                session_id=session_id,
                                llm_session_id=node.session_id,
                            ),
                        ),
                    )
                    event_id += 1
                    break

                # Echo each residual as a user_insert frame so the client
                # dismisses its pending entry and renders the user bubble —
                # the same wire shape the in-run filter path emits via the
                # InteractionBroker.
                for text in residual:
                    event_id = await self._emit_user_insert_sse(task, text, event_id)
                combined = "\n\n".join(residual)
                if len(residual) > 1:
                    parts = []
                    for text in residual:
                        record = task.message_contents.get(getattr(text, "content_id", None))
                        if record is not None:
                            record["persist"] = False
                            parts.extend(record["parts"])
                        else:
                            parts.append({"type": "markdown", "payload": {"content": text}})
                    task.register_message_contents(combined, parts)
                previous_input = node.input
                node.input = self._create_node_input(
                    user_message=combined,
                    current_node=node,
                    at_tables=[],
                    at_metrics=[],
                    at_sqls=[],
                    at_hints=[],
                    catalog=request.catalog,
                    database=request.database,
                    db_schema=request.db_schema,
                    plan_mode=request.plan_mode or False,
                    source_session_id=None,
                    artifact_slug=request.artifact_slug,
                )
                if isinstance(previous_input, AtContextInput) and isinstance(node.input, AtContextInput):
                    from datus.tools.func_tool._visual_artifact_target import selected_visual_slug

                    for kind in ("report", "dashboard"):
                        previous_slug = selected_visual_slug(previous_input, kind)
                        if previous_slug:
                            node.input.studio_edit_targets[kind] = [previous_slug]
                            # Reject conflicting cards before even a chat parent can issue a write.
                            selected_visual_slug(node.input, kind)

            # 6.5 Persist this turn's @-context (table/metric/sql/knowledge refs)
            # so the history API can re-render them. Best-effort and off the
            # event loop; must never fail the turn.
            await asyncio.to_thread(
                self._persist_turn_at_context, agent_config, session_id, request, user_id, pre_turn_number
            )

            await self._persist_message_contents(task, agent_config, node.session_id, user_id)

            persisted.set()

            # Compare only after every pass, host finalization and rollback has finished.
            await emit_semantic_diff()

            if answer_blocks and turn_error is None:
                await self._push_event(
                    task,
                    SSEEvent(
                        id=event_id,
                        event="final_answer",
                        data=SSEFinalAnswerData(
                            session_id=session_id, run_id=task.run_id, blocks=list(answer_blocks.values())
                        ),
                    ),
                )
                event_id += 1

            # 7. End event
            token_kwargs: dict = {}
            try:
                token_kwargs = _usage_kwargs(await node.get_last_turn_usage() or last_usage)
            except Exception:
                logger.debug("Failed to extract turn token usage for end event", exc_info=True)

            await emit_ready_title()
            end_data = SSEEndData(
                title_pending=title_task is not None,
                session_id=session_id,
                llm_session_id=node.session_id,
                total_events=event_id,
                action_count=action_count,
                duration=(datetime.now() - start_time).total_seconds(),
                **token_kwargs,
            )
            task.end_usage = end_data.model_dump()
            await self._push_event(
                task,
                SSEEvent(id=event_id, event="end", data=end_data, timestamp=now_utc_iso()),
            )
            event_id += 1

            if turn_error is not None:
                task.status = "error"
                task.error = turn_error
            else:
                task.status = "completed"

        except asyncio.CancelledError:
            await emit_semantic_diff(finish_on_cancel=True)
            task.status = "cancelled"

        except Exception as e:
            logger.error(f"Chat task error for session {session_id}: {e}")
            await emit_semantic_diff(finish_on_cancel=True)
            task.status = "error"
            task.error = str(e)
            await self._push_event(
                task,
                SSEEvent(
                    id=event_id,
                    event="error",
                    data=SSEErrorData(
                        error=str(e),
                        error_type=type(e).__name__,
                        session_id=session_id,
                        llm_session_id=task.node.session_id if task.node else None,
                    ),
                    timestamp=now_utc_iso(),
                ),
            )
            event_id += 1

        finally:
            if task.status != "completed" and title_task is not None:
                title_task.cancel()
            if task.status != "completed" and task.node is not None:
                await self._drain_cleanup(
                    self._persist_message_contents(task, agent_config, task.node.session_id, user_id)
                )
            trace_stack.close()
            self._emit_turn_stats(
                task,
                turn_stats,
                agent_config=agent_config,
                request=request,
                sub_agent_id=sub_agent_id,
                user_id=user_id,
                started_at=turn_started_at,
                turn_id=turn_id,
            )
            self._settle_turn(task, last_usage)
            await self._drain_cleanup(self._release_task_resources(task))
            async with task.condition:
                task.condition.notify_all()
            self._tasks.pop(session_id, None)
            # Keep completed task for resume within TTL
            task.completed_at = self._clock()
            self._completed_tasks.pop(session_id, None)
            self._completed_tasks[session_id] = task
            self._purge_expired_completed()
            self._schedule_expiry()

    @staticmethod
    async def _drain_cleanup(coroutine):
        """Repeated stop/cancel requests must not abandon terminal cleanup."""
        cleanup = asyncio.create_task(coroutine)
        while True:
            try:
                return await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                if cleanup.done():
                    return cleanup.result()

    async def _release_task_resources(self, task: ChatTask) -> None:
        """Keep replay data, not the complete agent and persistence buffers."""
        node = task.node
        if node is not None:
            task.llm_session_id = node.session_id
            close = getattr(type(node), "aclose", None)
            if close is not None:
                try:
                    await close(node)
                except Exception:
                    logger.exception("Failed to release chat node for %s", task.session_id)
        task.node = None
        task.title_question = ""
        task.message_contents.clear()
        task.tool_result_contents.clear()
        task.content_events.clear()
        task.pending_input_queue.drain()
        task.on_turn_end = None
        task.stats_context.clear()
        task.live_permission_profile = None

    def _schedule_expiry(self) -> None:
        if self._expiry_handle is not None:
            self._expiry_handle.cancel()
            self._expiry_handle = None
        deadlines = [
            t.completed_at + self._completed_task_ttl
            for t in self._completed_tasks.values()
            if t.completed_at is not None
        ]
        if deadlines:
            delay = max(0, min(deadlines) - self._clock())
            self._expiry_handle = asyncio.get_running_loop().call_later(delay, self._expire_completed)

    def _expire_completed(self) -> None:
        self._expiry_handle = None
        self._purge_expired_completed()
        self._schedule_expiry()

    @staticmethod
    def _settle_turn(task: ChatTask, last_usage: Any) -> None:
        """Hand the finished turn's usage to the host so it can be billed.

        Runs from ``_run_loop``'s ``finally``, so a turn is settled however it
        ended: completed (the ``end`` event's usage), failed, or cancelled by
        ``/chat/stop`` — the last two with the usage the node had reported
        before it stopped. A client that disconnects no longer matters: the task
        keeps running and settles when it is done.
        """
        if task.settled:
            return
        task.settled = True
        callback = task.on_turn_end
        if callback is None:
            return

        status = task.status if task.status in ("completed", "error", "cancelled") else "error"
        try:
            usage = task.end_usage
            if usage is None:
                usage = {"session_id": task.session_id, **_usage_kwargs(last_usage)}
                if task.node is not None:
                    usage["llm_session_id"] = getattr(task.node, "session_id", None)
            callback(dict(usage), task.error if status == "error" else None, status, task.turn_id or "")
        except Exception:
            logger.warning("Turn settlement hook failed for session %s", task.session_id, exc_info=True)

    @staticmethod
    def _record_node_response(
        task, action, source: tuple[str, str], contents: List[IMessageContent], *, deferred: bool = False
    ) -> None:
        part = {
            "type": "node-response",
            "payload": {
                "parent_action_id": action.parent_action_id,
                **({"deferred": True} if deferred else {}),
                "raw_output": source[1],
                "node_class": _response_node_class(action),
                "content": [item.model_dump() for item in contents],
            },
        }
        if action.depth > 0 and action.parent_action_id:
            record = task.tool_result_contents.setdefault(
                f"tool-result:{action.parent_action_id}",
                {"tool_call_id": action.parent_action_id, "parts": []},
            )
            record["parts"] = [item for item in record["parts"] if item["type"] != "node-response"] + [part]
        else:
            task.message_contents[f"node-response:{source[0]}"] = {"assistant_text": source[1], "parts": [part]}

    async def _persist_message_contents(self, task, agent_config, session_id, user_id) -> None:
        contents = {**task.message_contents, **task.tool_result_contents}
        if not contents or task.previous_message_id is None:
            return
        try:
            await asyncio.to_thread(
                self._session_manager(agent_config, user_id).save_message_contents,
                session_id,
                contents,
                task.previous_message_id,
            )
        except Exception:
            logger.exception("Failed to persist message contents for %s", session_id)

    @staticmethod
    def _emit_turn_stats(
        task: ChatTask,
        collector: TurnStatsCollector,
        *,
        agent_config: AgentConfig,
        request: StreamChatInput,
        sub_agent_id: Optional[str],
        user_id: Optional[str],
        started_at: datetime,
        turn_id: str,
    ) -> None:
        """Hand the finished turn's call statistics to the host, if one listens.

        Runs from ``_run_loop``'s ``finally`` so completed, failed and cancelled
        turns are all reported — including ones whose SSE client disconnected.
        Scheduled as a background task; statistics must never fail a turn.
        """
        hook = get_turn_stats_hook()
        if hook is None:
            return

        try:
            status = task.status if task.status in ("completed", "error", "cancelled") else "error"
            duration_ms = max(0, int((datetime.now() - started_at).total_seconds() * 1000))
            direct = None
            if sub_agent_id and sub_agent_id != "chat" and sub_agent_id not in _SYSTEM_TRIGGERED_AGENTS:
                direct = resolve_subagent(agent_config, sub_agent_id)
            subagents, tools = collector.finalize(status, duration_ms, direct)
            event = TurnStatsEvent(
                session_id=task.session_id,
                user_id=user_id,
                agent_name=sub_agent_id or "chat",
                status=status,
                duration_ms=duration_ms,
                subagents=subagents,
                tools=tools,
                origin=getattr(request, "origin", None),
                error=task.error,
                context=dict(task.stats_context),
                turn_id=turn_id,
            )
        except Exception:
            logger.warning("Failed to build turn stats for session %s", task.session_id, exc_info=True)
            return

        async def _deliver() -> None:
            try:
                await hook.on_turn_finished(event)
            except Exception:
                logger.warning("Turn stats hook failed for session %s", event.session_id, exc_info=True)

        try:
            track_background_task(asyncio.create_task(_deliver(), name=f"turn-stats:{task.session_id}"))
        except Exception:  # pragma: no cover — defensive
            logger.warning("Failed to schedule turn stats hook", exc_info=True)

    @staticmethod
    def _drain_pending_for_continuation(node) -> Optional[List[str]]:
        """Drain mid-run messages left in the queue after a run finished.

        Returns the FIFO list to continue with, or ``None`` when there is
        nothing to continue or the run was interrupted (in which case the
        queue is cleared, matching the CLI's cancel semantics).
        """
        queue = getattr(node, "pending_input_queue", None)
        if queue is None or len(queue) == 0:
            return None
        ic = getattr(node, "interrupt_controller", None)
        if ic is not None and getattr(ic, "is_interrupted", False):
            queue.clear()
            return None
        return queue.drain()

    async def _emit_user_insert_sse(self, task: "ChatTask", text: str, event_id: int) -> int:
        """Emit a ``user_insert`` SSE frame for a residual mid-run message.

        Mirrors the in-run filter path (which surfaces injections via
        ``InteractionBroker.emit_user_insert``) so the client dismisses the
        matching pending entry and renders the user bubble. Returns the next
        ``event_id``.
        """
        action = ActionHistory(
            action_id=str(uuid.uuid4()),
            role=ActionRole.USER,
            status=ActionStatus.SUCCESS,
            action_type="user_insert",
            messages=text,
            input={"user_message": text, "source": "mid_run_insert"},
            output={"user_message": text},
        )
        sse = action_to_sse_event(action, event_id, action.action_id)
        if sse:
            original = task.restore_message_contents(text, action.action_id)
            if original is not None:
                sse.data.payload.content = [IMessageContent(**part) for part in original]
            await self._push_event(task, sse)
            return event_id + 1
        return event_id

    @staticmethod
    def session_manager(agent_config: AgentConfig, user_id: Optional[str]):
        """Build a SessionManager pointed at this run's session dir + scope."""
        from datus.models.session_manager import SessionManager
        from datus.utils.path_manager import get_path_manager

        base_dir = getattr(agent_config, "session_dir", None) or str(
            get_path_manager(agent_config=agent_config).sessions_dir
        )
        return SessionManager(session_dir=base_dir, scope=session_user_scope(agent_config, user_id))

    # Preserve the internal name for existing subclasses; hosts use session_manager.
    _session_manager = session_manager

    def _max_user_turn_number(self, agent_config: AgentConfig, session_id: str, user_id: Optional[str]) -> int:
        """Best-effort snapshot of the session's turn counter (0 on any error)."""
        try:
            return self._session_manager(agent_config, user_id).get_max_user_turn_number(session_id)
        except Exception:
            return 0

    def _max_message_id(self, agent_config: AgentConfig, session_id: str, user_id: Optional[str]) -> Optional[int]:
        try:
            return self._session_manager(agent_config, user_id).get_max_message_id(session_id)
        except Exception:
            logger.warning("Cannot snapshot message identities for %s", session_id, exc_info=True)
            return None

    def _persist_turn_at_context(
        self,
        agent_config: AgentConfig,
        session_id: str,
        request: StreamChatInput,
        user_id: Optional[str],
        previous_turn_number: int = -1,
    ) -> None:
        """Persist the just-completed turn's @-references to the session side table.

        Stores the raw request path identifiers (not the resolved objects) so
        :meth:`ChatService.get_history` can echo them back for front-end display.
        ``previous_turn_number`` (captured before the run) gates the write so a
        run that added no new user turn never mis-attaches to the prior bubble.
        No-op when the turn carried no references; failures are swallowed.
        """
        context: Dict[str, Any] = {}
        if request.table_paths:
            context["table_paths"] = list(request.table_paths)
        if request.metric_paths:
            context["metric_paths"] = list(request.metric_paths)
        if request.sql_paths:
            context["sql_paths"] = list(request.sql_paths)
        if request.knowledge_paths:
            context["knowledge_paths"] = list(request.knowledge_paths)
        if not context:
            return
        try:
            self._session_manager(agent_config, user_id).save_user_message_context(
                session_id, context, previous_turn_number=previous_turn_number
            )
        except Exception:
            logger.debug("Failed to persist turn @-context for session %s", session_id, exc_info=True)

    async def _push_event(self, task: ChatTask, event: SSEEvent) -> None:
        """Append an event to the task buffer and notify consumers."""
        if isinstance(event.data, SSEMessageData):
            for part in event.data.payload.content:
                call_id = part.payload.get("callToolId")
                if call_id and (
                    part.type == "call-tool-result" or (part.type == "call-tool" and part.payload.get("preview"))
                ):
                    key = f"tool-result:{call_id}"
                    record = task.tool_result_contents.setdefault(
                        key,
                        {
                            "tool_call_id": call_id,
                            "parent_action_id": event.data.payload.parent_action_id,
                            "parts": [],
                        },
                    )
                    record["parts"] = [p for p in record["parts"] if p["type"] != part.type]
                    record["parts"].append(part.model_dump(mode="json"))
        logger.debug(f"Pushing event: {event}")
        async with task.condition:
            task.events.append(event)
            if self._max_completed_bytes is not None:
                task.replay_bytes += len(event.model_dump_json().encode("utf-8"))
            task.condition.notify_all()

    def _purge_expired_completed(self) -> None:
        """Remove completed tasks older than COMPLETED_TASK_TTL."""
        now = self._clock()
        expired = [
            sid
            for sid, t in self._completed_tasks.items()
            if t.completed_at is not None and now - t.completed_at >= self._completed_task_ttl
        ]
        for sid in expired:
            self._completed_tasks.pop(sid, None)
        if self._max_completed_tasks is not None:
            while len(self._completed_tasks) > self._max_completed_tasks:
                self._completed_tasks.pop(next(iter(self._completed_tasks)))
        if self._max_completed_bytes is not None:
            total = sum(t.replay_bytes for t in self._completed_tasks.values())
            while self._completed_tasks and total > self._max_completed_bytes:
                task = self._completed_tasks.pop(next(iter(self._completed_tasks)))
                total -= task.replay_bytes

    # ------------------------------------------------------------------
    # Node factory
    # ------------------------------------------------------------------

    def _create_node(
        self,
        agent_config: AgentConfig,
        subagent_id: Optional[str],
        node_id: str,
        user_id: Optional[str] = None,
        interactive: bool = True,
        session_id: Optional[str] = None,
    ) -> AgenticNode:
        """Create a fresh AgenticNode based on subagent_id (builtin name or custom DB ID).

        Delegates dispatch to :func:`datus.agent.node.node_factory.create_interactive_node`
        so the API path matches the CLI exactly: every built-in sub_agent is wired to
        its dedicated AgenticNode subclass, and custom sub_agents honour their
        ``node_class`` field (``gen_visual_report`` / ``gen_table`` / ``gen_visual_dashboard`` /
        ``gen_job`` / ``gen_skill`` / ``explore``) instead of always falling back
        to ``GenSQLAgenticNode``.

        ``user_id`` is propagated as the node ``scope`` so that session files
        are isolated per user under ``{session_dir}/{user_id}/``. ``session_id``
        becomes the on-disk session identifier (defaults to ``node_id``); the
        feedback flow passes a pre-copied id so the new node opens the cloned
        session file directly instead of mutating ``node.session_id`` later.
        """
        session_id = session_id if session_id is not None else node_id
        if self._node_factory is not None:
            node = self._node_factory(
                agent_config=agent_config,
                subagent_id=subagent_id,
                node_id=node_id,
                user_id=user_id,
                interactive=interactive,
                session_id=session_id,
            )
            if node is not None:
                return node

        from datus.agent.node.node_factory import create_interactive_node

        execution_mode: Literal["interactive", "workflow"] = "interactive" if interactive else "workflow"

        # ``agentic_nodes`` is keyed by sanitized node_name; the API receives the
        # custom sub_agent's UUID under the "id" field. Translate UUID -> name so
        # the factory's ``_resolve_node_class_type`` can look up node_class and
        # downstream tools can resolve scoped_context via sub_agent_config().
        node_name = subagent_id
        if subagent_id:
            for key, entry in (agent_config.agentic_nodes or {}).items():
                entry_id = entry.get("id") if isinstance(entry, dict) else getattr(entry, "id", None)
                if entry_id == subagent_id:
                    node_name = key
                    break

        return create_interactive_node(
            subagent_name=node_name,
            agent_config=agent_config,
            scope=user_id,
            execution_mode=execution_mode,
            node_id=node_id,
            session_id=session_id,
        )

    # ------------------------------------------------------------------
    # Per-request permission profile override
    # ------------------------------------------------------------------

    def _apply_permission_mode_override(
        self,
        node: AgenticNode,
        agent_config: AgentConfig,
        permission_mode: Optional[str],
    ) -> None:
        """Apply a per-request permission profile to the freshly created node.

        Switches ``node.permission_manager`` to ``permission_mode`` without
        touching ``agent_config.active_profile_name`` — the AgentConfig is
        shared by every concurrent request in the SaaS deployment, so
        mutating it would leak the override across users. The CLI's
        ``/profile`` flow can still mutate the global field because it
        owns the process exclusively; this API path cannot.

        Because the override lives on the node, a subagent built later from
        the same shared config does not see it — ``SubAgentTaskTool`` copies
        it down explicitly.

        See :func:`apply_profile_override` for the no-op and failure rules;
        a raise from there aborts the turn in ``_run_loop`` and emits an SSE
        error, which is the intended fail-closed behaviour.
        """
        from datus.tools.permission.profile_override import apply_profile_override

        apply_profile_override(
            getattr(node, "permission_manager", None),
            agent_config,
            permission_mode,
            subject=f"session={getattr(node, 'session_id', None)}",
        )

    # ------------------------------------------------------------------
    # Node input factory
    # ------------------------------------------------------------------

    def _create_node_input(
        self,
        user_message: str,
        current_node: AgenticNode,
        at_tables: List[TableSchema],
        at_metrics: List[Metric],
        at_sqls: List[ReferenceSql],
        at_hints: Optional[List[Dict[str, Any]]] = None,
        catalog: Optional[str] = None,
        database: Optional[str] = None,
        db_schema: Optional[str] = None,
        plan_mode: bool = False,
        source_session_id: Optional[str] = None,
        artifact_slug: Optional[str] = None,
    ):
        """Create node input based on node type.

        Delegates to :func:`datus.agent.node.node_factory.create_node_input` so
        the API path covers every AgenticNode subclass the CLI knows about
        (visual artifact nodes / Explore / SkillCreator / GenTable / GenJob in addition to
        the GenSQL / Semantic / SqlSummary / Feedback / Chat branches).
        """
        from datus.agent.node.node_factory import create_node_input

        node_agent_config = getattr(current_node, "agent_config", None)
        if not isinstance(node_agent_config, AgentConfig):
            node_agent_config = None
        if node_agent_config is None or not node_agent_config.runtime_db_context():
            catalog, database, db_schema = _fill_database_context(
                node_agent_config, catalog=catalog, database=database, schema=db_schema
            )

        return create_node_input(
            user_message=user_message,
            node=current_node,
            catalog=catalog,
            database=database,
            db_schema=db_schema,
            at_tables=at_tables,
            at_metrics=at_metrics,
            at_sqls=at_sqls,
            context_hints=at_hints,
            prompt_language="en",
            plan_mode=plan_mode,
            source_session_id=source_session_id,
            artifact_slug=artifact_slug,
        )

    # ------------------------------------------------------------------
    # @ reference resolution
    # ------------------------------------------------------------------

    async def _push_degraded_capability_warnings(self, task: ChatTask, node: AgenticNode, event_id: int) -> int:
        degraded = getattr(node, "degraded_capabilities", {}) or {}
        context_warning = degraded.get("context_search_tools")
        if not context_warning:
            return event_id

        await self._push_event(
            task,
            SSEEvent(
                id=event_id,
                event="message",
                data=SSEMessageData(
                    type=SSEDataType.CREATE_MESSAGE,
                    payload=SSEMessagePayload(
                        message_id=f"context-degraded-{uuid.uuid4().hex[:8]}",
                        role="assistant",
                        content=[
                            IMessageContent(
                                type="markdown",
                                payload={"content": context_warning},
                            )
                        ],
                    ),
                ),
                timestamp=now_utc_iso(),
            ),
        )
        return event_id + 1

    @staticmethod
    def _match_table_entry(flatten: Dict[str, Any], coordinates: Dict[str, str]) -> Optional[Dict[str, Any]]:
        """Allow an omitted metadata namespace only when the remaining match is unique."""
        candidates = [
            entry
            for entry in flatten.values()
            if entry.get("table_name") == coordinates["table_name"]
            and all(
                not provided or not entry.get(field) or entry[field] == provided
                for field, provided in coordinates.items()
            )
        ]
        return candidates[0] if len(candidates) == 1 else None

    @staticmethod
    def _none_to_empty(detail: Dict[str, Any]) -> Dict[str, Any]:
        """Coerce ``None`` values to ``""`` for typed-model construction.

        The path-scoped store returns optional string columns as ``None`` (e.g.
        a reference SQL with no ``comment`` / ``tags``), but Metric / ReferenceSql
        declare those as ``str``; ``from_dict``'s ``.get(k, "")`` doesn't catch a
        present-but-None value, so normalise here.
        """
        return {k: ("" if v is None else v) for k, v in detail.items()}

    @staticmethod
    def _split_subject_path(path: str) -> tuple[List[str], str]:
        """Split a subject-tree ref path into ``(subject_path, name)``.

        The canonical form is ``/``-joined (``Commerce/Orders/aov``). A path that
        contains no ``/`` is treated as an older ``.``-joined form and converted;
        a ``/``-joined path is trusted verbatim so a ``.`` inside a leaf name
        (``v1.2``) is preserved. The last segment is the leaf name.
        """
        normalized = path if "/" in path else path.replace(".", "/")
        segs = [s.strip().strip('"') for s in normalized.split("/") if s.strip()]
        if not segs:
            return [], ""
        return segs[:-1], segs[-1]

    def _resolve_at_context(
        self,
        agent_config: AgentConfig,
        table_paths: Optional[List[str]],
        metric_paths: Optional[List[str]],
        sql_paths: Optional[List[str]],
        knowledge_paths: Optional[List[str]] = None,
        *,
        sub_agent_name: Optional[str] = None,
    ) -> tuple[List[TableSchema], List[Metric], List[ReferenceSql], List[Dict[str, Any]]]:
        """Resolve @-reference paths to typed objects (+ look-up hints).

        Tables come from the schema-metadata completer with a name-only fallback.
        Metrics and reference SQL are resolved by EXACT subject path via
        non-vector, path-scoped store lookups — deliberately NOT the completer's
        vector search, which is empty until the KB is vectorised (and is slated
        for removal).

        Unresolved references inside the active scope become name and path hints.
        A metric hint does not load the metric runtime.
        """
        logger.info(
            "AT-CONTEXT resolving: table_paths=%s metric_paths=%s sql_paths=%s knowledge_paths=%s "
            "(project=%s, datasource=%s)",
            table_paths,
            metric_paths,
            sql_paths,
            knowledge_paths,
            getattr(agent_config, "project_name", None),
            getattr(agent_config, "current_datasource", None),
        )
        tables = self._resolve_table_paths(agent_config, table_paths)
        metrics, metric_hints = self._resolve_metric_paths(agent_config, metric_paths, sub_agent_name)
        sqls, sql_hints = self._resolve_sql_paths(agent_config, sql_paths, sub_agent_name)
        hints = metric_hints + sql_hints + self._knowledge_hints(knowledge_paths)
        logger.info(
            "AT-CONTEXT resolved: tables=%s metrics=%s sqls=%s hints=%s",
            [t.table_name for t in tables],
            [m.name for m in metrics],
            [s.name for s in sqls],
            [f"{h['kind']}:{h['name']}" for h in hints],
        )
        return tables, metrics, sqls, hints

    def _knowledge_hints(self, knowledge_paths: Optional[List[str]]) -> List[Dict[str, Any]]:
        """@Knowledge has no store loader yet — surface every ref as a hint."""
        hints: List[Dict[str, Any]] = []
        for path in knowledge_paths or []:
            subject_path, name = self._split_subject_path(path)
            if name:
                hints.append({"kind": "knowledge", "name": name, "subject_path": subject_path})
        return hints

    def _resolve_table_paths(self, agent_config: AgentConfig, table_paths: Optional[List[str]]) -> List[TableSchema]:
        tables: List[TableSchema] = []
        if not table_paths:
            return tables
        try:
            completer = AtReferenceCompleter(agent_config)
            completer.table_completer.reload_data()
            table_flatten = completer.table_completer.flatten_data
        except Exception as exc:
            logger.warning("Table completer unavailable; falling back to name-only @Table refs: %s", exc)
            table_flatten = {}
        for path in table_paths:
            try:
                coordinates = parse_table_name_parts(path, str(agent_config.db_type or ""))
                if not coordinates["table_name"]:
                    continue
                entry = table_flatten.get(path) or self._match_table_entry(table_flatten, coordinates)
                if not entry:
                    # The @-picker builds table paths from live introspection, so a
                    # picked table always exists even when the schema-metadata store
                    # is empty/stale (KB not indexed for this datasource). The prompt
                    # injection can use the selected path while describe_table
                    # reads the live columns.
                    logger.warning(
                        "Unresolved @Table path '%s' (%d indexed tables); using name-only reference. Sample keys: %s",
                        path,
                        len(table_flatten),
                        list(table_flatten.keys())[:5],
                    )
                    entry = {**coordinates, "identifier": path, "definition": ""}
                tables.append(TableSchema.from_dict({**entry, "reference_path": path}))
            except Exception as e:
                logger.warning(f"Failed to resolve table path '{path}': {e}")
        return tables

    def _resolve_metric_paths(
        self,
        agent_config: AgentConfig,
        metric_paths: Optional[List[str]],
        sub_agent_name: Optional[str] = None,
    ) -> tuple[List[Metric], List[Dict[str, Any]]]:
        metrics: List[Metric] = []
        hints: List[Dict[str, Any]] = []
        if not metric_paths:
            return metrics, hints
        allow_hint = _subject_hint_filter(agent_config, sub_agent_name, "metrics")
        try:
            from datus.storage.metric.store import MetricRAG

            rag = MetricRAG(agent_config, sub_agent_name=sub_agent_name)
        except Exception as exc:
            logger.warning("MetricRAG unavailable for @Metric references: %s", exc)
            rag = None
        for path in metric_paths:
            subject_path, name = self._split_subject_path(path)
            if not name:
                continue
            try:
                details = rag.get_metrics_detail(subject_path=subject_path, name=name) if rag else []
                if details:
                    metric = Metric.from_dict(self._none_to_empty(details[0]))
                    # Authoritative subject_path from the picked path (the store row
                    # may omit it), so the prompt can name where the metric lives.
                    metric.subject_path = subject_path
                    metrics.append(metric)
                    continue
                logger.warning("Unresolved @Metric path '%s'", path)
            except Exception as e:
                logger.warning("Failed to resolve metric path '%s': %s", path, e)
            if allow_hint(subject_path, name):
                hints.append({"kind": "metric", "name": name, "subject_path": subject_path})
        return metrics, hints

    def _resolve_sql_paths(
        self,
        agent_config: AgentConfig,
        sql_paths: Optional[List[str]],
        sub_agent_name: Optional[str] = None,
    ) -> tuple[List[ReferenceSql], List[Dict[str, Any]]]:
        sqls: List[ReferenceSql] = []
        hints: List[Dict[str, Any]] = []
        if not sql_paths:
            return sqls, hints
        allow_hint = _subject_hint_filter(agent_config, sub_agent_name, "sqls")
        try:
            from datus.storage.reference_sql.store import ReferenceSqlRAG

            store = ReferenceSqlRAG(agent_config, sub_agent_name=sub_agent_name)
        except Exception as exc:
            logger.warning("ReferenceSqlRAG unavailable for @Sql references: %s", exc)
            store = None
        for path in sql_paths:
            subject_path, name = self._split_subject_path(path)
            if not name:
                continue
            try:
                details = store.get_reference_sql_detail(subject_path=subject_path, name=name) if store else []
                if details:
                    ref = ReferenceSql.from_dict(self._none_to_empty(details[0]))
                    ref.subject_path = subject_path
                    sqls.append(ref)
                    continue
                logger.warning("Unresolved @Sql path '%s'", path)
            except Exception as e:
                logger.warning("Failed to resolve sql path '%s': %s", path, e)
            if allow_hint(subject_path, name):
                hints.append({"kind": "reference_sql", "name": name, "subject_path": subject_path})
        return sqls, hints
