"""Tally subagent and tool calls across one chat turn.

Every model backend streams a tool call as a PROCESSING action keyed by its
call id, then a ``complete_<call_id>`` action carrying SUCCESS / FAILED.
Subagent actions are forwarded into the parent's stream at ``depth=1`` with
``parent_action_id`` pointing at the ``task()`` call that spawned them, so a
single pass over the parent's stream sees both levels.

Calls are paired by id rather than counted on completion alone: a call that
started but never completed (turn stopped, permission denied, run crashed) is
reported as ``interrupted`` instead of silently vanishing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from datus.api.hooks.turn_stats_hooks import (
    SubagentCallStat,
    SubagentEntry,
    SubagentKind,
    ToolAttemptStats,
    ToolCaller,
    ToolCallOutcome,
    ToolCallStat,
    TurnStatus,
)
from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus
from datus.tools.registry.tool_registry import known_tool_category
from datus.utils.constants import SYS_SUB_AGENTS

TASK_TOOL_NAME = "task"
_COMPLETE_PREFIX = "complete_"
# Addressable by name like SYS_SUB_AGENTS but kept out of that set.
_EXTRA_BUILTIN_AGENTS = frozenset({"explore", "ask_report", "ask_dashboard"})

SubagentResolver = Callable[[str], Tuple[str, SubagentKind]]
_ToolSequence = Tuple[str, ToolCaller, Optional[str]]
_ToolInvocationKey = Tuple[Optional[str], str]


@dataclass
class _ToolInvocation:
    name: str
    caller: ToolCaller
    start: datetime
    outcome: ToolCallOutcome = "interrupted"
    after_first_failure: bool = False


def resolve_subagent(agent_config: Any, name_or_id: str) -> Tuple[str, SubagentKind]:
    """Map a subagent name (or custom DB id) to ``(root_type, kind)``.

    Built-ins report under their own name. A custom subagent reports under the
    ``node_class`` it derives from, so statistics never fan out by user-chosen
    names. Unknown names fall back to ``gen_sql`` — the node factory's default.
    """
    if name_or_id in SYS_SUB_AGENTS or name_or_id in _EXTRA_BUILTIN_AGENTS:
        return name_or_id, "builtin"

    entry = _find_agentic_node(agent_config, name_or_id)
    node_class = _entry_field(entry, "node_class") or _entry_field(entry, "type")
    return (node_class or "gen_sql"), "custom"


def _find_agentic_node(agent_config: Any, name_or_id: str) -> Any:
    nodes = getattr(agent_config, "agentic_nodes", None) or {}
    if name_or_id in nodes:
        return nodes[name_or_id]
    for entry in nodes.values():
        if _entry_field(entry, "id") == name_or_id:
            return entry
    return None


def _entry_field(entry: Any, key: str) -> Optional[str]:
    if entry is None:
        return None
    value = entry.get(key) if isinstance(entry, dict) else getattr(entry, key, None)
    return value if isinstance(value, str) and value else None


def _elapsed_ms(start: Optional[datetime], end: Optional[datetime] = None) -> int:
    if start is None:
        return 0
    return max(0, int(((end or datetime.now()) - start).total_seconds() * 1000))


def _task_subagent_name(action: ActionHistory) -> Optional[str]:
    """Read the ``type`` argument off a ``task()`` call's start action."""
    payload = action.input if isinstance(action.input, dict) else {}
    arguments = payload.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (TypeError, ValueError):
            return None
    if not isinstance(arguments, dict):
        return None
    name = arguments.get("type")
    return name if isinstance(name, str) and name else None


class TurnStatsCollector:
    """Accumulates one turn's calls from the parent node's action stream."""

    def __init__(self, resolve: SubagentResolver, top_level_caller: ToolCaller = "main"):
        """``top_level_caller`` is who the depth-0 node is: ``"subagent"`` when the
        user is chatting with a subagent directly, since that node is then the
        subagent itself rather than the main agent."""
        self._resolve = resolve
        self._top_level_caller: ToolCaller = top_level_caller
        self._tools: Dict[Tuple[str, ToolCaller], ToolCallStat] = {}
        self._subagents: Dict[Tuple[str, SubagentKind, SubagentEntry], SubagentCallStat] = {}
        self._pending_tools: Dict[_ToolInvocationKey, _ToolInvocation] = {}
        self._completed_tools: set[_ToolInvocationKey] = set()
        # Store only the first two invocations per tool and execution branch.
        self._sequences: Dict[_ToolSequence, List[_ToolInvocation]] = {}
        self._unknown_sequences: set[_ToolSequence] = set()
        # task() call_id -> (root type, kind, start time)
        self._pending_tasks: Dict[str, Tuple[str, SubagentKind, datetime]] = {}
        # task() call_id -> tools its subagent started
        self._task_tool_calls: Dict[str, int] = {}
        # Tools the depth-0 node started (the direct subagent's own calls).
        self._top_level_tool_calls = 0

    def observe(self, action: ActionHistory) -> None:
        if action.role != ActionRole.TOOL or not action.action_id:
            return

        if action.action_id.startswith(_COMPLETE_PREFIX):
            self._on_complete(action, action.action_id[len(_COMPLETE_PREFIX) :])
        elif action.status == ActionStatus.PROCESSING:
            self._on_start(action)

    def _on_start(self, action: ActionHistory) -> None:
        call_id = action.action_id
        key = (self._branch(action), call_id)
        if key in self._pending_tools or key in self._completed_tools:
            return

        top_level = not action.depth
        caller: ToolCaller = self._top_level_caller if top_level else "subagent"
        invocation = _ToolInvocation(action.action_type, caller, action.start_time)
        self._pending_tools[key] = invocation
        sequence = self._sequence(action, caller)
        if sequence is not None:
            attempts = self._sequences.setdefault(sequence, [])
            if len(attempts) < 2:
                invocation.after_first_failure = bool(attempts and attempts[0].outcome == "failed")
                attempts.append(invocation)
        if top_level:
            self._top_level_tool_calls += 1
        elif action.parent_action_id in self._task_tool_calls:
            self._task_tool_calls[action.parent_action_id] += 1

        if top_level and action.action_type == TASK_TOOL_NAME:
            name = _task_subagent_name(action)
            if name:
                root, kind = self._resolve(name)
                self._pending_tasks[call_id] = (root, kind, action.start_time)
                self._task_tool_calls[call_id] = 0

    def _on_complete(self, action: ActionHistory, call_id: str) -> None:
        key = (self._branch(action), call_id)
        if key in self._completed_tools:
            return
        self._completed_tools.add(key)
        pending = self._pending_tools.pop(key, None)
        caller: ToolCaller = pending.caller if pending else ("subagent" if action.depth else self._top_level_caller)
        start = pending.start if pending else action.start_time
        failed = action.status == ActionStatus.FAILED
        duration = _elapsed_ms(start, action.end_time)

        if pending:
            pending.outcome = "failed" if failed else "success"
        else:
            # An unpaired result still counts in totals, but its ordinal is unknown.
            sequence = self._sequence(action, caller)
            if sequence is not None:
                self._unknown_sequences.add(sequence)

        stat = self._tool(action.action_type, caller)
        stat.calls += 1
        stat.duration_ms += duration
        if failed:
            stat.failed += 1
        else:
            stat.success += 1

        if action.depth or action.action_type != TASK_TOOL_NAME:
            return
        task = self._pending_tasks.pop(call_id, None)
        if task:
            root, kind, task_start = task
            sub = self._subagent(root, kind, "dispatch")
            sub.calls += 1
            sub.duration_ms += _elapsed_ms(task_start, action.end_time)
            sub.tool_calls += self._task_tool_calls.pop(call_id, 0)
            if failed:
                sub.failed += 1
            else:
                sub.success += 1

    def finalize(
        self,
        status: TurnStatus,
        duration_ms: int,
        direct: Optional[Tuple[str, SubagentKind]] = None,
    ) -> Tuple[List[SubagentCallStat], List[ToolCallStat]]:
        """Close out the turn: anything still pending was interrupted.

        ``direct`` is the ``(root_type, kind)`` of the subagent the user is
        chatting with directly, recorded as one invocation of that subagent.
        """
        now = datetime.now()
        for invocation in self._pending_tools.values():
            stat = self._tool(invocation.name, invocation.caller)
            stat.calls += 1
            stat.interrupted += 1
            stat.duration_ms += _elapsed_ms(invocation.start, now)
        self._pending_tools.clear()

        for call_id, (root, kind, start) in self._pending_tasks.items():
            sub = self._subagent(root, kind, "dispatch")
            sub.calls += 1
            sub.interrupted += 1
            sub.duration_ms += _elapsed_ms(start, now)
            sub.tool_calls += self._task_tool_calls.get(call_id, 0)
        self._pending_tasks.clear()

        if direct:
            root, kind = direct
            sub = self._subagent(root, kind, "direct")
            sub.calls += 1
            sub.duration_ms += duration_ms
            sub.tool_calls += self._top_level_tool_calls
            if status == "completed":
                sub.success += 1
            elif status == "error":
                sub.failed += 1
            else:
                sub.interrupted += 1

        for (name, caller, parent), attempts in self._sequences.items():
            if (name, caller, parent) in self._unknown_sequences:
                continue
            stat = self._tool(name, caller)
            if stat.attempts is None:
                stat.attempts = ToolAttemptStats()
            stat.attempts.first.record(attempts[0].outcome)
            if len(attempts) > 1:
                second = attempts[1]
                stat.attempts.second.record(second.outcome)
                if second.after_first_failure:
                    stat.attempts.after_first_failure.record(second.outcome)
        self._sequences.clear()

        # Looked up at the end: subagent nodes register their tools as they run.
        for stat in self._tools.values():
            stat.group = known_tool_category(stat.name) or ""
        return list(self._subagents.values()), list(self._tools.values())

    @staticmethod
    def _branch(action: ActionHistory) -> Optional[str]:
        return action.parent_action_id if action.depth else None

    @staticmethod
    def _sequence(action: ActionHistory, caller: ToolCaller) -> Optional[_ToolSequence]:
        branch = TurnStatsCollector._branch(action)
        if action.depth and not branch:
            return None
        return (action.action_type, caller, branch)

    def _tool(self, name: str, caller: ToolCaller) -> ToolCallStat:
        key = (name, caller)
        if key not in self._tools:
            self._tools[key] = ToolCallStat(name=name, caller=caller)
        return self._tools[key]

    def _subagent(self, name: str, kind: SubagentKind, entry: SubagentEntry) -> SubagentCallStat:
        key = (name, kind, entry)
        if key not in self._subagents:
            self._subagents[key] = SubagentCallStat(name=name, kind=kind, entry=entry)
        return self._subagents[key]
