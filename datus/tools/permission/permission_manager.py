# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Permission manager for unified permission control.

Provides permission checking and filtering for all tools, MCP servers, and skills
following Claude Code and OpenCode patterns.
"""

import logging
import threading
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, List, Optional

from datus.tools.permission.live_profile import LivePermissionProfile, guard_approval
from datus.tools.permission.permission_config import PermissionConfig, PermissionLevel, PermissionRule
from datus.tools.permission.profiles import get_profile

if TYPE_CHECKING:
    from datus.tools.func_tool.base import Tool
    from datus.tools.permission.bash_rules import BashCommandRules

logger = logging.getLogger(__name__)


class PermissionManager:
    """Unified permission manager for all tools, MCP, and skills.

    Handles permission checking, tool filtering, and user confirmation for ASK permissions.

    The permission system:
    1. Evaluates rules in order (last match wins)
    2. DENY permissions hide tools from system prompt (LLM never sees them)
    3. ASK permissions prompt user for confirmation before execution
    4. Node-specific overrides layer on top of global config

    Example usage:
        manager = PermissionManager(
            global_config=agent_config.permissions_config,
            node_overrides={"chatbot": chatbot_permissions}
        )

        # Check permission before tool execution
        perm = manager.check_permission("db_tools", "execute_sql", "chatbot")
        if perm == PermissionLevel.DENY:
            return error
        elif perm == PermissionLevel.ASK:
            approved = await manager.request_confirmation(...)
    """

    def __init__(
        self,
        global_config: Optional[PermissionConfig] = None,
        node_overrides: Optional[Dict[str, PermissionConfig]] = None,
        active_profile: str = "normal",
        plugin_bash_rules: Optional[Dict[str, "BashCommandRules"]] = None,
        project_bash_allows: Optional[List[str]] = None,
        project_sql_allows: Optional[List[str]] = None,
    ):
        """Initialize the permission manager.

        Args:
            global_config: Global permission configuration. Typically the
                result of ``profile_base.merge_with(user_rules)`` built by
                :meth:`AgentConfig._init_permissions_config`.
            node_overrides: Per-node permission overrides (node_name -> config).
            active_profile: Name of the currently active profile. The rules
                baked into ``global_config`` are authoritative; this string
                is what the status bar displays and what :meth:`switch_profile`
                mutates. Defaults to ``"normal"``.
            plugin_bash_rules: Per-profile bash rules declared by installed
                plugins (``AgentConfig.plugin_bash_rules``). NOT applied at
                init — the incoming ``global_config`` already carries the
                active profile's plugin rules — but kept so
                :meth:`switch_profile` can re-apply them for the new profile.
            project_bash_allows: Patterns granted at project scope
                (``./.datus/config.yml`` ``bash_allow``). Besides riding the
                normal allow-list merge, these are kept as an exact-match
                grant set that lets the hook bypass an *ask-rule* hit whose
                matched pattern the project explicitly allowed — plain allow
                entries cannot beat ask rules at evaluation time.
            project_sql_allows: SQL statement kinds granted at project scope
                (``./.datus/config.yml`` ``sql_allow``). Exact-match grant set
                consulted by ``PermissionHooks._handle_sql_permission`` to
                auto-allow a statement kind before prompting; never merged
                into rules.
        """
        # Copy the incoming config — ``get_profile`` returns shared module-level
        # objects, and ``add_persistent_rule`` mutates ``global_config.rules``
        # via ``insert(0, …)``. Without copying, every manager would share the
        # same rules list and leak persistent rules into unrelated nodes.
        self.global_config = self._copy_config(global_config) if global_config else PermissionConfig()
        self.node_overrides = node_overrides or {}
        self.active_profile = active_profile
        self.live_profile: LivePermissionProfile | None = None
        self._permission_callback: Optional[Callable[[str, str, Dict[str, Any]], Awaitable[bool]]] = None

        # Serializes mutations of the runtime permission state
        # (``global_config``, ``_session_approvals``, ``_persistent_rules``,
        # ``_persistent_bash_allows``) against the reads on the permission-check
        # path. The Ctrl+P shortcut runs :meth:`switch_profile` on the TUI event
        # loop (main thread) while ``check_permission`` /
        # ``request_user_confirmation`` run on the agent's background loop thread,
        # so these would otherwise race. Reentrant because guarded methods call
        # one another (e.g. ``switch_profile`` -> ``_install_bash_allow``). Never
        # held across ``await``.
        self._state_lock = threading.RLock()

        # Cache for session-approved permissions (tool_category.tool_name -> approved)
        self._session_approvals: Dict[str, bool] = {}

        # Rules injected at runtime that must survive profile switches.
        # A ``/profile dangerous`` switch rebuilds ``global_config`` and would
        # silently drop runtime-injected rules without this list.
        self._persistent_rules: List[PermissionRule] = []

        # Bash allow patterns granted via "allow (project)" this session.
        # Mirrors ``_persistent_rules``: replayed after ``switch_profile``
        # rebuilds ``global_config`` so the grant survives a /permission
        # switch (the on-disk ``.datus/config.yml`` copy covers restarts).
        self._persistent_bash_allows: List[str] = []

        # Per-profile plugin-declared bash rules, re-applied on every
        # ``switch_profile`` rebuild (a rebuild starts from the bare profile
        # singleton and would silently drop them otherwise).
        self._plugin_bash_rules: Dict[str, "BashCommandRules"] = dict(plugin_bash_rules or {})

        # Exact-match project grants (``.datus/config.yml`` bash_allow, plus
        # anything granted via "allow (project)" this session). Consulted by
        # the hook to bypass ask-rule hits the project explicitly allowed;
        # unaffected by profile switches — the on-disk grant is user intent.
        self._project_bash_grants: set = set(project_bash_allows or [])

        # Exact-match project SQL statement-kind grants (``.datus/config.yml``
        # sql_allow, plus "allow (project)" prompt choices this session).
        # Like bash grants, unaffected by profile switches; unlike bash
        # grants, never installed into ``global_config`` — the SQL gate
        # consults this set directly.
        self._project_sql_grants: set = {
            k.strip().lower() for k in (project_sql_allows or []) if isinstance(k, str) and k.strip()
        }

        logger.debug(
            f"PermissionManager initialized: profile={self.active_profile}, "
            f"{len(self.global_config.rules)} global rules"
        )

    @staticmethod
    def _copy_config(config: PermissionConfig) -> PermissionConfig:
        """Return a shallow copy of a ``PermissionConfig`` with a fresh rules list.

        Only copies when the input is actually a ``PermissionConfig``. Some
        unit tests stub ``agent_config.permissions_config`` with a
        ``MagicMock`` — reconstructing a ``PermissionConfig`` around mocked
        attributes would fail Pydantic validation, so fall back to returning
        the input untouched. The copy semantic only matters when the source
        is a real profile singleton anyway.
        """
        if not isinstance(config, PermissionConfig):
            return config
        return PermissionConfig(
            default_permission=config.default_permission,
            rules=list(config.rules),
            # Deep copy so runtime mutations (add_project_bash_allow) never
            # bleed into the shared profile singletons in profiles.py.
            bash_commands=config.bash_commands.model_copy(deep=True) if config.bash_commands else None,
            sql_statements=config.sql_statements.model_copy(deep=True) if config.sql_statements else None,
            auto_review=config.auto_review.model_copy(deep=True),
        )

    def set_permission_callback(self, callback: Callable[[str, str, Dict[str, Any]], Awaitable[bool]]) -> None:
        """Set callback for ASK permission user prompts.

        Args:
            callback: Async function(tool_category, tool_name, context) -> bool
        """
        self._permission_callback = callback

    def get_effective_config(self, node_name: str) -> PermissionConfig:
        """Get effective permission config for a node (global + overrides).

        Node overrides without an explicit ``default`` / ``default_permission``
        key inherit the profile base's default instead of ``PermissionConfig.from_dict``'s
        built-in ``allow`` — otherwise an ``agentic_nodes.<name>.permissions.rules``
        block quietly flips the node into ALLOW mode and bypasses the
        surrounding profile posture.
        """
        node_override = self.node_overrides.get(node_name)

        # Hold the lock across the read + merge so a concurrent
        # :meth:`switch_profile` (Ctrl+P on the TUI thread) can never expose a
        # half-rebuilt ``global_config`` (e.g. after the rebind but before
        # persistent safeguard rules are re-injected).
        with self._state_lock:
            # Convert dict to PermissionConfig if needed
            if node_override is not None and isinstance(node_override, dict):
                raw = node_override
                if "default" not in raw and "default_permission" not in raw:
                    dp = self.global_config.default_permission
                    raw = {
                        **raw,
                        "default_permission": dp.value if hasattr(dp, "value") else dp,
                    }
                node_override = PermissionConfig.from_dict(raw)

            return self.global_config.merge_with(node_override)

    def check_permission(
        self,
        tool_category: str,
        tool_name: str,
        node_name: str,
    ) -> PermissionLevel:
        """Check permission for a tool invocation.

        Evaluation order:
        1. Global rules (first to last)
        2. Node-specific override rules (first to last)

        Last matching rule wins. DENY takes precedence at same specificity.

        Args:
            tool_category: Category of the tool (db_tools, mcp, skills, etc.)
            tool_name: Name of the specific tool or skill
            node_name: Name of the current agentic node

        Returns:
            PermissionLevel (ALLOW, DENY, or ASK)
        """
        effective_config = self.get_effective_config(node_name)

        # Start with default permission
        result = effective_config.default_permission

        # Evaluate rules in order (last match wins)
        for rule in effective_config.rules:
            if self._rule_matches(rule, tool_category, tool_name):
                result = rule.permission
                logger.debug(
                    f"Permission rule matched: {rule.tool}.{rule.pattern} -> {rule.permission} "
                    f"for {tool_category}.{tool_name}"
                )

        logger.debug(f"Permission check: {tool_category}.{tool_name} @ {node_name} = {result}")
        return result

    def _rule_matches(self, rule: PermissionRule, tool_category: str, tool_name: str) -> bool:
        """Check if a permission rule matches the given tool.

        Supports glob patterns:
        - "*" matches everything
        - "db_tools" matches category exactly
        - "execute_*" matches tools starting with "execute_"
        - "dangerous-*" matches skills with that prefix

        Args:
            rule: Permission rule to check
            tool_category: Category of the tool
            tool_name: Name of the tool

        Returns:
            True if rule matches
        """
        return rule.matches(tool_category, tool_name)

    def filter_available_tools(
        self,
        tools: List["Tool"],
        node_name: str,
        tool_category: Optional[str] = None,
    ) -> List["Tool"]:
        """Filter tools list, hiding DENY tools from system prompt.

        DENY tools are completely hidden - the LLM never knows they exist.
        ALLOW and ASK tools are included.

        Args:
            tools: List of available tools
            node_name: Name of the current agentic node
            tool_category: Optional explicit tool category. Callers that know
                the category (e.g. from ``ToolRegistry``) should pass it;
                otherwise the ``tools`` catch-all applies, matching the
                fallback in ``PermissionHooks._get_category_and_pattern``.

        Returns:
            Filtered list of tools (DENY removed)
        """
        filtered = []
        for tool in tools:
            category = tool_category or "tools"

            permission = self.check_permission(category, tool.name, node_name)

            if permission != PermissionLevel.DENY:
                filtered.append(tool)
            else:
                logger.debug(f"Tool {tool.name} hidden due to DENY permission for node {node_name}")

        logger.debug(f"Filtered tools: {len(filtered)}/{len(tools)} visible for node {node_name}")
        return filtered

    def filter_available_skills(
        self,
        skills: List[Any],  # List[SkillMetadata]
        node_name: str,
    ) -> List[Any]:
        """Filter skills list, hiding DENY skills from system prompt.

        DENY skills are completely hidden from <available_skills>.

        Args:
            skills: List of SkillMetadata objects
            node_name: Name of the current agentic node

        Returns:
            Filtered list of skills (DENY removed)
        """
        filtered = []
        for skill in skills:
            permission = self.check_permission("skills", skill.name, node_name)

            if permission != PermissionLevel.DENY:
                filtered.append(skill)
            else:
                logger.debug(f"Skill {skill.name} hidden due to DENY permission for node {node_name}")

        logger.debug(f"Filtered skills: {len(filtered)}/{len(skills)} visible for node {node_name}")
        return filtered

    async def request_user_confirmation(
        self,
        tool_category: str,
        tool_name: str,
        context: Dict[str, Any],
    ) -> bool:
        """Request user confirmation for ASK permission.

        Args:
            tool_category: Category of the tool
            tool_name: Name of the tool
            context: Additional context (arguments, etc.)

        Returns:
            True if user approved, False otherwise
        """
        # Check session cache first. Single locked ``get`` so a concurrent
        # ``switch_profile`` clearing ``_session_approvals`` cannot slip between
        # a membership test and the lookup (which would raise ``KeyError``). The
        # lock is released before awaiting the callback below.
        cache_key = f"{tool_category}.{tool_name}"
        with self._state_lock:
            cached = self._session_approvals.get(cache_key)
        if cached is not None:
            return cached

        if not self._permission_callback:
            logger.warning(f"ASK permission for {cache_key} but no callback set, defaulting to deny")
            return False

        try:
            approved = await self._permission_callback(tool_category, tool_name, context)
            logger.info(f"User {'approved' if approved else 'rejected'} {cache_key}")
            return approved
        except Exception as e:
            logger.error(f"Permission callback failed for {cache_key}: {e}")
            return False

    def approve_for_session(self, tool_category: str, tool_name: str) -> None:
        """Mark a tool as approved for the rest of the session.

        Used when user selects "always" for an ASK permission.

        Args:
            tool_category: Category of the tool
            tool_name: Name of the tool
        """
        cache_key = f"{tool_category}.{tool_name}"
        with guard_approval(self.live_profile) as current:
            if not current:
                return
            with self._state_lock:
                self._session_approvals[cache_key] = True
        logger.debug(f"Session approval granted for {cache_key}")

    def clear_session_approvals(self) -> None:
        """Clear all session approvals (e.g., on session end)."""
        with self._state_lock:
            self._session_approvals.clear()

    def add_persistent_rule(self, rule: PermissionRule) -> None:
        """Register a rule that must survive future ``switch_profile`` calls.

        Used by nodes that inject belt-and-braces safeguards after setup.
        Without this, a runtime ``/profile dangerous`` rebuild of
        ``global_config`` would silently drop the injected rule.
        """
        with self._state_lock:
            self._persistent_rules.append(rule)
            # Also install immediately so the current session picks it up.
            if not any(r.tool == rule.tool and r.pattern == rule.pattern for r in self.global_config.rules):
                self.global_config.rules.insert(0, rule)

    def _install_bash_allow(self, pattern: str) -> None:
        """Add a bash allow pattern to the live ``global_config`` in place."""
        from datus.tools.permission.bash_rules import BashCommandRules

        with self._state_lock:
            if self.global_config.bash_commands is None:
                self.global_config.bash_commands = BashCommandRules(allow=[pattern])
            elif pattern not in self.global_config.bash_commands.allow:
                self.global_config.bash_commands.allow.append(pattern)

    def add_project_bash_allow(self, pattern: str, project_root: Optional[str] = None) -> bool:
        """Grant a bash command prefix at project scope ("allow (project)").

        Three effects:
        1. Persist the pattern to ``./.datus/config.yml`` (``bash_allow`` key)
           so it survives restarts — future sessions pick it up through
           ``_apply_project_override`` at config load time.
        2. Install it into the live ``global_config`` immediately.
        3. Record it in ``_persistent_bash_allows`` so a runtime
           ``switch_profile`` rebuild does not drop it.

        Returns True when the pattern was persisted to disk; False when the
        write failed (read-only checkout, etc.) — the in-memory grant still
        applies, so callers may degrade to a session-level approval message.
        A retired permission gate skips both the grant and the write.
        """
        with guard_approval(self.live_profile) as current:
            if not current:
                return False
            with self._state_lock:
                self._install_bash_allow(pattern)
                if pattern not in self._persistent_bash_allows:
                    self._persistent_bash_allows.append(pattern)
                self._project_bash_grants.add(pattern)

        try:
            from datus.configuration.project_config import append_project_bash_allow

            append_project_bash_allow(pattern, project_root or ".")
            logger.info(f"Project-level bash allow persisted: {pattern!r}")
            return True
        except Exception as e:
            logger.warning(f"Failed to persist project bash allow {pattern!r}: {e}; grant applies to this session only")
            return False

    def has_project_bash_grant(self, pattern: Optional[str]) -> bool:
        """True when ``pattern`` was granted at project scope (exact match).

        Used by the hook to let a project grant bypass an ask-rule hit: the
        grant string is the matched pattern itself, so equality — not glob
        matching — is the contract. A broader hand-written allow never
        silences a narrower ask rule.
        """
        return bool(pattern) and pattern in self._project_bash_grants

    def add_project_sql_allow(self, kind: str, project_root: Optional[str] = None) -> bool:
        """Grant a SQL statement kind at project scope ("allow (project)").

        Two effects (no ``global_config`` install — the SQL gate consults the
        grant set directly, so nothing needs to survive a config rebuild):
        1. Add the kind to the in-memory ``_project_sql_grants`` set.
        2. Persist it to ``./.datus/config.yml`` (``sql_allow`` key) so future
           sessions pick it up through ``_apply_project_override``.

        Returns True when the kind was persisted to disk; False when the
        write failed (read-only checkout, etc.) — the in-memory grant still
        applies, so callers may degrade to a session-level approval message.
        A retired permission gate skips both the grant and the write.
        """
        kind = kind.strip().lower()
        with guard_approval(self.live_profile) as current:
            if not current:
                return False
            with self._state_lock:
                self._project_sql_grants.add(kind)

        try:
            from datus.configuration.project_config import append_project_sql_allow

            append_project_sql_allow(kind, project_root or ".")
            logger.info(f"Project-level sql allow persisted: {kind!r}")
            return True
        except Exception as e:
            logger.warning(f"Failed to persist project sql allow {kind!r}: {e}; grant applies to this session only")
            return False

    def has_project_sql_grant(self, kind: Optional[str]) -> bool:
        """True when statement ``kind`` was granted at project scope.

        Exact match, like :meth:`has_project_bash_grant`: the grant string is
        the concrete kind produced by ``parse_sql_statement_kind`` (e.g.
        ``"drop"``), so a grant can never widen to a different kind.
        """
        return bool(kind) and kind.strip().lower() in self._project_sql_grants

    def is_plugin_ask_pattern(self, pattern: Optional[str]) -> bool:
        """True when ``pattern`` is an ask rule declared by a plugin for the
        active profile.

        The confirmation prompt offers "allow (project)" for these — a plugin
        ask is a third-party default the user may relax per project — but not
        for ask rules the user wrote in agent.yml (those are the user's own
        explicit posture; relaxing them belongs in their config).
        """
        if not pattern:
            return False
        plugin_rules = self._plugin_bash_rules.get(self.active_profile)
        return plugin_rules is not None and pattern in plugin_rules.ask

    def switch_profile(
        self,
        profile_name: str,
        user_overrides: Optional[PermissionConfig] = None,
    ) -> None:
        """Switch to a different permission profile at runtime.

        Replaces ``global_config`` with ``get_profile(profile_name)`` merged
        with ``user_overrides`` (if any), updates ``active_profile``, and
        clears ``_session_approvals`` so prior ``always-allow`` grants never
        leak across profiles (spec decision #7). Any rules registered via
        :meth:`add_persistent_rule` are re-applied after the rebuild so
        runtime safeguards (chat's bash ASK, etc.) don't get dropped.

        Args:
            profile_name: One of ``"normal"``, ``"auto"``, ``"dangerous"``.
            user_overrides: Optional user rules to layer on top (typically
                reconstructed from ``agent.yml``'s ``permissions.rules``).

        Raises:
            DatusException: if ``profile_name`` is not a known profile.
        """
        try:
            base = get_profile(profile_name)
        except ValueError as exc:
            from datus.utils.exceptions import DatusException, ErrorCode

            raise DatusException(
                code=ErrorCode.COMMON_CONFIG_ERROR,
                message_args={"config_error": str(exc)},
            ) from exc
        # Hold the lock across the whole rebuild so the permission-check path
        # (``get_effective_config`` / ``request_user_confirmation`` on the agent
        # background thread) never observes a partially-applied switch: the
        # ``global_config`` rebind, persistent-rule re-injection, bash-allow
        # replay, profile rename and approval clear all publish atomically.
        with self._state_lock:
            # Copy before merging/mutating — ``get_profile`` returns shared
            # module-level configs and ``merge_with`` without overrides returns
            # the same instance, so mutating ``global_config.rules`` below would
            # corrupt the singleton.
            base_copy = self._copy_config(base)
            # Re-apply plugin-declared bash rules for the new profile BEFORE user
            # overrides — a rebuild starts from the bare profile singleton, which
            # never carries them. Order matters: ``build_effective_config`` (startup)
            # layers plugin rules into the profile base and only then merges user
            # rules, so merging in the same order here keeps runtime ``/profile``
            # switches identical to startup — same-kind ask patterns then bucket and
            # match project grants the same way. Same ``bash_commands is not None``
            # guard: ``dangerous`` intentionally has no command-level ruleset and
            # stays fully open.
            plugin_rules = self._plugin_bash_rules.get(profile_name)
            if plugin_rules is not None and base_copy.bash_commands is not None:
                base_copy.bash_commands = base_copy.bash_commands.merge_with(plugin_rules)
            self.global_config = base_copy.merge_with(user_overrides) if user_overrides else base_copy
            # Re-inject persistent rules at the front so last-match-wins still
            # lets explicit YAML rules override them, while bare profile defaults
            # don't clobber their safety posture.
            for rule in self._persistent_rules:
                if not any(r.tool == rule.tool and r.pattern == rule.pattern for r in self.global_config.rules):
                    self.global_config.rules.insert(0, rule)
            # Re-apply project-scope bash allows granted earlier this session —
            # but only when the rebuilt config already carries a command-level
            # ruleset. Installing one where the profile intentionally left
            # ``bash_commands`` unset (``dangerous``) would flip its documented
            # zero-friction bash posture and start force-ASKing wrapper commands.
            if self.global_config.bash_commands is not None:
                for pattern in self._persistent_bash_allows:
                    self._install_bash_allow(pattern)
            self.active_profile = profile_name
            self._session_approvals.clear()
        logger.info(
            f"Profile switched to '{profile_name}': "
            f"{len(self.global_config.rules)} effective rules, "
            f"session approvals cleared"
        )

    def get_permission_summary(self, node_name: str) -> Dict[str, Any]:
        """Get a summary of permissions for debugging.

        Args:
            node_name: Name of the agentic node

        Returns:
            Dictionary with permission summary
        """
        effective_config = self.get_effective_config(node_name)
        return {
            "node_name": node_name,
            "default_permission": effective_config.default_permission.value,
            "rule_count": len(effective_config.rules),
            "rules": [
                {"tool": r.tool, "pattern": r.pattern, "permission": r.permission.value} for r in effective_config.rules
            ],
            "session_approvals": list(self._session_approvals.keys()),
        }
