# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Skill manager for coordinating skill discovery, permissions, and loading.

High-level coordinator that combines SkillRegistry with PermissionManager
to provide a unified interface for skill operations.
"""

import filecmp
import fnmatch
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape
from xml.sax.saxutils import quoteattr as xml_quoteattr

from datus.tools.permission.permission_config import PermissionLevel
from datus.tools.skill_tools.skill_config import SkillConfig, SkillMetadata
from datus.tools.skill_tools.skill_registry import (
    MARKETPLACE_RECEIPT,
    MARKETPLACE_TRANSACTION_PREFIX,
    SkillRegistry,
    marketplace_transaction,
    marketplace_write_lock,
)

if TYPE_CHECKING:
    from datus.configuration.agent_config import AgentConfig
    from datus.tools.permission.permission_manager import PermissionManager

logger = logging.getLogger(__name__)


class SkillManager:
    """High-level skill manager coordinating registry and permissions.

    Provides a unified interface for:
    - Discovering available skills (filtered by permissions)
    - Loading skill content (with permission checks)
    - Generating XML context for system prompts
    - Filtering skills by patterns

    Example usage:
        manager = SkillManager(
            config=skills_config,
            permission_manager=permission_manager
        )

        # Get skills available for a node (respects DENY permissions)
        skills = manager.get_available_skills("chatbot", patterns=["sql-*"])

        # Load a skill (checks permissions)
        success, message, content = manager.load_skill("sql-optimization", "chatbot")

        # Generate XML for system prompt
        xml = manager.generate_available_skills_xml("chatbot")
    """

    def __init__(
        self,
        config: Optional[SkillConfig] = None,
        permission_manager: Optional["PermissionManager"] = None,
        registry: Optional[SkillRegistry] = None,
        config_mutable: bool = True,
        agent_config: Optional["AgentConfig"] = None,
        supports_visualizations: Optional[Callable[[], bool]] = None,
    ):
        """Initialize the skill manager.

        Args:
            config: Skills configuration
            permission_manager: Permission manager for access control
            registry: Optional pre-configured registry (for testing)
            config_mutable: Whether the agent config file may be edited in
                this deployment. When False (chat API / gateway), skills
                declaring ``requires_mutable_config: true`` are hidden from
                listings and refused on load.
            agent_config: Optional request-scoped AgentConfig used when
                ``config`` is omitted. This keeps plugin skill discovery
                tenant-local instead of consulting CWD configuration.
        """
        self.config = config or SkillConfig.from_dict({}, agent_config=agent_config)
        self.permission_manager = permission_manager
        self.registry = registry or SkillRegistry(config=self.config, agent_config=agent_config)
        self.config_mutable = bool(config_mutable)
        # The host resolves presentation capabilities after node construction.
        self._supports_visualizations = supports_visualizations
        self.loaded_skill_roots: set[Path] = set()

        # Scan directories on initialization
        self.registry.scan_directories()

        logger.debug(f"SkillManager initialized with {self.registry.get_skill_count()} skills")

    def _can_render(self, skill: SkillMetadata) -> bool:
        return not skill.requires_visualizations or (
            self._supports_visualizations is not None and self._supports_visualizations()
        )

    def get_available_skills(
        self,
        node_name: str,
        patterns: Optional[List[str]] = None,
        node_class: Optional[str] = None,
    ) -> List[SkillMetadata]:
        """Get skills available for a node, filtered by permissions and patterns.

        Skills with DENY permission are hidden. Skills with ALLOW or ASK are included.

        Args:
            node_name: Agent node name (alias).
            patterns: Optional glob patterns to filter skills (e.g., ``["sql-*"]``).
            node_class: Canonical node class identifier (e.g. ``gen_visual_dashboard``
                for a subagent aliased as ``my_dashboard``). Passed alongside
                ``node_name`` when matching ``allowed_agents`` so class-level
                scoping applies to custom aliases.

        Returns:
            List of available SkillMetadata
        """
        all_skills = self.registry.list_skills()

        # Filter by patterns if provided
        if patterns:
            filtered_by_pattern = []
            for skill in all_skills:
                for pattern in patterns:
                    if pattern == "*" or fnmatch.fnmatch(skill.name, pattern):
                        filtered_by_pattern.append(skill)
                        break
            all_skills = filtered_by_pattern

        # Filter by permissions (hide DENY)
        if self.permission_manager:
            all_skills = self.permission_manager.filter_available_skills(all_skills, node_name)

        # Filter by model invocation (respect disable_model_invocation)
        all_skills = [s for s in all_skills if s.is_model_invocable() and self._can_render(s)]

        # Filter by agent scoping (respect allowed_agents whitelist). Match
        # against both the alias and the canonical class name so custom
        # subagent aliases still pick up class-level scoping.
        all_skills = [s for s in all_skills if s.is_allowed_for(node_name, node_class)]

        # Exclude validator skills. They are driven exclusively by
        # ValidationHook and must NOT be exposed in the main agent's
        # <available_skills> list or via SkillFuncTool — otherwise the
        # validator body would run twice (softly by the main agent + hardly
        # by the hook). See ValidationHook design doc (Part §5.3).
        all_skills = [s for s in all_skills if not s.is_validator()]

        # Hide config-editing setup skills when the runtime config is
        # immutable (chat API / gateway): the agent must not be pointed at
        # skills whose whole purpose is editing the agent config file.
        if not self.config_mutable:
            all_skills = [s for s in all_skills if not s.requires_mutable_config]

        logger.debug(f"Available skills for {node_name}: {[s.name for s in all_skills]}")
        return all_skills

    def load_skill(
        self,
        skill_name: str,
        node_name: str,
        check_permission: bool = True,
        check_scope: bool = True,
        node_class: Optional[str] = None,
    ) -> Tuple[bool, str, Optional[str]]:
        """Load a skill's full content.

        Checks permissions before loading (unless disabled).
        Does NOT handle ASK permission prompts - caller should handle that.

        Args:
            skill_name: Name of the skill to load.
            node_name: Agent node name (alias) of the current agentic node.
            check_permission: Whether to check permission (default True).
            check_scope: Whether to enforce the skill's ``allowed_agents``
                whitelist (default True). Authoring workflows (``gen_skill``)
                pass False so they can read scoped skills for editing.
            node_class: Canonical class identifier for the current agent,
                matched against ``allowed_agents`` alongside ``node_name`` so
                scope rules written in terms of the class (e.g. ``gen_visual_dashboard``)
                apply to custom aliases.

        Returns:
            Tuple of (success, message, content)
            - success: True if loaded successfully
            - message: Success or error message
            - content: Full SKILL.md content if successful, None otherwise
        """
        # Check if skill exists
        skill = self.registry.get_skill(skill_name)
        if not skill:
            return False, f"Skill '{skill_name}' not found", None

        if not self._can_render(skill):
            return False, f"Skill '{skill_name}' requires inline visualization support", None

        # Validator skills are driven exclusively by ``ValidationHook`` and
        # must never be resolved through the main SkillFuncTool path. If a
        # hallucinated / cached skill name leaks through, refusing here
        # preserves the "runs once, by hook" invariant noted above at the
        # ``get_available_skills`` filter.
        if skill.is_validator():
            logger.warning(
                "Skill '%s' is a validator and cannot be loaded directly; it runs via ValidationHook only",
                skill_name,
            )
            return (
                False,
                f"Skill '{skill_name}' is a validator — executed by ValidationHook, not loadable here",
                None,
            )

        # Refuse config-editing setup skills when the runtime config is
        # read-only. Placed before the scope/authoring bypasses so even a
        # ``gen_skill`` authoring flow in API mode cannot load one.
        if not self.config_mutable and skill.requires_mutable_config:
            logger.warning(
                "Skill '%s' requires a mutable agent config; refused in read-only config mode",
                skill_name,
            )
            return (
                False,
                f"Skill '{skill_name}' walks through editing the agent configuration, "
                "which is read-only in this deployment. Plugin profiles are managed by "
                "the administrator — ask them to configure it.",
                None,
            )

        # Enforce ``allowed_agents`` scope unless an authoring workflow opts
        # out. Matches both the alias and the canonical class name so that
        # aliased subagents still satisfy class-level whitelists.
        from datus.tools.skill_tools.skill_config import _HOST_ALLOWED_AGENTS

        if (check_scope or skill.name in _HOST_ALLOWED_AGENTS) and not skill.is_allowed_for(node_name, node_class):
            logger.warning(f"Skill '{skill_name}' is not available for agent '{node_name}'")
            return (
                False,
                f"Skill '{skill_name}' is not available for agent '{node_name}'",
                None,
            )

        # Check permission
        if check_permission and self.permission_manager:
            permission = self.permission_manager.check_permission("skills", skill_name, node_name)

            if permission == PermissionLevel.DENY:
                logger.warning(f"Skill '{skill_name}' denied for node '{node_name}'")
                return False, f"Permission denied for skill '{skill_name}'", None

            if permission == PermissionLevel.ASK:
                # Return special status - caller should handle user prompt
                return False, "ASK_PERMISSION", None

        # Load content
        content = self.registry.load_skill_content(skill_name)
        if not content:
            return False, f"Failed to load content for skill '{skill_name}'", None

        logger.info(f"Loaded skill '{skill_name}' for node '{node_name}'")
        self.loaded_skill_roots.add(skill.location.resolve())
        return True, f"Skill '{skill_name}' loaded successfully", content

    def format_skill_content(self, skill_name: str, content: str) -> str:
        """Locate supporting files consistently for injected and manually loaded skills."""
        try:
            skill = self.registry.get_skill(skill_name)
            location = getattr(skill, "location", None)
        except Exception:
            logger.debug("Could not locate skill '%s'", skill_name, exc_info=True)
            return content
        if not location:
            return content
        location = xml_escape(str(Path(location).resolve()))
        return (
            f"<skill_location>{location}</skill_location>\n"
            "<!-- Resolve references/ and scripts/ relative to skill_location; "
            "read only the supporting files needed for this task. -->\n\n"
        ) + content

    def generate_available_skills_xml(
        self,
        node_name: str,
        patterns: Optional[List[str]] = None,
        node_class: Optional[str] = None,
    ) -> str:
        """Generate XML context for available skills (for system prompt injection).

        Produces the <available_skills> XML block that lists skills the LLM can use.

        Args:
            node_name: Agent node name (alias).
            patterns: Optional patterns to filter skills.
            node_class: Canonical node class name, passed through to
                ``get_available_skills`` for class-level scoping.

        Returns:
            XML string for system prompt injection
        """
        skills = self.get_available_skills(node_name, patterns, node_class=node_class)

        lines = ["<available_skills>"]
        if not skills:
            # Emit an explicit empty block instead of returning "" so the LLM
            # has a definitive signal that no skills are available. Without
            # this, an LLM asked "what skills can I use?" tends to hallucinate
            # names from adjacent tool schemas — most commonly the subagent
            # types enumerated by the ``task()`` tool — and then calls
            # ``load_skill()`` with a subagent name.
            lines.append("  (none)")
        else:
            for skill in skills:
                # XML-escape every interpolated field — SKILL.md metadata is
                # author-controlled (especially for marketplace-installed
                # skills), and an unescaped ``</available_skills>`` or similar
                # control sequence inside a description/tag would otherwise
                # close the block early and open a prompt-injection channel
                # right before our guardrail lines below.
                lines.append(f"<skill name={xml_quoteattr(skill.name)}>")
                lines.append(f"  <description>{xml_escape(skill.description or '')}</description>")
                if skill.tags:
                    tags_text = ", ".join(xml_escape(tag) for tag in skill.tags)
                    lines.append(f"  <tags>{tags_text}</tags>")
                lines.append("</skill>")
        lines.append("</available_skills>")
        lines.append("")
        if skills:
            lines.append('To use a skill, call: load_skill(skill_name="<skill_name>")')
            lines.append(
                "Unless the node's instructions specify an earlier prerequisite step, check the descriptions in "
                "`<available_skills>` before calling tools for the current task. "
                "When a listed workflow clearly applies and its instructions are not already in context, "
                'call `load_skill(skill_name="<skill_name>")` and wait for the result before calling tools for '
                "that workflow, even when those tools are already available. Respect the skill's stated trigger "
                "and the node's tool and permission rules."
            )
            lines.append(
                "HARD RULES for skill references:\n"
                "  1. The list above is EXHAUSTIVE. Only names appearing inside "
                "``<available_skills>`` are real.\n"
                "  2. Never invent, guess, extrapolate, or infer skill names from "
                "naming patterns (e.g. do NOT assume ``<domain>-creation`` / "
                "``<domain>-validation`` sibling skills exist just because one does).\n"
                "  3. Subagent names (from the ``task()`` tool) are NOT skill names.\n"
                "  4. Do not mention, propose, or ask the user about skill names that "
                "are not in the list — not in ``ask_user`` prompts, not in plans, not "
                "in explanations. If the needed skill is absent, delegate to a "
                "subagent via ``sub_agent_tools.task(type=<subagent>, ...)`` and let "
                "the subagent load its own skills.\n"
                "  5. If loaded skill instructions mention a tool that is available "
                "as a native tool in the current run, call that native tool directly."
            )
        else:
            lines.append(
                "HARD RULES — no skills are available to this agent:\n"
                "  1. Do NOT call ``load_skill()``. There is nothing to load.\n"
                "  2. Do NOT mention, propose, or ask the user about any skill name "
                "in ``ask_user`` prompts, plans, or explanations. Any skill name you "
                "produce is fabricated by definition — the list above is empty.\n"
                "  3. Subagent names from the ``task()`` tool are NOT skill names.\n"
                "  4. For tasks that would typically use a skill, delegate via "
                "``sub_agent_tools.task(type=<subagent>, ...)``. The subagent will "
                "load whichever skill it needs — that decision is NOT yours to make."
            )

        return "\n".join(lines)

    def get_skill(self, skill_name: str) -> Optional[SkillMetadata]:
        """Get skill metadata by name.

        Args:
            skill_name: Name of the skill

        Returns:
            SkillMetadata if found, None otherwise
        """
        return self.registry.get_skill(skill_name)

    def refresh(self) -> None:
        """Re-scan directories for skills.

        Useful when skills are added or modified at runtime.
        """
        self.registry.refresh()

    def get_skill_count(self) -> int:
        """Get total number of discovered skills.

        Returns:
            Number of skills
        """
        return self.registry.get_skill_count()

    def list_all_skills(self) -> List[SkillMetadata]:
        """List all discovered skills (ignoring permissions).

        For admin/debugging purposes.

        Returns:
            List of all SkillMetadata
        """
        return self.registry.list_skills()

    def parse_skill_patterns(self, patterns_str: str) -> List[str]:
        """Parse skill patterns string from configuration.

        Args:
            patterns_str: Comma-separated patterns (e.g., "sql-*, data-*")

        Returns:
            List of pattern strings
        """
        if not patterns_str:
            return []

        patterns = [p.strip() for p in patterns_str.split(",") if p.strip()]
        return patterns

    def check_skill_permission(self, skill_name: str, node_name: str) -> PermissionLevel:
        """Check permission level for a specific skill.

        Args:
            skill_name: Name of the skill
            node_name: Name of the agentic node

        Returns:
            PermissionLevel (ALLOW, DENY, or ASK)
        """
        if not self.permission_manager:
            return PermissionLevel.ALLOW

        return self.permission_manager.check_permission("skills", skill_name, node_name)

    # --- Marketplace operations ---

    def _get_marketplace_client(self):
        """Lazy-initialize and cache marketplace client."""
        if not hasattr(self, "_marketplace_client") or self._marketplace_client is None:
            from datus.tools.skill_tools.marketplace_client import SkillMarketplaceClient

            self._marketplace_client = SkillMarketplaceClient(base_url=self.config.marketplace_url)
        return self._marketplace_client

    def search_marketplace(self, query: str = "", tag: str = "") -> List[dict]:
        """Search skills in the remote marketplace.

        Args:
            query: Search query
            tag: Filter by tag

        Returns:
            List of skill info dicts from marketplace
        """
        try:
            client = self._get_marketplace_client()
            return client.search(query=query, tag=tag)
        except Exception as e:
            logger.error(f"Marketplace search failed: {e}")
            return []

    def install_from_marketplace(self, name: str, version: str = "latest") -> Tuple[bool, str]:
        """Install a skill from the marketplace.

        Downloads the bundle from Town and extracts it to the install directory.

        Args:
            name: Skill name
            version: Version to install (default: "latest")

        Returns:
            Tuple of (success, message)
        """
        try:
            if not name or Path(name).name != name or name in {".", ".."} or "\\" in name:
                raise ValueError("Expected a single skill name")
            if name.startswith(MARKETPLACE_TRANSACTION_PREFIX):
                raise ValueError("Skill name conflicts with the marketplace transaction directory prefix")
            client = self._get_marketplace_client()
            install_dir = Path(self.config.install_dir).expanduser().resolve()
            install_dir.mkdir(parents=True, exist_ok=True)
            dest = install_dir / name
            with marketplace_transaction(install_dir) as temp_dir:
                staging = Path(temp_dir)
                downloaded = client.download_bundle(name, version, staging / "incoming")
                with marketplace_write_lock(install_dir):
                    previous = staging / "previous"
                    if dest.is_symlink():
                        raise ValueError(f"Refusing to replace linked skill directory: {dest}")
                    if dest.exists():
                        if not (dest / MARKETPLACE_RECEIPT).is_file():
                            # Older installs have no receipt and share a directory with hand-authored skills.
                            # An explicit reinstall of identical bundle contents can safely adopt one.
                            if not _same_skill_files(dest, downloaded):
                                raise ValueError(
                                    f"{dest} contains untracked files; reinstall its matching version or move it aside"
                                )
                        dest.rename(previous)
                    try:
                        downloaded.rename(dest)
                        if self.registry.install_skill(name, dest) is None:
                            raise ValueError("Downloaded SKILL.md is missing, invalid, or has a different name")
                    except BaseException:
                        if dest.exists():
                            dest.rename(staging / "failed")
                        if previous.exists():
                            previous.rename(dest)
                        raise

            return True, f"Installed {name}@{version} to {dest}"
        except Exception as e:
            logger.error(f"Failed to install {name}: {e}")
            return False, f"Installation failed: {e}"

    def publish_to_marketplace(self, skill_dir: str, owner: str = "") -> Tuple[bool, str]:
        """Publish a local skill to the marketplace.

        Args:
            skill_dir: Path to the skill directory, OR a skill name
                       (resolved from registry if not a valid path)
            owner: Optional owner name

        Returns:
            Tuple of (success, message)
        """
        try:
            from pathlib import Path

            path = Path(skill_dir)
            # If path doesn't exist or has no SKILL.md, try resolving as a skill name
            if not (path.is_dir() and (path / "SKILL.md").exists()):
                skill_meta = self.registry.get_skill(skill_dir)
                if skill_meta and skill_meta.location and (skill_meta.location / "SKILL.md").exists():
                    path = skill_meta.location
                    logger.debug(f"Resolved skill name '{skill_dir}' to {path}")

            client = self._get_marketplace_client()
            result = client.publish_skill(path, owner=owner)
            name = result.get("name", "unknown")
            version = result.get("latest_version", "?")
            return True, f"Published {name}@{version} to marketplace"
        except Exception as e:
            logger.error(f"Failed to publish: {e}")
            return False, f"Publish failed: {e}"

    def sync_promoted_skills(self) -> List[str]:
        """Auto-sync promoted skills from marketplace.

        Downloads any promoted skills that aren't locally installed.

        Returns:
            List of newly synced skill names
        """
        synced = []
        try:
            client = self._get_marketplace_client()
            promoted = client.list_skills(promoted=True)
            for skill_info in promoted:
                name = skill_info.get("name")
                if name and not self.registry.skill_exists(name):
                    ok, _msg = self.install_from_marketplace(name)
                    if ok:
                        synced.append(name)
                        logger.info(f"Auto-synced promoted skill: {name}")
        except Exception as e:
            logger.error(f"Failed to sync promoted skills: {e}")
        return synced


def _same_skill_files(existing: Path, downloaded: Path) -> bool:
    """Recognize an unchanged pre-receipt install without taking ownership of unrelated local files."""
    existing_files = {path.relative_to(existing) for path in existing.rglob("*")}
    downloaded_files = {path.relative_to(downloaded) for path in downloaded.rglob("*")}
    if existing_files != downloaded_files:
        return False
    for relative in existing_files:
        old, new = existing / relative, downloaded / relative
        if old.is_symlink() or old.is_dir() != new.is_dir():
            return False
        if not old.is_dir() and (not old.is_file() or not filecmp.cmp(old, new, shallow=False)):
            return False
    return True
