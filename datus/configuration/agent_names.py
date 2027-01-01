# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
"""Check configured names against discovery, independently of per-turn visibility."""

from fnmatch import fnmatchcase
from functools import cache
from pathlib import Path
from typing import Any, Iterable

from datus.utils.exceptions import DatusException, ErrorCode


def _patterns(value: str | Iterable[str] | None) -> Iterable[str]:
    values = [value] if isinstance(value, str) else value or ()
    for item in values:
        for part in item.split(","):
            if part.strip():
                yield part.strip()


def _matches(pattern: str, names: set[str]) -> bool:
    return pattern in names or any(fnmatchcase(name, pattern) for name in names)


def _known_tool(pattern: str, tools: set[str], *, configurable: bool) -> bool:
    # MCP method inventories are negotiated at connection time.
    if pattern.startswith(("mcp.", "mcp__")):
        return True
    if configurable:
        return pattern in tools
    if pattern.startswith("semantic_tools."):
        return pattern == "semantic_tools.*" or pattern in tools
    return pattern == "mcp" or _matches(pattern, tools)


def invalid_agent_names(config, nodes: dict[str, Any], *, plugin_tools: Iterable[str] = ()) -> list[str]:
    """Collect every invalid reference in the supplied agents, including deny rules."""
    from datus.tools.permission.permission_config import PermissionRule
    from datus.tools.registry.capabilities import TOOL_CAPABILITIES

    tools = set(TOOL_CAPABILITIES)
    # GenSQL mounts PlanTool under plan_tools, with contracts in the tools category.
    tools.update("plan_tools." + name.split(".")[1] for name in TOOL_CAPABILITIES if name.startswith("tools.todo_"))
    if config is not None:
        from datus.plugins.registry import collect_plugin_agents

        for agent in collect_plugin_agents(config, strict=False).values():
            tools.update(tool.tool_id for tool in agent.tool_definitions)
    tools.update(plugin_tools)
    methods = [name.split(".", 1) for name in tools if "." in name]
    exact_tools = tools | {method for _, method in methods}
    # Group-based agents select Dosi methods by qualified ID only.
    tools.update(category for category, _ in methods)
    tools.update(method for category, method in methods if category != "semantic_tools")

    @cache
    def discovered_skills(configurable: bool) -> set[str]:
        from datus.tools.skill_tools.skill_config import SkillConfig
        from datus.tools.skill_tools.skill_registry import SkillRegistry

        settings = getattr(config, "skills_config", None) or SkillConfig.from_dict({}, agent_config=config)
        # Configurable agents anchor their skill directories to the project.
        directories = None
        if configurable and config is not None:
            root = Path(config.project_root)
            directories = [str(root / Path(path).expanduser()) for path in settings.discovery_directories()]
        registry = SkillRegistry(config=settings, directories=directories, agent_config=config)
        return {skill.name for skill in registry.list_skills()}

    def known_skill(pattern: str, *, configurable: bool) -> bool:
        # Dynamic selectors and rules can match skills installed after startup.
        if "*" in pattern or "?" in pattern:
            return not configurable
        return pattern in discovered_skills(configurable)

    errors = []
    for name, node in nodes.items():
        if hasattr(node, "model_dump"):
            node = node.model_dump()
        if not isinstance(node, dict):
            continue
        configurable = (node.get("node_class") or node.get("type")) == "configurable"
        choices = exact_tools if configurable else tools
        for pattern in _patterns(node.get("tools")):
            if not _known_tool(pattern, choices, configurable=configurable):
                errors.append(f"{name} unknown tool {pattern}")
        for pattern in _patterns(node.get("skills")):
            # The skill creator warns and removes this obsolete guide at setup.
            if pattern == "optimize-skill" and not configurable and (node.get("node_class") or name) == "gen_skill":
                continue
            if not known_skill(pattern, configurable=configurable):
                errors.append(f"{name} unknown skill {pattern}")
        permissions = node.get("permissions") or {}
        rules = permissions.get("rules", []) if isinstance(permissions, dict) else None
        if not isinstance(rules, list):
            errors.append(f"{name} permissions.rules must be a list")
            continue
        for index, raw in enumerate(rules):
            if not isinstance(raw, dict):
                errors.append(f"{name} invalid permission rule at index {index}")
                continue
            try:
                rule = PermissionRule.from_dict(raw)
            except ValueError:
                errors.append(f"{name} invalid permission rule {raw.get('tool', '*')}.{raw.get('pattern', '*')}")
                continue
            if rule.tool.startswith("mcp.") and rule.tool[4:].strip():
                continue
            # The runtime matches category and method separately, including for deny rules.
            if any(rule.matches(category, method) for category, method in methods):
                continue
            if fnmatchcase("skills", rule.tool) and known_skill(rule.pattern, configurable=configurable):
                continue
            errors.append(f"{name} unknown permission rule {rule.tool}.{rule.pattern}")
    return errors


def validate_agent_names(config, nodes: dict[str, Any], *, plugin_tools: Iterable[str] = ()) -> None:
    if errors := invalid_agent_names(config, nodes, plugin_tools=plugin_tools):
        raise DatusException(ErrorCode.COMMON_CONFIG_ERROR, message_args={"config_error": "; ".join(errors)})


def validate_selected_agent(config, name: str | None) -> None:
    nodes = getattr(config, "agentic_nodes", None)
    if name and isinstance(nodes, dict) and name in nodes:
        validate_agent_names(config, {name: nodes[name]})
