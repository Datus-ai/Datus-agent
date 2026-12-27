# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Tool and skill names a sub-agent's configuration may still use after they were replaced.

Every node resolves its ``tools`` list its own way, and each drops a name it
does not know (``ask_metrics`` logs it, ``chat`` does not). A configuration
written for a replaced tool would quietly lose the capability. So a replaced
name is expanded to its successors where the list is read — ``AgentConfig``
loading ``agentic_nodes``, ``SubAgentConfig.tools`` and ``AgentSpec`` — before
any node sees it, with one warning per sub-agent. The same goes for ``skills``.
The configuration file is not rewritten on load. A permission rule written for
a replaced name applies to its successors too (``replaced_names``), so a denied
tool is not allowed again under its new names.

Remove an entry one release after it is added: the old name then stops
working like any other unknown tool.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Set, Tuple

from datus.utils.loggings import get_logger

logger = get_logger(__name__)

# Old name -> its successors, as they are written in a ``tools`` list; none for a tool
# that is gone.
REPLACED_TOOLS: Dict[str, Tuple[str, ...]] = {
    "semantic_tools.attribution_analyze": (
        "semantic_tools.attribute_metrics",
        "semantic_tools.attribute_dimensions",
    ),
    "semantic_tools.validate_semantic": ("semantic_tools.validate",),
    # Read the rest of a kept query result. An answer now says how to ask for less.
    "semantic_tools.get_query_metrics_result": (),
    # Compared a metric with a reference query. The modeling agent now compares with its query tools.
    "semantic_tools.verify_semantic_outputs": (),
}

REPLACED_SKILLS: Dict[str, Tuple[str, ...]] = {
    # The engine brings the skill on writing a model.
    "dosi-semantic-authoring": ("dosi-modeling",),
}

_warned: Set[Tuple[str, str]] = set()
_warned_lock = threading.Lock()


def _warn_once(node_name: str, key: str, old: str, new: Tuple[str, ...], *, kept: bool) -> None:
    with _warned_lock:
        if (node_name, old) in _warned:
            return
        _warned.add((node_name, old))
    where = f"agentic_nodes.{node_name}.{key}"
    if not new:
        advice = "Remove it."
        if kept and old.rpartition(".")[2] == "verify_semantic_outputs":
            advice = (
                "It still makes this agent one that edits semantic models. "
                "Name `semantic_tools.list_existing_osi_semantic_models` in its place to keep that."
            )
        logger.warning(f"{where}: `{old}` no longer exists and is ignored. {advice}")
        return
    successors = " and ".join(f"`{name}`" for name in new)
    logger.warning(
        f"{where}: `{old}` has been replaced by {successors}; "
        "enabled for this run. Rename it in agent.yml — the old name stops working in the next release."
    )


def is_gone(name: str) -> bool:
    """Whether ``name`` is of a tool without a successor, with its category or without."""
    return any(not new and name in (old, old.partition(".")[2]) for old, new in REPLACED_TOOLS.items())


def expand_replaced_tools(node_name: str, tools: Any, *, configurable: bool = False) -> Any:
    """``tools`` with every replaced name swapped for its successors.

    ``configurable`` marks the list of an agent of that type. It may name a tool
    without its category. A name without a successor stays in it, for the node to
    pass over (``is_gone``): the list as it was saved says what kind of agent it is.
    """
    replaced = dict(REPLACED_TOOLS)
    if configurable:
        replaced.update({old.partition(".")[2]: new for old, new in REPLACED_TOOLS.items()})
    return _expand(node_name, "tools", tools, replaced, keep_gone=configurable)


def expand_replaced_skills(node_name: str, skills: Any) -> Any:
    """``skills`` with every replaced name swapped for its successors."""
    return _expand(node_name, "skills", skills, REPLACED_SKILLS)


def _expand(
    node_name: str, key: str, value: Any, replaced: Dict[str, Tuple[str, ...]], *, keep_gone: bool = False
) -> Any:
    """Swap the replaced names in ``value``, the setting ``key`` of a sub-agent.

    ``value`` is as configured: a comma-separated string, or a list whose strings
    may each hold several comma-separated names; a string comes back as a string,
    a list as a list of single names. Entries that are not strings are kept where
    they were, for the caller to handle as before. Anything else, and a value
    without a replaced name, is returned as is.
    """
    if isinstance(value, str):
        entries: List[Any] = [value]
    elif isinstance(value, (list, tuple)):
        entries = list(value)
    else:
        return value
    names = [name.strip() for entry in entries if isinstance(entry, str) for name in entry.split(",")]
    if not any(name in replaced for name in names):
        return value
    expanded: List[Any] = []
    for entry in entries:
        if not isinstance(entry, str):
            expanded.append(entry)
            continue
        for item in entry.split(","):
            name = item.strip()
            successors = replaced.get(name)
            if successors is None:
                if name:
                    expanded.append(name)
                continue
            _warn_once(node_name or "<unnamed>", key, name, successors, kept=keep_gone)
            expanded.extend(successors or ((name,) if keep_gone else ()))
    if not expanded:
        # An empty list would select the agent's defaults, which is more than was asked for.
        return value
    seen: Set[str] = set()
    unique: List[Any] = []
    for item in expanded:
        if isinstance(item, str):
            if item in seen:
                continue
            seen.add(item)
        unique.append(item)
    if isinstance(value, str):
        return ", ".join(unique)
    return tuple(unique) if isinstance(value, tuple) else unique


def replaced_names(category: str, name: str) -> Tuple[str, ...]:
    """The names ``category.name`` replaced, within its category:
    ``("attribution_analyze",)`` for ``semantic_tools.attribute_metrics``."""
    if category == "skills":
        return tuple(old for old, new in REPLACED_SKILLS.items() if name in new)
    tool = f"{category}.{name}"
    old_names = []
    for old, successors in REPLACED_TOOLS.items():
        old_category, _, old_name = old.partition(".")
        if tool in successors and old_category == category:
            old_names.append(old_name)
    return tuple(old_names)


def _reset_warnings_for_tests() -> None:
    """Forget which sub-agents were warned (tests only)."""
    with _warned_lock:
        _warned.clear()
