# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Pure helpers and the sub-agent persistence stream for ``/bootstrap-bi``.

Everything here is plain Python — no Rich console, no progress callbacks.
The single async generator (``stream_bi_save_subagents``) wraps the two
``SubAgentManager.save_agent`` calls plus ``agent_config.agentic_nodes``
refresh into a chat-style ``task(save_subagents, …)`` group via
:func:`bootstrap_subagent.as_task_subagent`.
"""

from __future__ import annotations

import re
from typing import Any, AsyncGenerator, Optional

from datus.cli.bootstrap_subagent import as_task_subagent
from datus.configuration.agent_config import AgentConfig
from datus.schemas.action_history import (
    ActionHistory,
    ActionHistoryManager,
    ActionRole,
    ActionStatus,
)
from datus.schemas.agent_models import ScopedContext, SubAgentConfig
from datus.utils.loggings import get_logger
from datus.utils.sub_agent_manager import SubAgentManager

logger = get_logger(__name__)


# ── identifier / naming ───────────────────────────────────────────────


def normalize_identifier(text: str, max_words: Optional[int] = None, fallback: str = "item") -> str:
    """Normalize a free-form label into a filesystem/identifier-friendly token.

    Keeps ASCII alphanumerics and CJK ranges; lower-cases ASCII tokens; joins
    with ``_``; collapses repeated separators. Mirrors the behaviour from
    the original ``bi_dashboard._normalize_identifier`` so existing
    sub-agent names remain stable.
    """
    raw = (text or "").strip()
    if not raw:
        return fallback

    pattern = r"[A-Za-z0-9]+|[\u4E00-\u9FFF]+"
    tokens = re.findall(pattern, raw)
    if max_words is not None and len(tokens) > max_words:
        tokens = tokens[:max_words]
    if not tokens:
        return fallback

    normalized = [tok.lower() if tok.isascii() else tok for tok in tokens]
    out = "_".join(p for p in normalized if p)
    out = re.sub(r"_+", "_", out).strip("_")
    return out or fallback


def build_sub_agent_name(platform: str, dashboard_name: str) -> str:
    platform_token = normalize_identifier(platform, fallback="bi")
    dashboard_token = normalize_identifier(dashboard_name, max_words=3, fallback="dashboard")
    name = f"{platform_token}_{dashboard_token}".strip("_")
    if not name or not name[0].isalpha():
        name = f"dashboard_{name}" if name else "dashboard_agent"
    return name


def stream_bi_save_subagents(
    agent_config: AgentConfig,
    *,
    sub_agent_name: str,
    description: str,
    scoped_context: ScopedContext,
    sub_agent_manager: SubAgentManager,
    cli_ref: Any = None,
) -> AsyncGenerator[ActionHistory, None]:
    """Wrap the two sub-agent yaml writes plus agentic_nodes refresh as one task group.

    Two ``SubAgentConfig`` rows are persisted (the main sub-agent and its
    ``_attribution`` companion). Each save emits a depth=1 TOOL action;
    failure yields a FAILED entry instead of raising. After both writes,
    ``agent_config.agentic_nodes`` is refreshed and the CLI's known
    sub-agent set is updated when present.
    """
    main_cfg = SubAgentConfig(
        system_prompt=sub_agent_name,
        agent_description=description,
        tools="context_search_tools,db_tools.search_table,db_tools.describe_table,db_tools.execute_sql",
        scoped_context=scoped_context,
    )
    attribution_cfg = SubAgentConfig(
        system_prompt=f"{sub_agent_name}_attribution",
        agent_description=f"Attribution analysis for {description}",
        node_class="gen_visual_report",
        tools="semantic_tools.*,db_tools.*,context_search_tools.*",
        scoped_context=scoped_context,
    )

    async def _inner(_mgr: ActionHistoryManager) -> AsyncGenerator[ActionHistory, None]:
        for cfg in (main_cfg, attribution_cfg):
            label = cfg.system_prompt
            try:
                sub_agent_manager.save_agent(cfg, previous_name=label)
                yield ActionHistory.create_action(
                    role=ActionRole.TOOL,
                    action_type="persist_yaml",
                    messages=f"Sub-Agent `{label}` saved",
                    input_data={"function_name": "persist_yaml", "name": label},
                    status=ActionStatus.SUCCESS,
                )
            except Exception as exc:
                logger.error("Failed to persist sub-agent %s: %s", label, exc, exc_info=True)
                yield ActionHistory.create_action(
                    role=ActionRole.TOOL,
                    action_type="persist_yaml",
                    messages=f"Sub-Agent `{label}` persist failed: {exc}",
                    input_data={"function_name": "persist_yaml", "name": label},
                    status=ActionStatus.FAILED,
                )

        # Refresh agent_config + cli's known sub-agent set.
        try:
            agents = sub_agent_manager.list_agents()
        except Exception as exc:
            logger.warning("list_agents after save failed: %s", exc)
            agents = None

        if agents is not None:
            try:
                agent_config.agentic_nodes = agents
            except Exception:
                pass
            if cli_ref is not None and getattr(cli_ref, "available_subagents", None):
                try:
                    cli_ref.available_subagents.update(name for name in agents.keys() if name != "chat")
                except Exception:
                    pass

    return as_task_subagent(
        subagent_type="save_subagents",
        description=sub_agent_name,
        inner_factory=_inner,
    )


__all__ = ["build_sub_agent_name", "normalize_identifier", "stream_bi_save_subagents"]
