# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""``/bootstrap-bi`` compatibility shortcut for ``dashboard-bootstrap``.

Dashboard bootstrap orchestration lives in the bundled
``dashboard-bootstrap`` skill. The slash command only injects a deterministic
request into the standard chat pipeline, so plugin discovery, selection,
confirmation, export, and Knowledge Base construction remain skill/LLM driven.

"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from rich.console import Console

from datus.cli.cli_styles import print_error
from datus.cli.skill_command_utils import render_skill_prompt
from datus.configuration.agent_config import AgentConfig
from datus.utils.traceable_utils import optional_traceable

if TYPE_CHECKING:
    from datus.cli.repl import DatusCLI

_DASHBOARD_BOOTSTRAP_PROMPT = (
    "Bootstrap the requested BI dashboard outputs by following the "
    "`dashboard-bootstrap` skill. "
    'Call `load_skill(skill_name="dashboard-bootstrap")` first and execute its steps in order. '
    "Use the selected BI plugin for dashboard discovery and SQL export, and use the builtin "
    "agents named by the skill to build only the requested context and/or visual dashboard. "
    "If outputs are unspecified, default to reference SQL and metrics. "
    "Complete required metric authoring before visual generation. "
    "Let the skill decide whether its optional final subagent step is "
    "available. For explicitly requested subagents, include the pair in the Generation Manifest, then "
    "verify both saved nodes in the active configuration or report which prerequisite blocked persistence."
    "{user_context}"
)


class BootstrapBiCommands:
    """Bind point for the ``/bootstrap-bi`` REPL slash command."""

    def __init__(
        self,
        agent_config: "AgentConfig | DatusCLI",
        console: Optional[Console] = None,
    ) -> None:
        self.cli: Optional["DatusCLI"] = None
        if hasattr(agent_config, "agent_config"):
            self.cli = agent_config
            self.agent_config = agent_config.agent_config
            self.console = console or agent_config.console
        else:
            self.agent_config = agent_config
            self.console = console or Console(log_path=False)

    @optional_traceable(name="bootstrap_bi")
    def cmd(self, args: str = "") -> None:
        """Delegate ``/bootstrap-bi`` to the skill-aware chat pipeline."""
        chat_commands = getattr(self.cli, "chat_commands", None) if self.cli else None
        if chat_commands is None:
            print_error(
                self.console,
                "Chat is not initialized — /bootstrap-bi relies on the chat pipeline.",
                prefix=False,
            )
            return

        chat_commands.execute_chat_command(
            render_skill_prompt(_DASHBOARD_BOOTSTRAP_PROMPT, args),
            plan_mode=getattr(self.cli, "plan_mode_active", False),
            subagent_name=None,
        )


__all__ = ["BootstrapBiCommands"]
