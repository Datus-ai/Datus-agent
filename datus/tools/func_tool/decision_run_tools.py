# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Interactive tools for a host-managed formal decision run."""

import asyncio
import json
import re
from collections.abc import Callable
from datetime import date
from typing import Literal, Protocol

from datus.cli.execution_state import InteractionBroker
from datus.tools.func_tool.ask_user_tools import AskUserTool
from datus.tools.func_tool.base import FuncToolResult, tool_schema
from datus.tools.registry.contracts import tool_contract

Scalar = str | int | float | bool


def _code_fence(text: str, minimum_length: int) -> str:
    longest_run = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(minimum_length, longest_run + 1)


def _inline_code(text: str) -> str:
    fence = _code_fence(text, 1)
    padding = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{padding}{text}{padding}{fence}"


class DecisionRunHost(Protocol):
    def list_actions(self, *, metric_uids: list[str], **filters) -> dict: ...
    def get_action(self, *, metric_uids: list[str], record_id: str) -> dict: ...
    def prepare(
        self, *, session_id: str, metric_uids: list[str], version_id: str, as_of: str, params: dict, scope: dict
    ) -> dict: ...
    def answer(
        self, *, session_id: str, run_id: str, input_digest: str, interaction_id: str, confirmed: bool
    ) -> dict: ...
    def execute(self, *, session_id: str, metric_uids: list[str], run_id: str) -> dict: ...


class DecisionRunTools:
    permission_category = "decision_tools"

    def __init__(
        self,
        host: DecisionRunHost,
        broker: Callable[[], InteractionBroker],
        session: Callable[[], str],
        metrics: Callable[[], list[str]],
    ):
        self.host = host
        self.broker = broker
        self.session = session
        self.metrics = metrics

    @tool_schema(strict_mode=False)
    @tool_contract(access="session", direct_call=False)
    async def prepare_decision_run(
        self,
        version_id: str,
        as_of: date,
        params: dict[str, Scalar | None],
        population: Literal["all", "keys"],
        keys: dict[str, Scalar | list[Scalar]] | None = None,
    ) -> FuncToolResult:
        """Freeze a formal decision run and ask the user to confirm the exact inputs. Select all subjects or explicit subject keys. Returns runId and confirmation status."""
        session_id = self.session()
        try:
            pending = await asyncio.to_thread(
                self.host.prepare,
                session_id=session_id,
                metric_uids=self.metrics(),
                version_id=version_id,
                as_of=as_of.isoformat(),
                params=params,
                scope={"population": population, "keys": keys or {}},
            )
            zh = pending["locale"].lower().startswith("zh")
            title, accept, cancel = ("确认正式运行", "执行", "取消") if zh else ("Confirm formal run", "Run", "Cancel")
            summary = pending["confirmationSummary"]
            labels = (
                ("决策", "数据时点", "对象范围", "参数", "规则")
                if zh
                else ("Decision", "Data as of", "Subjects", "Parameters", "Rule")
            )
            scope = summary["scope"]
            subjects = (
                ("全部" if zh else "All")
                if scope["population"] == "all"
                else json.dumps(scope["keys"], ensure_ascii=False)
            )
            decision = f"{summary['decision']} ({summary['versionId']})"
            parameters = json.dumps(summary["params"], ensure_ascii=False)
            definition = summary["definition"]
            fence = _code_fence(definition, 3)
            question = "\n".join(
                [
                    f"{labels[0]}: {_inline_code(decision)}",
                    f"{labels[1]}: {_inline_code(summary['asOf'])}",
                    f"{labels[2]}: {_inline_code(subjects)}",
                    f"{labels[3]}: {_inline_code(parameters)}",
                    f"{labels[4]}:",
                    "",
                    fence,
                    definition,
                    fence,
                ]
            )
            approved = False
            try:
                approved = await AskUserTool(self.broker()).confirm(
                    action_id=pending["interactionId"], title=title, question=question, accept=accept, cancel=cancel
                )
            finally:
                result = await asyncio.to_thread(
                    self.host.answer,
                    session_id=session_id,
                    run_id=pending["runId"],
                    input_digest=pending["inputDigest"],
                    interaction_id=pending["interactionId"],
                    confirmed=approved,
                )
            return FuncToolResult(result=result)
        except ValueError as exc:
            return FuncToolResult(success=0, error=str(exc))

    @tool_contract(access="execute", direct_call=False)
    async def execute_decision(self, run_id: str) -> FuncToolResult:
        """Execute or reopen this session's confirmed run by ID. Inputs are fixed at confirmation."""
        try:
            result = await asyncio.to_thread(
                self.host.execute, session_id=self.session(), metric_uids=self.metrics(), run_id=run_id
            )
            return FuncToolResult(result=result)
        except ValueError as exc:
            return FuncToolResult(success=0, error=str(exc))

    @tool_contract(access="read", direct_call=False)
    async def list_action_records(
        self,
        subject: str = "",
        action: str = "",
        executed_from: date | None = None,
        executed_to: date | None = None,
        cursor: str | None = None,
    ) -> FuncToolResult:
        """Find executed actions in this task for review. Filter by subject, action or inclusive UTC execution dates.
        Follow nextCursor to see additional matches. Ask which action to review if several match.
        """
        try:
            page = await asyncio.to_thread(
                self.host.list_actions,
                metric_uids=self.metrics(),
                status="executed",
                subject=subject,
                action=action,
                executed_from=executed_from,
                executed_to=executed_to,
                cursor=cursor,
            )
            return FuncToolResult(result=page)
        except ValueError as exc:
            return FuncToolResult(success=0, error=str(exc))

    @tool_contract(access="read", direct_call=False)
    async def get_action_record(self, record_id: str) -> FuncToolResult:
        """Read an action and its original review contract, execution date and observation window by record ID."""
        try:
            result = await asyncio.to_thread(self.host.get_action, metric_uids=self.metrics(), record_id=record_id)
            return FuncToolResult(result=result)
        except ValueError as exc:
            return FuncToolResult(success=0, error=str(exc))
