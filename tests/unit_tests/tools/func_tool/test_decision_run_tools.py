# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import asyncio
from contextlib import aclosing
from datetime import date
from unittest.mock import Mock

import pytest

from datus.cli.execution_state import InteractionBroker
from datus.tools.func_tool.decision_run_tools import DecisionRunHost, DecisionRunTools


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "locale, population, choice, expected_lines",
    [
        (
            "en-US",
            "all",
            "confirm",
            [
                "Decision: `store_remediation (v00000001)`",
                "Data as of: `2026-11-22`",
                "Subjects: `All`",
                'Parameters: `{"min_failures": 8}`',
                "Rule:",
            ],
        ),
        (
            "zh-CN",
            "keys",
            "cancel",
            [
                "决策: `store_remediation (v00000001)`",
                "数据时点: `2026-11-22`",
                '对象范围: ``{"store_id": ["A`1"]}``',
                '参数: `{"min_failures": 8}`',
                "规则:",
            ],
        ),
    ],
)
async def test_formal_run_confirmation_displays_inputs_as_markdown(locale, population, choice, expected_lines):
    definition = "decision store_remediation for stores\n-- ```\nelse OK"
    keys = {"store_id": ["A`1"]} if population == "keys" else {}
    as_of = date(2026, 11, 22)
    host = Mock(spec=DecisionRunHost)
    host.prepare.return_value = {
        "locale": locale,
        "runId": "run",
        "interactionId": "interaction",
        "inputDigest": "digest",
        "confirmationSummary": {
            "decision": "store_remediation",
            "versionId": "v00000001",
            "asOf": as_of.isoformat(),
            "scope": {"population": population, "keys": keys},
            "params": {"min_failures": 8},
            "definition": definition,
        },
    }
    host.answer.return_value = {"runId": "run", "status": "confirmed" if choice == "confirm" else "cancelled"}
    broker = InteractionBroker()
    tools = DecisionRunTools(host, lambda: broker, lambda: "session", lambda: ["metric"])

    run = asyncio.create_task(tools.prepare_decision_run("v00000001", as_of, {"min_failures": 8}, population, keys))
    try:
        async with aclosing(broker.fetch()) as events:
            action = await asyncio.wait_for(anext(events), timeout=5)
        question = action.input["events"][0]
        assert action.action_id == "interaction"
        assert question["content"] == "\n".join([*expected_lines, "", "````", definition, "````"])
        assert await broker.submit(action.action_id, [[choice]])
        result = await asyncio.wait_for(run, timeout=5)
        assert result.result == host.answer.return_value
        host.answer.assert_called_once_with(
            session_id="session",
            run_id="run",
            input_digest="digest",
            interaction_id="interaction",
            confirmed=choice == "confirm",
        )
    finally:
        broker.close()
        await run
