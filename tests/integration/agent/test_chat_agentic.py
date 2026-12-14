import re
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from datus.cli.repl import DatusCLI
from tests.integration.conftest import wait_for_agent


def _fresno_average_reading_scores(uri: str) -> list[float]:
    """Fresno averages of AvgScrRead under each defensible reading of "schools in Fresno county"."""
    path = Path(uri.removeprefix("sqlite:///")).expanduser()
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        rows = db.execute(
            """
            SELECT AVG(AvgScrRead),
                   AVG(CASE WHEN rtype = 'S' THEN AvgScrRead END),
                   SUM(AvgScrRead * NumTstTakr) * 1.0 / SUM(CASE WHEN AvgScrRead IS NOT NULL THEN NumTstTakr END)
            FROM satscores
            WHERE cname = 'Fresno'
            """
        ).fetchone()
    values = [value for value in rows if value is not None]
    assert values, f"No Fresno SAT reading scores found in {path}"
    return values


def _states_average(answer: str, expected: list[float], tolerance: float = 0.5) -> bool:
    """Whether a value stated as the average matches one of the expected values.

    A value counts when it appears in a sentence or table row that names the average, or in a Markdown
    table column whose header names it. Nearby counts ("441 schools") never qualify.
    """
    average = re.compile(r"\b(?:average|avg|mean)\b", re.IGNORECASE)

    def matches(text: str) -> bool:
        numbers = [float(value.replace(",", "")) for value in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]
        return any(abs(number - value) <= tolerance for number in numbers for value in expected)

    average_columns: list[int] = []
    for line in answer.splitlines():
        if line.strip().startswith("|"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells if cell):
                continue
            if average_columns and any(matches(cells[index]) for index in average_columns if index < len(cells)):
                return True
            header_columns = [index for index, cell in enumerate(cells) if average.search(cell)]
            if header_columns and not any(matches(cell) for cell in cells):
                average_columns = header_columns
            elif average.search(line) and matches(line):
                return True
            continue
        average_columns = []
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            if average.search(sentence) and matches(sentence):
                return True
    return False


@pytest.mark.nightly
@pytest.mark.product_e2e
class TestChatAgentic:
    """N5: Chat agentic workflow tests."""

    def test_multi_turn_context(self, mock_args):
        """N5-02: Multi-turn dialogue preserves context."""
        question1 = "How many schools are in Fresno county?"
        question2 = "And how many in Alameda county?"

        with patch("datus.cli.repl.PromptSession.prompt") as mock_prompt:
            mock_prompt.side_effect = [
                question1,
                question2,
                EOFError,
            ]
            with (
                patch("datus.cli.repl.DatusCLI.prompt_input") as mock_internal,
                patch("datus.cli.repl.AtReferenceCompleter.parse_at_context") as at_data,
            ):
                at_data.return_value = [], [], [], None
                mock_internal.side_effect = ["n", "n"]
                cli = DatusCLI(args=mock_args)

                wait_for_agent(cli)
                cli.run()

        actions = cli.actions.get_actions()
        chat_responses = [a for a in actions if a.action_type == "chat_response"]
        assert len(chat_responses) >= 2, f"Should have at least 2 chat responses for 2 turns, got {len(chat_responses)}"

        # Both should be successful
        for i, resp in enumerate(chat_responses):
            assert resp.output.get("success") is True, f"Chat response {i + 1} should be successful"

    def test_tool_call_combination(self, mock_args):
        """N5-03: Tool call combination -- multiple tools used during execution."""
        question = "What is the average SAT reading score for schools in Fresno county?"

        with patch("datus.cli.repl.PromptSession.prompt") as mock_prompt:
            mock_prompt.side_effect = [question, EOFError]
            with (
                patch("datus.cli.repl.DatusCLI.prompt_input") as mock_internal,
                patch("datus.cli.repl.AtReferenceCompleter.parse_at_context") as at_data,
            ):
                at_data.return_value = [], [], [], None
                mock_internal.side_effect = ["n"]
                cli = DatusCLI(args=mock_args)

                wait_for_agent(cli)
                cli.run()

        actions = cli.actions.get_actions()
        chat_responses = [a for a in actions if a.action_type == "chat_response"]
        assert len(chat_responses) == 1, f"Should have exactly one chat_response, got {len(chat_responses)}"

        response = chat_responses[0]
        assert response.output.get("success") is True, "Chat response should be successful"

        # How many tools the model needs is its own choice; the contract is that it queried the
        # datasource and answered from the data. "Average for schools" has three defensible readings.
        tools_used = response.output.get("execution_stats", {}).get("tools_used", [])
        assert "execute_sql" in tools_used, f"The answer must come from executed SQL, got tools: {tools_used}"
        expected = _fresno_average_reading_scores(cli.agent_config.current_db_config().uri)
        # A count near an average must not pass for the average itself.
        assert not _states_average(
            f"There are {round(expected[0])} schools in Fresno county. I cannot determine the average SAT reading score.",
            expected,
        )
        answer = response.output.get("response") or ""
        assert _states_average(answer, expected), (
            f"Answer should state one of the data-backed averages {expected}: {answer!r}"
        )

    @pytest.mark.asyncio
    async def test_streaming_response(self, mock_args):
        """N5-05: Streaming response generates action sequence."""
        question = "How many schools are there in Los Angeles county?"

        with patch("datus.cli.repl.PromptSession.prompt") as mock_prompt:
            mock_prompt.side_effect = [question, ".chat_info", EOFError]
            with (
                patch("datus.cli.repl.DatusCLI.prompt_input") as mock_internal,
                patch("datus.cli.repl.AtReferenceCompleter.parse_at_context") as at_data,
            ):
                at_data.return_value = [], [], [], None
                mock_internal.side_effect = ["n"]
                cli = DatusCLI(args=mock_args)

                wait_for_agent(cli)
                cli.run()

        actions = cli.actions.get_actions()
        assert len(actions) > 0, "Should have action history"

        # Verify action sequence includes chat_response
        action_types = [a.action_type for a in actions]
        assert "chat_response" in action_types, f"Should have chat_response action, got types: {action_types}"

        # Verify session info
        assert cli.chat_commands.current_node is not None, "Should have an active chat node"
        session_info = await cli.chat_commands.current_node.get_session_info()
        assert session_info.get("session_id"), "Should have a valid session ID"
        assert session_info.get("action_count", 0) > 0, "Session should have recorded actions"

    def test_single_turn_chat(self, mock_args):
        """N5-01: Basic single-turn chat generates SQL and returns result."""
        question = "List 5 schools in Fresno county using a SQL query"

        with patch("datus.cli.repl.PromptSession.prompt") as mock_prompt:
            mock_prompt.side_effect = [question, EOFError]
            with (
                patch("datus.cli.repl.DatusCLI.prompt_input") as mock_internal,
                patch("datus.cli.repl.AtReferenceCompleter.parse_at_context") as at_data,
            ):
                at_data.return_value = [], [], [], None
                mock_internal.side_effect = ["n"]
                cli = DatusCLI(args=mock_args)

                wait_for_agent(cli)
                cli.run()

        actions = cli.actions.get_actions()
        chat_responses = [a for a in actions if a.action_type == "chat_response"]
        assert len(chat_responses) == 1, f"Should have exactly one chat_response, got {len(chat_responses)}"

        response = chat_responses[0]
        assert response.output.get("success") is True, "Chat response should be successful"

        # Verify by behavior, not response formatting: the agent must have actually
        # executed a SQL query (tools_used contains read_query/run_query) AND the
        # response must mention the subject ("fresno"). The chat node is free to
        # present results as a markdown summary without quoting the SELECT verbatim,
        # so asserting on the literal string "select" makes the test LLM-brittle.
        execution_stats = response.output.get("execution_stats", {}) or {}
        tools_used = execution_stats.get("tools_used", []) or []
        assert any(t and ("query" in t.lower() or "sql" in t.lower()) for t in tools_used), (
            f"Agent should execute a SQL/query tool to answer the data question, tools_used: {tools_used}"
        )
        response_text = (response.output.get("response") or "").lower()
        assert "fresno" in response_text, (
            f"Response should reference 'Fresno' (the filter from the question), got response: {response_text[:500]}"
        )
