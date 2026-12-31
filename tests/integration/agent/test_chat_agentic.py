import re
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from datus.cli.repl import DatusCLI
from datus.schemas.action_history import ActionHistory
from datus.storage.schema_metadata import create_metadata_rag
from datus.storage.schema_metadata.local_init import init_local_schema
from datus.tools.func_tool.database import DBFuncTool
from datus.utils.exceptions import ErrorCode
from tests.integration.conftest import wait_for_agent


def _assert_no_policy_denials(actions: list[ActionHistory]) -> None:
    # A successful final answer can mask an earlier rejected tool call.
    denial = re.compile(
        rf"error_code={ErrorCode.POLICY_DENIED.code}|policy denied|metadata access denied|"
        r"object inspection is unavailable|unable to determine metadata visibility",
        re.IGNORECASE,
    )
    assert not [action.action_id for action in actions if denial.search(str(action.output))]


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
        _assert_no_policy_denials(actions)

        tool = DBFuncTool(agent_config=cli.agent_config, read_only=True)
        try:
            first = tool.list_tables(page_size=2)
            assert first.success == 1, first.error
            assert first.result["total"] == 3
            assert len(first.result["items"]) == 2
            assert first.result["has_more"] is True
            page = first.result["extra"]
            assert page["snapshot_id"] and page["next_offset"] == 2
            last = tool.list_tables(page_size=2, offset=page["next_offset"], snapshot_id=page["snapshot_id"])
            assert last.success == 1, last.error
            assert last.result["has_more"] is False
            assert last.result["extra"]["snapshot_id"] == page["snapshot_id"]
            items = first.result["items"] + last.result["items"]
            assert sorted(item["qualified_name"].split(".")[-1] for item in items) == ["frpm", "satscores", "schools"]

            schema = tool.describe_table("schools")
            assert schema.success == 1, schema.error
            assert {"CDSCode", "County", "School"} <= {col["name"] for col in schema.result["columns"]}
        finally:
            tool.close()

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

        # Verify action sequence includes chat_response
        action_types = [a.action_type for a in actions]
        assert "chat_response" in action_types, f"Should have chat_response action, got types: {action_types}"

        # Verify session info
        node = cli.chat_commands.current_node
        session_info = await node.get_session_info()
        assert session_info["session_id"] == node.session_id and node.session_id
        assert session_info.get("action_count", 0) > 0, "Session should have recorded actions"

        reading = node.session_manager.load_context_state(session_info["session_id"])
        assert reading is not None and reading.last_call_input_tokens > 0
        assert reading.context_length == (node.context_length or 0)

    def test_single_turn_chat(self, mock_args, tmp_path):
        """N5-01: Basic single-turn chat generates SQL and returns result."""
        question = "List 5 schools in Fresno county using a SQL query"

        # Build a private index from the same SQLite datasource without relying on a warm embedding cache.
        config = yaml.safe_load(Path(mock_args.config).read_text())
        config["agent"]["home"] = str(tmp_path)
        config["agent"]["autocomplete"] = {"background_sync_on_startup": False}
        config["agent"]["kb"] = {"search": {"mode": "fts"}}
        config_path = tmp_path / "agent.yml"
        config_path.write_text(yaml.safe_dump(config))
        mock_args.config = str(config_path)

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
        _assert_no_policy_denials(actions)

        init_local_schema(create_metadata_rag(cli.agent_config), cli.agent_config, cli.db_manager)
        tool = DBFuncTool(agent_config=cli.agent_config, read_only=True)
        try:
            search = tool.search_table("schools")
            assert search.success == 1, search.error
            schools = [row for row in search.result["metadata"] if row["table_name"].split(".")[-1] == "schools"]
            assert len(schools) == 1
            sample = str(schools[0]["sample_rows"][0])
            assert "CDSCode" in sample and "NCESDist" in sample and "School" in sample
        finally:
            tool.close()
