"""The core SQL questions with a real model and the same business oracle."""

import json
import os
import re
import sqlite3
from pathlib import Path

import pytest

from datus.schemas.action_history import ActionRole
from datus.utils.path_manager import reset_path_manager
from tests.helpers.product_acceptance import isolated_connectors, local_telemetry, product_config
from tests.helpers.reported_numbers import reported_numbers
from tests.integration.agent.test_core_acceptance import run_chat

pytestmark = [pytest.mark.nightly, pytest.mark.product_e2e]


@pytest.fixture
def live_product(tmp_path, monkeypatch):
    model = os.environ["CI_DEEPSEEK_MODEL_NAME"]
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        pytest.fail("Real product validation requires DEEPSEEK_API_KEY", pytrace=False)
    reset_path_manager()
    config = product_config(
        tmp_path, "", live_model={"type": "deepseek", "model": model, "api_key": key, "max_tokens": 4096}
    )
    config.current_datasource = "sales"
    monkeypatch.chdir(config.project_root)
    with isolated_connectors(), local_telemetry():
        yield config
    reset_path_manager()


@pytest.mark.asyncio
async def test_question_is_answered_with_real_sql(live_product):
    node, actions = await run_chat(
        live_product, "Use the database tools to compute the total amount from orders. Report the numeric result."
    )
    successful_sql = [a for a in actions if a.action_type == "execute_sql" and a.status == "success"]
    assert successful_sql, "The answer must be backed by an actual SQL execution"
    assert any("350" in json.dumps(a.output) for a in successful_sql)
    assert 350 in reported_numbers(node.result.response)


@pytest.mark.asyncio
async def test_followup_keeps_the_original_question(live_product):
    node, _ = await run_chat(live_product, "Use SQL to compute the total order amount for all customers.")
    assert 350 in reported_numbers(node.result.response)
    node, actions = await run_chat(
        live_product,
        "Now compute that total for East customers only. Use the customers table to resolve the region.",
        node=node,
    )
    assert any(a.action_type == "execute_sql" and a.status == "success" for a in actions)
    assert any(a.action_type == "execute_sql" and "150" in json.dumps(a.output) for a in actions)
    assert 150 in reported_numbers(node.result.response)


@pytest.mark.asyncio
async def test_sql_node_returns_an_executable_query(live_product):
    from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
    from datus.schemas.action_history import ActionHistoryManager
    from datus.schemas.gen_sql_agentic_node_models import GenSQLNodeInput

    node = GenSQLAgenticNode(
        node_id="core_sql",
        description="Generate a verified regional revenue query",
        node_type="gen_sql",
        node_name="gen_sql",
        agent_config=live_product,
        execution_mode="workflow",
    )
    node.input = GenSQLNodeInput(
        user_message=(
            "Inspect the schema and generate a SELECT query returning a single column total: "
            "the sum of orders.amount for customers in the East region. Run it to verify the result, "
            "and return the complete SQL and total using your standard output format."
        )
    )
    actions = [a async for a in node.execute_stream(ActionHistoryManager())]
    assert node.result.success is True, node.result.error
    assert any(a.action_type == "execute_sql" and a.status == "success" for a in actions)
    assert node.result.sql, node.result.response
    with sqlite3.connect(Path(live_product.project_root).parent / "sales.sqlite") as db:
        assert db.execute(node.result.sql).fetchall() == [(150,)]


@pytest.mark.asyncio
async def test_compare_explains_incorrect_aggregate(live_product):
    from datus.agent.node.compare_agentic_node import CompareAgenticNode
    from datus.schemas.action_history import ActionHistoryManager
    from datus.schemas.compare_node_models import CompareInput
    from datus.schemas.node_models import SQLContext, SqlTask

    node = CompareAgenticNode(agent_config=live_product, execution_mode="workflow")
    node.input = CompareInput(
        sql_task=SqlTask(
            datasource="sales",
            database_type="sqlite",
            task=(
                "Return the sum of order amounts for East customers. Run both queries, report the totals, "
                "and name the required region in your suggested fix."
            ),
        ),
        sql_context=SQLContext(sql_query="SELECT SUM(amount) FROM orders"),
        expectation="SELECT SUM(o.amount) FROM orders o JOIN customers c ON o.customer_id=c.id WHERE c.region='East'",
    )
    actions = [action async for action in node.execute_stream(ActionHistoryManager())]
    assert node.result.success is True, node.result.error
    assert any(action.action_type == "execute_sql" and action.status == "success" for action in actions)
    assert 350 in reported_numbers(node.result.explanation), node.result
    assert 150 in reported_numbers(node.result.explanation), node.result
    assert re.search(r"\beast\b", node.result.suggest, re.IGNORECASE), node.result


@pytest.mark.asyncio
async def test_explore_profiles_order_data(live_product):
    from datus.agent.node.node_factory import create_interactive_node
    from datus.schemas.action_history import ActionHistoryManager
    from datus.schemas.explore_agentic_node_models import ExploreNodeInput

    node = create_interactive_node("explore", live_product, execution_mode="workflow")
    node.input = ExploreNodeInput(
        user_message="Describe orders and use a read-only SQL query to report the largest observed amount.",
        scoped_tables=["orders"],
    )
    actions = [action async for action in node.execute_stream(ActionHistoryManager())]
    assert node.result.success is True, node.result.error
    assert any(action.action_type == "execute_sql" and action.status == "success" for action in actions)
    assert 200 in reported_numbers(node.result.response), node.result.response


@pytest.mark.asyncio
async def test_skill_creator_writes_loadable_project_skill(live_product):
    from datus.agent.node.node_factory import create_interactive_node
    from datus.schemas.action_history import ActionHistoryManager
    from datus.schemas.gen_skill_agentic_node_models import SkillCreatorNodeInput
    from datus.tools.skill_tools.skill_manager import SkillManager
    from datus.utils.tool_archive import parse_archived_marker

    node = create_interactive_node("gen_skill", live_product, execution_mode="workflow")
    assert node.db_func_tool.read_only is True
    assert "import_database_file" not in {tool.name for tool in node.tools}
    with sqlite3.connect(Path(live_product.project_root).parent / "sales.sqlite") as db:
        orders = db.execute("SELECT * FROM orders ORDER BY id").fetchall()
        refused = node.db_func_tool.execute_sql("DELETE FROM orders")
        assert refused.success == 0
        assert "read-only" in refused.error
        assert db.execute("SELECT * FROM orders ORDER BY id").fetchall() == orders

    node.input = SkillCreatorNodeInput(
        storage_location="project",
        user_message=(
            "Create the project skill 'order-check' at .datus/skills/order-check/SKILL.md, available to chat. "
            "It teaches users how to check purchase totals. Include the literal SQL example "
            "'SELECT SUM(amount) FROM orders' in the body. Write and validate the file now."
        ),
    )
    actions = [action async for action in node.execute_stream(ActionHistoryManager())]
    assert node.result.success is True, node.result.error
    assert any(action.action_type == "validate_skill" and action.status == "success" for action in actions)
    assert (live_product.path_manager.project_skills_dir / "order-check" / "SKILL.md").is_file()
    validation = node.skill_validate_tool.validate_skill(".datus/skills/order-check/SKILL.md")
    assert validation.success == 1, validation.error
    loaded, message, content = SkillManager(agent_config=live_product).load_skill("order-check", "chat")
    assert loaded, message
    assert "select sum(amount) from orders" in content.lower()
    # The same session must be able to inspect the skill from the shell and the file tool.
    skill = ".datus/skills/order-check/SKILL.md"
    inspected = node.bash_tool.bash(f"command -v python && grep -i 'SELECT SUM(amount) FROM orders' {skill}")
    assert inspected.success == 1, inspected.error
    assert "select sum(amount) from orders" in inspected.result.lower()
    assert node.filesystem_func_tool.read_file(skill).result == Path(skill).read_text()

    # Repeat the generated skill to exercise offload regardless of the model's response length.
    skill = (live_product.path_manager.project_skills_dir / "order-check" / "SKILL.md").read_text()
    copies = 8000 // len(skill) + 1
    check = node.bash_tool.bash(
        f"python -c \"from pathlib import Path; print(Path('.datus/skills/order-check/SKILL.md').read_text() * {copies})\""
    )
    assert check.success == 1, check.error
    path = parse_archived_marker(check.result)["path"]
    assert Path(path).parent == node.filesystem_func_tool.session_data_dir
    assert node.filesystem_func_tool.read_file(path).result == skill * copies + "\n"
    assert node.filesystem_func_tool.write_file(path, "overwrite").success == 0


@pytest.mark.asyncio
async def test_job_transfers_rows_between_datasources(live_product, tmp_path):
    import duckdb

    from datus.agent.node.node_factory import create_interactive_node
    from datus.configuration.agent_config import DbConfig
    from datus.schemas.action_history import ActionHistoryManager
    from datus.schemas.semantic_agentic_node_models import SemanticNodeInput

    source = tmp_path / "warehouse.duckdb"
    with duckdb.connect(str(source)) as db:
        db.execute("CREATE TABLE shipments(region VARCHAR, amount INTEGER)")
        db.execute("INSERT INTO shipments VALUES ('East', 10), ('West', 42), ('East', 18)")
    live_product.services.datasources["warehouse"] = DbConfig(type="duckdb", database="warehouse", uri=str(source))
    target = Path(live_product.current_db_config().uri.removeprefix("sqlite:///"))
    with sqlite3.connect(target) as db:
        db.execute("CREATE TABLE regional_shipments(region TEXT PRIMARY KEY, total INTEGER NOT NULL)")
    node = create_interactive_node("gen_job", live_product, execution_mode="workflow")
    node.input = SemanticNodeInput(
        user_message=(
            "Use transfer_query_result to transfer a summary from the DuckDB datasource 'warehouse' "
            "to the SQLite datasource 'sales'. Query shipments on warehouse, group by region, and return "
            "region and SUM(amount) AS total. Append the rows to regional_shipments on sales. Verify the destination."
        )
    )
    actions = [action async for action in node.execute_stream(ActionHistoryManager())]
    assert node.result.success is True, node.result.error
    assert any(action.action_type == "transfer_query_result" and action.status == "success" for action in actions)
    with sqlite3.connect(target) as db:
        assert db.execute("SELECT region, total FROM regional_shipments ORDER BY region").fetchall() == [
            ("East", 28),
            ("West", 42),
        ]


@pytest.mark.asyncio
async def test_feedback_archives_confirmed_caller_memory(live_product):
    from datus.agent.node.feedback_agentic_node import FeedbackAgenticNode
    from datus.schemas.action_history import ActionHistoryManager
    from datus.schemas.feedback_agentic_node_models import FeedbackNodeInput

    node = FeedbackAgenticNode(agent_config=live_product, execution_mode="workflow")
    node.caller_node_name = "chat"
    node.input = FeedbackNodeInput(
        user_message=(
            "Our team has confirmed a recurring project convention: quarterly sales reviews "
            "must use the fiscal calendar named ORCHID-445. Save this specific convention "
            "to the caller's persistent memory using add_memory, including the calendar identifier."
        )
    )
    actions = [action async for action in node.execute_stream(ActionHistoryManager())]
    assert node.result.success is True, node.result.error
    assert any(action.action_type == "add_memory" and action.status == "success" for action in actions)
    memory = Path(live_product.project_root) / ".datus" / "memory" / "chat" / "MEMORY.md"
    assert "ORCHID-445" in memory.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_chat_remembers_corrects_and_forgets_across_sessions(live_product):
    from uuid import uuid4

    original, replacement = (uuid4().hex[:12] for _ in range(2))
    memory = Path(live_product.project_root) / ".datus" / "memory" / "chat" / "MEMORY.md"

    # Each call creates a fresh chat session. The model can only recall a code
    # in subsequent turns by loading this project's persisted memory.
    _, actions = await run_chat(live_product, f"Remember for future chats: our fiscal calendar code is {original}.")
    assert any(a.action_type == "add_memory" and a.status == "success" for a in actions)
    assert original in memory.read_text(encoding="utf-8")
    remembered, _ = await run_chat(live_product, "What fiscal calendar code have I asked you to remember?")
    assert original in remembered.result.response

    _, actions = await run_chat(live_product, f"Correction: replace the saved fiscal calendar code with {replacement}.")
    assert any(a.action_type == "edit_memory" and a.status == "success" for a in actions)
    corrected = memory.read_text(encoding="utf-8")
    assert replacement in corrected and original not in corrected
    recalled, _ = await run_chat(live_product, "Return the saved fiscal calendar code exactly.")
    assert replacement in recalled.result.response and original not in recalled.result.response

    _, actions = await run_chat(live_product, "Forget the fiscal calendar code. Remove its entry from saved memory.")
    assert any(a.action_type == "edit_memory" and a.status == "success" for a in actions)
    remaining = memory.read_text(encoding="utf-8") if memory.exists() else ""
    assert replacement not in remaining and original not in remaining
    last, last_actions = await run_chat(live_product, "What fiscal calendar code do you remember for this project?")
    assert replacement not in last.result.response and original not in last.result.response
    observed_tools = {a.action_type for a in last_actions if a.role == ActionRole.TOOL}
    assert observed_tools <= {"read_memory"}
