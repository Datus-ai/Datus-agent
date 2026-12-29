"""Opening prompts, conditional SQLite writes and title events."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from datus.api.models.cli_models import StreamChatInput
from datus.api.services.background_drain import drain_background_tasks
from datus.api.services.chat_service import ChatService
from datus.api.services.chat_task_manager import ChatTaskManager
from datus.api.services.session_title_service import _validate_title, generate_session_title, opening_question
from datus.configuration.agent_config import ModelConfig
from datus.models.base import LLMBaseModel
from datus.models.session_manager import SessionManager


@pytest.mark.parametrize(
    "question,title",
    [
        ("请帮我分析上周的 GMV 变化", "上周 GMV 变化"),
        ("分别执行以下 SQL", "执行相关 SQL 分析数据"),
        ("我能访问哪些表", "数据表访问权限"),
        ("Run SQL: SELECT COUNT(*) FROM schools", "Run SQL to count schools"),
        ("Please run the following SQL: SELECT COUNT(*) FROM schools;", "Run SQL to tally schools"),
        ("SQL: SELECT * FROM orders; Please explain the query", "Explain SQL query"),
        ("Please select products from this list; show the top five", "Product selection"),
        ("Check `SELECT id FROM users` and explain duplicates", "Investigate duplicates"),
        ("Check SELECT * FROM orders and explain duplicates", "Investigate duplicates"),
        ("Ejecuta estas consultas SQL", "Ejecutar SQL para analizar datos"),
        ("先月の売上を地域別に調べて", "地域別の売上"),
        ("지난달 매출 추이를 보여줘", "지난달 매출 추이"),
        ("Montrez les ventes par région", "Ventes par région"),
        ("¿Cómo cambian las ventas mensuales?", "Ventas mensuales"),
        ("اعرض المبيعات حسب المنطقة", "المبيعات حسب المنطقة"),
        ("Покажи продажи за июнь", "Продажи за июнь"),
        ("Show daily sales", "Daily sales"),
        ("Show C# sales", "C# sales"),
        ("Compare net_order_total by region", "Net_order_total by region"),
        ("Explain COUNT(*) in SQL", "SQL COUNT(*)"),
    ],
)
def test_title_preserves_question_language(question, title):
    assert _validate_title(question, title) == title


@pytest.mark.parametrize(
    "question,title",
    [
        ("用 SQL 分析 GMV", "GMV SQL"),
        ("请解释订单转化率的计算公式", "订单转化率 = 已完成订单数 ÷ 访客数 × 100%"),
        ("先月の売上を調べて", "明日の天気予報"),
        ("请执行 SQL 查询订单", "SQL 旅行计划"),
        ("分析销售趋势", "Sales trends"),
        ("分析销售趋势", "销售 Sales trends"),
        ("Show sales trends", "销售趋势"),
        ("¿Cuáles son las ventas?", "Sales overview"),
        ("Ejecuta estas consultas SQL: SELECT COUNT(*) FROM pedidos", "Run SQL to count orders"),
        ("先月の売上を教えて", "Monthly sales"),
        ("Show sales", "**Sales**"),
        ("Show C# sales", "C# **sales**"),
        ("Show daily sales", "Daily _sales_"),
        ("Show sales", "`Sales`"),
        ("分析销售趋势", "# 销售趋势"),
        ("Show sales", "Sales\nShow"),
        ("Show sales", "S" * 65),
        ("Show sales", "   "),
    ],
)
def test_unusable_titles_fall_back_to_question(question, title):
    assert _validate_title(question, title) is None


def test_only_an_original_human_question_supplies_a_prompt():
    for kwargs in (
        {"session_id": "continued"},
        {"source_session_id": "copy"},
        {"origin": "orchestrator"},
        {"subagent_id": "feedback"},
    ):
        assert not opening_question(StreamChatInput(message="Show sales", **kwargs))
    file = {
        "type": "text_file",
        "payload": {
            "attachmentId": "a" * 32,
            "fileName": "secret.csv",
            "size": 1,
            "mimeType": "text/csv",
            "createdAt": "now",
        },
    }
    request = StreamChatInput(messages=[file], language="en")
    request.message = "Call read_file on: /private/secret.csv"
    assert not opening_question(request)
    request = StreamChatInput(
        messages=[file, {"type": "markdown", "payload": {"content": "分析销售趋势"}}], language="en"
    )
    request.message += " Call read_file on: /private/secret.csv"
    assert opening_question(request) == "分析销售趋势"


@pytest.mark.asyncio
async def test_codex_skips_unbounded_title_generation(real_agent_config):
    manager = SessionManager(real_agent_config.session_dir)
    session = manager.get_session("unbounded")
    question = "Show daily sales"
    await session.add_items([{"role": "user", "content": question}])
    codex = ModelConfig(type="codex", model="gpt-5.3-codex", api_key="dummy")

    with (
        patch.object(real_agent_config, "active_model", return_value=codex),
        patch(
            "datus.models.codex_model.CodexModel.generate_with_tools", return_value={"content": "Daily sales"}
        ) as send,
    ):
        result = await generate_session_title(real_agent_config, manager, "unbounded", question, asyncio.Event())
        send.assert_not_called()

    info = manager.get_session_info("unbounded")
    assert result is None
    assert info["first_user_message"] == question
    assert info.get("display_name") is None


@pytest.mark.asyncio
async def test_preexisting_name_skips_model(real_agent_config):
    manager = SessionManager(real_agent_config.session_dir)
    session = manager.get_session("named")
    await session.add_items([{"role": "user", "content": "Sales last month"}])
    assert manager.rename_session("named", "Mine")
    with patch.object(LLMBaseModel, "from_config") as create:
        assert (
            await generate_session_title(real_agent_config, manager, "named", "Sales last month", asyncio.Event())
            is None
        )
        create.assert_not_called()
    assert manager.get_session_info("named")["display_name"] == "Mine"


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["rename", "delete", "failure", "success"])
async def test_late_generation_preserves_user_changes(real_agent_config, outcome):
    manager = SessionManager(real_agent_config.session_dir)
    session = manager.get_session("late")
    question = "Show daily sales"
    started = asyncio.Event()
    release = asyncio.Event()
    persisted = asyncio.Event()

    async def answer(**kwargs):
        started.set()
        await release.wait()
        if outcome == "failure":
            raise TimeoutError
        return {"content": "Daily sales"}

    with patch.object(LLMBaseModel, "from_config") as create:
        create.return_value.generate_with_tools = AsyncMock(side_effect=answer)
        task = asyncio.create_task(generate_session_title(real_agent_config, manager, "late", question, persisted))
        await asyncio.wait_for(started.wait(), timeout=3)
        await session.add_items([{"role": "user", "content": question}])
        if outcome == "rename":
            assert manager.rename_session("late", "Personal")
        elif outcome == "delete":
            manager.delete_session("late")
        persisted.set()
        release.set()
        result = await task
        create.return_value.generate_with_tools.assert_awaited_once()
    if outcome == "delete":
        assert not manager.session_exists("late")
        assert result is None
    else:
        info = manager.get_session_info("late")
        assert info["first_user_message"] == question
        assert info.get("display_name") == {"success": "Daily sales", "rename": "Personal"}.get(outcome)
        assert result == ("Daily sales" if outcome == "success" else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("subagent_id", [None, "gen_sql"])
async def test_title_event_is_replayable_and_only_first_turn_calls_model(real_agent_config, subagent_id):
    tasks = ChatTaskManager()
    service = ChatService(real_agent_config, tasks)
    manager = tasks.session_manager(real_agent_config, None)
    saved = asyncio.Event()
    question = "分析本周的订单金额"

    async def answer(**kwargs):
        await saved.wait()
        return {"content": "本周订单金额"}

    class Node:
        def __init__(self, node_id):
            self.session_id = node_id

        async def execute_stream_with_interactions(self, history):
            session = manager.get_session(self.session_id)
            await session.add_items([{"role": "user", "content": question}])
            saved.set()
            await drain_background_tasks()
            if False:
                yield

        async def get_last_turn_usage(self):
            return None

    def create_node(*args, node_id, **kwargs):
        return Node(node_id)

    with patch.object(tasks, "_create_node", create_node), patch.object(LLMBaseModel, "from_config") as create:
        create.return_value.generate_with_tools = AsyncMock(side_effect=answer)
        request = StreamChatInput(message=question, language="en", subagent_id=subagent_id)
        events = [e async for e in service.stream_chat(request, sub_agent_id=subagent_id)]
        (title,) = [e for e in events if e.event == "title"]
        sid = request.session_id
        assert title.data.model_dump() == {"session_id": sid, "title": "本周订单金额"}
        assert events[-1].event == "end" and not events[-1].data.title_pending
        assert [e.id for e in events] == list(range(len(events)))
        replay = [e async for e in tasks.consume_events(tasks.get_task(sid), start_from=title.id)]
        assert replay[0] == title
        followup = [e async for e in service.stream_chat(request, sub_agent_id=subagent_id)]
        assert followup[-1].event == "end"
        assert all(e.event != "title" for e in followup)
        create.return_value.generate_with_tools.assert_awaited_once()
