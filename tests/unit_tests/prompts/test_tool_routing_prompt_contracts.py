"""Check system-prompt instructions against the tools exposed on a real node turn."""

import re

import pytest
import pytest_asyncio

from datus.agent.node.deliverable_node import DeliverableAgenticNode
from datus.agent.node.gen_dashboard_agentic_node import GenDashboardAgenticNode
from datus.agent.node.gen_job_agentic_node import GenJobAgenticNode
from datus.agent.node.node_factory import create_interactive_node, create_node_input
from datus.agent.node.scheduler_agentic_node import SchedulerAgenticNode
from datus.agent.node.stream_run_context import StreamRunContext
from datus.prompts.prompt_manager import PromptManager
from datus.schemas.action_history import ActionHistoryManager
from datus.tools.registry.capabilities import TOOL_CAPABILITIES
from datus.utils.path_manager import DatusPathManager

DELIVERABLE_NODES = {
    "gen_job": GenJobAgenticNode,
    "scheduler": SchedulerAgenticNode,
    "gen_dashboard": GenDashboardAgenticNode,
}
NATIVE_TOOL_NAMES = {tool_id.split(".", 1)[1] for tool_id in TOOL_CAPABILITIES}
TOOL_CALL = re.compile(r"`([a-z_]\w*)\(([^\n`]*)\)`")
KEYWORD_ARGUMENT = re.compile(r"(?:^|,)\s*([a-z_]\w*)\s*=")
PROHIBITION = re.compile(r"\b(?:do not|never) (?:manually )?(?:call|use)\b[^.;\n]*", re.IGNORECASE)
AVAILABILITY_CHECK = re.compile(r"\b(?:if|when) `[a-z_]\w*` is available\b", re.IGNORECASE)
CHAT_GROUPS = {
    "Database tools for matching tables": "execute_sql",
    "Filesystem tools for reading and writing": "read_file",
    "Contextual search tools for listing domain": "search_metrics",
    "Date parsing tools:": "parse_temporal_expressions",
    "When users ask about data, use database tools": "execute_sql",
    "Use `ask_user` only for material choices": "ask_user",
}
LEAN_CHAT_GROUPS = {
    "read-only `execute_sql`": "execute_sql",
    "`knowledge/pending-questions.md`, when present, records unresolved proposals": "read_file",
    "After explicit confirmation or correction, update": "write_file",
    "Use `parse_temporal_expressions` only for complex or ambiguous": "parse_temporal_expressions",
    "Use `ask_user` for unresolved material choices": "ask_user",
    "Use `export_query` for query-result files": "export_query",
    "Load relevant guidance with `load_skill`": "load_skill",
    "## Delegation": "task",
}
DISCOVERY_TOOLS = {"list_databases", "list_schemas", "list_tables", "search_table"}
MIGRATION_HELPERS = {"get_migration_capabilities", "suggest_table_layout", "validate_ddl"}


@pytest_asyncio.fixture(
    params=[
        ("chat", "interactive", None, False),
        ("chat", "interactive", "db_tools.*", False),
        ("chat", "workflow", "bash_tools.*", False),
        ("chat", "interactive", None, False, "1.3"),
        ("chat", "interactive", "db_tools.*", False, "1.3"),
        ("chat", "workflow", "bash_tools.*", False, "1.3"),
        ("explore", "workflow", None, False),
        ("explore", "workflow", None, True),
        ("gen_job", "interactive", None, False),
        ("gen_job", "workflow", None, False),
        ("scheduler", "workflow", None, False),
        ("gen_dashboard", "interactive", None, False),
        ("ask_metrics", "workflow", None, False),
        (
            "ask_metrics",
            "workflow",
            "semantic_tools.get_metric, semantic_tools.query_metrics, context_search_tools.search_metrics",
            False,
        ),
    ],
    ids=[
        "chat-default",
        "chat-db-only",
        "chat-workflow",
        "lean-chat-default",
        "lean-chat-db-only",
        "lean-chat-workflow",
        "explore-default",
        "explore-scoped",
        "gen-job-interactive",
        "gen-job-workflow",
        "scheduler-workflow",
        "dashboard-without-bi",
        "ask-metrics-default",
        "ask-metrics-search-only-discovery",
    ],
)
async def rendered_turn(request, real_agent_config, mock_llm_create):
    name, mode, patterns, scoped, *version_override = request.param
    version = next(iter(version_override), "1.2" if name == "chat" else "1.0")
    config = real_agent_config
    config.agentic_nodes.setdefault(name, {})
    if patterns:
        config.agentic_nodes[name]["tools"] = patterns
    if name == "scheduler":
        config.init_scheduler_services({"test_scheduler": {"type": "airflow"}})
    if name == "gen_dashboard":
        config.dashboard_config = {}
        config.agentic_nodes[name]["bi_platform"] = None

    if name in DELIVERABLE_NODES:
        node = DELIVERABLE_NODES[name](agent_config=config, execution_mode=mode)
    else:
        node = create_interactive_node(None if name == "chat" else name, config, execution_mode=mode)

    inputs = {"scoped_tables": ["satscores"]} if scoped else {}
    node.input = create_node_input("Inspect the available data", node, **inputs)
    ctx = StreamRunContext(node.input, ActionHistoryManager())
    node._apply_turn_db_context()
    await node._before_stream(ctx)
    node._prepare_turn_tools(ctx)
    if isinstance(node, DeliverableAgenticNode):
        prompt = node._get_system_prompt(node._prepare_template_context(node.input), prompt_version=version)
    else:
        prompt = node._get_system_prompt(prompt_version=version)

    # The date block starts runtime additions such as project context and skill
    # prose. Only the shipped template (including its Jinja includes) is tested.
    template_prompt = prompt.split("\n\nCurrent context:\n- Current date:", 1)[0]
    return name, mode, patterns, scoped, version, template_prompt, {tool.name: tool for tool in node.tools}


def _positive_instructions(prompt: str) -> str:
    return PROHIBITION.sub("", prompt)


@pytest.mark.parametrize(
    ("template", "version"),
    [("chat_system", "1.2"), ("chat_system", "1.3"), ("ask_metrics_system", "1.0")],
)
@pytest.mark.parametrize("missing_tool", [None, "get_metric", "get_dataset"], ids=["both", "no-metric", "no-dataset"])
def test_wait_for_metric_definition_only_when_both_tools_are_available(tmp_path, template, version, missing_tool):
    manager = PromptManager(path_manager=DatusPathManager(tmp_path / "home"))
    tools = [tool for tool in ("query_metrics", "get_metric", "get_dataset") if tool != missing_tool]
    prompt = manager.render_template(template, version=version, tool_names=tools)

    instruction = "If you need `get_metric` to identify a dataset, wait for its result before calling `get_dataset`."
    assert (instruction in prompt) is (missing_tool is None)


def test_positive_tool_instructions_use_exposed_tools(rendered_turn):
    name, mode, patterns, scoped, version, prompt, tools = rendered_turn
    assert "get_table_ddl" not in prompt
    instructions = _positive_instructions(prompt)
    # A tool named only in an availability check is not an instruction to call it.
    required = AVAILABILITY_CHECK.sub("", instructions)
    calls = {tool for tool, _ in TOOL_CALL.findall(required)} - {"fixed"}  # Semantic expression, not a tool.
    if name == "chat" and version == "1.2" and "load_skill" not in tools:
        # The conversion preamble makes the call conditional on dashboard-bootstrap
        # appearing in available_skills, which requires a mounted skill loader.
        calls.discard("load_skill")
    mentions = set(re.findall(r"`([a-z_]\w*)`", required)) & NATIVE_TOOL_NAMES
    if "Use ask_user" in required:
        mentions.add("ask_user")
    capability_lists = re.findall(r"^[-] \*\*(?:Read Operations|\w+ CRUD)\*\*: (.+)$", prompt, re.MULTILINE)
    for capability_list in capability_lists:
        mentions.update(re.findall(r"\b[a-z]+_\w+", capability_list))

    unexpected = (calls | mentions) - tools.keys()
    assert not unexpected, f"Prompt advertises unavailable tools: {sorted(unexpected)}"

    tool_instructions = {
        "chat": LEAN_CHAT_GROUPS if version == "1.3" else CHAT_GROUPS,
        "gen_job": {"Use `ask_user` to request confirmation": "ask_user"},
    }.get(name, {})
    assert {text for text in tool_instructions if text in prompt} == {
        text for text, tool in tool_instructions.items() if tool in tools
    }

    expected_asks = {"chat", "gen_job", "gen_dashboard"}
    assert ("ask_user" in tools) is (name in expected_asks and mode == "interactive")

    required_tools = {
        "explore": {"describe_table", "execute_sql"} | (set() if scoped else {"list_tables"}),
        "ask_metrics": {"get_metric", "query_metrics", "search_metrics"},
        "scheduler": {"update_job", "trigger_scheduler_job"},
    }.get(name, set())
    assert required_tools <= (calls | mentions)

    hidden_tools = DISCOVERY_TOOLS if scoped else set()
    if name == "ask_metrics" and patterns:
        hidden_tools = {"list_metrics"}
    assert not (hidden_tools & tools.keys())
    assert all(f"`{tool}`" not in instructions for tool in hidden_tools)

    required_guidance = {
        "gen_job": r"explicit authorization[^\n]+before (?:passing|using) `target_table`",
        "scheduler": (
            r"### Troubleshoot Failures\n[^#]+update_job\(\)[^#]+[Dd]eterministic validation"
            r"[^#]+only if the user explicitly asks for an immediate run"
        ),
        "ask_metrics": (
            r"## Subject Tree\s+No subject tree entries were available at startup\.\s+Use `search_metrics` to find metrics\."
            if patterns
            else r"\A"
        ),
    }
    assert re.search(required_guidance.get(name, r"\A"), prompt)
    assert ("**Read Operations**" in prompt) is ("list_dashboards" in tools)


def test_tool_call_keyword_arguments_match_mounted_schema(rendered_turn):
    name, _, _, _, version, prompt, tools = rendered_turn
    examples = TOOL_CALL.findall(_positive_instructions(prompt))
    checked = set()
    for tool, arguments in examples:
        keywords = set(KEYWORD_ARGUMENT.findall(arguments))
        if not keywords:
            continue
        if name == "chat" and version == "1.2" and tool == "load_skill" and tool not in tools:
            continue  # The skill may be requested only if advertised at runtime.
        assert tool in tools, tool
        properties = tools[tool].params_json_schema["properties"]
        assert keywords <= properties.keys(), f"{tool}: {sorted(keywords - properties.keys())}"
        checked.add(tool)

    expected = {"gen_job": MIGRATION_HELPERS, "ask_metrics": {"query_metrics"}}.get(name, set())
    assert expected <= checked
