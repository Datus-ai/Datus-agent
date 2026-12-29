"""Check system-prompt instructions against the tools exposed on a real node turn."""

import re

import pytest
import pytest_asyncio
from agents import FunctionTool

from datus.agent.node.deliverable_node import DeliverableAgenticNode
from datus.agent.node.gen_job_agentic_node import GenJobAgenticNode
from datus.agent.node.node_factory import create_interactive_node, create_node_input
from datus.agent.node.stream_run_context import StreamRunContext
from datus.prompts.prompt_manager import PromptManager
from datus.schemas.action_history import ActionHistoryManager
from datus.tools.func_tool.semantic_tools import SemanticTools
from datus.tools.registry.capabilities import TOOL_CAPABILITIES
from datus.tools.semantic_tools.dosi.runtime import DosiRuntime
from datus.utils.path_manager import DatusPathManager

DELIVERABLE_NODES = {
    "gen_job": GenJobAgenticNode,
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


TURN_CASES = [
    pytest.param(("chat", "interactive", None, False), id="chat-default"),
    pytest.param(("chat", "interactive", "db_tools.*", False), id="chat-db-only"),
    pytest.param(("chat", "workflow", "bash_tools.*", False), id="chat-workflow"),
    pytest.param(("chat", "interactive", None, False, "1.3"), id="lean-chat-default"),
    pytest.param(("chat", "interactive", "db_tools.*", False, "1.3"), id="lean-chat-db-only"),
    pytest.param(("chat", "workflow", "bash_tools.*", False, "1.3"), id="lean-chat-workflow"),
    pytest.param(("explore", "workflow", None, False), id="explore-default"),
    pytest.param(("explore", "workflow", None, True), id="explore-scoped"),
    pytest.param(("gen_job", "interactive", None, False), id="gen-job-interactive"),
    pytest.param(("gen_job", "workflow", None, False), id="gen-job-workflow"),
    pytest.param(("ask_metrics", "workflow", None, False), id="ask-metrics-default"),
    pytest.param(
        (
            "ask_metrics",
            "workflow",
            "semantic_tools.get_metric, semantic_tools.query_metrics, context_search_tools.search_metrics",
            False,
        ),
        id="ask-metrics-search-only-discovery",
    ),
    pytest.param(("gen_sql_summary", "interactive", None, False, "1.1"), id="gen-sql-summary-interactive"),
    pytest.param(("gen_sql_summary", "workflow", None, False, "1.1"), id="gen-sql-summary-workflow"),
    pytest.param(("ontology_analyst", "workflow", None, False), id="ontology-analyst"),
    pytest.param(("gen_table", "interactive", None, False), id="gen-table-interactive"),
    pytest.param(("gen_table", "workflow", None, False), id="gen-table-workflow"),
    pytest.param(("analytics_explorer", "interactive", None, False), id="analytics-explorer-interactive"),
    pytest.param(("analytics_explorer", "workflow", None, False), id="analytics-explorer-workflow"),
    pytest.param(("analytics_builder", "interactive", None, False), id="analytics-builder-interactive"),
    pytest.param(("analytics_builder", "workflow", None, False), id="analytics-builder-workflow"),
]


@pytest_asyncio.fixture
async def rendered_turn(request, real_agent_config, mock_llm_create, monkeypatch):
    name, mode, patterns, scoped, *version_override = request.param
    version = next(iter(version_override), "1.2" if name == "chat" else "1.0")
    config = real_agent_config
    config.agentic_nodes.setdefault(name, {})
    if patterns:
        config.agentic_nodes[name]["tools"] = patterns
    if name == "ontology_analyst":
        monkeypatch.setattr("datus.agent.node.ontology_analyst_agentic_node.binding_supports_ontology", lambda: True)
        monkeypatch.setattr(DosiRuntime, "has_ontology", lambda self: True)

        async def describe_catalog(self):
            return {"concepts": [{"name": "FlightAlert"}]}

        monkeypatch.setattr(DosiRuntime, "describe", describe_catalog)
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
    if name == "gen_sql_summary":
        prompt = node._get_system_prompt(prompt_version=version, template_context=node._build_template_context(ctx))
    elif isinstance(node, DeliverableAgenticNode):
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


@pytest.mark.parametrize(("template", "version"), [("chat_system", "1.2"), ("ask_metrics_system", "1.0")])
def test_metric_workflow_selects_and_presents_business_labels(tmp_path, template, version):
    manager = PromptManager(path_manager=DatusPathManager(tmp_path / "home"))
    prompt = manager.render_template(template, version=version, tool_names=["query_metrics"])
    assert re.search(r"most specific metric .*`display_name`.*description", prompt)
    assert re.search(r"`display_name`.*table headers.*logical identifiers in queries", prompt)
    assert re.search(r"dedicated catalog metric .*`display_name`.*fixed comparison", prompt)


@pytest.mark.parametrize("rendered_turn", TURN_CASES, indirect=True)
def test_positive_tool_instructions_use_exposed_tools(rendered_turn):
    name, mode, patterns, scoped, version, prompt, tools = rendered_turn
    assert "get_table_ddl" not in prompt
    instructions = _positive_instructions(prompt)
    # A tool named only in an availability check is not an instruction to call it.
    required = AVAILABILITY_CHECK.sub("", instructions)
    required = re.sub(r"No `[a-z_]\w*` tool is available\.", "", required)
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

    expected_asks = {"chat", "gen_job", "gen_sql_summary", "gen_table", "analytics_explorer", "analytics_builder"}
    assert ("ask_user" in tools) is (name in expected_asks and mode == "interactive")

    required_tools = {
        "explore": {"describe_table", "execute_sql"} | (set() if scoped else {"list_tables"}),
        "ask_metrics": {"get_metric", "query_metrics", "search_metrics"},
    }.get(name, set())
    assert required_tools <= (calls | mentions)

    hidden_tools = DISCOVERY_TOOLS if scoped else set()
    if name == "ask_metrics" and patterns:
        hidden_tools = {"list_metrics"}
    assert not (hidden_tools & tools.keys())
    assert all(f"`{tool}`" not in instructions for tool in hidden_tools)

    required_guidance = {
        "gen_job": r"explicit authorization[^\n]+before (?:passing|using) `target_table`",
        "ask_metrics": (
            r"## Subject Tree\s+No subject tree entries were available at startup\.\s+Use `search_metrics` to find metrics\."
            if patterns
            else r"\A"
        ),
    }
    assert re.search(required_guidance.get(name, r"\A"), prompt)


@pytest.mark.parametrize("rendered_turn", TURN_CASES, indirect=True)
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


@pytest.mark.parametrize(
    "rendered_turn", [("gen_sql_summary", "interactive", None, False, "1.1")], indirect=True, ids=["sql-summary-1.1"]
)
def test_sql_summary_examples_use_named_arguments_from_mounted_schema(rendered_turn):
    _, _, _, _, _, prompt, tools = rendered_turn
    expected = {"generate_sql_summary_id": {"sql_query"}, "write_file": {"path", "content"}}
    invalid = {}
    for tool_name, required in expected.items():
        tool = tools[tool_name]
        assert isinstance(tool, FunctionTool)
        properties = tool.params_json_schema["properties"]
        assert required <= properties.keys()
        examples = [arguments for name, arguments in TOOL_CALL.findall(prompt) if name == tool_name]
        assert examples, tool_name
        invalid[tool_name] = [
            example
            for example in examples
            if not required <= set(KEYWORD_ARGUMENT.findall(example)) <= properties.keys()
        ]
    assert invalid == {name: [] for name in expected}, f"Missing or invalid named arguments: {invalid}"


@pytest.mark.parametrize(
    "rendered_turn", [("ontology_analyst", "workflow", None, False)], indirect=True, ids=["ontology-analyst"]
)
@pytest.mark.parametrize(
    ("tool_name", "datasource"), [("query_metrics", True), ("select_records", False)], ids=["metrics", "records"]
)
def test_ontology_prompt_teaches_native_continuation(rendered_turn, tool_name, datasource):
    _, _, _, _, _, prompt, tools = rendered_turn
    assert '"name": "FlightAlert"' in prompt
    tool = tools[tool_name]
    assert isinstance(tool, FunctionTool)
    assert getattr(SemanticTools, tool_name).__datus_default_page_size__ > 0
    page_args = {"result_id", "offset", "page_size"}
    properties = tool.params_json_schema["properties"]
    assert page_args <= properties.keys()
    assert ("datasource" in properties) is datasource

    # Follow-up examples must use the cache cursor, not repeat the original query.
    calls = [(name, args) for name, args in TOOL_CALL.findall(prompt) if name == tool_name and "result_id" in args]
    expected = page_args | ({"datasource"} if datasource else set())
    assert calls and all(set(KEYWORD_ARGUMENT.findall(args)) == expected for _, args in calls), (
        f"{tool_name} continuation must show {sorted(expected)}; found {calls}"
    )
    assert re.search(r"\boffset\b[^.\n]*\bnext_offset\b|\bnext_offset\b[^.\n]*\boffset\b", prompt), (
        "Use the returned next_offset as the next offset"
    )


@pytest.mark.parametrize(
    "rendered_turn", [("ontology_analyst", "workflow", None, False)], indirect=True, ids=["ontology-analyst"]
)
def test_ontology_prompt_interprets_nulls_and_pages_without_requerying(rendered_turn):
    _, _, _, _, _, prompt, _ = rendered_turn
    rules = " ".join(prompt.split("## Tool Rules", 1)[1].split("## ", 1)[0].split()).lower()
    expectations = {
        "metric selection considers the business label": r"most specific metric .*`display_name`.*description",
        "user labels preserve logical query names": r"`display_name`.*table headers.*logical identifiers in queries",
        "joined NULL needs evidence of a missing match": r"(non-null joined key|match indicator)",
        "blank metric has multiple possible causes": r"(null inputs?|undefined calculation|zero denominator)",
        "blank metric is not replaced with zero": r"(?:do not|never) substitute zero",
        "omitted rows are fetched from the cached result": r"next_offset",
        "preview does not justify re-querying": r"(?:do not|never) (?:re-query|rerun|re-run)",
    }
    missing = [contract for contract, pattern in expectations.items() if not re.search(pattern, rules)]
    contradictions = re.findall(
        r"joined value is empty or null holds facts that match no related record"
        r"|metric left blank for a group means no facts|shows its first and last rows",
        rules,
    )
    assert (missing, contradictions) == ([], []), f"Missing guidance: {missing}; stale claims: {contradictions}"


def _plan_prompt_actions(prompt: str) -> tuple[bool, bool, bool]:
    return (
        bool(re.search(r"launch up to \d+ explore agents|only use the `explore` sub-agent", prompt, re.I)),
        bool(re.search(r"a call to the `ask_user`|terminate with `ask_user`|AskUser-style", prompt)),
        "auto-approved" in prompt,
    )


@pytest.mark.parametrize("reminder", [False, True], ids=["full", "reminder"])
def test_plan_template_respects_capabilities_and_defaults(tmp_path, reminder):
    manager = PromptManager(path_manager=DatusPathManager(tmp_path / "home"))
    cases = {
        "legacy defaults": ({}, (not reminder, True, False)),
        "no explore": ({"can_explore": False}, (False, True, False)),
        "no ask": ({"can_ask_user": False}, (not reminder, False, False)),
        "auto execute": ({"can_ask_user": True, "auto_execute_plan": True}, (not reminder, False, True)),
        "auto execute without ask": ({"can_ask_user": False, "auto_execute_plan": True}, (not reminder, False, True)),
    }
    observed = {}
    for name, (options, _) in cases.items():
        prompt = manager.render_template(
            "plan_mode_system",
            version="2.0",
            plan_file_path=".datus/plans/plan.md",
            workflow_prompt_sent=reminder,
            **options,
        )
        assert "confirm_plan" in prompt, name
        observed[name] = _plan_prompt_actions(prompt)
    mismatches = {name: observed[name] for name, (_, expected) in cases.items() if observed[name] != expected}
    assert mismatches == {}, f"Incorrect (delegates to Explore, offers ask_user, auto-approves): {mismatches}"


def test_plan_prompt_uses_current_node_capabilities(real_agent_config, mock_llm_create):
    builder = create_interactive_node("analytics_builder", real_agent_config, execution_mode="workflow")
    assert set(builder.sub_agent_task_tool._allowed_subagents) == {"gen_visual_report", "gen_visual_dashboard"}
    assert {"task", "confirm_plan", "write_file"} <= {tool.name for tool in builder.tools}
    assert "ask_user" not in {tool.name for tool in builder.tools}
    builder.input = create_node_input("Plan the dashboard", builder)
    builder.input.plan_mode = True
    path = builder.activate_plan_mode()
    observed = {}
    for auto_execute in (False, True):
        builder.input.auto_execute_plan = auto_execute
        builder.workflow_prompt_sent = False
        full = builder.build_plan_mode_enhanced_prompt()
        reminder = builder.build_plan_mode_enhanced_prompt()
        assert "## Plan Workflow" in full
        assert "## Plan Workflow" not in reminder
        assert all(path in prompt and "confirm_plan" in prompt for prompt in (full, reminder))
        observed[auto_execute] = [_plan_prompt_actions(prompt) for prompt in (full, reminder)]
    assert observed == {False: [(False, False, False)] * 2, True: [(False, False, True)] * 2}, (
        f"Builder rendered (delegates to Explore, offers ask_user, auto-approves): {observed}"
    )
