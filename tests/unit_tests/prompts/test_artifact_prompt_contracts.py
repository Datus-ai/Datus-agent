# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Check rendered artifact instructions against mounted tools and render validation."""

import json
import re
from importlib.resources import files
from pathlib import Path

import pytest

from datus.agent.node.ask_dashboard_agentic_node import AskDashboardAgenticNode
from datus.agent.node.ask_report_agentic_node import AskReportAgenticNode
from datus.agent.node.gen_visual_dashboard_agentic_node import GenVisualDashboardAgenticNode
from datus.agent.node.gen_visual_report_agentic_node import GenVisualReportAgenticNode
from datus.configuration.agent_config import DbConfig
from datus.schemas.gen_visual_dashboard_models import GenVisualDashboardNodeInput
from datus.schemas.gen_visual_report_models import GenVisualReportNodeInput
from datus.storage.metric.store import MetricRAG
from datus.tools.func_tool._visual_artifact_cards import scan_render_cards
from datus.tools.func_tool.context_search import ContextSearchTools
from datus.tools.registry.contracts import tool_definition


@pytest.fixture(params=[AskDashboardAgenticNode, AskReportAgenticNode], ids=["dashboard", "report"])
def ask_node_factory(request, real_agent_config, mock_llm_create):
    node_cls = request.param
    kind = node_cls.ARTIFACT_KIND
    name = f"ask_{kind}"
    slug = "school_counts"
    root = Path(real_agent_config.project_root) / f"{kind}s" / slug
    analysis = root / "analysis"
    analysis.mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"slug": slug, "name": "School counts", "kind": kind}))
    (analysis / "subject_refs.json").write_text(
        json.dumps({"reference_sql": [{"path": ["Schools"], "name": "school_counts"}]})
    )
    MetricRAG(real_agent_config).store_batch(
        [
            {
                "name": "school_count",
                "semantic_model_name": "schools",
                "subject_path": ["Schools"],
                "description": "Number of schools",
            }
        ]
    )
    ContextSearchTools(real_agent_config).reference_sql_store.store_batch(
        [
            {
                "id": "school_counts",
                "name": "school_counts",
                "subject_path": ["Schools"],
                "sql": "SELECT COUNT(*) FROM schools",
                "summary": "Count schools",
                "search_text": "Count schools",
            }
        ]
    )

    def make_node(context_tools: str, semantic_tools: str = "semantic_tools.*"):
        real_agent_config.agentic_nodes[name] = {
            "type": name,
            "system_prompt": name,
            "artifact_slug": slug,
            "tools": f"db_tools.*,filesystem_tools.*,{semantic_tools},{context_tools}",
        }
        return node_cls(
            node_id=name, description=name, node_type="chat", agent_config=real_agent_config, node_name=name
        )

    return make_node


def test_ask_artifact_prompt_uses_tool_signatures(ask_node_factory):
    node = ask_node_factory("context_search_tools.*")
    node._prepare_turn_tools()
    prompt = node._get_session_system_prompt()

    # These signatures are instructions the model uses to call the tools.
    assert "get_table_ddl" not in prompt
    assert "`get_metric(name)`" in prompt
    assert re.findall(r"`execute_sql\(([^)]*)\)`", prompt) == ["sql, datasource?"]
    assert re.findall(r"`get_reference_sql\(([^)]*)\)`", prompt) == ["subject_path, name"] * 2
    assert '`grep(pattern, path="queries/")`' in prompt
    is_report = node.ARTIFACT_KIND == "report"
    assert ("treat it as a request to run the equivalent SQL" in prompt) is (not is_report)
    assert ("queries/<name>.json" in prompt) is is_report
    assert ("**`jsx-path` explains" in prompt) is is_report
    assert ("answer from the JSX" in prompt) is is_report


@pytest.mark.parametrize(
    ("context_tools", "exposed"),
    [
        ("context_search_tools.list_subject_tree", False),
        ("context_search_tools.search_metrics", True),
        ("context_search_tools.search_reference_sql", False),
    ],
)
def test_ask_artifact_prompt_tracks_mounted_subject_tools(ask_node_factory, context_tools, exposed):
    node = ask_node_factory(context_tools, "semantic_tools.list_metrics")
    node._prepare_turn_tools()
    assert ("search_metrics" in {tool.name for tool in node.tools}) is exposed
    prompt = node._get_session_system_prompt()
    assert ("search_metrics" in prompt) is exposed
    assert "`list_metrics`" in prompt
    assert "get_metric" not in prompt
    assert "get_reference_sql" not in prompt


@pytest.fixture(
    params=[
        (GenVisualDashboardAgenticNode, GenVisualDashboardNodeInput, "_template"),
        (GenVisualReportAgenticNode, GenVisualReportNodeInput, ""),
    ],
    ids=["dashboard", "report"],
)
def visual_node_factory(request, real_agent_config, mock_llm_create):
    node_cls, input_cls, save_suffix = request.param
    kind = node_cls.ARTIFACT_KIND
    name = f"gen_visual_{kind}"

    def make_node(requested_slug: str | None, tool_config: str, db_tools: str = "db_tools.*"):
        real_agent_config.agentic_nodes[name]["tools"] = f"{db_tools},{tool_config}"
        node = node_cls(node_id=name, description=name, node_type=name, agent_config=real_agent_config, node_name=name)
        node._prepare_artifacts(input_cls(user_message="Show school counts", **{f"{kind}_slug": requested_slug}))
        node._prepare_turn_tools()
        return node

    return make_node, f"{kind}_slug", ("validate_render", f"save_query{save_suffix}", f"save_metric_query{save_suffix}")


@pytest.mark.parametrize("requested_slug", [None, "school_counts"], ids=["free-form", "studio-pinned"])
def test_visual_artifact_prompt_slug_matches_mounted_schema(visual_node_factory, requested_slug):
    make_node, slug_field, tool_names = visual_node_factory
    node = make_node(requested_slug, "semantic_tools.*")
    schemas = {tool.name: tool.params_json_schema for tool in node.tools if tool.name in tool_names}
    prompt = node._get_session_system_prompt()
    assert re.search(r"`display_name`.*card titles.*logical names in queries.*actual result keys.*`dataKey`", prompt)
    expects_slug = requested_slug is None

    for name in tool_names:
        schema = schemas[name]
        assert (slug_field in schema["properties"]) is expects_slug, name
        assert (slug_field in schema.get("required", [])) is expects_slug, name
        calls = re.findall(rf"`{name}\(([^)]*)\)`", prompt)
        assert len(calls) >= 1, name
        assert [bool(re.search(rf"\b{slug_field}\b", call)) for call in calls] == [expects_slug] * len(calls), name


@pytest.mark.parametrize(
    ("tool_config", "exposed"),
    [
        ("semantic_tools.*,context_search_tools.list_subject_tree", False),
        ("context_search_tools.search_metrics", True),
    ],
)
def test_visual_artifact_prompt_tracks_mounted_metric_search(visual_node_factory, tool_config, exposed):
    make_node, _, _ = visual_node_factory
    node = make_node(None, tool_config)
    assert ("search_metrics" in {tool.name for tool in node.tools}) is exposed
    prompt = node._get_session_system_prompt()
    assert ("search_metrics" in prompt) is exposed
    assert ("`search_metrics` — find metrics by keyword." in prompt) is exposed
    assert ("`search_metrics(query_text, subject_path)`" in prompt) is exposed


@pytest.mark.parametrize(
    ("db_tools", "schema_tools"),
    [
        ("db_tools.*", {"list_tables", "describe_table"}),
        ("db_tools.execute_sql", set()),
        ("db_tools.execute_sql,db_tools.list_tables", {"list_tables"}),
        ("db_tools.execute_sql,db_tools.describe_table", {"describe_table"}),
    ],
    ids=["full", "sql-only", "sql-and-list", "sql-and-describe"],
)
def test_visual_artifact_prompt_tracks_mounted_schema_tools(visual_node_factory, db_tools, schema_tools):
    make_node, _, _ = visual_node_factory
    node = make_node(None, "semantic_tools.*,context_search_tools.*", db_tools=db_tools)
    schema_names = {"list_tables", "describe_table"}
    assert {tool.name for tool in node.tools} & schema_names == schema_tools

    prompt = node._get_session_system_prompt()
    database_tools = prompt.split("**Database Tools:**", 1)[1].split("\n**", 1)[0]
    workflow = prompt.split("## Workflow", 1)[1]
    discovery, probe_and_save = workflow.split("\n5. **Discover context", 1)[1].split("\n6. **Probe**", 1)
    probe = probe_and_save.split("\n7. ", 1)[0]
    for section in (prompt, database_tools, discovery):
        assert {name for name in schema_names if f"`{name}`" in section} == schema_tools
    rule_nine = re.search(r"^9\. \*\*Metrics are the source of truth.*$", prompt, re.MULTILINE)
    assert {name for name in schema_names if rule_nine and f"`{name}`" in rule_nine[0]} == (
        schema_tools if node.ARTIFACT_KIND == "dashboard" else set()
    )

    assert "metrics FIRST" in discovery
    assert "when no metric or reference SQL fits" in discovery
    assert "`fallback_reason`" in discovery
    assert "`candidate_metrics`" in discovery
    assert "`execute_sql`" in probe and "size the data" in probe
    assert all(name not in probe for name in schema_names)
    assert "confirm tables and columns exist" not in probe
    assert "**Probe unit conventions too**" in probe


def test_visual_artifact_chart_card_examples_pass_render_validation():
    template = files("datus.prompts").joinpath("prompt_templates", "_visual_artifact_common.j2").read_text()
    examples = [
        snippet
        for snippet in re.findall(r"^```jsx\n(.*?)^```", template, re.MULTILINE | re.DOTALL)
        if re.search(r"<ChartCard\b", snippet)
    ]
    known_queries = {"revenue_by_month", "monthly_contribution", "monthly_supply_cost", "monthly_margin"}
    assert len(examples) >= 1

    # Each snippet is a standalone example and can reuse ids from another snippet.
    for index, source in enumerate(examples, start=1):
        rel = f"chart-card-example-{index}.jsx"
        result = scan_render_cards(
            {rel: {"rel": rel, "source": source}},
            query_exists=known_queries.__contains__,
            missing_query_hint="an unknown example query",
            require_static_sources=True,
        )
        assert result.issues == [], rel
        assert list(result.kinds.values()).count("chart") >= 1, rel


@pytest.mark.parametrize("requested_slug", [None, "school_counts"], ids=["free-form", "studio-pinned"])
def test_visual_artifact_tool_inventory_includes_metric_save_schema(visual_node_factory, requested_slug):
    make_node, slug_field, (_, _, metric_save_name) = visual_node_factory
    node = make_node(requested_slug, "semantic_tools.*")
    tool = next(tool for tool in node.tools if tool.name == metric_save_name)
    properties = tool.params_json_schema["properties"]
    assert (slug_field in properties) is (requested_slug is None)

    inventory = node._get_session_system_prompt().split("\n## Available tools\n", 1)[1].split("\n## ", 1)[0]
    calls = re.findall(rf"`{metric_save_name}\(([^)]*)\)`", inventory)
    assert calls, f"Available tools must document the mounted {metric_save_name} signature"
    assert all(bool(re.search(rf"\b{slug_field}\b", call)) == (slug_field in properties) for call in calls)


def test_visual_artifact_has_one_datasource_footer_with_or_without_db_tools(
    visual_node_factory, real_agent_config, monkeypatch
):
    real_agent_config.services.datasources["other_schools"] = DbConfig(type="sqlite", uri=":memory:")
    make_node, _, _ = visual_node_factory
    node = make_node(None, "semantic_tools.*")

    # Artifact initialization needs a DB provider. Simulate its absence only
    # at the prompt boundary, after the real artifact tools are mounted.
    db_prompt = node._get_session_system_prompt()
    monkeypatch.setattr(node, "db_func_tool", None)
    monkeypatch.setattr(node, "tools", [tool for tool in node.tools if tool_definition(tool).category != "db_tools"])
    assert "execute_sql" not in {tool.name for tool in node.tools}
    prompts = {"with DB tools": db_prompt, "no DB tools": node._get_session_system_prompt()}
    datasource_lines = {
        mode: re.findall(r"^\s*-\s+Available datasources:\s*(.+)$", prompt, re.M) for mode, prompt in prompts.items()
    }
    expected = {"california_schools (sqlite)", "other_schools (sqlite)"}
    assert all(set(line.split(", ")) == expected for lines in datasource_lines.values() for line in lines)
    counts = {mode: len(lines) for mode, lines in datasource_lines.items()}
    assert counts == {"with DB tools": 1, "no DB tools": 1}, f"Datasource block counts: {counts}"


@pytest.fixture
def dashboard_node(real_agent_config, mock_llm_create):
    name = "gen_visual_dashboard"
    node = GenVisualDashboardAgenticNode(
        node_id=name, description=name, node_type=name, agent_config=real_agent_config, node_name=name
    )
    node._prepare_artifacts(GenVisualDashboardNodeInput(user_message="Show school counts"))
    node._prepare_turn_tools()
    return node


@pytest.fixture
def dashboard_prompt(dashboard_node):
    return dashboard_node._get_session_system_prompt()


def test_dashboard_instructions_are_self_contained(dashboard_node, dashboard_prompt):
    normalized = " ".join(dashboard_prompt.split())
    assert "save_metric_query_template" in {tool.name for tool in dashboard_node.tools}
    assert re.search(r"Call `save_metric_query_template\([^`]*\bparams, sample_params\b[^`]*\)`", normalized)
    assert "declare params as [{name,type,required}] and supply sample_params for trial execution" in normalized
    assert "View-time execution reads the saved recipe" in normalized
    stale = [
        text
        for text in (
            "A report uses literal values only.",
            "no other subagent shares these tools",
            "see `save_query` there",
        )
        if text in normalized
    ]
    assert stale == [], f"Dashboard contains stale or cross-prompt instructions: {stale}"


def test_dashboard_render_guidance_and_canonical_jsx_use_source_neutral_hook(dashboard_prompt):
    common = files("datus.prompts").joinpath("prompt_templates", "_visual_artifact_common.j2").read_text()
    jsx = re.findall(r"^```jsx\n(.*?)^```", common, re.M | re.S)
    example_hooks = {hook for example in jsx for hook in re.findall(r"\b(useQuery(?:Sql)?)\s*\(", example)}
    render_guidance = " ".join(dashboard_prompt.split())
    # Accept a legacy hook mention when it is explicitly documented as a compatibility alias.
    render_guidance = re.sub(
        r"useQuerySql[`)]?\s+(?:remains|is|still works)\b[^.]*?\b(?:compatib\w*|legacy|alias)\b",
        "",
        render_guidance,
        flags=re.I,
    )
    observed = {
        "canonical JSX hooks": sorted(example_hooks),
        "recommends useQuery": bool(re.search(r"\buseQuery\b", render_guidance)),
        "legacy hook references outside compatibility notes": render_guidance.count("useQuerySql"),
    }
    assert observed == {
        "canonical JSX hooks": ["useQuery"],
        "recommends useQuery": True,
        "legacy hook references outside compatibility notes": 0,
    }


def test_dashboard_monthly_reuse_example(dashboard_prompt):
    import shutil
    import subprocess

    example = re.search(r"```js\n(function monthlyTrend\(.*?\n})\n```", dashboard_prompt, re.S)
    assert example, "The generated dashboard instructions need a runnable monthly reuse example"
    if not shutil.which("node"):
        pytest.skip("Node is required to execute the render example")
    subprocess.run(
        ["node", "-"],
        check=True,
        input=example[1]
        + """
const assert = require('node:assert/strict');
const rows = Array.from({length: 24}, (_, i) => ({
  month: new Date(Date.UTC(2024, i, 1)).toISOString().slice(0, 7), value: i
})).reverse();
const snapshot = JSON.stringify(rows);
const query = {data: {rows, row_count: 24, columns: ['month', 'value']}};
const plan = {rangeIndependent:true, firstMonth:'2024-01', lastMonth:'2025-12', order:'desc', limit:24};
const view = monthlyTrend(query, null, plan);
assert.equal(view.row_count, 12);
assert.equal(view.columns, query.data.columns);
assert.equal(query.data.row_count, 24);
assert.equal(monthlyTrend({...query, isLoading:true}, null, plan), undefined);
assert.equal(monthlyTrend({...query, errorMessage:'denied'}, null, plan), undefined);
assert.equal(monthlyTrend({data:{rows:[]}}, null, plan), undefined);
assert.equal(monthlyTrend(query, '2024-11', plan), null);
assert.equal(monthlyTrend({data:{rows:rows.slice(0,12), row_count:24}}, null, plan), null);
// One sale each month. A running total resets at the start of the requested range.
const monthly = rows.map(r => ({month:r.month, value:1}));
const totals = rows.map(r => ({month:r.month, value:r.value+1}));
const response = rows => ({data:{rows, row_count:rows.length}});
assert.deepEqual(monthlyTrend(response(monthly), null, plan).rows, monthly.slice(0,12).reverse());
assert.equal(monthlyTrend(response(totals), null, {...plan, rangeIndependent:false}), null);
assert.equal(monthlyTrend(response(totals), null, {...plan, rangeIndependent:undefined}), null);
assert.equal(monthlyTrend(query, null), null);
// 25 eligible months, but LIMIT 24 reports row_count=24 in either direction.
const all = [...rows].reverse().concat({month:'2026-01', value:24});
const capped = {...plan, lastMonth:'2026-01', order:'asc'};
const oldest = response(all.slice(0,24));
assert.equal(monthlyTrend(oldest, null, capped), null);
assert.equal(monthlyTrend(oldest, null, {...capped, order:'unordered'}), null);
assert.equal(monthlyTrend(oldest, '2026-01', capped), null);
assert.deepEqual(monthlyTrend(oldest, '2025-12', capped).rows, all.slice(12,24));
const newest = response([...all].reverse().slice(0,24));
assert.deepEqual(monthlyTrend(newest, null, {...capped, order:'desc'}).rows, all.slice(-12));
assert.equal(monthlyTrend(newest, null, capped), null);
assert.deepEqual(monthlyTrend(response(all), null, {...capped, limit:null}).rows, all.slice(-12));
const shuffled = response([...rows.slice(5), ...rows.slice(0,5)]);
assert.deepEqual(monthlyTrend(shuffled, null, {...plan, order:'unordered', limit:10000}).rows, view.rows);
assert.equal(monthlyTrend(shuffled, null, plan), null);
for (const key of ['firstMonth','lastMonth','order','limit']) {
  assert.equal(monthlyTrend(query, null, {...plan, [key]:undefined}), null);
}
assert.equal(monthlyTrend(query, null, {...plan, limit:12}), null);
assert.equal(monthlyTrend(query, null, {...plan, firstMonth:'2024-02'}), null);
assert.equal(monthlyTrend(query, null, {...plan, lastMonth:'2025-11'}), null);
const refreshed = {data:{row_count:24,rows:rows.map(r => ({...r, value:0}))}};
assert.equal(monthlyTrend(refreshed, null, plan).rows[11].value, 0);
const latest = view.rows;
assert.deepEqual(latest.map(r => r.value), [12,13,14,15,16,17,18,19,20,21,22,23]);
const dates = rows.map(r => ({...r, month:r.month+'-01'}));
for (const time of ['T00:00:00', 'T00:00:00Z', 'T00:00:00.000+08:00', 'T00:00:00-05:30']) {
  const timestamps = dates.map(r => ({...r, month:r.month+time}));
  const original = JSON.stringify(timestamps);
  const series = monthlyTrend({data:{rows:timestamps, row_count:24}}, '2025-01-01'+time, plan);
  assert.deepEqual(series.rows, timestamps.slice(11,23).reverse());
  assert.equal(series.rows[11], timestamps[11]);
  assert.equal(JSON.stringify(timestamps), original);
}
for (const invalid of ['02T00:00:00', '01T01:00:00', '01T00:00:00.001', '01T00:00:00+24:00']) {
  assert.equal(rollingYear(dates, '2025-01-'+invalid, plan), null);
}
assert.deepEqual(rollingYear(dates, '2025-12-01', plan), dates.slice(0,12).reverse());
assert.equal(rollingYear(dates, '2024-12', plan)[0].value, 0);
assert.equal(rollingYear(dates, '2024-12-15', plan), null);
assert.equal(rollingYear([...dates,rows[0]], null, plan), null);
assert.equal(rollingYear(rows, '2024-12', plan)[0].value, 0);
assert.equal(rollingYear(rows, '2024-11', plan), null);
assert.equal(rollingYear(rows, '2026-01', plan), null);
assert.equal(rollingYear(rows.filter(r => r.value !== 16), null, plan), null);
assert.equal(rollingYear([...rows, rows[0]], null, plan), null);
assert.equal(rollingYear([], null, plan), null);
assert.equal(JSON.stringify(rows), snapshot);
""",
        text=True,
    )
