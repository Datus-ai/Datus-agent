"""The Dosi engine's agent tools as an agent gets them: the installed engine, real models and databases."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Barrier, Event, Thread
from types import SimpleNamespace

import duckdb
import pytest

from datus.configuration.agent_config import AgentConfig
from datus.tools.db_impersonation import db_impersonation_scope
from datus.tools.func_tool import dosi_tools as loader
from datus.tools.func_tool.dosi_tools import DosiTools
from datus.tools.func_tool.semantic_tools import SemanticTools
from datus.tools.registry.contracts import tool_definition
from datus.tools.registry.dosi_catalog import DOSI_TOOL_GROUPS, dosi_tool_names, dosi_tools
from datus.tools.semantic_tools.exceptions import SemanticCoreException

SALES = """
version: 0.3.0.dev0
name: sales
datasets:
- name: orders
  source: main.orders
  fields:
  - {name: day, expression: {sql: day}, dimension: {is_time: true}}
  - {name: region, expression: {sql: region}}
  - {name: amount, expression: {sql: amount}}
- name: payroll
  source: main.payroll
  fields:
  - {name: salary, expression: {sql: salary}}
metrics:
- {name: revenue, expression: {sql: SUM(orders.amount)}}
- {name: Order_Count, expression: {sql: COUNT(orders.amount)}}
"""
LEDGER = """
version: 0.3.0.dev0
name: ledger
datasets:
- name: entries
  source: main.entries
  fields:
  - {name: cost, expression: {sql: cost}}
metrics:
- {name: total_cost, expression: {sql: SUM(entries.cost)}}
"""
BROKEN_MAPPING = """
version: 0.3.0.dev0
name: broken
ontology_ref: {name: nothing}
semantic_model_ref: {iri: ../semantic_models/sales_dw/sales.yml}
concept_mappings: [{concept: Nothing, identified_by: missing.id}]
"""
REVENUE = {"metrics": ["revenue"]}
ROWS = {"from": "orders", "fields": ["orders.region", "orders.amount"]}
#: A metric that no model defines, on data that no defined metric reads.
SALARIES = {"metrics": ["MAX(payroll.salary) AS x"]}


def write_models(root: Path) -> None:
    for name, text in (("sales_dw/sales.yml", SALES), ("ledger_dw/ledger.yml", LEDGER)):
        file = root / "subject/semantic_models" / name
        file.parent.mkdir(parents=True)
        file.write_text(text)


def agent_config(tmp_path, datasources, **agents) -> AgentConfig:
    config = AgentConfig(
        nodes={},
        models={},
        services={"datasources": datasources},
        home=str(tmp_path / "home"),
        project_root=str(tmp_path),
        project_name="dosi_tools",
        skip_init_dirs=True,
        agentic_nodes=agents,
        channels={},
    )
    config.current_datasource = "sales_dw"
    return config


@pytest.fixture(autouse=True)
def knowledge_base(monkeypatch):
    """The metrics the knowledge base has for an agent, as its models name them."""
    base = SimpleNamespace(read=lambda: [{"name": "Order_Count", "subject_path": ["Sales"]}])

    class Metrics:
        _sub_agent_filter = None

        def __init__(self, config, name=None, datasource_id=None):
            self.datasource_id = datasource_id or config.current_datasource

        def search_all_metrics(self, **_):
            return base.read()

    monkeypatch.setattr("datus.tools.func_tool.semantic_tools.MetricRAG", Metrics)
    return base


@pytest.fixture
def project(tmp_path):
    """Two data sources, each with a model and a database of its own."""
    write_models(tmp_path)
    sales, ledger = tmp_path / "sales.duckdb", tmp_path / "ledger.duckdb"
    with duckdb.connect(str(sales)) as db:
        db.execute("CREATE TABLE orders(day DATE, region VARCHAR, amount INTEGER)")
        db.execute("INSERT INTO orders VALUES ('2026-01-01', 'east', 10), ('2026-01-02', 'west', 7)")
        db.execute("CREATE TABLE payroll AS SELECT 990 AS salary")
    with duckdb.connect(str(ledger)) as db:
        db.execute("CREATE TABLE entries(cost INTEGER)")
        db.execute("INSERT INTO entries VALUES (3)")
    datasources = {
        "sales_dw": {"type": "duckdb", "uri": str(sales)},
        "ledger_dw": {"type": "duckdb", "uri": str(ledger)},
    }
    return lambda **agents: agent_config(tmp_path, datasources, **agents)


def tools_of(config, name=None, groups=("browse", "query", "attribution"), metrics_only=False, **options) -> DosiTools:
    host = SemanticTools(
        config, name, tool_groups=groups, metrics_only=metrics_only, initialize_runtime=False, **options
    )
    return host.engine_tools()


def names(tools) -> set[str]:
    return {tool.name for tool in tools.available_tools()}


def invoke(tool, arguments) -> dict:
    return asyncio.run(tool.on_invoke_tool(SimpleNamespace(tool_call_id="1"), json.dumps(arguments)))


SCOPED = {"scoped_context": {"metrics": "Sales.Order_Count"}}


# --- which tools an agent gets -------------------------------------------------


@pytest.mark.parametrize("group", [group for group in DOSI_TOOL_GROUPS if group not in ("ontology", "materialization")])
def test_an_agent_gets_the_tools_of_its_groups(project, group):
    assert names(tools_of(project(), groups=[group])) == set(dosi_tool_names([group])) - {"list_models"}


def test_a_tool_is_the_engines_own_with_its_contract(project):
    tools = tools_of(project()).available_tools()
    for tool in tools:
        engine = dosi_tools()[tool.name]
        assert tool.description == engine.description
        assert tool_definition(tool) == engine.definition
        assert not tool.strict_json_schema
    assert tools


def test_the_loader_knows_no_tool_by_name():
    source = Path(loader.__file__).read_text()
    assert [name for name in dosi_tools() if name in source] == []


def test_ontology_tools_appear_only_with_an_ontology(project):
    assert names(tools_of(project(), groups=["ontology"])) == set()


def test_the_data_source_is_a_parameter_only_where_there_is_a_choice(project):
    def asks(tools):
        return ["datasource" in tool.params_json_schema["properties"] for tool in tools.available_tools()]

    assert not any(asks(tools_of(project(ask={}), "ask")))
    assert any(asks(tools_of(project(), "chat")))


# --- the answer ----------------------------------------------------------------


def test_the_agent_reads_the_engines_text(project):
    tool = tools_of(project()).function_tool("query_metrics")
    answer = invoke(tool, REVENUE)
    assert answer["success"] == 1 and answer["error"] is None
    assert answer["result"].splitlines()[-2:] == ["revenue", "17"]
    assert answer["execution_context"]["datasource"] == "sales_dw"


def test_a_failure_is_the_engines_text_as_it_is(project):
    tools = tools_of(project())
    answer = invoke(tools.function_tool("query_metrics"), {"metrics": ["revenu"]})
    engine = tools._workspace(tools._host).call_tool(
        "query_metrics",
        {"metrics": ["revenu"]},
        context=loader.load_binding().ToolContext(policy_required=False, datasource="sales_dw"),
    )
    assert engine.is_error
    assert answer == {"success": 0, "error": engine.text, "result": None}


def test_an_unknown_argument_is_refused(project):
    answer = invoke(tools_of(project()).function_tool("query_metrics"), {**REVENUE, "where": "orders.amount > 8"})
    assert answer["success"] == 0 and answer["error"].startswith("error invalid_arguments\n")


def test_a_broken_ontology_does_not_reach_an_agent_that_reads_none(project, tmp_path):
    ontology = tmp_path / "subject/ontology/broken.yml"
    ontology.parent.mkdir()
    ontology.write_text(BROKEN_MAPPING)
    assert tools_of(project()).call("query_metrics", REVENUE).success == 1
    assert tools_of(project(), groups=("ontology", "query")).call("query_metrics", REVENUE).success == 0


# --- data sources --------------------------------------------------------------


def test_a_call_reads_the_data_source_it_names(project):
    tools = tools_of(project(), "chat")
    answer = tools.call("query_metrics", {"metrics": ["total_cost"], "datasource": "ledger_dw"})
    assert answer.result.splitlines()[-1] == "3"
    assert answer.execution_context["datasource"] == "ledger_dw"


@pytest.mark.parametrize(
    "arguments", [{"metrics": ["total_cost"], "datasource": "ledger_dw"}, {"metrics": ["total_cost"]}]
)
def test_a_data_source_outside_the_agents_is_refused(project, arguments):
    answer = tools_of(project(ask={}), "ask").call("query_metrics", arguments)
    assert answer.success == 0
    assert "ledger_dw" not in answer.error


def test_an_agent_granted_no_data_source_reads_none(project):
    tools = tools_of(project(ask={"scoped_context": {"subjects_by_datasource": {}}}), "ask")
    for datasource in ({}, {"datasource": "sales_dw"}):
        assert tools.call("query_metrics", {**REVENUE, **datasource}).success == 0


# --- metrics -------------------------------------------------------------------


GROUPED = {
    "scoped_context": {
        "datasource": "sales_dw",
        "tables_by_datasource": {"sales_dw": "*"},
        "subjects_by_datasource": {"sales_dw": [{"kind": "metric", "path": ["Sales", "Order_Count"]}]},
    }
}


@pytest.mark.parametrize("scope", [SCOPED, GROUPED], ids=["metrics", "subjects by data source"])
@pytest.mark.parametrize("enforced", [True, False])
def test_a_metric_scope_bounds_what_is_listed_and_asked(project, scope, enforced):
    tools = tools_of(project(ask=scope), "ask", enforce_metric_scope=enforced)
    assert tools.call("query_metrics", {"metrics": ["Order_Count"]}).result.splitlines()[-1] == "2"
    listed = tools.call("list_metrics", {}).result
    assert "Order_Count" in listed and "revenue" not in listed
    for metric in ("revenue", "AGG(revenue) AS x", "SUM(orders.amount) AS x", *SALARIES["metrics"]):
        answer = tools.call("query_metrics", {"metrics": [metric]})
        assert answer.success == 0 and answer.error.startswith("error metric_not_allowed\n"), metric


def test_an_agent_that_answers_from_metrics_reads_no_field_of_its_own_choice(project):
    """No scope is configured: it may ask for every metric a model defines, and calculate with them."""
    tools = tools_of(project(), "chat", metrics_only=True, groups=("browse", "query", "compile"))
    assert tools.call("query_metrics", REVENUE).result.splitlines()[-1] == "17"
    average = {"metrics": ["AGG(revenue) / AGG(Order_Count) AS average"]}
    assert tools.call("query_metrics", average).result.splitlines()[-1] == "8.5"
    other = {"datasource": "ledger_dw", "metrics": ["AGG(total_cost) * 2 AS x"]}
    assert tools.call("query_metrics", other).result.splitlines()[-1] == "6"
    for arguments in (SALARIES, {**other, "metrics": ["MAX(entries.cost) AS x"]}):
        for name in ("query_metrics", "compile_metrics"):
            answer = tools.call(name, arguments)
            assert answer.success == 0 and answer.error.startswith("error metric_not_allowed\n"), name
    grouping = tools.call("query_metrics", {"metrics": [], "group_by": ["payroll.salary"]})
    assert grouping.success == 0 and grouping.result is None


@pytest.mark.parametrize("create", [SemanticTools.create_static, SemanticTools.create_dynamic])
def test_an_mcp_server_answers_from_metrics(project, create):
    call = create(project()).engine_tools().call
    assert call("query_metrics", REVENUE).result.splitlines()[-1] == "17"
    assert call("query_metrics", SALARIES).error.startswith("error metric_not_allowed\n")


def test_without_a_model_the_engine_says_so(project, tmp_path):
    config = project()
    (tmp_path / "subject/semantic_models/sales_dw/sales.yml").unlink()
    call = SemanticTools.create_dynamic(config).engine_tools().call
    answers = {call(tool, arguments).error for tool, arguments in (("list_metrics", {}), ("query_metrics", REVENUE))}
    assert len(answers) == 1
    assert answers.pop().startswith("error no_model\n")


def test_another_agent_without_a_metric_scope_may_define_metrics_in_a_query(project):
    assert tools_of(project()).call("query_metrics", SALARIES).result.splitlines()[-1] == "990"


@pytest.mark.parametrize("enforced", [True, False])
def test_a_metric_scope_that_cannot_be_read_grants_nothing(project, knowledge_base, monkeypatch, enforced):
    def unavailable():
        raise OSError("knowledge base is unavailable")

    monkeypatch.setattr(knowledge_base, "read", unavailable)
    tools = tools_of(project(ask=SCOPED), "ask", enforce_metric_scope=enforced)
    answer = tools.call("query_metrics", {"metrics": ["Order_Count"]})
    assert answer.success == 0 and "could not be checked" in answer.error


@pytest.mark.parametrize("enforced", [True, False])
@pytest.mark.parametrize("after, error", [([], "Call again"), (None, "could not be checked")])
def test_a_metric_taken_back_during_a_query_takes_its_answer_back(
    project, policies, knowledge_base, monkeypatch, enforced, after, error
):
    """The configuration stays as it is: only the knowledge base knows of the change."""

    def unavailable():
        raise OSError("knowledge base is unavailable")

    def revoke():
        monkeypatch.setattr(knowledge_base, "read", unavailable if after is None else lambda: after)

    policies(lambda _: RegionPolicy("east", revoke))
    tools = tools_of(project(ask=SCOPED), "ask", enforce_metric_scope=enforced)
    answer = tools.call("query_metrics", {"metrics": ["Order_Count"]})
    assert answer.success == 0 and answer.result is None and error in answer.error


# --- tables --------------------------------------------------------------------


def tables(**by_datasource) -> dict:
    return {"scoped_context": {"datasource": "sales_dw", "tables_by_datasource": by_datasource}}


@pytest.mark.parametrize(
    "scope",
    [tables(sales_dw="main.orders"), tables(sales_dw=""), {"scoped_context": {"tables": "main.orders"}}],
    ids=["by data source", "none", "of the current data source"],
)
def test_an_agent_granted_tables_reads_the_models_metrics_and_no_other_data(project, scope):
    tools = tools_of(project(sql=scope), "sql", groups=("browse", "query", "compile"))
    assert not names(tools) & set(BEYOND_METRICS)
    for name in BEYOND_METRICS:
        assert tools.function_tool(name) is None
        answer = tools.call(name, ROWS, named=True)
        assert answer.success == 0 and "granted tables" in answer.error, name
    assert tools.call("query_metrics", REVENUE).result.splitlines()[-1] == "17"
    for name in ("query_metrics", "compile_metrics"):
        assert tools.call(name, SALARIES).error.startswith("error metric_not_allowed\n"), name


def test_an_agent_granted_all_tables_is_not_held_to_the_metrics(project):
    tools = tools_of(project(sql=tables(sales_dw="*")), "sql", groups=("browse", "query", "compile"))
    assert set(BEYOND_METRICS) <= names(tools)
    assert tools.call("query_metrics", SALARIES).result.splitlines()[-1] == "990"


def test_the_tables_of_the_data_source_that_is_read_decide(project):
    scope = tables(sales_dw="*", ledger_dw="main.other")
    # What a configuration without any metric selection was turned into: both data sources, all their metrics.
    scope["scoped_context"].update(
        subjects_by_datasource={"sales_dw": [], "ledger_dw": []},
        legacy_subjects_by_datasource={"sales_dw": "", "ledger_dw": ""},
    )
    tools = tools_of(project(chat=scope), "chat", groups=("query",))
    assert tools.call("select_records", ROWS).success == 1
    entries = {"from": "entries", "fields": ["entries.cost"], "datasource": "ledger_dw"}
    assert "granted tables" in tools.call("select_records", entries).error
    ledger = {"datasource": "ledger_dw"}
    assert tools.call("query_metrics", {"metrics": ["total_cost"], **ledger}).result.splitlines()[-1] == "3"
    assert tools.call("query_metrics", {"metrics": ["MAX(entries.cost) AS x"], **ledger}).success == 0


def test_a_tool_is_listed_where_one_of_the_data_sources_allows_it(project):
    scope = tables(sales_dw="main.orders", ledger_dw="*")
    scope["scoped_context"].update(
        subjects_by_datasource={"sales_dw": [], "ledger_dw": []},
        legacy_subjects_by_datasource={"sales_dw": "", "ledger_dw": ""},
    )
    tools = tools_of(project(chat=scope), "chat", groups=("query", "compile"))
    assert set(BEYOND_METRICS) <= names(tools)
    for name in BEYOND_METRICS:
        tool = tools.function_tool(name)
        entries = {"from": "entries", "fields": ["entries.cost"], "datasource": "ledger_dw"}
        assert invoke(tool, entries)["success"] == 1, name
        refused = invoke(tool, ROWS)
        assert refused["success"] == 0 and "granted tables" in refused["error"], name


def test_a_metric_added_to_the_model_can_be_asked_for_at_once(project, tmp_path):
    tools = tools_of(project(sql=tables(sales_dw="main.orders")), "sql")
    assert tools.call("query_metrics", {"metrics": ["largest"]}).success == 0
    model = tmp_path / "subject/semantic_models/sales_dw/sales.yml"
    model.write_text(SALES + "- {name: largest, expression: {sql: MAX(orders.amount)}}\n")
    assert tools.call("query_metrics", {"metrics": ["largest"]}).result.splitlines()[-1] == "10"


def test_an_agent_granted_tables_asks_nothing_while_the_metrics_cannot_be_read(project, monkeypatch):
    tools = tools_of(project(sql=tables(sales_dw="main.orders")), "sql")
    monkeypatch.setattr(SemanticTools, "metric_datasets", lambda self: None)
    answer = tools.call("query_metrics", REVENUE)
    assert answer.success == 0 and "metrics of data source 'sales_dw' cannot be read" in answer.error


BEYOND_METRICS = [name for name in dosi_tool_names(("query", "compile")) if dosi_tools()[name].exceeds_metrics]


@pytest.mark.parametrize("enforced", [True, False])
def test_an_agent_granted_metrics_gets_no_tool_that_reads_other_data(project, enforced):
    withheld = {name for name in dosi_tool_names() if dosi_tools()[name].exceeds_metrics}
    assert withheld == {"select_records", "compile_select", "materialize_verify"}
    tools = tools_of(
        project(ask=SCOPED), "ask", groups=("query", "compile", "materialization"), enforce_metric_scope=enforced
    )
    assert names(tools) == {"query_metrics", "compile_metrics"}
    for name in withheld:
        assert tools.function_tool(name) is None
        for named in (True, False):
            answer = tools.call(name, {} if name == "materialize_verify" else ROWS, named=named)
            assert answer.success == 0 and "granted metrics" in answer.error


def test_an_agent_that_answers_from_metrics_gets_such_a_tool_only_by_name(project):
    tools = tools_of(project(ask={}), "ask", groups=("query", "compile"), metrics_only=True)
    assert not names(tools) & set(BEYOND_METRICS)
    assert tools.call("select_records", ROWS).success == 0
    assert "east,10" in invoke(tools.function_tool("select_records"), ROWS)["result"]


def test_a_tool_outside_the_agents_groups_is_given_only_by_name(project):
    tools = tools_of(project(), groups=["browse"])
    assert tools.call("query_metrics", REVENUE).success == 0
    assert invoke(tools.function_tool("query_metrics"), REVENUE)["success"] == 1


def test_a_configuration_selects_the_agents_groups_or_single_tools(project):
    tools = tools_of(project(), groups=["browse"])

    def selected(*selections):
        return {tool.name for tool in tools.selected_tools(selections)}

    assert selected("semantic_tools.*") == selected("semantic_tools") == names(tools)
    assert selected("semantic_tools.query_metrics", "semantic_tools.unknown", "db_tools.*") == {"query_metrics"}
    assert selected("semantic_tools.*", "semantic_tools.query_metrics") == names(tools) | {"query_metrics"}


@pytest.mark.parametrize("name", [name for name, tool in dosi_tools().items() if tool.group == "decision"])
def test_no_agent_gets_a_tool_that_runs_or_shows_decisions(project, name):
    tools = tools_of(project(), groups=DOSI_TOOL_GROUPS)
    assert tools.function_tool(name) is None
    assert "does not have the tool" in tools.call(name, {}, named=True).error


def test_a_tool_without_the_engines_mark_is_withheld(project, monkeypatch):
    """The engine may add a tool before anybody here has read of it."""
    from dataclasses import replace

    unmarked = {name: replace(tool, metric_scope=False) for name, tool in dosi_tools().items()}
    tools = tools_of(project(ask={}), "ask", metrics_only=True)
    monkeypatch.setattr(loader, "dosi_tools", lambda: unmarked)
    monkeypatch.setattr(loader.DosiTool, "from_engine", lambda tool: unmarked[tool["name"]])
    assert "query_metrics" not in names(tools)
    assert tools.call("query_metrics", REVENUE).success == 0


@pytest.mark.parametrize("after, error", [("other", "Call again"), (None, "could not be checked")])
def test_a_scope_that_changes_during_a_call_takes_its_answer_back(project, monkeypatch, after, error):
    tools = tools_of(project(ask=SCOPED), "ask", enforce_metric_scope=True)
    scopes = iter(["before", after])

    def read_scope(self, bound):
        scope = next(scopes)
        if scope is None:
            raise RuntimeError("policy context is down")
        return scope

    monkeypatch.setattr(SemanticTools, "read_scope", read_scope)
    answer = tools.call("query_metrics", {"metrics": ["Order_Count"]})
    assert answer.success == 0 and answer.result is None and error in answer.error


def test_an_agent_that_may_read_some_model_files_is_refused_with_the_reason(project, tmp_path):
    other = tmp_path / "subject/semantic_models/sales_dw/other.yml"
    other.write_text(LEDGER)
    config = project()
    assert tools_of(config, path_allowed=lambda path: True).call("query_metrics", REVENUE).success == 1
    answer = tools_of(config, path_allowed=lambda path: path.name != "other.yml").call("query_metrics", REVENUE)
    assert answer.success == 0 and "only some of the model files" in answer.error
    assert "other.yml" not in answer.error


# --- policies and identities ---------------------------------------------------


@pytest.fixture
def coordinator(tmp_path):
    """A project on a Trino that answers every statement with one row, and keeps the statements."""
    asked = []

    class Coordinator(BaseHTTPRequestHandler):
        def do_POST(self):
            asked.append(self.rfile.read(int(self.headers["Content-Length"])).decode())
            body = {"columns": [{"name": "revenue", "type": "double"}], "data": [[17.0]]}
            body = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    write_models(tmp_path)
    with ThreadingHTTPServer(("127.0.0.1", 0), Coordinator) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        source = {"type": "trino", "uri": f"http://127.0.0.1:{server.server_port}", "username": "etl"}
        yield lambda **more: agent_config(tmp_path, {"sales_dw": {**source, **more}}), asked
        server.shutdown()


class RegionPolicy:
    """Lets the orders of one region be read."""

    api_version = 1
    context_json = json.dumps({"datasource": "sales_dw"})

    def __init__(self, region, meet=lambda: None):
        self.region = region
        self.meet = meet
        self.snapshot_json = json.dumps({"version": region, "policies": {}})

    def verify_context(self):
        pass

    def protect_reads(self, tables_json, *_):
        self.meet()
        columns = [{"name": name, "is_text": name == "region"} for name in ("day", "region", "amount")]
        rows = [{"column": "region", "values": [self.region]}]
        allow = {"rows": rows, "columns": {}, "all_columns": columns}
        tables = json.loads(tables_json)
        return json.dumps([{"allow": {**allow, "source": {"bind": {"reference": table}}}} for table in tables])


@pytest.fixture
def policies(monkeypatch):
    """Install a policy provider that binds what ``bind`` returns for the caller's context."""

    def install(bind):
        provider = SimpleNamespace(
            validate_context=lambda context: SimpleNamespace(allowed=True),
            requires_bound_read=lambda context: True,
        )
        if bind is not None:
            provider.bind_read = lambda *, read_context, policy_context: bind(policy_context)
        monkeypatch.setattr(
            "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
            lambda _: {"sql-policy": lambda profile: provider},
        )
        manager = SimpleNamespace(get_conn=lambda *a, **k: SimpleNamespace(dialect="trino"))
        monkeypatch.setattr("datus.tools.db_tools.db_manager.db_manager_instance", lambda configs: manager)

    return install


def fails(_):
    raise ValueError("the policy service does not answer")


SQL_TOOLS = [("query_metrics", REVENUE), ("select_records", ROWS), ("compile_metrics", REVENUE)]


@pytest.mark.parametrize("bind", [None, lambda _: None, fails], ids=["no provider", "nothing bound", "binding fails"])
def test_a_policy_that_cannot_be_bound_stops_the_call(coordinator, policies, bind):
    config, asked = coordinator
    policies(bind)
    tools = tools_of(config(), groups=("browse", "query", "compile"))
    for name, arguments in SQL_TOOLS:
        answer = tools.call(name, arguments)
        assert answer.success == 0 and answer.result is None, name
    assert asked == []
    # What the model says of a metric reads no rows.
    assert tools.call("get_metric", {"name": "revenue"}).success == 1


SECRETS = [
    "cannot connect to postgresql://etl:p@ss/w0rd@db.internal:5432/sales",
    "cannot connect with host=db.internal user=etl password=p@ss/w0rd",
    "cannot connect with {'user': 'etl', 'password': 'p@ss/w0rd'}",
]


@pytest.mark.parametrize("message", SECRETS)
@pytest.mark.parametrize("raised", ["by the provider", "by Datus", "by anything else"])
def test_a_refusal_tells_neither_the_agent_nor_the_log_a_password(
    coordinator, policies, monkeypatch, caplog, message, raised
):
    config, _ = coordinator

    def bind(*_):
        raise SemanticCoreException(message) if raised == "by Datus" else ConnectionError(message)

    if raised == "by the provider":
        policies(bind)
    else:
        monkeypatch.setattr(SemanticTools, "_bind_dosi_read", bind)
    with caplog.at_level("INFO"):
        answer = tools_of(config()).call("query_metrics", REVENUE)
    assert answer.success == 0 and answer.result is None
    assert ("cannot connect" in answer.error) == (raised != "by anything else")
    assert "cannot connect" in caplog.text
    for text in (answer.error, caplog.text):
        assert "w0rd" not in text and "postgresql://" not in text


def test_without_a_required_policy_the_same_call_runs(coordinator):
    config, asked = coordinator
    assert tools_of(config()).call("query_metrics", REVENUE).success == 1
    assert len(asked) == 1


def test_a_tool_no_policy_can_hold_is_withheld_where_one_is_required(coordinator, policies):
    from dataclasses import replace

    config, _ = coordinator
    tool = replace(dosi_tools()["select_records"], user_policy=False)
    tools = tools_of(config())
    assert tools._withheld(tool, tools._host) is None
    policies(fails)
    assert "requires a policy" in tools._withheld(tool, tools._host)


def decision(target, status="resolved"):
    entry = {
        "datasourceId": "ds1",
        "datasourceName": "sales_dw",
        "dialect": "trino",
        "mode": "user",
        "status": status,
        "target": target,
    }
    return {"version": 1, "datasources": {"ds1": entry}}


@pytest.mark.parametrize("payload", [None, {"version": 1, "datasources": {}}, decision("ann", status="denied")])
def test_a_required_identity_that_is_missing_stops_the_call(coordinator, payload):
    config, asked = coordinator
    tools = tools_of(config(datasource_id="ds1", impersonation_required=True), groups=("query", "compile"))
    with db_impersonation_scope(payload):
        for name, arguments in SQL_TOOLS:
            answer = tools.call(name, arguments)
            assert answer.success == 0 and "impersonation refused" in answer.error, name
    assert asked == []


@pytest.fixture
def grants(monkeypatch):
    """What the engine is told of the caller, call by call."""
    binding = loader.load_binding()
    told = []

    def context(**granted):
        told.append(granted)
        return binding.ToolContext(**granted)

    recorded = SimpleNamespace(ToolContext=context, ToolResult=binding.ToolResult, Workspace=binding.Workspace)
    monkeypatch.setattr(loader, "load_binding", lambda: recorded)
    return told


def test_the_engine_is_told_which_user_made_the_call(coordinator, grants):
    config, _ = coordinator
    tools = tools_of(config(datasource_id="ds1", impersonation_required=True))

    def ask(user):
        with db_impersonation_scope(decision(user)):
            tools.call("query_metrics", REVENUE)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(ask, ["ann", "bob"] * 4))
    identities = [granted["impersonation"] for granted in grants if "impersonation" in granted]
    assert sorted(identity["target"] for identity in identities) == ["ann"] * 4 + ["bob"] * 4
    assert {identity["mode"] for identity in identities} == {"user"}


def test_the_engine_is_told_that_a_policy_is_required(project, policies, grants):
    policies(lambda _: RegionPolicy("east"))
    assert tools_of(project()).call("query_metrics", REVENUE).result.splitlines()[-1] == "10"
    assert [granted["policy_required"] for granted in grants if "policy" in granted] == [True]


def test_two_users_at_a_time_read_their_own_rows(project, policies):
    together = Barrier(2, timeout=20)

    def bind(context):
        return RegionPolicy(context["region"], together.wait)

    policies(bind)
    config = project()

    def ask(region):
        tools = tools_of(config, policy_context_provider=lambda: {"region": region})
        return [tools.call("query_metrics", REVENUE) for _ in range(20)]

    with ThreadPoolExecutor(2) as pool:
        east, west = pool.map(ask, ["east", "west"])
    for results, value in ((east, "10"), (west, "7")):
        assert [(r.success, r.result.splitlines()[-1]) for r in results] == [(1, value)] * 20


# --- cancelling ----------------------------------------------------------------


def test_a_cancelled_call_stops_and_no_other(project, policies):
    started, release = Event(), Event()

    def meet():
        started.set()
        release.wait(20)

    policies(lambda context: RegionPolicy("east", meet if context.get("slow") else lambda: None))
    config = project()
    slow = tools_of(config, policy_context_provider=lambda: {"slow": True})
    other = tools_of(config, policy_context_provider=lambda: {})
    answers = []
    call = slow.call

    def recorded(*args, **options):
        answers.append(call(*args, **options))
        return answers[-1]

    slow.call = recorded

    async def scenario():
        tool = slow.function_tool("query_metrics")
        running = asyncio.create_task(tool.on_invoke_tool(SimpleNamespace(tool_call_id="1"), json.dumps(REVENUE)))
        await asyncio.to_thread(started.wait, 20)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        release.set()
        return await asyncio.to_thread(other.call, "query_metrics", REVENUE)

    assert asyncio.run(scenario()).success == 1
    assert [answer.success for answer in answers] == [0]


def test_metric_read_provenance_is_bound_to_the_executing_source(project):
    import re

    from datus.tools.func_tool.base import QueryToolResult

    eligible = [
        t.name for t in dosi_tools().values() if t.group == "query" and t.reads == "warehouse" and t.metric_scope
    ]
    assert eligible == ["query_metrics"]
    tools = tools_of(project(), "chat")
    answer = tools.call("query_metrics", {"metrics": ["total_cost"], "datasource": "ledger_dw"})
    assert isinstance(answer, QueryToolResult)
    assert answer.result.splitlines()[-1] == "3"
    assert re.fullmatch("q_[0-9a-f]{12}", answer.query_id)
    # Chat provenance identifies the query without offering a cached result to page through.
    assert "result_id" not in answer.model_dump()
    assert not {"result_id", "offset", "page_size"} & dosi_tools()["query_metrics"].input_schema["properties"].keys()
    assert answer.execution_context["datasource"] == "ledger_dw"
    assert (answer.row_count, answer.metric_definitions) == (None, {})
    for name, args in (("query_metrics", {"metrics": ["unknown"]}), ("select_records", ROWS)):
        assert "query_id" not in invoke(tools.function_tool(name), args)


def test_empty_grant_is_not_unrestricted(project, knowledge_base):
    knowledge_base.read = lambda: []
    config = project(ask=SCOPED)
    refused = tools_of(config, "ask").call("query_metrics", REVENUE)
    assert refused.success == 0 and "metric_not_allowed" in refused.error
    assert tools_of(config).call("query_metrics", REVENUE).result.splitlines()[-1] == "17"


def test_turn_schemas_follow_the_workspace_in_engine_order(project, tmp_path):
    import shutil

    config = project()
    root = tmp_path / "subject"
    models = root / "semantic_models"
    aviation = Path(__file__).parents[3] / "data"
    (models / "ledger_dw/ledger.yml").rename(tmp_path / "ledger.yml")
    (models / "sales_dw/sales.yml").rename(tmp_path / "sales.yml")
    shutil.copy(aviation / "semantic_models/aviation/aviation.yaml", models / "sales_dw")
    groups = ["browse", "query", "compile", "attribution", "ontology"]
    tools = tools_of(config, "chat", groups=groups)
    ws = tools._workspace(tools._host)

    def faces():
        mounted = tools.available_tools()
        actual = [(t.name, t.description, t.params_json_schema) for t in mounted]
        expected = [
            (t["name"], t["description"], t["inputSchema"]) for t in ws.tools(groups, ["ledger_dw", "sales_dw"])
        ]
        assert json.dumps(actual) == json.dumps(expected)
        return json.dumps(actual), {t.name for t in mounted}

    first, initial = faces()
    assert len(initial) == 10
    assert faces()[0] == first
    shutil.copytree(aviation / "ontology", root / "ontology")
    for path in (root / "ontology").glob("*.mapping.yaml"):
        path.write_text(path.read_text().replace("semantic_models/aviation/", "semantic_models/sales_dw/"))
    _, ontology = faces()
    assert ontology == initial | {"describe_concept", "find_concept_paths"}
    sql = tools_of(config, "gen_sql", groups=("browse", "query"))
    [concept] = sql.selected_tools(["semantic_tools.describe_concept"])
    answer = invoke(concept, {"datasource": "sales_dw", "name": "FlightAlert"})
    assert answer["success"] == 1 and "FlightAlert.status" in answer["result"]
    assert "describe_concept" not in names(sql)
    (tmp_path / "ledger.yml").rename(models / "ledger_dw/ledger.yml")
    assert faces()[1] == ontology | {"list_models"}
    (models / "ledger_dw/ledger.yml").rename(tmp_path / "ledger.yml")
    (root / "ontology").rename(tmp_path / "removed")
    assert faces() == (first, initial)


def test_new_browse_tool_needs_no_host_declaration(project, monkeypatch):
    tools = tools_of(project())
    workspace = tools._workspace(tools._host)
    original = type(workspace).tools

    def extended(self, *args, **kwargs):
        rows = original(self, *args, **kwargs)
        sample = next(row for row in rows if row["_meta"]["group"] == "browse")
        return [*rows, {**sample, "name": "browse_example"}]

    with monkeypatch.context() as scoped:
        scoped.setattr(type(workspace), "tools", extended)
        dosi_tools.cache_clear()
        try:
            assert "browse_example" in names(tools)
            assert dosi_tools()["browse_example"].group == "browse"
        finally:
            dosi_tools.cache_clear()


def test_agent_policy_predicate_keeps_the_native_filter_once(project):
    from datus.tools.middleware.tool_middleware import wrap_tool_with_transformers

    seen = []

    def narrow(name, args, context):
        return {**args, "where": "orders.amount > 0"}

    def observe(name, args, context):
        seen.append(args.copy())
        return args

    tool = tools_of(project()).function_tool("query_metrics")
    wrapped = wrap_tool_with_transformers(tool, [narrow, observe])
    result = invoke(wrapped, {**REVENUE, "where_sql": "orders.region = 'east'"})
    assert result["success"] == 1, result
    assert seen == [{**REVENUE, "where_sql": "(orders.region = 'east') AND (orders.amount > 0)"}]
