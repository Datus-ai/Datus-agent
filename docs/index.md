# Introduction

**[Datus](https://github.com/Datus-ai/Datus-agent)** is the open-source data engineering agent for the modern data stack: one agent that connects your warehouse, catalog, semantic layer, and BI, grounded in an evolvable context engine your team owns.

Datus handles SQL authoring and validation, semantic model and metric construction, and the generation of pipelines, reports, and dashboards. Every run and every correction settles into context, which steadily raises the accuracy of its output. The whole stack stays open and flexible: databases, BI, schedulers, LLMs, and your team's own tools all connect through standard interfaces.

!!! info "Powered by DOSI"
    Datus Agent authors reusable semantic models using the [Apache Ossie](https://dosi.datus.ai/concepts/what-is-osi/) specification, formerly Open Semantic Interchange (OSI). [DOSI](https://dosi.datus.ai/) is the independently deployable semantic layer engine developed by Datus. It validates models and uses their metric definitions to generate SQL that runs on the connected data source.

    The DOSI engine is licensed under [Elastic License 2.0](https://github.com/Datus-ai/dosi-dist/blob/main/LICENSE). Start with [your first metric query](https://dosi.datus.ai/tutorials/first-metric-query/). Ontology support is experimental. See the [ontology reference](https://dosi.datus.ai/reference/ontology/) for limitations and the [OntologyAnalyst guide](subagent/ontology_analyst.md) for usage in Datus Agent.

## Architecture

![Datus Architecture](assets/datus_architecture.svg)

The diagram reads top to bottom: who uses Datus, what the agent is made of, and what it connects to.

- **Three entry points, by role**: data engineers work in [Datus-CLI](cli/introduction.md) to explore data and build assets; analysts ask through [Datus-Chat](web_chatbot/introduction.md) on the web, in Slack/Feishu, or in VS Code, and their feedback flows back into the agent; other agents and applications consume [Datus-API](API/introduction.md) over REST and MCP.
- **The agent core**: [subagents](subagent/introduction.md) package curated context, tools, and rules for one business domain, and [skills](skills/introduction.md) add packaged tools. Underneath sits the [context engine](knowledge_base/introduction.md): metadata, metrics, reference SQL, knowledge, and local files, retrieved through business-domain trees plus vector search, with [storage](configuration/storage.md) on embedded LanceDB and SQLite and PostgreSQL for teams that share context.
- **Connected systems**: Adapters and [plugins](plugin/introduction.md) connect the agent to warehouses, BI tools, schedulers, LLMs, and MCP services. When the agent queries a modeled metric, [DOSI](https://dosi.datus.ai/) plans the query and the warehouse executes the generated SQL.

## Features

Accuracy comes from two places: the semantic layer turns business definitions into executable form, and the context engine keeps the knowledge produced during use. Subagents deliver those assets to the people who use them, and the plugin ecosystem plus governance let the whole system plug into an existing stack and run under control in production.

### Automated semantic modeling

The agent reads schemas and historical SQL to identify datasets, relationships, and metric definitions. It drafts and maintains an Apache Ossie semantic model. Once DOSI validates the model, the agent registers its definitions for reuse in metric queries.

You can query the same model outside the agent through the DOSI [CLI](https://dosi.datus.ai/cli/), [REST API](https://dosi.datus.ai/rest-api/), or [MCP server](https://dosi.datus.ai/mcp/). See [how Datus Agent uses DOSI](semantic/dosi_engine.md) for integration details.

![Semantic modeling: from schema and SQL history to a validated semantic model](assets/semantic_modeling_session.svg)

### Metric Q&A and attribution

[AskMetrics](subagent/ask_metrics.md) answers business questions from metric definitions instead of improvising SQL, and when a metric moves, `attribute_metrics` splits the change over the inputs of its formula and `attribute_dimensions` over the groups of its dimensions.

![A metric Q&A session: question, semantic-layer tool calls, attribution result](assets/metric_qa_session.svg)

### A context engine that sharpens with use

The [context engine](getting_started/contextual_data_engineering.md) gathers schema metadata, reference SQL, and business rules, organized in a business-domain tree with vector retrieval on top. Every correction made during use is written back into the [knowledge base](knowledge_base/introduction.md), so later answers keep getting more accurate.

![Building context: schema crawling, reference SQL indexing, the subject tree](assets/context_engine_session.svg)

### Subagent delivery

Curate context, tools, and rules for one business domain and package them as a [dedicated chatbot](subagent/customized_subagent.md) that analysts use directly.

- Analysts ask from the browser, Slack/Feishu, or the IDE; [reports and dashboards](subagent/gen_visual_report.md) are generated in the conversation and previewed locally, with no SaaS backend.
- [Built-in subagents](subagent/builtin_subagents.md) also cover engineering tasks such as cross-database migration, ETL job generation, and wide-table builds, with [Airflow](plugin/airflow.md) orchestration.

![Create a subagent and serve it through six entry points](assets/subagent_delivery_session.svg)

### Plugin ecosystem and governance

- The [plugin](plugin/introduction.md) framework connects third-party platforms and in-house tools to the agent: one `datus-plugin.yml` manifest declares CLI commands, skills, and prompt context, activated per project.
- Adapters cover [21 databases](adapters/db_adapters.md) and 10+ LLM providers, and Datus ships both an [MCP](integration/mcp.md) server and client; [skills](skills/introduction.md) follow the agentskills.io convention and install from a marketplace.
- Governance covers tiered permission profiles, statement-level [SQL authorization](cli/execution_command.md) with AI pre-review, bash confined to an OS-level sandbox, and [traces](develop/observability.md) exportable to any OTLP platform.

![Open ecosystem: install a plugin, connect the stack you already run](assets/ecosystem_plugins.svg)

## How Datus works

The quality of an agent's answers is set by the quality of the context it receives. Datus therefore concentrates on accumulating and reusing context; the diagram shows the full loop:

![How Datus works](assets/how_it_works.svg)

The diagram reads in two halves. The front half is the data engineer's work: exploring data, building context, and modeling semantics; its output is reusable assets. The back half is how the organization consumes those assets: subagents turn them into a service anyone can question.

The handoff is not one-way either: every correction an analyst makes flows back, and the assets thicken with use.

1. **Explore**: no groundwork required. Chat with your database in the [CLI](cli/chat_command.md), referencing tables with `@table` and files with `@file`, and get familiar with the data as you go.
2. **Build context**: [`/init`](skills/init.md) scans the current project, and `/bootstrap` and [`/build-kb`](skills/build_kb.md) collect the knowledge scattered across schemas, SQL history, and documents into the [knowledge base](knowledge_base/introduction.md); this is the raw material for all the accuracy that follows.
3. **Model semantics**: the [semantic modeling subagent](subagent/semantic_modeling.md) mines datasets, semantic models, and metrics from your schema and SQL history, validates them, and registers them in the semantic layer; business definitions gain a single, executable form.
4. **Create subagents**: with `/agent`, package the curated context, tools, and rules into a [subagent for one business domain](subagent/customized_subagent.md); from this step on, the assets become a service others can use directly.
5. **Deliver**: analysts ask where they already work, whether that is the browser, Slack/Feishu, or the IDE (see [interfaces](#interfaces)); [AskMetrics](subagent/ask_metrics.md) answers from metric definitions, and [reports and dashboards](subagent/gen_visual_report.md) are generated right in the conversation.
6. **Measure**: [benchmark](benchmark/benchmark_manual.md) SQL accuracy on BIRD, Spider 2.0-Snow, or [your own datasets](configuration/benchmark.md), turning what context adds into a quantified number.

Corrections, feedback, and success stories from stage 5 flow back into the context of stage 2. The assets grow more complete with use, rather than starting to age the day they are built.

## Getting started

The first run needs no database of your own: the install bundles the California Schools sample dataset with its datasource `california_schools` pre-registered. Linux or macOS:

```bash
curl -fsSL https://raw.githubusercontent.com/datus-ai/datus-agent/main/install.sh | sh
```

Open a new shell and run `datus`, then:

1. `/model` to configure an LLM
2. `/datasource` to add your own datasource (skip it to stay on the bundled sample)
3. `/init` (optional) to scan the current project

Manual install works too: `pip install datus-agent` (Python 3.12+). Configuration has two levels: a global `agent.yml` for the main settings, and a per-project `.datus/config.yml` for overrides such as the active model and default datasource (see the [configuration docs](configuration/introduction.md)).

Start with [Install and First Query](getting_started/Quickstart.md), then use [Choose Your Getting Started Path](getting_started/index.md) to pick the scenario that matches your goal:

!!! tip "Go deeper"
    [:material-rocket-launch: **Install and First Query**](getting_started/Quickstart.md){ .md-button .md-button--primary }
    [:material-sign-direction: **Choose a Path**](getting_started/index.md){ .md-button }

To build reusable context, follow [Build a Context-Rich Agent](getting_started/contextual_data_engineering.md). To create a pipeline and dashboard from source data, follow [End-to-End Data Engineering](getting_started/data_engineering_quickstart.md). To start from an existing dashboard, follow [Turn a Dashboard into a Copilot](getting_started/dashboard_copilot.md).

## Interfaces

All six entry points share one agent backend and one body of context: assets built in the CLI apply equally when an analyst asks from the browser or Slack. In the table, `demo` is a sample datasource name for the commands that take `--datasource`; create one first with `/datasource`, or substitute `california_schools` to use the bundled sample.

| Interface | Command | Use Case |
|-----------|---------|----------|
| [**CLI**](cli/introduction.md) (interactive REPL) | `datus --datasource demo` | Data engineers exploring data, building context, creating subagents |
| [**Web Chatbot**](web_chatbot/introduction.md) (FastAPI + React) | `datus --web --datasource demo` | Analysts chatting with subagents via browser (`http://localhost:8501`) |
| [**REST API**](API/introduction.md) (FastAPI) | `datus-api --datasource demo` | Applications consuming data services via REST (`http://localhost:8000`) |
| [**MCP Server**](integration/mcp.md) | `datus-mcp --datasource demo` | MCP-compatible clients (Claude Desktop, Cursor, etc.) |
| [**IM Gateway**](gateway/introduction.md) | `datus-gateway` | Analysts talking to subagents in Slack or Feishu/Lark |
| [**VS Code**](vscode_extension/introduction.md) (Datus Studio) | connects to `datus --web` | Catalog explorer, chat panel, SQL results & AI charts in the IDE |

!!! note "Print mode"
    Print mode streams JSON to stdout for scripting and CI: `datus -p "your question" --datasource demo`.

## Explore the docs

<div class="grid cards" markdown>

-   :material-layers-triple: **Semantic Layer**

    ---

    See how the agent stores models and metric definitions and how DOSI uses them to run queries.

    [:octicons-arrow-right-24: DOSI semantic engine](semantic/dosi_engine.md) · [:octicons-arrow-right-24: dosi.datus.ai](https://dosi.datus.ai/)

-   :material-robot-outline: **Subagents**

    ---

    Package context, tools, and rules for one domain into a chatbot analysts can use directly.

    [:octicons-arrow-right-24: Explore subagents](subagent/introduction.md)

-   :material-database: **Knowledge Base**

    ---

    The context engine's storage: metadata, semantic models, metrics, reference SQL, and memory.

    [:octicons-arrow-right-24: Browse knowledge base](knowledge_base/introduction.md)

-   :material-puzzle-outline: **Plugins**

    ---

    Connect third-party platforms and in-house tools through a single manifest.

    [:octicons-arrow-right-24: Learn about plugins](plugin/introduction.md)

-   :material-console-line: **CLI**

    ---

    The interactive REPL: chat, context, and execution commands, MCP extensions, and plan mode.

    [:octicons-arrow-right-24: CLI reference](cli/introduction.md)

-   :material-tools: **Skills**

    ---

    Built-in and installable skills, including project init, knowledge extraction, and memory organization.

    [:octicons-arrow-right-24: Browse skills](skills/introduction.md)

-   :material-cog-outline: **Configuration**

    ---

    Datasources, models, semantic layer, storage, and everything else in `agent.yml`.

    [:octicons-arrow-right-24: Configure Datus](configuration/introduction.md)

-   :material-speedometer: **Benchmark**

    ---

    Measure SQL accuracy on BIRD, Spider 2.0-Snow, or datasets you define yourself.

    [:octicons-arrow-right-24: Run benchmarks](benchmark/benchmark_manual.md)

</div>
