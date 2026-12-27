# AskMetrics Guide

!!! info "Dosi semantic layer"
    AskMetrics runs every query through [Dosi](https://dosi.datus.ai/), the Datus semantic layer. See [metric attribution](https://dosi.datus.ai/attribution/) and [metric lineage](https://dosi.datus.ai/lineage/) in the Dosi docs.

## Overview

`ask_metrics` is a built-in metric question-answering subagent that can package a specific business context and tool surface for selected users. It answers questions from existing semantic metrics; Dosi compiles and executes the query. The main chat also provides metric queries and attribution directly. Choose AskMetrics when you want its scoped context or explicitly selected agent interface.

Use AskMetrics when the user asks for:

- KPI values, such as "What was revenue last month?"
- Metric trends, such as "How did shipped quantity change by month?"
- Grouped metric results, such as "Revenue by region for Q1"
- Metric attribution, such as "Which customer segment drove the revenue drop?"

AskMetrics is intentionally narrow. If no existing metric can answer the question, it says so directly and does not fall back to raw SQL.

## Prerequisites

AskMetrics needs executable semantic metrics on the current datasource. Dosi is built in. See [Dosi Semantic Engine](../semantic/dosi_engine.md) for model discovery.

Metrics can come from existing OSI models or from the [`semantic_modeling`](semantic_modeling.md) subagent. After `semantic_modeling` successfully returns `generated`, it validates the target YAML and syncs the metrics to the Knowledge Base. They are immediately available on the same datasource without a manual publish, import, or Datus restart.

A metric subject tree is optional, but recommended because AskMetrics uses it as a routing catalog before searching.

## Quick Start: Query Newly Generated Metrics

Continue from the DuckDB example in [Semantic Modeling](semantic_modeling.md#quickstart-with-the-built-in-duckdb-sample) and start Datus with the same datasource:

```bash
datus --datasource duckdb_demo
```

After creating the `bank_failures` model, ask directly in the main chat, which can query the metrics itself:

```text
Show bank failure count and failed assets by year.
```

AskMetrics matches the business wording against the subject tree and metric definitions, selecting the generated `bank_failure_count` and `failed_assets_million` metrics without requiring the user to know their names. This query uses yearly `date` buckets. The real test returned 14 yearly groups; for example, 2008 returned `26` and `768576.8`, while 2024 returned `2` and `6107.8`.

If `/agent semantic_modeling` was used to make the authoring agent current, return to the main chat first:

```text
/agent chat
```

To route one question explicitly, use an agent reference:

```text
Show the number of failed banks and their total assets by year. @Agent ask_metrics
```

For several consecutive metric questions, select AskMetrics first and then enter normal messages:

```text
/agent ask_metrics
```

The legacy `/ask_metrics <question>` form is no longer supported. Web/API callers can route directly by using `subagent_id: "ask_metrics"`.

AskMetrics is scoped to the current datasource. If the user asks for another datasource, switch datasource first and ask again.

## How It Works

AskMetrics follows a metric-first workflow:

```mermaid
graph LR
    A[User metric question] --> B[Match subject tree]
    B --> C{Direct metric match?}
    C -->|Yes| D[Use metric name and path]
    C -->|No| E[Search metrics]
    D --> F[Read the metric's definition]
    E --> F
    F --> G[Query metrics]
    G --> H{Attribution question?}
    H -->|Yes| I[Run attribution analysis]
    H -->|No| J[Return Markdown answer]
    I --> J
```

Key behavior:

- Direct subject-tree matches are preferred over search.
- `search_metrics` is used only when the subject tree is missing, partial, or ambiguous.
- Finding, querying, and reading metrics follow `dosi-query`, the skill that comes with Dosi. Its text is always in the agent's instructions.
- `query_metrics` is the primary tool for metric values. A calculation over existing metrics that is not a metric itself, such as a ratio of two of them, can be written in the query; the answer says that the calculation is the query's own. It is made of metrics only: a query that aggregates a field of a dataset directly is refused.
- Change explanation and contribution questions load the `dosi-attribution` skill and use `attribute_metrics` and `attribute_dimensions`.
- Raw SQL tools are not part of the default AskMetrics surface.

## Default Tools

| Tool | Purpose |
|------|---------|
| `context_search_tools.search_metrics` | Find candidate metrics when direct subject-tree matching is not enough |
| `context_search_tools.list_subject_tree` | List metric subject paths when the startup subject tree is too large to inline |
| `semantic_tools.list_models` | List the semantic models, in a project that has several |
| `semantic_tools.list_metrics` | List the executable metrics |
| `semantic_tools.get_metric` | One metric's definition, and what a query of it can use |
| `semantic_tools.list_datasets` | List the datasets |
| `semantic_tools.get_dataset` | One dataset's fields and relationships |
| `semantic_tools.query_metrics` | Query metric values |
| `semantic_tools.attribute_metrics` | Explain a metric's change through its formula: how much each input contributed |
| `semantic_tools.attribute_dimensions` | Explain a metric's change by groups: how much each group contributed |
| `load_skill` | Load `dosi-attribution` when a question asks why a metric changed |
| `filesystem_tools.read_file` | Read relevant project business definitions or background |
| `filesystem_tools.glob` | Locate relevant project files |
| `filesystem_tools.grep` | Search project files for specific business terms |

The `semantic_tools` entries are Dosi's own tools. Their parameters and answers are described in the [Dosi documentation](https://dosi.datus.ai/mcp/).

File exploration is optional for any question when business scope or interpretation needs more context. AskMetrics first reuses supplied knowledge and metric/dataset descriptions; a simple query with enough context proceeds without a file lookup. Attribution may benefit from business definitions or operational records, but does not require a file-discovery step. When using project documents, AskMetrics cites their paths and distinguishes measured contributions from business hypotheses.

If the Dosi runtime is unavailable, AskMetrics cannot safely answer metric questions. If context search is unavailable, AskMetrics can still query Dosi, but it will not have subject-tree routing context.

## Output

AskMetrics returns a concise Markdown report with:

- the interpreted question and time range
- the metric names used
- the result values from metric tools
- attribution findings when attribution was run
- limitations when the question cannot be answered with existing metrics

It does not return raw SQL and does not invent metric values.

## Configuration

The built-in `ask_metrics` subagent works once the current datasource has executable metrics. You can override its model and turn budget:

```yaml
agent:
  agentic_nodes:
    ask_metrics:
      model: claude
      max_turns: 100
      subject_tree_prompt_limit: 100
```

### Custom AskMetrics Agents

Use `type: ask_metrics` to create a custom metric QA agent with its own name, prompt template, or tool allowlist:

```yaml
agent:
  agentic_nodes:
    sales_metric_qa:
      type: ask_metrics
      model: claude
      max_turns: 100
      prompt_version: "1.0"
      tools: "context_search_tools.search_metrics,semantic_tools.get_metric,semantic_tools.query_metrics"
      subject_tree_prompt_limit: 50
      agent_description: "Answer sales metric questions using the sales semantic layer."
```

When `system_prompt` is omitted, Datus first looks for a prompt template matching the custom agent name, such as `sales_metric_qa_system_1.0.j2`, then falls back to the built-in `ask_metrics_system` template.

`tools` can be a comma-separated string or a list. An explicit allowlist replaces the defaults; the three file tools are not appended automatically. To enable project-file access in an existing custom allowlist, add the desired `filesystem_tools.read_file`, `filesystem_tools.glob`, and `filesystem_tools.grep` entries alongside its metric tools. Custom agents can also opt into other user-facing tool categories when needed.

For existing custom tool lists, remove `context_search_tools.get_metrics`. Use `semantic_tools.get_metric` when the metric definition is needed; `context_search_tools.search_metrics` remains available for discovery.

`skills` replaces the skills the agent can load on demand. An empty string turns the loader off; `dosi-query` stays in the instructions.

## When Not To Use AskMetrics

Use another subagent when the task is not answerable through existing semantic metrics:

| Need | Use |
|------|-----|
| Generate new Dosi metric definitions from SQL | [semantic_modeling](semantic_modeling.md) |
| Generate or fix SQL over raw tables | [gen_sql](builtin_subagents.md#gen_sql) |
| Explore schemas, samples, or reference context | [explore](builtin_subagents.md#explore) |
| Build a visual report artifact | [gen_visual_report](gen_visual_report.md) |
| Create a dashboard in an external BI tool | Ask the main agent to use the installed BI plugin directly |
