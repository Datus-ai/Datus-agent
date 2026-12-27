# Metrics

!!! info "Dosi semantic layer"
    Metrics are compiled and executed by [Dosi](https://dosi.datus.ai/), the Datus semantic layer. See [metric expressions](https://dosi.datus.ai/metric-expressions/), [parameterized metrics](https://dosi.datus.ai/parameterized-metrics/), and [querying metrics](https://dosi.datus.ai/query/) in the Dosi docs.

A metric is a reusable, executable business calculation such as revenue, active customers, or failed-bank assets. It gives a calculation one stable name and definition so users can ask business questions without rewriting its aggregation logic.

Metrics are part of a [semantic model](semantic_model.md). Their definitions live in the model's OSI YAML; Datus projects them into a separate Knowledge Base store for discovery, and the built-in Dosi engine compiles and executes metric queries.

## What a metric defines

A metric normally includes:

- a datasource-wide unique `name`;
- a business `description` and `ai_context.instructions`;
- an aggregate, ratio, or arithmetic `expression`;
- the dataset and business time it uses;
- a three-level `subject_path` for discovery;
- optional display metadata such as `unit` and `format`.

The expression may read other metrics, and values of an earlier period, a moving or running range, or a wider group, so that growth, moving averages, and shares are metrics too.

The dataset, fields, and relationships required by a metric are defined in the same semantic-model file. This keeps the calculation and the model needed to execute it in one authoritative artifact.

## Definition, discovery, and execution

Metric data has three distinct roles:

1. **OSI YAML is the definition.** It is the source of truth for expressions, time behavior, descriptions, and extensions.
2. **The `metrics` Knowledge Base store is the discovery projection.** It indexes the metric name, description, subject path, model, dimensions, source YAML, and other retrieval metadata for the active datasource.
3. **Dosi executes queries.** `query_metrics` is Dosi's own tool: it takes the metrics, the grouping, the period, and the conditions, and compiles and runs the query.

Moving a metric to another `subject_path` changes its classification, not its identity. Metric names must therefore remain unique within one datasource.

## Quick start with natural language

The recommended user flow is to ask a business question. The main agent recognizes metric questions and automatically delegates them to `ask_metrics`:

```bash
datus --datasource duckdb_demo
```

```text
Show the annual trend in the number of failed banks and their total assets.
```

The user does not need to know the metric names. AskMetrics uses the subject tree and metric descriptions to infer that this question needs `bank_failure_count` and `failed_assets_million`, discovers the available time dimension, and queries them by year.

This flow assumes the metrics already exist on the active datasource. If no existing metric can answer the question, AskMetrics reports that limitation instead of switching to an unrelated raw-SQL answer. See [AskMetrics](../subagent/ask_metrics.md) for routing, configuration, and output behavior.

## Current metric YAML

The following excerpt is the `metrics` section from the `bank_failures.yml` file generated against Datus's sample DuckDB database. It uses the dataset and fields shown in [Semantic Models](semantic_model.md). The leading indentation is intentional: this block belongs inside a semantic model and is not a standalone YAML document.

```yaml
    metrics:
      - name: bank_failure_count
        expression:
          sql: COUNT(*)
        description: Number of failed banks, measured as bank failure event rows.
        ai_context:
          instructions: Use date as business time; group by state or a time grain when requested.
        nonportable_extensions:
          - vendor_name: DATUS
            data: {"v":"1.17","subject_path":["banking","bank_failures","count"],"unit":"banks"}

      - name: failed_assets_million
        expression:
          sql: SUM(bank_failures.assets_million)
        description: Total assets of failed banks, in millions of US dollars.
        ai_context:
          instructions: Use date as business time and sum assets at failure.
        nonportable_extensions:
          - vendor_name: DATUS
            data: {"v":"1.17","subject_path":["banking","bank_failures","assets"],"unit":"USD million"}
```

Dosi's documentation describes how a metric is written: [metric expressions](https://dosi.datus.ai/metric-expressions/) for the calculation, [extensions](https://dosi.datus.ai/datus-extensions/) for what a `nonportable_extensions` entry declares, and [parameterized metrics](https://dosi.datus.ai/parameterized-metrics/) for values a query sets.

`subject_path`, `unit`, `format`, `uid`, and `owner` in the DATUS entry organize and display the metric. They change no number. `subject_path` places the metric in a three-level discovery hierarchy.

`semantic_modeling` writes the extension version required by the installed engine. Preserve generated version values and keep only one DATUS entry on each object.

## Querying metrics

AskMetrics and the main chat are the normal user-facing query paths. The tools they use come from two places:

- `search_metrics` and `list_subject_tree` are Datus's. They search the Knowledge Base for candidate definitions.
- `list_metrics`, `get_metric`, `get_dataset`, `query_metrics`, `compile_metrics`, `select_records`, `attribute_metrics`, and `attribute_dimensions` are Dosi's. Datus passes their names, parameters, descriptions, and answers on as they are, limits them to the data source and metrics the agent is granted, and runs their SQL through the configured connection and SQL policies.

A query names its metrics and says how to group them:

```python
query_metrics(
    metrics=["bank_failure_count", "failed_assets_million"],
    group_by=["DATE_TRUNC('year', metric_time) AS year"],
    time_range={"start": "2008-01-01", "end": "2011-01-01"},
    order_by=["year"],
)
```

Each tool's description says what it takes and how to read its answer. An executed query does not return its SQL; `compile_metrics` does, with the same arguments. For every parameter, and for what a condition on rows and one on results each change, see [querying metrics](https://dosi.datus.ai/query/), and for the tools the [MCP server reference](https://dosi.datus.ai/mcp/).

How agents are to use the tools is in the skills that come with Dosi: `dosi-query` for questions and `dosi-attribution` for changes. AskMetrics always has the first; agents with a skill loader load both when they need them.

## Creating and updating metrics

Use `semantic_modeling` for normal authoring. It can create required datasets and fields, add or update metrics in the same YAML, validate the complete model, query the new metrics and compare them with reference results, and synchronize both Knowledge Base projections.

```text
Add a monthly revenue growth metric to the sales model, use order_date as business time, validate it, and query it by year.
```

For batch authoring from a CSV containing `question` and `sql`, use the unified semantic-modeling component:

```bash
datus-agent bootstrap-kb \
  --datasource <your_datasource> \
  --components semantic_modeling \
  --success_story path/to/success_story.csv \
  --kb_update_strategy incremental \
  --metrics-batch-size 5
```

`--metrics-batch-size` controls how many history rows are processed in one authoring batch. `--subject_tree` may provide allowed comma-separated categories; when omitted, authoring reuses existing categories or creates suitable ones.

The default `check` strategy does not author metrics. It only reports the current semantic-dataset and metric projection counts, so use `incremental` or `overwrite` when generation is intended.

## Synchronizing the Knowledge Base

A successful `semantic_modeling` run synchronizes its target file automatically. If YAML was edited manually, reconcile all semantic-object and metric projections with:

```bash
datus-agent bootstrap-kb \
  --datasource <your_datasource> \
  --components semantic_model \
  --kb_update_strategy sync-yaml
```

`sync-yaml` reads every model under the active datasource by default, replaces each artifact's projected rows, removes metrics no longer declared in that artifact, and prunes rows for deleted files during a directory-wide sync. It does not call an LLM or query the warehouse.

To check the number of indexed metrics without changing them:

```bash
datus-agent bootstrap-kb \
  --datasource <your_datasource> \
  --components metrics \
  --kb_update_strategy check
```

## Related guides

- [AskMetrics](../subagent/ask_metrics.md): natural-language metric questions and capability boundaries
- [Semantic Modeling](../subagent/semantic_modeling.md): end-to-end authoring and complete generated YAML
- [Semantic Models](semantic_model.md): datasets, fields, relationships, and Knowledge Base projection
- [Dosi engine](../semantic/dosi_engine.md): model location and query behavior
