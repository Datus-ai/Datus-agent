# Metrics

!!! info "Dosi semantic layer"
    Metrics are compiled and executed by [Dosi](https://dosi.datus.ai/), the Datus semantic layer. See [derived metrics](https://dosi.datus.ai/derived-metrics/), [parameterized metrics](https://dosi.datus.ai/parameterized-metrics/), and [querying metrics](https://dosi.datus.ai/query/) in the Dosi docs.

A metric is a reusable, executable business calculation such as revenue, active customers, or failed-bank assets. It gives a calculation one stable name and definition so users can ask business questions without rewriting its aggregation logic.

Metrics are part of a [semantic model](semantic_model.md). Their definitions live in the model's OSI YAML; Datus projects them into a separate Knowledge Base store for discovery, and the built-in Dosi engine compiles and executes metric queries.

## What a metric defines

A metric normally includes:

- a datasource-wide unique `name`;
- a business `description` and `ai_context.instructions`;
- an aggregate, ratio, or arithmetic `expression`;
- the dataset and business time it uses;
- a three-level `subject_path` for discovery;
- optional display metadata such as `unit` and `format`;
- optional reusable window behavior, such as rolling, cumulative, or period comparison.

The dataset, fields, and relationships required by a metric are defined in the same semantic-model file. This keeps the calculation and the model needed to execute it in one authoritative artifact.

## Definition, discovery, and execution

Metric data has three distinct roles:

1. **OSI YAML is the definition.** It is the source of truth for expressions, time behavior, descriptions, and extensions.
2. **The `metrics` Knowledge Base store is the discovery projection.** It indexes the metric name, description, subject path, model, dimensions, source YAML, and other retrieval metadata for the active datasource.
3. **Dosi executes queries.** `query_metrics` sends metric names, dimensions, time bounds, filters, and ordering to Dosi, which compiles and runs the query.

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
            data: {"v":"1.4","dataset":"bank_failures","time_dimension":"bank_failures.date","subject_path":["banking","bank_failures","count"],"unit":"banks"}

      - name: failed_assets_million
        expression:
          sql: SUM(bank_failures.assets_million)
        description: Total assets of failed banks, in millions of US dollars.
        ai_context:
          instructions: Use date as business time and sum assets at failure.
        nonportable_extensions:
          - vendor_name: DATUS
            data: {"v":"1.4","time_dimension":"bank_failures.date","subject_path":["banking","bank_failures","assets"],"unit":"USD million"}
```

Write metric and field expressions in `expression.sql`. An `expression.nonportable_dialects[]` entry is only for a construct of the datasource's warehouse that Ossie SQL cannot write. Dosi sends such an entry to the warehouse as written, so a metric's entry must be a single aggregate call. Qualify fields with their dataset name, as in `SUM(bank_failures.assets_million)`. An aggregate such as `COUNT(*)` cannot reveal its dataset from a qualified field, so its DATUS extension supplies `dataset` explicitly.

Do not place `dataset`, `time_dimension`, `subject_path`, `unit`, or window settings at the metric's top level. They are Datus behavior and belong in the metric's DATUS `nonportable_extensions` entry.

## Metric extensions

The DATUS extension is an OSI `nonportable_extensions` entry whose `data` value is a JSON object:

```yaml
nonportable_extensions:
  - vendor_name: DATUS
    data: {"v":"1.4","time_dimension":"orders.order_date","subject_path":["sales","revenue","total"],"unit":"USD"}
```

Common keys are:

| Key | Purpose |
| --- | --- |
| `dataset` | Anchors an expression when its dataset cannot be inferred, for example `COUNT(*)`. |
| `time_dimension` | Selects the metric's business time field. Qualify it when names may collide. |
| `subject_path` | Places the metric in a three-level discovery hierarchy. |
| `unit`, `format` | Describe how results should be labeled or displayed. |
| `fill_nulls_with` | Defines explicit null-filling behavior. |
| `window` | Defines a reusable rolling, cumulative, comparison, ranking, or value window. |

`semantic_modeling` writes the extension version required by the installed engine. Preserve generated version values and keep only one DATUS entry on each object.

## Querying metrics

AskMetrics is the normal user-facing query path. For integrations or advanced agent workflows, the underlying tools separate discovery from execution:

```python
# Discover candidate definitions from the Knowledge Base.
search_metrics(
    query_text="annual failed-bank count and assets",
    top_n=5,
)

# How each metric is computed, what it reads, and its time grains.
get_metric(name="bank_failure_count")

# The fields of a dataset a metric reads, with their definitions.
get_dataset(name="bank_failures")

# Execute both metrics by year.
query_metrics(
    metrics=["bank_failure_count", "failed_assets_million"],
    group_by=["DATE_TRUNC('year', metric_time) AS year"],
    order_by=["year"],
)
```

Use `get_metric` and `get_dataset` to check definitions. Use `compile_metrics` to inspect SQL and `query_metrics` for a text result. Group by the fields in `group_by` and specify a half-open period with `time_range`. Input predicates in `where_sql` run before aggregation. Use `having` for metric predicates to avoid `metric_in_where`.

For ranks and shares, filter grouping dimensions on the page. To show one region's share of company revenue, query all regions first. Restricting the query to that region gives it a 100% share.

## Creating and updating metrics

Use `semantic_modeling` for normal authoring. It can create required datasets and fields, add or update metrics in the same YAML, validate the complete model, dry-run representative queries when requested, and synchronize both Knowledge Base projections.

```text
Add a monthly revenue growth metric to the sales model, use order_date as business time, validate it, and dry-run a yearly query.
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
