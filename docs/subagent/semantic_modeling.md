# Semantic Modeling

!!! info "Dosi semantic layer"
    Models authored here follow the [Dosi](https://dosi.datus.ai/) semantics contract. See the [semantics contract](https://dosi.datus.ai/semantics/) and the [LOD commerce modeling walkthrough](https://dosi.datus.ai/tutorials/lod-commerce/) for the model format in depth.

`semantic_modeling` turns physical database structures and business definitions into a reusable semantic layer. Instead of embedding table joins and metric formulas in every question, you define datasets, fields, relationships, and metrics once. Datus can then use the model to generate consistent SQL, answer metric questions, and index the definitions in the Knowledge Base.

The subagent is an authoring workflow for Dosi. It can create a business-domain model from database metadata, update an existing model, translate reusable SQL logic into datasets and metrics, and validate the result before it becomes available to other agents.

## What it models

A semantic model connects four kinds of information:

- **Datasets** map business entities such as orders and customers to physical tables or reusable queries.
- **Fields** give columns stable names, expressions, descriptions, and time-dimension metadata.
- **Relationships** describe valid joins. The `from` dataset is the many side and the `to` dataset is the one side.
- **Metrics** give business measures such as revenue and order count a reusable aggregate expression and business context.

The YAML file is the source of truth. Knowledge Base records are a searchable index derived from that file, not a second model that should be edited independently.

## Source evidence and business checks

The user's description and designated documents determine which outputs are generated. SQL supplies calculation evidence and dependencies; other legacy calculations are included only when explicitly requested. When the requested definition conflicts with supplied SQL, an interactive run asks you to resolve the conflict. A noninteractive run follows SQL for that conflicting definition and reports the choice.

Provide relevant table names, SQL text or file paths in `SemanticNodeInput.user_message`. Files may contain multiple semicolon-separated statements and comments. The agent reads relevant documents and SQL files with `read_file`, discovers tables with `list_tables` or `search_table`, and checks fields with `describe_table`. Batch initialization includes each source question and its full SQL in the message. Without SQL, the agent can model from the requested definitions and live schema.

The agent follows each requested calculation through the original SQL to its source tables. Read-only queries can resolve questions about the data. Missing definitions or unsupported calculations are reported explicitly.

The rules for writing a model come with the installed Dosi engine, as its `dosi-modeling` skill. Datus gives that skill to the modeling agent and adds only what is its own: which file is edited, plan review, metric identities and publication.

### Validation and comparison

| Tool | What it is for |
|------|----------------|
| `validate` | Model structure, references and compilation. It runs no business query. |
| `query_metrics` | Runs a metric query and returns its rows. |
| `compile_metrics` | Returns the SQL of a metric query without running it, to compare inside the database. |
| `execute_sql` | Runs a read-only reference query, under the same permissions as elsewhere. |
| `materialize_verify` | Compares a stored table with the dataset that defines it. |

When there is reference SQL, a stored result or a set of numbers, the agent compares the metrics it created or changed with it and states in its delivery summary which metrics were compared, with what, over which period and with what result, what still differs, and which were not compared. Datus does not check these statements. A model that validates, or a query that runs, says nothing about whether its numbers are right.

## Availability and supported databases

Dosi powers semantic authoring. The directly supported warehouse scope is the intersection of SQL dialects implemented by `osi-engine` and installable products in `datus-db-adapters`:

| Database adapter | Dosi SQL dialect |
| --- | --- |
| StarRocks | `starrocks` |
| Snowflake | `snowflake` |
| PostgreSQL | `postgres` |
| Greenplum | `postgres` |
| MySQL | `mysql` |
| Doris | `doris` |
| ClickHouse | `clickhouse` |
| Trino | `trino` |
| Redshift | `redshift` |
| Hologres | `hologres` |
| GaussDB | `gaussdb` |
| Oracle | `oracle` |

This is 12 adapter products backed by 11 engine dialects because Greenplum uses the PostgreSQL renderer. DuckDB and SQLite are also supported as built-in Datus datasource paths; they are not part of the external `datus-db-adapters` intersection. An engine dialect alone, or a database adapter alone, does not imply end-to-end semantic-modeling support.

## Quickstart with the built-in DuckDB sample

The Datus package includes `duckdb-demo.duckdb`. On the first `datus` startup, if no global configuration exists yet, Datus copies it into the `sample/` directory under Datus home. Datus home defaults to `~/.datus` for the current operating-system user, so the database is normally at `~/.datus/sample/duckdb-demo.duckdb`; if Datus home is customized, use `sample/duckdb-demo.duckdb` under that directory. No separate download is normally needed, but the file must still be registered as a datasource. If it does not exist yet, start `datus` once to complete initialization.

```yaml
agent:
  services:
    datasources:
      duckdb_demo:
        type: duckdb
        uri: ~/.datus/sample/duckdb-demo.duckdb
        default: true
```

Dosi is built in. Start Datus:

```bash
datus --datasource duckdb_demo
```

Then ask for the business model in plain language. The main agent recognizes semantic-authoring requests and delegates them to `semantic_modeling` automatically:

```text
Model bank_failures. Add bank, state, failure date, and assets fields; use failure date as the primary time dimension; and define bank_failure_count and failed_assets_million. Validate the model and execute both metrics.
```

In a manual REPL run with DeepSeek, `semantic_modeling` inspected a source table with 545 rows and seven physical columns, modeled the four requested business fields, and generated `subject/semantic_models/duckdb_demo/bank_failures.yml`. It did not assert a primary or unique key. Full-model validation passed with no issues.

After `semantic_modeling` successfully returns `generated`, the target YAML is validated and its metrics are synced to the Knowledge Base. Keep using the `duckdb_demo` datasource and query them immediately; no separate publish, import, or Datus restart is needed. Ask in the main chat:

```text
Show bank failure count and failed assets by year.
```

The main agent delegates this metric-first question to `ask_metrics` automatically. If `/agent semantic_modeling` was used to make the authoring agent current, run `/agent chat` first; alternatively, append `@Agent ask_metrics` to route one question explicitly. See [AskMetrics](ask_metrics.md#quick-start-query-newly-generated-metrics) for the complete flow.

The executed query returned 14 yearly buckets. Selected results are:

| Year | `bank_failure_count` | `failed_assets_million` |
| --- | ---: | ---: |
| 2008 | 26 | 768,576.8 |
| 2009 | 140 | 169,507.4 |
| 2010 | 157 | 95,975.0 |
| 2023 | 6 | 572,650.0 |
| 2024 | 2 | 6,107.8 |

Without dimensions, the two metrics return `545` and approximately `1,695,997.0`. See [Datasource Configuration](../configuration/datasources.md) for other connection types and [Dosi Semantic Engine](../semantic/dosi_engine.md) for model discovery.

## Use the subagent

In the Datus REPL, normally describe the business outcome directly. The main agent delegates requests that create or update semantic datasets and metrics to `semantic_modeling`. Name the tables, target model, metrics, or source SQL when those details matter.

```text
Update sales.yml. Add monthly revenue growth based on orders.order_date and execute the metric query. Compare with relevant source SQL or stored results when available.
```

```text
Turn the following SQL into a reusable revenue metric while preserving its filters: SELECT ...
```

To force one request to this subagent, add an agent reference:

```text
Update sales.yml and validate the new metrics. @Agent semantic_modeling
```

For several consecutive turns, select it as the current agent first, then enter normal messages. Use `/agent chat` to return to the main agent:

```text
/agent semantic_modeling
```

The legacy `/<subagent> <message>` form is no longer supported, so `/semantic_modeling ...` is treated as an unknown command. API callers select the built-in agent with `subagent_id: semantic_modeling`.

During one run, the subagent:

1. Inspects existing models and chooses one target using an explicit filename hint, a unique fact table, or the business domain.
2. Reads the live datasource schema and relationship evidence before authoring.
3. Creates or updates datasets, fields, relationships, and metrics in dependency order.
4. Validates the complete target file, queries requested outputs and compares them with reference results when available.
5. Reconciles the validated YAML into the Knowledge Base.

It edits exactly one semantic model per run. If no existing model fits, it creates a business-domain model rather than one file per physical table. Supplied SQL describes the calculation to preserve, not a required shape of the datasets.

The result reports `generated`, `skipped`, or `blocked`. A blocked result identifies a missing, ambiguous or invalid target model. Missing calculation evidence is reported for the affected outputs and does not by itself block independent work.

The `write_semantic_model_plan_file` tool is available by default to write a review graph without changing the semantic model. Use it as directed by a planning workflow; ordinary authoring needs no plan file. Permission rules still apply. Its tool specification defines the plan object format, which differs from OSI model objects.

## Generated files and organization

New files are written under the active project and datasource:

```text
subject/semantic_models/<datasource>/<semantic_model>.yml
```

Each authored file defines one model at the document root. Group related fact and dimension datasets by business domain, such as `sales.yml` or `marketing.yml`.

## YAML contract

Dosi authors OSI Core `0.3.0.dev0` YAML. Unknown core fields are rejected, so Datus-specific behavior belongs in `nonportable_extensions` rather than arbitrary YAML keys.

The dataset and metric upsert tools take complete objects as the file writes them, in `datasets_json` and `metrics_json`, and write them unchanged. The engine checks the whole model before anything is written; a rejected edit answers with the engine's findings and how to fix them.

Metrics authored through semantic modeling carry a stable, host-managed `uid` in their DATUS extension's JSON `data`. Semantic modeling assigns a 24-character CUID2 to new metrics and fills missing identities in the selected model before final validation. Preserve an existing `uid` when updating or renaming its metric; omit it when creating a different metric. The Knowledge Base stores the same value in its existing `uid` field. This identity comes from the extension, not `locked_metadata`.

The principal fields are:

| Object | Required or important fields | Meaning |
| --- | --- | --- |
| Root | `version`, `name`, `datasets` | Ossie version and model definition |
| Semantic model | `name`, `datasets`; optional `description`, `ai_context`, `relationships`, `metrics`, `nonportable_extensions` | One business domain |
| Dataset | `name`, `source`; optional `primary_key`, `unique_keys`, `fields`, descriptions and extensions | A physical table or reusable query |
| Field | `name`, `expression`; optional `dimension`, `label`, descriptions and extensions | A source column or expression; dimension policy controls grouping availability |
| Relationship | `name`, `from`, `to`, `from_columns`, `to_columns` | An equi-join; column arrays pair by position |
| Metric | `name`, `expression`; optional descriptions, `ai_context`, and extensions | A reusable aggregate calculation |
| Expression | `sql`, or `nonportable_dialects` containing `dialect` and `expression` | Ossie SQL, the same on every warehouse; a dialect entry only for what Ossie SQL cannot write |

Write expressions in `expression.sql`. Only a construct that Ossie SQL cannot write goes in a `nonportable_dialects` entry, tagged with the active datasource's dialect, for example `DUCKDB`, `POSTGRESQL`, `SNOWFLAKE`, `STARROCKS`, `DORIS`, `MYSQL`, `CLICKHOUSE`, `TRINO`, `REDSHIFT`, `HOLOGRES`, `GAUSSDB`, or `ORACLE`; that expression then has no `sql`. Dosi sends a dialect entry to the warehouse as written, so a metric's entry must be a single aggregate call.

### Complete example

The following model of the sample passes native Dosi validation.

```yaml
version: 0.3.0.dev0
name: bank_failures
datasets:
  - name: bank_failures
    source: main.bank_failures
    description: Each row records one bank failure, its date, and assets at failure.
    ai_context: Analyze bank failure counts and failed assets by time and state.
    fields:
      - name: bank
        expression:
          sql: Bank
        description: Name of the failed bank.
      - name: state
        expression:
          sql: State
        description: US state code for the bank.
      - name: date
        expression:
          sql: Date
        dimension:
          is_time: true
        description: Date of the bank failure.
        nonportable_extensions:
          - vendor_name: DATUS
            data: {"v":"1.17","time_granularity":"day"}
      - name: assets_million
        expression:
          sql: '"Assets ($mil.)"'
        label: Assets ($mil.)
        description: Bank assets at failure, in millions of US dollars.
    nonportable_extensions:
      - vendor_name: DATUS
        data: {"v":"1.17","time_dimension":"date"}

relationships: []
metrics:
  - name: bank_failure_count
    expression:
      sql: COUNT(*)
    description: Number of bank failure events.
    ai_context:
      instructions: Use date as business time; group by state or time granularity when requested.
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

It models only the four fields requested in the prompt and does not declare a key. DuckDB resolves the simple identifiers `Bank`, `State`, and `Date` without quotes; the physical name `Assets ($mil.)` requires double quotes because it contains spaces and punctuation.

## DATUS custom extensions

`nonportable_extensions` is the OSI-standard place for vendor behavior. A DATUS entry keeps the document valid OSI while adding what Dosi reads beyond the core format. Consumers that do not understand DATUS may ignore the entry and still read the core model.

- Put at most one DATUS entry on an OSI object. Its `data` is an object, not a JSON-encoded string.
- `v` is the version of the extensions. Let `semantic_modeling` write it instead of fixing a version in automation.
- `subject_path`, `unit`, `format`, `uid` and `owner` organize and display the model. They change no number.

The [semantics contract](https://dosi.datus.ai/semantics/) describes every key. See also the [Dosi Semantic Engine](../semantic/dosi_engine.md), [Semantic Models](../knowledge_base/semantic_model.md), and [Metrics](../knowledge_base/metrics.md).

## Validation and compatibility

Always validate the whole file after manual edits. `semantic_modeling` performs this final validation and compares requested outputs as described above.

Existing OSI YAML can be repaired and validated in place. Models in other formats need conversion to OSI first.

For `bootstrap-kb`, historical component names are compatibility aliases:

- `--components semantic_model` runs datasets-only scope. It may update model metadata, datasets, fields, and relationships, but protects existing metrics.
- `--components metrics` and `--components semantic_modeling` run the full workflow.
- Combining these components runs the workflow once; full scope wins when `metrics` or `semantic_modeling` is present.

Existing YAML import and `refresh-profile` remain non-LLM operations. They do not reactivate either retired subagent.
