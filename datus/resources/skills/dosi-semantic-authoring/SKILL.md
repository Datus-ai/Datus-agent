---
name: dosi-semantic-authoring
description: Dosi native OSI dataset, relationship, and metric authoring guidance
tags:
  - semantic-model
  - metrics
  - osi
  - dosi
version: "1.7.0"
user_invocable: false
disable_model_invocation: false
allowed_agents:
  - semantic_modeling
---

# Dosi Semantic Authoring

Dataset-scoped metrics reference fields on their own dataset without a dataset prefix, e.g. `SUM(amount)`.
Use this skill for modeling decisions. The node prompt owns request scope, target selection, mutation order, verification and synchronization. The active engine owns executable syntax and constraints.

## Read the active contract

The appended OSI shapes retain all core members and enums; they are reference shapes, not a complete model to paste. Required members are root `version`/`name`/`datasets`, dataset `name`/`source`, field and metric `name`/`expression`, and relationship `name`/`from`/`to`/`from_columns`/`to_columns`. Write every expression in `expression.sql`, Ossie SQL, which means the same on every warehouse; the `expression_language` reference lists its rules and the functions it calls. Only for a construct of this warehouse that Ossie SQL cannot write, add an entry under `nonportable_dialects` whose `dialect` is the rendered OSI dialect token from the system prompt, verbatim, and write no `expression.sql` for that expression (Dosi reads `expression.sql` first); when the system prompt names no token, write `expression.sql` only. When you edit an expression that still has dialect entries, rewrite it into `expression.sql` and remove the entries it replaces; keep an entry only for a construct Ossie SQL cannot write. Never write both `dialects` and `nonportable_dialects` on one expression. Reject unknown core keys.

The appended DATUS directory lists every active capability, its carriers and when to use it. Before authoring a capability with `schema_ref`, use `read_file` to read its full rules and examples from the generated authoring reference directory below. The directory entry gives its filename, such as `capability-window.yaml` or `capability-derive.yaml`; referenced definitions are included. Follow `related_references` when combining capabilities, such as windows with parameters. Read `osi-core.yaml` for full core details or `datus.yaml` for the complete extension contract when needed. An unread definition is not an unsupported capability.

Put Dosi metadata in at most one `nonportable_extensions` entry per object, with `vendor_name: DATUS` and an object-valued `data`. Use runtime version `<datus_extension_version>` and the directory's `requires` rules. Never invent extension keys or infer support from an older example. Native validation remains authoritative.

## Sources and relationships

- Default to qualified physical tables or views. Declare every referenced source column as a field. Physical datasets, single-table aggregates, ratios and windows need no primary or unique key.
- Declare keys only from source DDL: preserve complete physical primary keys and whole-table unique constraints/indexes on plain columns, including composite order. Partial/expression indexes, sort keys, names, samples, JOINs and stated grain do not establish uniqueness. Never query data to discover or verify keys. Without DDL evidence, omit the key and continue independent modeling.
- OSI core `cardinality` accepts `ManyToOne` (default), `OneToOne`, or `OneToMany`. Pair `from_columns` and `to_columns` in order. For `ManyToOne`, reference a complete DDL-declared target key.
- The DATUS `many_to_many` extension pairs conformed fact dimensions after separate aggregation. It requires compatible dimension meaning and encoding. Read the `cardinality` reference before using it. It cannot replace an arbitrary row-level JOIN.
- Try native fields, relationships, metric composition and windows before a query-backed dataset. Use the smallest query only for a concrete required row-set transformation those capabilities cannot express faithfully, or an explicit user requirement for a query source. Identify affected outputs and the gap or user requirement; preserve grain, retained rows, filters and NULLs. Missing keys, shared ranking populations, convenient preaggregation or a request to reproduce SQL do not justify SQL sources by themselves. Keep independent physical inputs and metrics. A SELECT establishes no new uniqueness; retain a source DDL key only when the query provably preserves it. Explain unsupported outputs and continue the rest.

This model fragment links `order_lines` to `orders` using logical field names. Declare `primary_key` on the target dataset only when the source DDL declares that primary key.

```yaml
datasets:
  - name: order_lines
    source: analytics.order_lines
    fields:
      - {name: order_id, expression: {sql: order_id}}
  - name: orders
    source: analytics.orders
    primary_key: [order_id]
    fields:
      - {name: order_id, expression: {sql: id}}
relationships:
  - name: order_lines_to_orders
    from: order_lines
    to: orders
    from_columns: [order_id]
    to_columns: [order_id]
    cardinality: ManyToOne
```

## Fields and grain

- Distinguish original calculation grain, dataset row grain and query grouping. A queryable field does not prove a stored result can be reaggregated across it. Preserve business time and stored encoding; `metric_time` must resolve to that intended axis.
- Review live fields against requested analysis and SQL lineage, including group keys and projected attributes. GROUP BY is not the complete dimension inventory; field names or types alone do not decide roles, and not every field is a dimension. Mark business time with `dimension: {is_time: true}` and use the directory's `is_dimension` policy for grouping availability. Report meaningful omissions or uncertainty.
- `dimension.is_time` is independent of datatype; temporal datatypes default to a time role unless explicitly opted out. Omit unknown `datatype`; use `Opaque` with extensions for known nonportable types.

## Business meaning and query guidance

- Use `description` to say what an object represents and summarize its grain or calculation. Use `ai_context` for guidance a caller needs beyond that summary. Preserve existing context, including unfamiliar keys, when replacing an object unless the requested change affects it.
- Write short text or a structured object. Use `ai_context.synonyms` for aliases, abbreviations and colloquial names, `instructions` for query conventions, pitfalls and which time axis to use, and `examples` for typical filter values or questions. Quote strings that look like codes, dates or booleans in YAML (e.g. `"001"`, `"2026-01-01"`, `"yes"`). Qualify logical fields as `dataset.field`. Name both datasets in directional relationship guidance so it reads correctly from either end.
- Encode every fixed calculation condition in an executable expression or governed filter. A note in `ai_context` alone cannot enforce a condition.
- Keep `name` stable as the logical identifier. Use `display_name` for one official business label in the project's established language and confirmed terminology. Preserve it on edits. When only the business wording changes, update `display_name` alone. Do not switch languages for a single question, combine aliases, mechanically translate or copy `name`. Omit the label when no reliable business term is available.
- Set `display_name` directly on fields and metrics. For a dataset, merge `data.display_name` into its `vendor_name: DATUS` entry in `nonportable_extensions` (D-DISPLAY), preserving other extension data.
- Metric `extended_metadata.desired_direction` (`higher_is_better`, `lower_is_better` or `neutral`) guides interpretation only. It changes neither the query nor its sort order.
- Follow Dosi's catalog rules for helper metrics. Metric `extended_metadata.hidden: true` omits a metric from default discovery while authorized callers can still query it by name. It provides no access control. Do not rely on field `hidden` to suppress fields.

## Metric definitions

- Qualify every logical field in a model-scoped metric expression as `dataset.field`. Dataset-local field SQL and physical SQL aliases follow their own SQL scope. In `derive.expr`, reference metrics by name.
- Use a plain aggregate, ratio or arithmetic expression for a base metric, with durable conditions in `CASE WHEN`. Use a derived filter for a governed subset; compose two or more reusable metrics rather than copying their calculations or making one-input passthroughs. Define dependencies first. Use explicit measure metadata only when engine-facing identity/behavior requires it.
- Use structured windows for comparisons, rolling, cumulative, rank, distribution or framed calculations. Define the input metric separately and reference it by name in the required `window.base`. Follow the active rules for nested stages. Preserve time axis, fixed levels, denominator/ranking population, partition, ordering, frame, ties and semantic NULLs. Reuse a window only when all these agree.
- Parameterize only bounded business inputs that callers need to vary; keep stable policy in the definition. Read `params` and the capability using it together. Use declared defaults/domains and the node's checks for meaningful bindings. Combine capabilities only as their rules permit.
- Use a level of detail (`lod`) when a value must be computed at a grain other than the query's: a per-entity aggregate to group or filter by, or a total to divide by. A fixed value has its own rows. To narrow them, use its `_src` alias from `get_metric`, including for date conditions. The main query's period and ordinary filters do not narrow those rows. Describe what the value means (a customer's first order over all history), not how to query it; when callers need it over a window other than the query's period, give its base window parameters rather than fixed dates.
- Resolve ambiguous business time with `time_dimension`; use `time_granularity` for stored grain and metric `dataset` for otherwise unbound aggregates such as `COUNT(*)`. Give business metrics descriptions, useful `ai_context.instructions` and a three-level `subject_path`.

## Author advanced metrics without trial models

Every persisted metric has an `expression`. With `upsert_osi_metrics`, omit it (or pass null) for a flattenable `filter` or `compose` derive and the host will generate and validate the SQL. Base metrics, windows, and derives that directly or indirectly read window or LOD semantics still need explicit SQL. Define dependencies first or in the same batch. When an upstream change makes a downstream expression stale, include the affected downstream metrics in the batch and omit their expressions if they can be materialized. Read returned errors and the relevant capability reference rather than creating temporary probe metrics to discover syntax. Follow the node workflow for writing and verifying the model.

- **Base:** `expression` uses declared `dataset.field` columns and aggregates. Metric names are not dataset columns; `MAX(other_metric)` is not a reference to another metric.
- **Flattenable filter or compose:** reference existing metrics by name in the derive declaration. If you supply an explicit `expression`, it must match the expansion, including filters, DISTINCT, arithmetic, zero-denominator and NULL behavior. Put any `NULLIF` or `COALESCE` logic in the derive definition. Omit the whole `expression` to generate it.
- **Window:** put the ranking/frame in `window`, never `OVER(...)` in `expression`. Reference the input metric in `window.base` and use its expression for basic-mode readers. `partition.exclude` lists dimensions that each query must include; it does not remove them from the result grouping.
- **Compose after windows:** `derive.expr` references the window metric names, so ranking/scoring executes after aggregation. Its mandatory SQL is a basic-mode approximation, not a replacement for the window calculation; follow stage-tier rules. Preserve the full business formula in `derive.expr` and query the final derived metric itself.

The following complete model shows the base → composition → ranking → scoring path. Read the active `derive`, `window` and `time` references before adapting it. The example's ratio deliberately uses unguarded division in both representations; choose any required zero/NULL policy consistently, rather than adding a guard to only the SQL. The score's SQL replaces the rank with its basic base value; Dosi executes the referenced rank through `derive`. Query its ranks/scores with `orders.market` and the intended time grain so the ranking population is retained.

```yaml
version: 0.3.0.dev0
name: sales_patterns
datasets:
  - name: orders
    source: analytics.orders
    description: One row per order.
    ai_context: Use orders.month for booking periods. The finest available grain is month.
    fields:
      - name: month
        expression: {sql: month}
        dimension: {is_time: true}
        nonportable_extensions:
          - vendor_name: DATUS
            data: {"v":"<datus_extension_version>","requires":["time"],"time":{"format":"%Y-%m","storage":"string","granularity":"month"}}
      - name: market
        expression: {sql: market}
        ai_context: {synonyms: [Territory], examples: ["market1", "market2"]}
      - name: order_id
        expression: {sql: order_id}
      - name: amount
        expression: {sql: amount}
metrics:
  - name: revenue
    description: Sum of booked order amounts.
    ai_context:
      synonyms: [Sales, Bookings]
      instructions: Group by orders.market for territory comparisons.
      examples: ["Which market had the most sales in January 2024?"]
    expression: {sql: SUM(orders.amount)}
  - name: order_count
    expression: {sql: COUNT(DISTINCT orders.order_id)}
  - name: average_order_value
    expression: {sql: SUM(orders.amount) / COUNT(DISTINCT orders.order_id)}
    nonportable_extensions:
      - vendor_name: DATUS
        data: {"v":"<datus_extension_version>","derive":{"type":"compose","expr":"revenue / order_count"}}
  - name: revenue_rank
    expression: {sql: SUM(orders.amount)}
    nonportable_extensions:
      - vendor_name: DATUS
        data: {"v":"<datus_extension_version>","window":{"base":"revenue","rank":{"function":"rank","order":{"by":"value","direction":"desc"},"partition":{"mode":"query_dimensions_except","exclude":["orders.market"]}}}}
  - name: market_count
    expression: {sql: SUM(orders.amount)}
    nonportable_extensions:
      - vendor_name: DATUS
        data: {"v":"<datus_extension_version>","window":{"base":"revenue","frame":{"function":"count","scope":"partition","partition":{"mode":"query_dimensions_except","exclude":["orders.market"]}}}}
  - name: revenue_score
    expression: {sql: "CASE WHEN SUM(orders.amount) <= 3 THEN 90 WHEN SUM(orders.amount) >= SUM(orders.amount) - 2 THEN 0 ELSE 40 END"}
    nonportable_extensions:
      - vendor_name: DATUS
        data: {"v":"<datus_extension_version>","derive":{"type":"compose","expr":"CASE WHEN revenue_rank <= 3 THEN 90 WHEN revenue_rank >= market_count - 2 THEN 0 ELSE 40 END"}}
```

The score's basic SQL is a mechanical expansion for basic-mode readers: `SUM(orders.amount) >= SUM(orders.amount) - 2` does not encode ranking. Runtime ranking and scoring come from `derive.expr` and its referenced windows.

## Identity and source semantics

- Keep one model per file and stable `snake_case` names. Upserts replace complete same-named objects: read before updating and preserve unrelated properties. Preserve an existing metric's host-managed `uid` verbatim, including a rename; omit it for new metrics or those without one. Never generate or copy a UID, or use `locked_metadata.uid` as its source.
- Preserve aggregate/DISTINCT semantics, complete Boolean logic, CASE constants, NULL versus zero, weighting, denominators and arithmetic/rounding order. Follow UNION branches and ALL/DISTINCT. Keep JOIN ON, WHERE, conditional aggregates, HAVING and post-window filtering at their original stages, including LEFT JOIN retained populations and zero-result cohorts.
- Follow upstream evidence for passthrough calculations and their original grain. Numeric types/samples or missing producer SQL cannot establish a definition. Unknown UDFs/templates and missing dependencies are specific gaps. Reuse a metric only when its definition agrees. Use the node's verification workflow to distinguish compilation, execution and numerical equivalence.

## Minimal physical model

```yaml
version: 0.3.0.dev0
name: sales
datasets:
  - name: orders
    source: analytics.orders
    nonportable_extensions:
      - vendor_name: DATUS
        data: {"v":"<datus_extension_version>","display_name":"Sales orders"}
    fields:
      - name: amount
        display_name: Order amount
        extended_metadata: {default_aggregation: sum}
        expression:
          sql: amount
metrics:
  - name: revenue
    display_name: Order revenue
    description: Sum of order amounts in USD.
    extended_metadata: {desired_direction: higher_is_better}
    ai_context: {synonyms: [Sales], instructions: Report values in USD without currency conversion.}
    expression:
      sql: SUM(orders.amount)
    nonportable_extensions:
      - vendor_name: DATUS
        data: {"v":"<datus_extension_version>","subject_path":["sales","revenue","total"],"unit":"USD"}
```
