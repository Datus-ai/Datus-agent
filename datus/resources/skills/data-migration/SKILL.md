---
name: data-migration
description: "Activate when gen_job moves data between configured datasources. Covers type mapping via adapter Mixin hints, DDL generation, transfer_query_result, and lightweight reconciliation."
tags:
  - data-engineering
  - migration
  - cross-database
  - etl
  - reconciliation
version: "1.1.0"
user_invocable: false
disable_model_invocation: false
allowed_agents:
  - gen_job
---

# Data Migration

Use this skill when `gen_job` moves data between configured datasources. Use `gen-table` for ETL within the same datasource and physical database. `table-validation` is an automatic validator (`kind: validator`) invoked by `ValidationHook.on_end` for schema-contract checks.

This skill covers the full lifecycle: source inspection, target DDL generation (using adapter Mixin hints), data transfer, and post-transfer reconciliation.

## When to use this skill

Activate when you need to:

- Migrate a single table from one database to another
- Rebuild a target table with correct cross-database type mapping
- Transfer data across database engines
- Reconcile source vs target after migration

## Prerequisites

- Both source and target databases must be configured and accessible
- Source database must support pandas query execution
- Target database must support DDL and DML operations

## Core workflow

### Phase 1: Inspect Source

- Use `describe_table(table_name=source_table, datasource=source_datasource, database=source_database)` to get the source schema.
- Use `execute_sql(sql=..., datasource=source_datasource, database=source_database)` for the source row count and a small sample.
- Identify column types, nullable columns, and primary key candidates
- Document the source schema for DDL generation

### Phase 2: Inspect Target

- Before any writes, verify that `source_datasource` and `target_datasource` resolve to the intended physical databases. If either datasource argument cannot select the requested physical database, stop and report the mismatch.
- Check target access and look for the table with `list_tables(datasource=target_datasource, database=target_database)`. An empty table list can be valid.
- If the target table exists, compare it with `describe_table(table_name=target_table, datasource=target_datasource, database=target_database)`.
- Determine whether to create new or replace existing

### Phase 3: Build Target DDL (dialect-neutral)

- Call `get_migration_capabilities(datasource=target_datasource)` to read the target dialect's requirements, type hints, and example DDL.
  - If the result reports `supported == false`, the target adapter has not implemented migration hints. Proceed in pure-LLM mode, relying on your own knowledge of that dialect.
- For OLAP-like targets call `suggest_table_layout(datasource=target_datasource, columns_json=...)` to get distribution, partition, and order-by hints.
- Map source types → target types guided by `type_hints`. When ambiguous, prefer widening over narrowing.
- Draft the CREATE TABLE DDL.
- Call `validate_ddl(datasource=target_datasource, database=target_database, ddl=<draft>)`. Iterate until `errors == []`. Pass `target_table` only with explicit authorization for the dry run, which can execute a real CREATE and DROP.
- Execute authorized DDL with `execute_sql(sql=..., datasource=target_datasource, database=target_database)`.

### Phase 4: Transfer Data

- Use `transfer_query_result(source_sql=..., source_datasource=..., target_table=..., target_datasource=..., mode=...)` to move data.
- For fresh migration use `mode='replace'` (creates the target table if missing; otherwise truncates it first)
- For incremental load use `mode='append'`
- Verify the transfer result (rows_transferred count)

### Phase 5: Reconcile

Cross-database transfer sanity checks are normally driven by the
`transfer-reconciliation` validator skill via ValidationHook at the end
of the agent run — **provided
`agent.validation.skill_validators_enabled` is on** (the default). When
the validator is enabled, focus on correct transfer execution and let the
hook compare tool-reported row counts plus a small target-side sanity
query; if it reports blocking failures they will be injected back into
this conversation so you can fix the transfer and retry.

**When skill validators are disabled**, the hook cannot reconcile for
you. In that case you MUST compare the transfer tool's source/target row
counts and run at least one target-side sanity query before declaring the
transfer done.

### Phase 6: Report

Summarize migration results including:

- Source and target table names
- Rows transferred
- Reconciliation summary with pass/fail status
- Any issues or warnings

## Critical rules

- Specify `datasource` to select the configured connection. Supply `database` when a physical database is specified and the tool supports that parameter.
- Source database is read-only: never execute DDL or write operations against it
- Target database is write-target: all DDL and writes go here
- Reconciliation is mandatory: never skip the row-count and target sanity checks after data transfer
- Report reconciliation results even if some checks fail
- NEVER fall back to a different database if the target is unavailable — STOP and report the error
- Before starting, verify source and target access using the table inspections above.

## Execution checklist

Use this checklist as the in-skill runbook. Keep the default path lightweight;
only run expensive reconciliation when the user or project-specific validator
rules ask for it.

### Pre-transfer

1. Confirm the source table exists and has the expected shape.
2. Document source columns, types, nullability, and the source row count
   reported or needed for the transfer.
3. Identify key columns only when they are needed for layout, deduplication,
   or optional reconciliation.
4. Confirm the target database / schema exists, or create it if the target
   connector supports schema creation and the user asked for it.
5. Verify target connectivity and write permissions before executing DDL.

### DDL generation

1. Map source column types to the target dialect using adapter migration
   capabilities when available.
2. Handle unsupported complex types (for example LIST, STRUCT, MAP, BLOB) by
   either reporting a blocking issue or explicitly excluding / serializing them
   with user approval.
3. For StarRocks or OLAP-style targets, choose a safe key and distribution
   layout (`DUPLICATE KEY`, `DISTRIBUTED BY HASH`, buckets, partitions) using
   `suggest_table_layout` when available.
4. Generate the target `CREATE TABLE` DDL.
5. Validate the DDL, execute it on the target, then verify the target schema.

### Data transfer

1. Execute `transfer_query_result`.
2. Verify the tool-reported `rows_transferred` and any reported source /
   target counts.
3. If the transfer fails partially, report rows written and the exact error;
   do not continue as if the migration succeeded.

### Default reconciliation

1. Compare the transfer tool's source/target row counts when both are
   available.
2. Run one small target-side sanity query only when the validator hook is
   disabled or the transfer result is ambiguous.
3. Treat blocking mismatches as retryable transfer failures and fix them before
   reporting success.

### Optional extended reconciliation

Do not run these by default on large systems. They can be added by
project-level validator skills or used when the user explicitly requests a
deep audit:

- null ratio comparison for nullable columns
- min/max comparison for numeric and date columns
- distinct count comparison for key columns
- duplicate-key checks on the target table
- key-based sample diff
- numeric aggregate comparison such as `SUM` or `AVG`

### Reporting

1. Compile check results with pass/fail status.
2. Flag blocking issues separately from warnings.
3. Output the final migration summary with source, target, rows transferred,
   and reconciliation status.

## Output expectations

At minimum, return:

- source and target database/table names
- rows transferred
- reconciliation summary with pass/fail
- blocking issues that must be addressed
