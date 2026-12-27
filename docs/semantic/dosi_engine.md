# Dosi Semantic Engine

!!! info "Dosi semantic layer"
    This page covers how Datus integrates [Dosi](https://dosi.datus.ai/), its semantic layer. For the engine itself (semantics contract, query, attribution, lineage, CLI, REST, MCP), see the [Dosi documentation](https://dosi.datus.ai/); new to it? Start with [What is OSI and why Dosi](https://dosi.datus.ai/concepts/what-is-osi/).

Datus Agent includes the `dosi-engine` Python binding as a locked dependency. Agent's semantic tools call the native engine through a small runtime in `datus/tools/semantic_tools/dosi/`.

## Install

From a Datus-agent checkout:

```bash
uv sync --locked
```

The lockfile pins the engine version used by Agent and CI. Use the locked environment for development and deployment.

## Configure

```yaml
agent:
  services:
    datasources:
      warehouse:
        type: duckdb
        uri: /absolute/path/to/warehouse.db
```

Dosi is built in and needs no engine selection. Agent discovers OSI YAML or JSON files recursively under `subject/semantic_models/<datasource>/`, excluding per-metric fragments. Use `semantic_model_path` to select a specific file for a request. Old `agent.services.semantic_layer` and project `semantic` settings are ignored with a warning.

Apache Ossie ontologies live in the flat, project-wide `subject/ontology/` directory, with the mapping documents that bind each one to semantic model files. A mapping names its model by a relative `semantic_model_ref.iri`, so one ontology can map onto models of several datasources; a datasource loads the mappings whose model is in its own directory. Only the [`ontology_analyst`](../subagent/ontology_analyst.md) subagent loads them, unless a datasource has no model file and its only models are inline in mapping documents.

## Agent features

Agents and MCP clients of Datus get Dosi's own tools: listing and reading models, metrics, datasets, and concepts, querying metrics and records, compiling, validating, and attribution. Datus passes their names, parameters, descriptions, and answers on unchanged, so what an agent is told always matches the installed engine. Datus decides which agent gets which tools, limits them to the data sources and metrics it is granted, and runs the SQL through the configured connection and SQL policies.

The instructions on using the tools come with the engine too, as [skills](../skills/introduction.md#dosi-skills). `semantic_modeling` follows the engine's modeling skill and validates with the engine.

Explorer reads, writes, and deletes metric nodes in OSI YAML files, then synchronizes the affected Knowledge Base entries. The external Dosi CLI, REST server, and MCP server are outside Agent's integration.

Each model file has its own engine instance. The runtime refreshes it after the model file changes. Dosi handles SQL dialects and query planning; Agent supplies the active datasource connection and keeps subject paths in its Knowledge Base.

## Dashboard Metric Queries

IDE previews compile saved metric queries against the project's current Semantic Model. Editing a metric or upgrading its file format does not require regenerating the dashboard query.

Published dashboards compile against the model snapshot saved with the artifact. Project model edits do not change their calculation definitions. Dosi can upgrade a frozen model's file format in the temporary execution directory without invalidating the query.
