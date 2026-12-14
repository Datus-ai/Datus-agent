# Dashboard Bootstrap

`dashboard-bootstrap` initializes BI context from external dashboards. It builds
reference SQL, DOSI semantic models and metrics, and optional scoped subagents.
The installed BI plugin provides source access, native interpretation and commands.

Use natural language or `/bootstrap-bi`; the shortcut forwards scope to the same
chat/skill pipeline, without the legacy picker or BI streams:

```text
/bootstrap-bi use Superset profile prod and dashboard 42
```

An unspecified shortcut request defaults to reference SQL and metric context.
Visual dashboard reconstruction requires a host-provided conversion workflow.
If the host lacks one, the agent reports that gap. Reference SQL and metric context
initialization remain available.

## Select outputs and policy

Examples:

```text
Build reference SQL from this dashboard: https://bi.example/views/revenue/overview
Build reference SQL and metrics from the revenue dashboard.
Reuse existing metrics that match the selected dashboard's queries.
Build context from the selected dashboard and save scoped subagents for it.
```

Reference SQL, metrics and optional agent persistence are independent selections.
With `create_missing`, the skill reuses matching definitions and authors only
missing metrics for the selected evidence. An explicit existing-metrics-only
instruction selects `reuse_only`. Editing conflicting business definitions needs
explicit edit scope.

## Source prerequisites

Enable an appropriate BI plugin/profile and configure physical databases as Datus
datasources. Source skills may provide query exports, or verified native asset
bundles with stable chart/dataset IDs, definitions, dependencies and coverage.
The workflow does not require every native chart to expose runtime SQL. Dataset
Custom SQL is not automatically the chart's aggregate query.

Preserve exact native grouping expressions, including calendar date parts versus
year-retaining time buckets. A 12-group month-of-year chart must not silently
become 24 year-month groups. Carry required derived dimensions into metric
authoring and compare grouping keys as well as totals during validation.
Unspecified source units and currencies stay unspecified.

Metric authoring requires strong per-evidence physical connection matching to the
active datasource. A profile can front many sources; no BI-profile-level datasource
mapping or automatic shared-datasource switch is used. Reuse of an independently
complete curated DOSI target uses its actual semantic/datasource binding instead.
Use the effective runtime identity returned by `get_datasource_identity`, including
the selected file path for file databases; configured coordinates alone are only
diagnostic. Unknown effective coordinates block authoring.

## Workflow and on-demand references

The skill records plugin/profile/site, dashboard/chart scope, selected outputs,
metric policy, source identity evidence or pending inspection, exclusions and
optional subagent intent in a Generation Manifest. The agent stops after the
manifest and waits for confirmation unless the user has confirmed the scope or
explicitly asked to run automatically. Plan-only, preview-first and
ask-before-writing instructions take precedence. System tool permissions still apply.

For context requests that include a dashboard URL, plugin references resolve it
to a verified native ID, matching the configured origin/site without exposing
secrets. Use the main agent’s
`ask_user` only when read-only discovery leaves a material choice unresolved, such
as ambiguous connections, conflicting business meaning, changed semantics or an
unclear edit scope for an existing definition. Child tasks return blockers to the
main agent. A unique URL match or faithfully authorable missing metric needs no
additional clarification.

The packaged skill loads only relevant supporting documents:

- `references/source-contract.md`: query exports/native bundles, identity matching,
  checksum verification, provenance and coverage.
- `references/context.md`: selected reference indexing and semantic/metric authoring.
- `references/subagents.md`: optional persistence of the legacy scoped agent pair.
- `references/validation.md`: separate phase/chart evidence, completion and retries.

Plugin skills provide native syntax, commands and limitations; vendor guides are
not copied into the common skill. Use CLI, prompts and skills from one plugin
release. An observed release/location mismatch stops source consumption.

After confirmed source export/inspection, `gen_sql_summary` owns reference indexing
and `semantic_modeling` owns DOSI datasets, relationships and metrics. Reference
indexing can proceed independently. After metric validation and reconciliation,
verify the exact metric identities and active model revision.

The main agent passes verified source IDs, the source checksum and the resolved
datasource to each context-building task. `gen_sql_summary` receives the original
question and complete retrieved SQL. `semantic_modeling` receives the selected SQL
or native semantic evidence and the business rules for the selected model and metrics.
The main agent provides relevant skill and reference locations. Each child loads
the required skills before reading the supporting references.

A verified no-semantic-change result requires no authoring/reconciliation evidence. A successful
host-generated modeling result with exact files certifies its mandatory validation
and KB sync when separate evidence fields are absent; numerical checks and
rediscovery still apply.

## Optional dashboard subagents

Context bootstrap can persist an optional pair when `create-subagent` is available.
The pair consists of `<platform>_<dashboard>` (`gen_sql`) and its `_attribution`
node (`gen_visual_report`).
Both use successful active-datasource artifacts and exact post-sync metric and
reference-SQL subject references. Pair ownership includes both source dashboard
and datasource partition. Include only that dashboard's selected/confirmed metrics
and required dependencies, retaining verified reused metrics even without newly
authored files; do not overwrite another partition or degrade selected metrics to
SQL-only scope. The generic creation skill preserves unrelated
configuration and verifies writes. In immutable API deployments this phase is
skipped. Completed context stays usable if agent creation fails.

## Completion and limitations

Report source coverage, reference index resolution, model and metric results, and
optional agents. Preserve partial or blocked outcomes and retry only the smallest
affected set.

- Retrieved, derived and target SQL keep distinct provenance. Identical SQL is
  deduplicated downstream only with matching physical source, dialect and execution
  context, preserving all original references and immutable source snapshots.
- A saved reference YAML is only `written` until its exact subject/search reference
  resolves; do not presume an unexplained indexing delay.
- Unsupported native semantics and missing required upstream processing block
  dependent charts; generated SELECT models do not deploy or execute ETL.
- Report changes to calculations, grain, filters and security. Verify numerical
  equivalence by comparing source and metric results under matching conditions.
