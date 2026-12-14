# Completion and Retry Evidence

Read before reporting completion or checking an earlier bootstrap run. Inspect
actual source/artifact/model/index evidence instead of trusting an earlier answer.

| Phase | Required evidence | Insufficient evidence |
| --- | --- | --- |
| Source | Verified selected snapshot/files, checksums, dependencies, coverage and native support | HTTP success, export exit code, another asset's SQL, or a directory's existence |
| Reference SQL | Owning builtin result, saved summary and exact subject/search resolution | YAML exists; presume an index delay |
| Metrics | Discovered identities/model binding, semantic validation, reconciliation and actual relevant result checks | Metric names in prose, YAML alone, compile-only checks |
| Source equivalence | Source and metric results compared for the same filters, grain, time bounds, units and security context | Matching names, target-only totals, or inferred source SQL |
| Optional subagents | Verified config entries with exact post-sync subject references | Bare names/subtrees, datasource-only scope or an attempted config write |

Maintain separate per-phase and per-chart outcomes: completed, partial, blocked,
failed, pending, not requested or unverified, with concrete tool/file evidence.
Retain original source statuses/codes even when a documented existing-target
resolution permits a chart to proceed. Never rewrite coverage to make it green.
A source without Prep/ETL nodes does not need a fabricated processing plan:
record `not applicable`; a required but unbuilt model remains blocked.

For each selected chart report its stable source identity, the resolved reference
SQL or metric identities where applicable, semantic differences, checks and
remaining blockers. Make changes to calculations, grain, filters, windows or
row security explicit.

For target checks, compare relevant KPI/breakdown/time totals on identical parameter
values where mathematically comparable; do not sum distinct counts, ratios or
snapshots as if they were additive. Follow metric-specific tolerances. If only
synthetic/local data was checked, label it separately from warehouse/source evidence.

Check grouping keys and cardinality as well as totals against the independently
pinned native intent. For example, two years of data grouped by month-of-year
can produce 12 groups, while year-month buckets produce 24; equal grand totals
do not make those charts equivalent. A target metric versus SQL written from
the same changed assumption is only a target check. Audit declared/unknown units
too: an unspecified source currency cannot become USD merely because an example
or a newly authored metric says USD. Return these mismatches to the main agent
for correction through `semantic_modeling` before marking affected metrics complete.

The final report states selected outputs, source bundle/checksum, reference index
status, model/metric results, optional subagents and the smallest retry set. Mark
the requested context as complete only when every required item is verified.
Report successful independent phases without forcing a retry of them. A retry
reuses verified unchanged source and completed artifacts, checks model revisions
and scope, and targets only failed/pending items.
