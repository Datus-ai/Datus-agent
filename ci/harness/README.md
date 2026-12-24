# Core product acceptance

| Tests | Execution | Boundary and assertions |
| --- | --- | --- |
| `tests/integration/agent/test_core_acceptance.py` | Code PRs | Production model adapter, Agents SDK, node loop, tools, SQLite and filesystem. Only remote model responses are scripted over HTTP. Covers chat, metadata discovery, SQL results, joins, follow-up context, tool error recovery, memory across sessions, init knowledge reuse, read-only enforcement, bounded tool results, plan confirmation and a queryable table product with its validator. |
| `tests/integration/api/test_chat_acceptance.py` | Affected code PRs; Nightly core acceptance | Real FastAPI routes, task manager, chat service and model transport. Covers SQL, follow-up, history, user isolation, stop/reuse, terminal cleanup, replay expiry, project eviction and cancelled native SQL workers. |
| `test_real_tool_concurrent_cold_connection_and_owner_eviction` in `test_func_tools_db.py` | Affected code PRs | Fully initialized database tools, real SQLite/DuckDB connections and concurrent queries. Checks one cold construction, bounded owner eviction, reopening and independent borrowers. No model calls. |
| `tests/integration/storage/test_fastembed_lancedb_smoke.py` | Existing main Nightly group | Real FastEmbed/ONNX inference and LanceDB. Fresh-process concurrent loading and repeated wrapper lifetimes check one native session and emit RSS observations. No remote LLM calls; model assets must be available. |
| `test_dosi_authoring_validates_reconciles_and_queries_without_llm` in `test_semantic_modeling_agentic.py` | Code PRs; existing dedicated Nightly group | Real Dosi authoring, validation, reconciliation and metric execution. No external model required. |
| Capacity, image round-trip and native observability model contracts | Affected model / shared-runtime PRs | Real initialized adapters and SDK paths with external IO replaced. Includes nested JSON tool schemas and native model calls. |
| Remaining affected unit tests | PR diff | Exact-file / longest-prefix unit owners retain explicit consumers, including harness-marked unit tests. Shared model adapters include observability and node consumers. |
| `tests/integration/agent/test_core_live.py` | Scheduled Nightly; explicit branch evaluation | Real LLM answers independent business questions: total 350 and East-region total 150. Checks SQL tool results and answers through Chat, then runs GenSQL and independently executes its generated query. Credentials missing means failure. |
| Existing node-specific real-model suites | Scheduled Nightly and affected branch evaluation | The live plan expands for nodes, models, configuration, prompts, skills, tools, storage, context, API and CLI changes. Semantic modeling, Superset and Airflow retain dedicated service setup. All nightly live model calls use the configured DeepSeek model, including init and capacity. The runner prerequisites are listed below. |

`tests/helpers/product_acceptance.py` owns a small independent business dataset:
three orders total 350, East customers contribute 150 and West customers 200.
Assertions check rows, files and persisted state, rather than exact answer wording
or exact generated SQL. Scripted acceptance verifies runtime wiring and effects;
the real-model questions additionally assess tool selection and reasoning.

Resource regressions for #1639–#1641 reuse these fixtures and execution groups.
The HTTP cases drive real model adapters and tools using scripted local HTTP
responses, including an actual provider error, stop and client disconnect. They
check immediate connection returns, resume before a one-second test TTL, automatic
expiry without another request, persisted history and repeated concurrent turns.
Native SQL cancellation blocks inside SQLite itself to prove eviction waits for
the worker. Project eviction verifies the original native handles are closed and
that the next request rebuilds a working service. Object collection of successful
nodes is checked after tracing drains. Error/cancel
tracebacks can temporarily survive in the HTTP client's cancelled timeout
handles, so those cases assert returned borrows and detached tool connections
without depending on asyncio timer-heap GC. Resource closure is checked before
waiting for TTL.

Review regressions also hold real SQLite metadata execution across catalogue
timeouts, table-detail/batch cancellation and project eviction. Active SSE cases
cover service shutdown, cache shutdown and refreshed configuration generations.
Unit cases check replay completion order, cancelled creation waiters, creator
draining, retired-generation request protection and rejected post-close borrows.
Concurrency unit tests rendezvous constructors with their real Future waiters
instead of relying on sleeps. The expiry fixture observes actual timer callbacks
and never performs the purge itself.

Catalogue deadline cases require a timeout response while native SQLite remains
blocked, then verify that a worker-owned service borrow prevents early disposal.
Artifact-save cancellation cases invoke real function tools and SQL/metric save
paths; under connection pressure, tool cleanup must wait for the save before the
native connection can be evicted. Follow-up cases receive the previous `end`
while cleanup is held, then verify next-turn admission and cancellation isolation.
Device-isolation tests explicitly set CPU/CUDA inputs and cover a CUDA default.
Faulted teardown checks release their leases in `finally` before executor join.

The native embedding cases prefetch assets before measurement, then use three
rounds of eight concurrent inferences in a fresh interpreter. Construction count,
wrapper collection and live native-model count are hard assertions. RSS is
reported as evidence without a platform-dependent memory threshold. These cases
retain their existing `nightly` mark and are excluded from PR selection; the
deterministic HTTP and database cases are selected through the existing map.

## Adding coverage groups

The root `coverage-map.yml` holds global metadata and documentation exclusions.
Add a regular `.yml` or `.yaml` file directly under [coverage-groups](coverage-groups/).
Use lowercase letters, digits, hyphens and underscores, starting with a letter or digit.
CI assembles files in filename order. No index, generated file or workflow edit is needed.
The numbers on existing files preserve list order during migration. New filenames need no number.

Each file can contribute any combination of these sections.

| Section | Contents | Example |
| --- | --- | --- |
| `flow_groups` | New named groups with their flows and evidence | [Onboarding](coverage-groups/flow-01-onboarding.yml) |
| `execution.core_nodeids` | Mandatory pytest IDs | [Core](coverage-groups/core.yml) |
| `execution.unit_rules` | Source ownership and unit test targets | [Agent](coverage-groups/unit-03-agent.yml) |
| `execution.integration_rules` | Deterministic integration targets | [API](coverage-groups/integration-03-api.yml) |
| `execution.impact_rules` | Product, service and Nightly requirements | [Runtime](coverage-groups/impact-03-runtime.yml) |
| `unit_targets` | Additional tests for existing unit rule IDs | See below |

For example, to register a new test against two existing owners, commit the test
and add `coverage-groups/process-capture.yml` with the following content.

```yaml
unit_targets:
  tests/unit_tests/ci/test_process_capture.py:
    - datus-observability
    - datus-tools-func_tool
```

The loader resolves these references after reading all files and includes a target
only once per owner. The existing longest-path match still selects the unit owner.
Define each group name, flow ID and core node ID once. Rule IDs must be unique
within their rule type. An unknown owner, repeated YAML key, duplicate ID or
invalid file fails validation.

New flows still need a matching new integration or E2E case. PR admission reads
each revision from Git, including older single-file bases. See the [PR evidence guide](../acceptance-gate.md#how-to-show-coverage-in-a-pr)
for operation bindings, case IDs and exemption scope. Run the following check from the repository root before pushing.

```sh
uv run --no-project --with pyyaml python ci/harness/validate_coverage_map.py --strict
```

## Selection and evidence

The assembled coverage map contains mandatory `execution.core_nodeids`, unit ownership
rules and additive product impact rules. The 19 exact core nodeids run for runtime changes and changes to test selection,
execution or shared fixtures. Ordinary CI/workflow changes and test-only changes
select their owners without adding the runtime core. Core and affected tests execute in one pytest session with file-level
xdist distribution; whole-file selections subsume their core nodeids to prevent
duplicate execution. Recollecting the previous 71-file fixed list on this tree
selects 1,069 cases; the fixed requirement is now the 19 core cases, with the
remaining deterministic contracts selected by impact.
For each changed source file, `execution.unit_rules` selects the exact file or
longest matching directory prefix, including the consumers listed by that owner.
Node factories, inherited hooks and shared session/result behavior retain the
node package and its cross-package consumers. Audited leaf owners cover model helpers,
feedback, visual renderers, prompt compaction, retry, semantic authoring/runtime,
artifact tools, BI bootstrap and lineage. Each exact-file rule retains its static
consumers and reviewed caller family; subagent dispatch and SQL read context keep
their broad boundaries. Shared startup, configuration and
payload owners retain full unit coverage. Localized MCP, logging and SSL owners
keep their explicit, audited consumers. Shared model adapters still include
observability and node consumers. Unknown
runtime modules retain the full unit fallback, and full-suite rules document why
they are needed. Rule validation rejects stale targets and ambiguous source paths.

The 2026-11-11 static-consumer audit adds 35 exact source owners (25 rule
entries after coalescing identical target families). Replaying the same 60-commit
sample against the audited 625-file unit inventory reduces file selections from
27,295 to 25,613 (6.2%); 9 commits improve and none expand. These are selection
counts, not an estimate of elapsed CI time.

| Changed source | Previous unit files | Selected unit files |
| --- | ---: | ---: |
| `models/accepted_turn.py` | 431 | 1 |
| `models/text_completion.py` | 431 | 43 |
| `models/litellm_model.py` | 431 | 212 |
| `tools/func_tool/semantic_tools.py` | 553 | 132 |
| `tools/func_tool/dashboard_artifact_tools.py` | 553 | 29 |
| `utils/sql_lineage.py` | 585 | 11 |
| `configuration/agent_config.py` | 625 | 625 |

The 2026-11-14 leaf audit adds `bulk_query_tools.py` (34 unit files instead of
559) and `query_spool.py` (64 instead of 488), measured on main `6cba1e2d`.
These retain DBFuncTool inheritance callers, BaseFuncTool cancellation/concurrency
callers for spooling, configuration validation and capability contracts. The CLI
and database integration contracts still run for spooling changes.

Replaying historical changed paths with both selectors on the same `6cba1e2d`
source tree gives the following file selections (not elapsed-time estimates):

| PR | Previous unit files | Selected unit files | Core cases | Integration groups |
| --- | ---: | ---: | --- | --- |
| #1635 workflow triggers | 35 | 1 | 16 → 0 | none |
| #1634 export limits | 560 | 64 | 16 → 16 | CLI, database retained |
| #1638 dependency upgrade | 630 | 630 | 16 → 16 | all six retained |

Strict map validation and its CI regression test audit every Python module under
`datus/` against every `tests/unit_tests/**/test_*.py` consumer. The audit parses
imports (including function-local imports), package re-exports and literal dynamic
import or mock paths without importing application code. An omitted consumer or
unowned module fails CI with its source path, owner and test file. Conditional
re-exports retain every visible origin. This is a conservative reference check,
not proof of runtime coverage: computed imports, dependency injection and factory
dispatch still require the wider ownership boundaries above. Adding a narrow
rule requires retaining both the visible consumers and those shared contracts.

Changed unit tests select themselves; conftest, helper modules and fixture assets
select their enclosing test package. Shared test configuration and datasets select
the full unit suite. Parent directories subsume child targets without restricting
pytest collection. PR selection enumerates both sides of renames. Product planning
uses the same ownership map without widening leaf unit selections.

`execution.impact_rules` independently unions live targets and provisioned nightly
groups. Narrowing unit ownership does not remove those product requirements.
The PR artifact includes `ci/unit-test-plan.json` with each changed path's owner,
targets and fallback decision, JUnit timings, and execution reports containing
suite wall time. CI logs also report the 30 slowest test phases. Full unit tests
continue to run in Nightly.

PR and Nightly execution use `ci.pytest_gate_plugin`, which records selected nodeids and
actual execution outcomes, including xdist reports. `ci/gate-coverage.json`
fails the gate for missing reports or missing, skipped, xfailed, failed or
unexecuted core cases. A test merely existing in the repository is insufficient.
Flow claims marked `partial` retain references outside the fixed gate and are
not claims of complete execution. Full claims are checked against runtime evidence.

The normal PR job publishes `ci/product-test-plan.json`; it does **not** execute
credentialed models. To evaluate an authorized branch using the existing trusted
Nightly environment after these workflow changes are available:

```sh
gh workflow run run-nightly.yml --ref main \
  -f datus_agent_ref=feature-branch \
  -f product_test_base_ref=main
```

The comparison selects product targets and required service groups. In this mode
the derived group filter takes precedence over `nightly_group_filter`;
selected tests cannot silently skip. Full Nightly runs DeepSeek init and capacity in a dedicated group.
The base fetch restores shallow history before computing the merge-base diff.
Each executed pytest group writes a report under a fresh
`ci/product-execution.*` directory. The final verification checks every planned
file/nodeid against successful test outcomes across product and dedicated groups;
deselected or unexecuted targets fail even when other product tests pass.
Reports and `ci/product-execution-coverage.json` are uploaded with Nightly artifacts.
Without a group filter or `product_test_base_ref`, Nightly runs its core acceptance,
live SQL, PostgreSQL storage, SQL policy, semantic modeling and Superset suites
alongside the broader adapter, provider, UI and product suites. Real LLMs are not required
in merge-group runs.

## Full nightly E2E requirements

For each flow gated by nightly, `coverage.nightly.required_e2e` in the owning [flow file](coverage-groups/) names the individual pytest cases (including each required parameter). The full daily run checks the execution manifest after all groups finish. Every required case must be collected, executed and passed in a completed blocking suite. The trace summary must contain a real Langfuse observation for a passing required case. Targeted branch and group runs verify their selected scope separately.

Declare `layers.nightly.langfuse_sources` even if flows are renamed or reorganized. Each source must be a required Nightly E2E case. Include cases from at least two different test modules so trace collection can retry independent sources. The managed runner passes the root `coverage-map.yml` to the collector with `--coverage-map`. Only passing attempts of the configured cases retry empty observation reads. Omit that option for standard-library replay without source-specific retries.

### Trace attribution and process evaluation

`ci/pytest_trace_reference_plugin.py` binds one capture container to each pytest attempt before setup. Child asyncio tasks and `to_thread` workers inherit it, so trace references created there belong to the attempt that started them. The container is closed when the call report is made and ignores late writes. References are de-duplicated by trace ID. Each trace row has three separate states:

- `trace_expected`: the suite expects traces and this attempt made at least one model call.
- `trace_reference_captured`: a valid trace ID was recorded.
- `trace_observed`: Langfuse returned observations for that trace.

Rows from pytest-rerunfailures retries are kept per `attempt`, so `case_count` counts trace records and `unique_case_count` counts distinct cases. Token totals still count each trace ID once.

The Feishu headline, GitHub summary and `nightly-case-report.md` use two different denominators from `nightly-trace-summary.jsonl`:

- **Trace coverage** counts distinct `(suite, nodeid)` cases with a captured ID on at least one expected attempt, divided by all cases with an expected attempt. **Missing cases** is the difference. Retries and multiple IDs do not inflate case counts.
- **Langfuse success** counts distinct IDs with at least one backend observation, divided by all captured IDs, including optional traces. An empty fetch is not a success. This does not measure test outcomes or token availability.

The Markdown reports break these metrics down by group. A zero denominator shows `N/A`, absent trace data shows `Unavailable`, and skipped malformed records mark the headline `partial`. These metrics are diagnostic only.

Process evaluation runs only in Nightly or when explicitly enabled. It never fails a run and makes no extra model calls: every capture error is reported once as a warning and skipped, and an unsafe `NIGHTLY_PROCESS_EVIDENCE_DIR` disables process evidence instead of stopping the run. Cases matching `DATUS_NIGHTLY_PROCESS_SCOPE` are evaluated. The default scope covers every case in `tests/integration/agent/test_core_live.py` and the Superset bootstrap suite (`tests/integration/plugins/test_dashboard_bootstrap_plugin.py`), matched by nodeid prefix. The runner creates a fresh `run.XXXXXXXX` directory under `NIGHTLY_PROCESS_EVIDENCE_DIR` (default `nightly-process-evidence/`). It leaves existing files untouched and collects and uploads only this run’s evidence. For each attempt, the plugin atomically replaces one JSON file in the run directory. The file key combines the run, suite, nodeid, worker and attempt. A limited number of checkpoints keep partial evidence when a thread timeout stops the run. `ci/collect_nightly_process_evaluation.py` runs before temporary directories are removed. It writes:

- `nightly-process-evaluation.jsonl`: one row per attempt.
- `nightly-process-evaluation-summary.json`: an additive summary. Merge earlier summaries with `--history-summary` to build a multi-day view.

`ci/nightly_process_judge.py` is a pure rule engine. It reports capture completeness (`complete`, `partial` or `not_applicable`) and findings:

- `confirmed_ineffective_retry` requires all of the following. The same node run, target and conservatively normalized inline read-only SQL produce the same deterministic error category. The repeat comes from a later model decision batch, whose request contained the earlier tool result. No tool that can change state ran between them.
- `repeated_error_candidate` covers repeats after the SQL changed, or when batch, feedback or state evidence is missing.
- `insufficient_evidence` covers unpaired or missing end events, unknown status, truncation, unfinished attempts and other tools that may have changed state.

Calls from one model reply are exempt even when an adapter runs them one after another. Timeouts, rate limits and connection errors are also exempt. Cases without an agentic node run are `not_applicable`. Raw SQL, arguments and error text are compared only in memory. Files store only step numbers, tool names, statuses, fixed error categories and ordinal input or target references.

### Accounts and runner services

Supply runtime credentials through the runner's protected nightly environment. Use CI-owned fixtures and tenants for these tests.

| Surface | Required setup |
| --- | --- |
| Agent, dashboard, init and capacity | Set GitHub Actions secret `CI_DEEPSEEK_API_KEY` and repository variable `CI_DEEPSEEK_MODEL_NAME`. The configured model must support tool calls and long input. The runner also needs the existing embedding models and benchmark fixtures. Core SQL and CLI benchmark tests use isolated local data. |
| Nightly report | The workflow sends its final result to Feishu using the organization secret `FEISHU_NOTIFY_CI_URL`. |
| Manual IM conversations | With dedicated bot and user credentials, run `DATUS_RUN_LIVE_IM=1 pytest tests/integration/gateway/test_live_channels.py` for Slack and Feishu direct and group conversations. |
| Managed BI, scheduler, storage and HANA | Existing sibling source checkouts and private policy-release token, Docker Compose and capacity for the databases, HANA Express, Superset, Grafana and Airflow. The Superset bootstrap fixture requires PostgreSQL on the Compose bridge to be reachable by the host and Superset. |
| Image tool | Local filesystem and SQLite session storage. The nightly image test covers real image decoding and session resume. Visual inference and non-DeepSeek hosted search are outside nightly scope. |
| Tracing | Langfuse public/secret keys with observation readback. GitHub secret `BRAINTRUST_API_KEY` with access to the CI project (`BRAINTRUST_PROJECT_NAME` repository variable, default `datus-nightly-ci`), and Docker for the pinned generic OTLP collector. A runner-owned collector may be selected with `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` and optional `OTEL_EXPORTER_OTLP_TRACES_HEADERS`. |
| Platform documentation | GitHub read token and network access to the documented GitHub and website fixtures. |

## PR routing and merge queue

The integration files under [coverage-groups](coverage-groups/) define `execution.integration_rules` for deterministic API, CLI,
storage, database, semantic and MCP targets and their source/consumer paths.
`ci/harness/pr_test_plan.py` selects these groups by changed paths. Shared model/config/schema
boundaries select all groups. Selecting the full unit suite alone does not select
integration groups; each integration group has its own source/consumer ownership. Changed integration tests select themselves; helper
changes retain the registered deterministic integration groups. Dashboard/metric
artifact readers select native Dosi contracts, MCP execution helpers select the
HTTP MCP contract, and search helpers select document-storage contracts.
Strict map validation audits their literal imports, package re-exports and mock
references with the same static scanner as the unit-owner audit. Factories and
other indirect callers retain explicit source-family rules. Missing registered
targets or source paths fail both validation and PR planning; only deleted,
unregistered diff tests are filtered out.

The profile step derives `needs_excel` from the actual selected pytest targets,
using the same fetched base ref as the runner. Excel extension installation runs
only when the spreadsheet integration file is selected.

Unit tests keep all harness marks;
integration tests require acceptance/component/llm_harness. Nightly and quarantine
marks remain excluded, except the explicit local Dosi contracts registered in
`nightly_pr_contracts()` (legacy dual marks retained for scheduled P0). Every mandatory core case must actually pass: a skip,
xfail, crash, missing collection or missing execution fails PR CI. Diff coverage
requires 80% for changed application Python lines. Changed executable application
files absent from the coverage XML fail this check instead of disappearing from
diff-cover's denominator. CI, test-only, docs and dependency-only changes report
application coverage as **N/A**; pytest failures still fail the required check.
Explicit required files/nodeids must pass, including in scoped CI/test-only plans.
Scheduled-only, quarantined and unclassified integration cases keep their PR
exclusion; execution reports record the reason even when no PR-eligible cases
remain. Such exclusions cannot satisfy an explicit mandatory core nodeid.
Package selections permit their existing optional skips but must execute passing
tests, and still reject failed or unexecuted cases.

`ci/harness/gate_profile.py` routes ordinary documentation, image assets,
README translations and MkDocs navigation by changed paths. Pure docs skip the
Agent environment and runtime tests; Deploy Docs already builds both locales
strictly on PRs. Coverage-map documentation registrations retain CI tests.
Pure project-version metadata is recognized by semantic comparisons: only
`project.version`, the editable `datus-agent` lock entry's own version and
requirements comments/whitespace may differ. Third-party versions, sources,
hashes or any other configuration changes keep broad dependency regression.
Version-only changes retain release-readiness and locked-metadata validation.
Unknown runtime modules retain the full unit fallback and core journeys.
Ordinary CI leaves select their exact CI tests; unknown CI leaves retain the CI
package. Selector/runner/shared-fixture changes retain CI regression and the
runtime core. The selection artifact records owners, targets, integration groups
and broadening reasons. Classification uses paths and contents regardless of
the PR title. PR validation always publishes the stable
`format-check / format-check` and `run-coverage / coverage` contexts, including on
title/body edits and base-branch changes. Metadata-only edits first run a
read-only evidence check. Successful reuse skips dependency installation and
Ruff/pytest. The verifier requires the same head SHA, PR number, base
branch and base commit SHA. It selects the latest real Code Quality validation
run and accepts only the matching job's successful outcome. Pending results
are awaited; failed, cancelled or skipped validation cannot become green. The evidence wait
is bounded to the existing one-hour test-command budget. Code pushes and
base-branch changes always run real validation. Test selection, diff coverage
and the product-test plan all use the base commit SHA recorded in that run,
rather than a moving branch tip. If no real validation exists for that head and
base, such as after the base advances, the metadata run performs fresh
validation. Later edits can reuse that actual validation, but evidence-only
copies never become sources. Missing or invalid base SHAs and API errors fail closed.
Metadata-only events never cancel that validation.
Test Audit runs on PR events only; merge groups do not launch an audit job.
Merge-queue quality contexts live in `merge-queue.yml`, which does not handle PR
events. They run only on `merge_group`; manual dispatches use distinct, non-required
job names so skipped jobs cannot compete with the real PR check contexts.

Merge Queue checks the generated tool catalog and the assembled coverage map
on the merged tree. The consistency job needs only PyYAML and records both
results in `ci/merge-queue-results.json`. A separate E2E admission job validates
operation bindings and recomputes the plan on the merged tree. For squash
merges, an isolated job reads the verifier from the queue base. It checks
the live queue ref against the event commit and verifies the entry's base
and PR revision before returning a pinned SHA. Only that job has Actions
read access within E2E admission. The selector fetches the exact SHA and
recovers its trailers only if the merge reproduces the queue tree. If the
base lacks the verifier or recovery fails, the selector validates the queue
commits' own trailers using the usual per-file rules. A squash that drops
the only valid declaration may still require a new case or a corrected trailer.

Local cases may reuse a
successful PR execution with the same PR head, base commit, merged tree and
plan digest. Admission checks the latest matching workflow run, execution
step and unexpired plan artifact for that attempt. If evidence is missing,
the queue runs the selected local cases. Both jobs must pass for the
required `Merge Queue Gate` check to succeed. Native packages, real services and model quality remain owned by
Nightly, dedicated acceptance and release validation. PR plan artifacts expire after three days. Queue failures remain visible through GitHub checks and run artifacts;
automatic PR failure comments and Feishu notifications are no longer sent.

## SQL policy host acceptance

Code changes affecting plugin installation, policy execution, datasource reads,
Dosi, or shared integration fixtures select `SQL Policy Plugin Tests`.
The product plan includes this deterministic group even without live-model targets.
SQL policy integration runs once in the normal Nightly SQL policy group. The required
`Merge Queue Gate` checks merged-tree consistency; SQL policy and BI host
acceptance are not merge-queue dependencies. Documentation builds remain in Deploy Docs.

Nightly downloads the latest published stable `datus-sql-policies` GitHub Release
by default. The optional `policy_release` workflow input selects an explicit stable
tag for reproduction. One Release response selects the asset IDs for the entire
run; the wheel, platform build manifest and checksums all come from that response.
The helper verifies the runner's Python/platform tags, asset digests, SHA256SUMS,
release/source identity and that the manifest declares a valid Dosi host requirement.
A version mismatch emits a warning and allows preparation to continue.
`SQL Policy Plugin Tests` checks compatibility by executing protected queries with
the installed Dosi version.
Drafts, prereleases, incompatible/missing assets and failed checks stop preparation;
there is no source-build fallback.

The wheel is installed through the real managed-plugin CLI into an isolated HOME,
not the global Agent environment. The existing contract checks SQL row filtering,
Dosi metrics, denied and unrestricted contexts, HTTP Chat enforcement, and native
payload equality with the downloaded wheel. The nightly group also starts the checkout's
HTTP server and calls DeepSeek using the GitHub secret `CI_DEEPSEEK_API_KEY` and
the variable `CI_DEEPSEEK_MODEL_NAME`. The model must submit unfiltered SQL, receive
only the scoped row, and report its freshly seeded amount in the final chat reply.
The fixture accepts `DATUS_SQL_POLICY_WHEEL` without requiring a private source checkout.
Agent uses its normal test environment,
and Dosi stays on its published dependency. Nightly performs no Policy/Dosi Rust
builds; Policy's own build/release workflows own those checks.

`sql-policy-release.json` evidence records the resolved tag, release/asset IDs,
source/API revisions, Agent commit, declared Dosi requirement, installed Dosi version
and wheel hash. It is included in `nightly-manifest.json` and uploaded with the test
results. Payloads and credentials are not uploaded. A fresh per-run directory holds
downloaded assets and is removed after evidence upload; credentials are scoped to
the download step.
The final notification requires both successful Release preparation and tests.

The local `ci/sql_policy_gate.py` source-build diagnostic tool remains available;
its reusable GitHub Actions workflow has been removed. Nightly does not invoke it.

Local reproduction in the locked Agent environment:

```sh
policy_work="$(mktemp -d)"
uv run python ci/sql_policy_release.py --release v0.5.3 --work "$policy_work"
DATUS_SQL_POLICY_WHEEL="$(find "$policy_work" -name '*.whl')" \
  uv run pytest tests/integration/plugins/test_sql_policy_plugin.py
```

## Nightly product contracts

`ci/run-nightly-tests.sh` directly selects core acceptance, three real-model SQL
questions, PostgreSQL reconcile and feedback CRUD, SQL-policy enforcement through
HTTP, real-model semantic authoring, managed Superset export and real-model dashboard
creation. These ordinary Nightly groups retain isolated Agent homes, strict skip
checks, and the required PostgreSQL/pgvector or Superset service preparation.
The broader collectors exclude dedicated service tests to avoid duplicate runs.
Unknown filters that select no test groups fail before execution.

Targeted product plans keep exact required cases in the existing coverage map's
impact rules. Their execution reports must show successful outcomes for every
required case, including cases owned by dedicated service groups.

PR and merge queue explicitly select `DATUS_TEST_STORAGE_BACKENDS=sqlite+lance`;
installed external adapter entry points cannot add service-backed unit tests to
these gates. Feedback CRUD always has a local SQLite acceptance case. The same
business assertions run against PostgreSQL in the PostgreSQL Agent Storage Tests group,
sharing its PostgreSQL/pgvector session providers with semantic KB reconcile.
Full Nightly requires both cases to pass; missing `testcontainers`,
provider errors and service startup failures fail the group. Storage/configuration
and dependency changes also select this group for targeted product validation.

Release Candidate Validation checks package metadata, builds and validates the
distributions, installs the wheel in a clean environment, and strictly builds
English and Chinese docs. Product validation runs in scheduled Nightly and
weekly/manual benchmarks.
Publish And Finalize Release downloads the validated distributions, verifies their
hashes and publishes them without rebuilding.

Nightly installs the Agent and adapter repository-main source checkouts. The
standalone SQL policy host verifier stages its own wheel harness with
`ci/stage_harness.py`; it does not participate in release-candidate validation.

Local commands (the complete gate requires Dosi and Docker):

```sh
uv run python ci/run-merge-queue-tests.py --base-ref origin/main
uv run python ci/plan-product-tests.py --base-ref origin/main
uv run pytest tests/integration/agent/test_core_live.py --no-showlocals
```

Live core uses `CI_DEEPSEEK_MODEL_NAME`. The workflow exports the GitHub secret `CI_DEEPSEEK_API_KEY` as `DEEPSEEK_API_KEY` after loading runner settings.

## Cleanup retained coverage

- `/save` executes a real query and checks the exported JSON file.
- Legacy workflow routes remain compatibility tests; missing SSE headers must
  return 400 instead of tolerating server errors.
- Catalog navigation uses actual keyboard input. MCP checks a successful SQL
  response as well as registration and error envelopes.
- DuckDB setup failure fails the DML round-trip cases instead of skipping them.
- Version parsing is consolidated in `tests/unit_tests/storage/document/test_doc_init.py`.
  Existing cases cover duplicate scenarios; pre-release and non-version inputs
  have explicit regression checks. The duplicate single-directory document
  workflow was removed; pipeline and multi-directory acceptance remain.
- The permanently skipped plan-confirmation simulation and stale quarantine
  entry were replaced by the production-loop HTTP acceptance test. Other plan
  interaction tests remain.

### Managed plugin acceptance

The Superset nightly suites install the managed plugin and verify SQL export,
the dashboard-bootstrap confirmation boundary, and the persisted agent pair.
The Airflow nightly suite verifies the version returned through chat against
the server's REST API. Both use Docker Compose definitions from the adapter
checkouts and record pytest results with the nightly trace reference plugin.
