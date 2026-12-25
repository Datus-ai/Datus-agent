# Acceptance Gate Selection

Acceptance tests are the smallest deterministic representative set for product-critical cross-component contracts. A test should be promoted to the merge queue acceptance gate only after it passes the basic CI requirements and protects a core chain.

Basic requirements:

- No external API keys.
- No public network access.
- No real LLM calls.
- Stable temporary directory and cache isolation.
- Clear per-test timeout and bounded total runtime.

Core-chain criteria:

| Question | Strong signal for acceptance |
| --- | --- |
| Is this a user-visible entry point? | CLI, API, MCP, gateway, or a core subagent path |
| Does it cross component boundaries? | Config to tool registry to connector, API to workflow to node, storage path to document store to search tool |
| Would a break block a main product capability? | Querying data, running workflows, exposing MCP tools, retrieving context, rendering reference templates |
| Would unit tests miss the failure mode? | Registration, config resolution, path normalization, real local SQLite or DuckDB behavior, tool schemas |
| Is it representative rather than exhaustive? | One happy path plus one important boundary or failure case for each core chain |

Good merge queue acceptance candidates:

- API workflow execution over local fixtures.
- CLI commands that exercise real command dispatch and tool behavior.
- MCP tool registration and one or two real client calls over local datasources.
- Database tools over SQLite and DuckDB fixtures.
- Reference template search, get, and render over prebuilt local data.
- Platform document local fetch, parse, chunk, store, and search.
- Deterministic agentic harness tests with fake or mocked LLMs that verify tool wiring, output path, and state contracts.

Do not promote these to merge queue acceptance:

- Real provider model calls.
- External website or GitHub document fetching.
- Full real-LLM product E2E tests.
- Slow adapter smoke tests that depend on live services.
- Broad parameter matrices that duplicate lower-level coverage.

Cross-repository harness ownership is tracked separately in
`ci/cross-repo-harness.md`. Datus-agent merge queue acceptance should not replace
adapter-owned Docker or package/build gates.

### PR admission flow

[Code Quality](../.github/workflows/code-quality.yml) checks a PR when it opens,
reopens or receives a push. It verifies the PR head against the test merge's
second parent and uses the first parent as the comparison base.
[PR coverage declarations](../.github/workflows/pr-declarations.yml) handles
edits. Retargeting the PR or adding, changing or removing a declaration reruns
E2E admission. An unrelated title or description edit leaves the earlier
required results in place.

```mermaid
flowchart TD
    A[Compare the merged tree with its base] --> B[Check flows, function history and retired tests]
    B --> C[Review each changed function and declared case]
    C --> D{Any missing evidence?}
    D -->|Yes| E[Block the Merge Queue Gate]
    D -->|No| F[Build the E2E plan]
    F --> G[Local IDs must pass or match verified execution]
    F --> H[Check live case registration and schedule]
    H -.-> I[Scheduled Nightly runs live cases]
```

Read **E2E coverage review** in the job summary. An empty plan starts no
incremental E2E tests. Format, unit coverage and queue consistency have
separate checks. [Queue verification](harness/README.md#pr-routing-and-merge-queue)
rebuilds the plan on the merged tree and reruns local cases if proof is missing.

**Example.** A change to `rename_session` needs the rename case below.
The delete case alone cannot satisfy that operation. If the same PR changes
history pagination, review the pagination behavior separately. An integration rule identifies
the owner. Read the test to verify which assertions cover the change.

#### Before approving

Start with the coverage summary for the latest push and description.
If a change is missing or incorrectly exempted, remove the exemption and
cite a matching case with `E2E-Covers` or add a test. Check the updated
summary before approving.

- Check the full diff after each push. A single PR reason applies to every
  eligible file, including later commits. Remove it when the PR grows to
  include behavior changes. Check each `Automatic` and `Exempt` decision.
- Review project and user boundaries, role defaults and access changes
  even when the gate accepts an exemption. The detector relies on syntax
  and names, so it can miss a change in meaning.
- Confirm that changed and cited tests still run and reach the relevant
  assertions. Check for unconditional skips and early returns. A registered
  ID or a listed test alone does not establish execution.
- Declarations must stand alone. The parser ignores fenced examples,
  HTML comments and examples inside `<pre>` or `<code>`.

#### Replay a PR description locally

From the repository root on the PR branch, fetch the target and read the
current description using GitHub CLI. This example targets `main`. Substitute
the actual target for a release PR. The local comparison uses committed
`HEAD`, so it can differ from GitHub's test merge. Without the event file
the selector sees only Git trailers.

```bash
(
  set -eu
  git fetch origin main
  event=$(mktemp)
  summary=$(mktemp)
  trap 'rm -f "$event" "$summary"' EXIT
  gh pr view --json body --jq '{pull_request: {body: .body}}' > "$event"
  export GITHUB_EVENT_NAME=pull_request NIGHTLY_PR_EVENT="$event"
  export GITHUB_STEP_SUMMARY="$summary"
  python ci/e2e_admission.py --base origin/main --head HEAD --out /tmp/e2e-plan.json
  cat "$GITHUB_STEP_SUMMARY"
)
```

On success, the command prints the plan and the review table without
executing tests. Inspect `run` for local cases and `nightly` for deferred cases.

### How to show coverage in a PR

For changes under `datus/`, add a matching integration or E2E test.
If an existing case already exercises the changed behavior, cite its exact pytest
ID on its own line in the PR description. Repeat for each case. The gate
combines IDs from the description and commit trailers.

```text
E2E-Covers: tests/integration/api/test_api_chat.py::TestAPIChatN9::test_session_rename_keeps_original_question_and_history
```

The cited ID must exist in both revisions. Include the literal `[variant]`
for a parameterized observation. A new route, tool or flow needs a new
case. Removing a registered case requires replacement evidence.

#### How function evidence works

A successful full Nightly dispatch on the exact `main` revision publishes
`nightly-function-index-v1` for seven days. During the pytest call phase,
Python 3.12 records entries into functions and methods under `datus/`.
The controller merges worker reports and keeps passing integration and
regression cases by exact pytest ID. Setup, teardown and calls made by
separate service processes are outside this trace. A call proves reachability.
Reviewers still need to check what the assertion verifies.

PR and queue admission compare Python syntax trees and look up only changed
functions. The base revision downloads the index during Python setup for
product changes. Admission never waits for it or adds all observed tests to
the plan. Keep flow ownership and scheduling in the existing groups. There
is no per-function list to edit.

- **Observed** requires one matching ID per changed function. One test can
  cover several functions if it called each of them. Use the IDs in the
  summary when coverage is missing. A moved or renamed test must preserve
  its body, decorators, parameter IDs and inherited module and class markers.
  A rewritten test cannot reuse the old observation.
- **Static fallback** applies before the first successful run, when the index
  is unavailable or expired, and for functions with no usable history.
  Admission discards observations for product or test files changed between
  the indexed ancestor and the PR base. Provide a new test under the matching
  owner with a reachable assertion, or cite an existing matching test that
  directly calls the function or its HTTP method and path. Indirect calls
  through helpers may need a new case. Review module-level changes by owner.
  Missing evidence blocks admission for behavioral edits.

To replay with the same evidence, choose the successful full Nightly run
for the relevant base and set the variable before the local command above.

```bash
index_dir=$(mktemp -d)
gh run download "$RUN_ID" -n nightly-function-index-v1 -D "$index_dir"
export NIGHTLY_FUNCTION_INDEX="$index_dir/function-index.json"
```

Dropping a registered test's Nightly marker requires another scheduled case.

Documentation, tooling and unit-test changes outside product and E2E paths
need no declaration. Admission also recognizes equivalent Python syntax
and literal wording edits in standalone `logger` calls with the same level,
placeholders and arguments. The summary marks eligible files `Automatic`.
A behavioral edit in the same file still requires review. Functions with observed calls,
sensitive changes, E2E registration and retirement checks remain protected.
Reordering imports requires evidence, even within one `from` statement.
Each name can trigger submodule initialization.

One PR reason can cover Python docstring edits together with the automatic
changes above. The gate compares the full syntax trees again on every push.
A different default, changed project or user filter, or executable refactor
needs a matching case even if a reason remains in the description. Observed
functions and detected access changes stay protected. Without a PR reason,
each non-merge commit touching an eligible file must supply a trailer.
Editing or removing a declaration triggers another review.

The gate rejects obvious early exits and unconditional skips in evidence.
Evidence assertions must be reachable in the test's own scope. Disabling an
existing registered test requires replacement coverage even if the PR never
cites its ID. Runtime conditions still require execution in the assigned suite.

```text
Nightly-Exempt: Clarify the pagination helper docstring. The default page size is unchanged.
```

The queue reads the current description only when the active entry matches
the PR head and merging that head on the queue base reproduces the queue tree.
Otherwise it checks the queue commit alone.

Review the E2E coverage table in the Actions summary. PR-local cases must
execute and pass. Scheduled evidence is checked statically and runs during
Nightly. For suites excluded from broad daily collection, check that the
dedicated pytest command in `ci/run-nightly-tests.sh` selects the cited case.
See [local replay](#replay-a-pr-description-locally) to include PR declarations.
