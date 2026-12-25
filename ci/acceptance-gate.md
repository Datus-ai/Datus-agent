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

[Code Quality](../.github/workflows/code-quality.yml) runs the static
[E2E admission check](../.github/workflows/e2e-admission.yml) on PR updates.
[PR coverage declarations](../.github/workflows/pr-declarations.yml) refreshes
it on changes to the exemption or base branch. The merge queue checks its
own tree again. This job does not execute pytest cases, install Agent or
start services. The separate PR coverage harness keeps its normal selection.

1. Compare existing Python functions and methods under `datus/` against
   the first parent of the PR test merge or the queue base. Ignore unchanged
   syntax, comments and standalone literal logger wording with unchanged
   level, formatting directives and arguments. A new function or a function
   with no matching Nightly history needs no new test from this gate.
2. For each changed or removed function with history, update at least one
   corresponding test. The summary lists the exact pytest IDs. A single test
   may satisfy multiple functions only if it called each of them. Changing
   another test in the same module does not count.
3. For behavior-preserving refactors, explain the invariant in the PR
   description as shown below. Without an update or eligible exemption, the
   check blocks the PR. No coverage citation or per-commit declaration is needed.

#### How to show coverage in a PR

For a change to `rename_session`, update an observed rename scenario, for
example its request or its expected response. A test that only deletes
sessions cannot substitute for it. Admission compares the existing test ID,
the executable test body and literal inputs for the observed parameter ID.
It looks for a reachable assertion. Renaming the test, updating a comment,
editing only an assertion message or adjusting a different parameter row
does not count. Edits confined to a shared fixture or helper may require a
corresponding change to the scenario.

#### Removing or disabling an existing E2E test

Provide a registered replacement under the same owner or explain why the
coverage can be retired with `Nightly-Exempt` in the PR description. This
also applies to test-only PRs, even without a Nightly index. The gate checks
the base registry. It prefers a valid replacement and labels it **Replaced**.
Preserve Nightly scheduling when replacing a daily case. An equivalent move
must preserve the body, decorators, inherited markers and parameter scope.

For example, if the legacy API has been removed, put this line in the PR body.

```text
Nightly-Exempt: Remove v1 session tests because the v1 API has been retired.
```

The **E2E coverage review** summary lists each affected pytest ID, the
change, and either its replacement or the reason for its exemption.
Review deletions, disabled tests, removed Nightly markers and parameter
variants individually. Without a replacement or valid reason the gate blocks
the change. An exemption here does not modify the test registry, scheduled
commands or independent validation checks. Keep them consistent with the PR.

#### Scope of the exemption

Put the reason on one standalone line in the PR description, outside
comments, lists, quotes and code blocks. Write the ASCII colon immediately
after `Nightly-Exempt`. Use plain text for the reason. Lines containing
`<code>` or `<pre>` tags are ignored even inside Markdown backticks. An
unclosed tag earlier in the description can hide a later declaration,
even across blank lines. Remove the tag or close it before the declaration.
For a behavior-preserving refactor, describe what stays the same.

```text
Nightly-Exempt: Extract title formatting while preserving empty titles and whitespace handling.
```

One reason applies across the PR to eligible functions and retired cases.
The summary repeats the reason on every exempted row. Check that it explains
all of them after each push. For refactors, verify that inputs, returned
values, errors, side effects and access boundaries remain the same. Remove
the exemption when the explanation no longer applies. The check cannot prove
semantic equivalence and does not automatically approve the PR. Changes
flagged by the sensitive path, symbol or diff checks, including tenant and
permission edits, still require corresponding test updates. A docstring can
affect runtime prompts, so it is not automatically ignored.

The queue reads the current PR body only if the active queue ref, base and
PR head agree and merging the pinned PR head reproduces the queue tree.
Otherwise no PR exemption is applied.

#### Fixing a declaration error

Check the first message in **E2E coverage review** or the failure log.
It identifies common spelling, punctuation and Markdown mistakes and shows
one example for the affected change. Copy only the declaration line and
adapt the reason to the PR. Combine different reasons into a single line.
A reason needs at least ten letters or digits (five if it contains Chinese
characters), including at least four distinct characters. Placeholders such
as `refactor only` do not qualify.

Correcting the declaration in the PR description refreshes the gate without
a new commit. If an edit only changes the format hint, look in the
**PR coverage declarations** job summary. The previous gate result stays
in place. Format hints cannot grant an exemption. If the queue cannot verify
the PR description, check the queue lookup logs before editing it.

#### How function evidence works

A successful full Nightly dispatch on the exact main revision publishes
`nightly-function-index-v1` for seven days. Python 3.12 records in-process
function entries during passing integration and regression test calls.
The controller merges worker reports by pytest ID, including variants.
Setup, teardown and separate services are outside this trace. A call
shows reachability. Reviewers still assess what the assertion verifies.

The trusted base reader prefetches the index during Python setup for product
changes. It checks the repository, workflow, run, attempt and revision.
Only observations from an ancestor with unchanged product and test files
are used. Until the first successful main run, or when evidence is missing,
late, invalid or stale, admission warns and marks the affected scope
**Not checked**. Review these functions manually. Missing history does not
block a PR. Registered test retirement checks remain active independently.

#### Replay a PR description locally

Run from the PR checkout with a successful main Nightly run ID in `RUN_ID`.
The local comparison uses committed HEAD. GitHub checks its test merge.

```bash
git fetch origin main
work=$(mktemp -d)
gh run download "$RUN_ID" -n nightly-function-index-v1 -D "$work"
gh pr view --json body --jq '{pull_request: {body: .body}}' > "$work/event.json"
export GITHUB_EVENT_NAME=pull_request NIGHTLY_PR_EVENT="$work/event.json"
export NIGHTLY_FUNCTION_INDEX="$work/function-index.json"
export GITHUB_STEP_SUMMARY="$work/review.md"
python ci/e2e_admission.py --base "$(git merge-base origin/main HEAD)" --head HEAD
cat "$work/review.md"
```
