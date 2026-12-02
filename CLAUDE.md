# Datus-Agent Project Instructions

These instructions apply to all human contributors and coding agents. Datus reads `AGENTS.md` from the data project's current working directory at runtime, so this repository keeps its development instructions in `CLAUDE.md`.

## Overview

AI-powered data-analysis agent: NL → SQL, multi-DB, RAG knowledge base, MCP protocol.

- **Stack**: Python 3.12+, OpenAI Agents SDK + LiteLLM, LanceDB, FastAPI, FastMCP
- **Package manager**: uv · **License**: Apache-2.0

## Build & Run

```bash
uv sync                                                # Install dependencies
uv run python ci/run-pr-tests.py upstream/main         # Select PR tests from the committed diff and gate profile
uv run pytest -m nightly tests/                        # Run tests marked nightly
uv run pytest -m "nightly or regression" tests/        # Run tests marked nightly or regression
uv run ruff format datus/ tests/ && uv run ruff check --fix datus/ tests/  # Lint & format
bash build_scripts/build_test_data.sh                  # Clear and rebuild DATUS_TEST_HOME
```

The PR harness selects core acceptance, affected unit tests, and integration tests. Remote CI enforces the 80% diff coverage threshold where coverage applies. Marker-based runs require the real services, credentials, and fixtures used by the selected tests.

## Coding Conventions

- **ruff**: format + lint, line-length 120, `extend-exclude = mcp/`, isort groups stdlib → third-party → `datus.*`
- **Types**: hints throughout; Pydantic for data structures
- **Logging**: `from datus.utils.loggings import get_logger` — never `print()`
- **Errors**: raise `DatusException(ErrorCode.XXX, ...)` from `datus.utils.exceptions`. Code ranges: 1xxxxx common, 2xxxxx node, 3xxxxx model, 4xxxxx tool/storage, 5xxxxx database, 6xxxxx semantic
- **English only** in code, comments, commit/PR text — Chinese only in user-facing docs explicitly targeted to a Chinese audience

### CLI UI

All colours/symbols/helpers live in `datus/cli/cli_styles.py` — use the `print_*` helpers (`print_error`, `print_success`, `print_warning`, `print_info`, `print_status`, `print_usage`, `print_empty_set`) instead of inline Rich markup. Constraints:

- Colours never `bold`; `bold` is reserved for headers/prompt labels
- Unicode `✓`/`✗` only — no emoji in new code
- Closing tags use short form `[/]`
- Tables: `header_style=TABLE_HEADER_STYLE`; prefer `build_row_table()` from `_render_utils.py`
- Code rendering: `CODE_THEME = "monokai"` for all `Syntax()`
- Interactive selectors: import `CLR_CURSOR` / `CLR_CURRENT` from `cli_styles`

In an active TUI, `/model` mounts `ModelApp` through `tui_app.run_wizard(app.build_embedded_panel)`. The standalone picker uses `app.run()`. Use `tui_app.suspend_input()` for flows that temporarily take over terminal input. Never nest `asyncio.run()`. Use `DynamicContainer` with `Condition` guards and exit standalone apps via `app.exit(result=Selection(...))`.

### Async tests

Use `@pytest.mark.asyncio` and `pytest_asyncio.fixture`. Event-loop helpers (esp. Windows): `datus/utils/async_utils.py`.

## Architecture

### Storage Layout

- **Per-project**
  - `./AGENTS.md` — user data-project overview. `AgenticNode` reads it from process CWD and injects the first 200 lines into `<project_context>`. `/init` initializes it. `/build-kb` refreshes its KB index and creates the file if missing.
  - `./knowledge/*.md` — per-domain project knowledge and indexes in the data workspace.
  - `{project_root}/subject/{semantic_models,sql_summaries}/` — file-based KB content. LanceDB lives in the global data path below.
  - `./lineage/lineage.json` — persisted project table lineage graph (`upsert_lineage` / `query_lineage`). Keep the directory dedicated to this graph because it serves as the cross-process write lock.
  - `./.datus/skills/` — project skills, override `~/.datus/skills`.
  - `{project_root}/.datus/config.yml` — allowlisted project overrides such as `target`, `default_datasource`, and `project_name`.
  - `{workspace_root}/.datus/memory/{node}/MEMORY.md` — persistent memory anchored to the agent's resolved workspace root, which can be set per node and normally defaults to `project_root`. Built-in primary agents share `chat`, and custom primary agents use their own names. Use `add_memory` and `edit_memory` to make changes. Memory warns above 20,000 UTF-8 bytes and rejects additions or growth past 25,000 bytes while still allowing shrinking. Child agents inherit the caller's memory read-only, with `feedback` able to update it.
- **Global, sharded by project**:
  - `~/.datus/sessions/{project}/{session_id}.db`
  - `~/.datus/data/{project}/datus_db/` (LanceDB, document stores)
  - `~/.datus/{conf, logs, cache, template, run, benchmark, workspace, skills}` — shared
- **`project_root`** defaults to CWD at configuration time and can be supplied explicitly. Set `project_name` explicitly or let `_normalize_project_name` derive it from the project root, with an MD5 suffix for long paths.
- The former `agent.knowledge_base_home` YAML field is silently ignored. Project KB files live under `{project_root}/subject/`.

### LLM Configuration

Two-tier provider model:

1. **Provider-level** (`agent.providers.<name>` in `agent.yml`) — preferred for catalog models. Holds credentials and connection overrides such as `base_url` and `auth_type`. Available models come from `conf/providers.yml`.
2. **Custom/legacy** (`agent.models.<name>`) — for self-hosted endpoints not in `providers.yml`.

Switching models with `/model` writes the active selection to `{project_root}/.datus/config.yml`. Configuring authentication or a custom model can also write to `agent.yml`. For example, a project can select the following model.
```yaml
target: { provider: openai, model: gpt-4.1 }
```
Resolution order: `.datus/config.yml` → `agent.target` in `agent.yml`.

### Extension Points

- **New Node**: file in `datus/agent/node/`, inherit `Node` or `AgenticNode`, register type in `datus/configuration/node_type.py`, add factory mapping in `Node.new_instance()` (`node.py`)
- **New LLM provider (existing interface)**: add entry to `conf/providers.yml` and `datus/conf/providers.yml`; optionally add `model_specs`. No Python needed
- **New LLM model (new SDK/auth)**: file in `datus/models/`, inherit `LLMBaseModel` (`base.py`), register in `MODEL_TYPE_MAP`, add to `PROVIDER_MODELS` in `tests/regression/test_regression_llm.py`
- **New MCP tool** — define a class in `datus/tools/func_tool/` with `@mcp_tool_class(name=..., availability_property=...)`.
  - Set `permission_category` on the tool class so the MCP wrapper can match category-scoped policies at runtime.
  - Decorate each exposed method with `@mcp_tool()` and `@tool_contract(access=..., direct_call=...)`. The contract inherits `permission_category` from the class. An explicit `category` must match it.
  - Define or inherit both factory class methods, `create_dynamic(cls, agent_config, sub_agent_name=None)` and `create_static(cls, agent_config, sub_agent_name=None, database_name=None)`.
  - Explicitly import the class in `datus/mcp_server.py` to trigger registration. For dynamic mode, add `ToolContext` properties for the tool instance and its availability, matching the decorator's `name` and `availability_property`.
  - Regenerate the native tool catalog with `uv run python datus/tools/registry/catalog_builder.py`.
  - See [`DateParsingTools`](datus/tools/func_tool/date_parsing_tools.py) for an example.

### Permission Configuration Mutability

- `AgentConfig.config_mutable` controls whether permission prompts may offer project-scoped persistence.
- When `config_mutable=False` (multi-tenant API/gateway configurations supplied through `AgentConfig`), Bash and SQL prompts offer only once/session/deny choices; they must never offer or write project grants to `./.datus/config.yml`.
- Existing `project_bash_allow` and `project_sql_allow` grants supplied through `AgentConfig` remain effective in read-only configuration mode.
- CLI flows default to `config_mutable=True` and retain project-scoped persistence.

## Guardrails

- **No direct DB imports**: use `ConnectorRegistry` / `db_manager_instance`
- **No hardcoded LLM calls in nodes**: go through `LLMBaseModel`
- **PR tests are self-contained.** They run without external network services, API keys, or pre-built data.
- **No secrets in code**: env vars or `${ENV_VAR}` substitution in `agent.yml`
- **Config via YAML**: new tunable parameters belong in `agent.yml`, not hardcoded constants

## PR Conventions

### Title

Must start with one of: `[BugFix]` `[Enhancement]` `[Feature]` `[Refactor]` `[UT]` `[Doc]` `[Tool]` `[Others]`. CI rejects untyped titles.

### Body — must follow `.github/PULL_REQUEST_TEMPLATE.md`

Use all four sections of the template. Fill in the first three.

1. **`## Why`** — problem solved; link issues if any
2. **`## Solution`** — approach, key decisions, tradeoffs
3. **`## Test Cases`** — added/changed integration/nightly tests; if none, justify. `[BugFix]` PRs also state that the new tests fail on the pre-fix code (see **Bug-fix regression tests**)

Keep **`## Backport`** and its template comment. For PRs targeting `main`, `sync-backport-checklist.yml` refreshes the checklist on `opened`, `reopened`, and `synchronize`. Check only the branches that need the backport.

When using `gh pr create`, start from `.github/PULL_REQUEST_TEMPLATE.md`. Complete the first three sections before review.

Keep `[BugFix]` PRs minimal and independent. Avoid mixing unrelated refactors so backports stay clean.

## Commit Workflow

Run the same gates that protect ordinary PRs before pushing, and keep extra full-suite runs targeted to high-risk changes.

1. **Pre-format**: `uv run ruff format datus/ tests/ && uv run ruff check --fix datus/ tests/` before staging. CI checks the same paths with `ruff format --check datus/ tests/` and `ruff check datus/ tests/`.
2. **PR coverage harness** — `uv run python ci/run-pr-tests.py upstream/main` uses committed changes and the gate profile to select core acceptance, affected unit tests, and integration tests. Inspect `ci/test-report.md` and, when applicable, `ci/diff-cover-report.md`. Remote CI enforces the 80% diff coverage threshold where coverage applies.
3. **Test-quality audit** — `uv run python ci/audit_tests.py --repo-root . --diff-only upstream/main` selects files from the committed `BASE...HEAD` diff and scans their current working-tree contents. Before committing new or uncommitted tests in `tests/unit_tests/` or `tests/integration/`, run `uv run --no-sync python ci/audit_tests.py --paths <changed_test_paths>` and verify the `scanned=` count. An empty scan exits with status 0. Require **`P0=0`** for scans with results and address P1 warnings. Use `--all` for a full scan and `# audit-noqa: <rule>` only when justified.
4. **Merge-queue rehearsal** — run `uv run python ci/run-merge-queue-tests.py` when changing inputs to the generated tool catalog, the coverage map, or their validation scripts. It checks the generated catalog and coverage map.
5. **Pre-commit hooks**: never use `--no-verify`; auto-fix and retry until they pass.
6. **Push** — verify the actual push URLs with `git remote get-url --push --all <remote>`. Push only to your personal fork. Never push directly to `Datus-ai/Datus-agent`.
7. **PR body**: see **PR Conventions → Body** above.

## Testing Rules

### Tiers and mocking

| Tier | Marker | Mock policy |
|------|--------|-------------|
| PR CI | Core acceptance plus affected unit and integration tests selected by the gate profile | Keep tests deterministic. Mock external LLM, remote database, and other network calls. |
| Nightly | `@pytest.mark.nightly` | Provide the real services, credentials, and fixtures required by the selected tests. Mock unstable services as appropriate. |
| Regression | `@pytest.mark.regression` | Provide the required real services and fixtures. Gate missing credentials with `@pytest.mark.skipif`. |

PR tests that touch optional integrations such as `datus-bi-superset` or `datus-bi-grafana` must work with or without the optional package installed. `datus-bi-core` is a required dependency.

### File naming and location

| Location | Pattern |
|----------|---------|
| `tests/unit_tests/` | `test_{module}.py`, **mirroring** source path: `datus/a/b/c.py` → `tests/unit_tests/a/b/test_c.py` (e.g. `datus/utils/json_utils.py` → `tests/unit_tests/utils/test_json_utils.py`) |
| `tests/integration/` | `test_{scenario}.py` |
| `tests/regression/` | `test_regression_{dimension}.py` |

Create intermediate `__init__.py` when adding new subdirs. Common patterns: `@pytest.mark.skipif(not os.getenv("KEY"), reason=...)` for missing API keys; `@pytest.mark.parametrize("db_type", [DBType.SQLITE, DBType.DUCKDB])` to fan out across DBs.

### Targeted checks by module

Use these targeted checks alongside the unit-test mapping above. Select integration and regression cases based on the behavior affected by the change.

| Modified module | Targeted checks (relative to `tests/`) |
|---|---|
| `datus/models/{provider}_model.py` | `integration/models/test_*_model.py`, `regression/test_regression_llm.py` |
| `datus/agent/node/` | `unit_tests/agent/node/test_node.py`, `unit_tests/agent/node/test_schema_linking.py` |
| `datus/tools/date_tools/` | `unit_tests/tools/date_tools/test_date_parser.py`, `integration/tools/test_date_parser.py` (marked `nightly` and `product_e2e`, uses the configured LLM) |
| `datus/cli/repl.py` | `integration/cli/test_cli_commands.py`. Run browser E2E cases in `regression/test_regression_web_e2e.py` when the change affects the corresponding web behavior. |
| `datus/tools/func_tool/` | `integration/tools/test_func_tools_db.py`, `integration/tools/test_mcp_server.py` |
| `datus/tools/skill_tools/` | `unit_tests/tools/skill_tools/test_skill_*.py` |
| `datus/tools/permission/` | `unit_tests/tools/permission/test_permission_*.py` |
| `datus/mcp_server.py` | `unit_tests/test_mcp_server.py`, `integration/tools/test_mcp_server.py` |
| `datus/storage/reference_template/` | `unit_tests/storage/reference_template/test_*.py`, `integration/tools/test_reference_template.py` |
| `datus/storage/document/` | `integration/storage/test_doc_search.py`, `integration/storage/test_platform_doc.py` |

### Test quality (beyond coverage)

Beyond happy paths, exercise: **input format variants** (all valid shapes, not just the common one); **return-type contracts** (every branch returns the same structure); **cross-component contracts** (consume the producer's real output); **adversarial inputs** for regex/SQL/path sandboxes; **recursive/nested structures** at depth ≥ 3; **spec compliance** for standards (`.gitignore`, SQL dialects).

### Bug-fix regression tests

- **Red first** — apply the test changes to a worktree at the pre-fix commit and run them there. Verify they fail for the expected reason, then verify they pass with the fix. Record both results in `## Test Cases`.
- **Assert the property, not the instance**: pin the invariant the bug violated, not the value the fix happens to produce — "no binary source type ever maps to VARBINARY", not "BYTEA maps to STRING" — so the test stays red when the bug returns under a different spelling.

### No tombstone tests when removing code

When removing code, update or delete the existing tests that covered it. Do **not** add tests asserting that code/functions/strings no longer exist (`not hasattr(...)`, `"xxx" not in source`, import-failure checks) — these pin implementation details, never catch real bugs, and break legitimate future refactors. The proof that a removal is safe is the existing behavioral tests passing, not a new negative assertion.

Exception: when the removal itself is an external contract, add a regression test that asserts the **behavior** does not occur, and note in the test which contract it protects. Qualifying cases: deprecated public APIs/config fields (e.g. a removed YAML key must be silently ignored), security fixes (e.g. secrets must not appear in logs), and removed side effects with real regression risk (`assert_not_called` on a mock).
