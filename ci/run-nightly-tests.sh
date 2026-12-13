#!/usr/bin/env bash
set -u
set -o pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT" || {
  echo "Failed to enter repository root: $REPO_ROOT" >&2
  exit 1
}

LOG_FILE="${NIGHTLY_LOG_FILE:-test_output_nightly_$(date +%Y%m%d_%H%M%S).log}"
NIGHTLY_MANIFEST_FILE="${NIGHTLY_MANIFEST_FILE:-nightly-manifest.json}"
NIGHTLY_MANIFEST_ENABLED="${NIGHTLY_MANIFEST_ENABLED:-1}"
NIGHTLY_MANIFEST_FINALIZED=0
NIGHTLY_FAILURE_CLASSIFICATION_FILE="${NIGHTLY_FAILURE_CLASSIFICATION_FILE:-nightly-failure-classification.json}"
NIGHTLY_FAILURE_CLASSIFICATION_ENABLED="${NIGHTLY_FAILURE_CLASSIFICATION_ENABLED:-1}"
NIGHTLY_FAILURE_CLASSIFICATION_FINALIZED=0
PROVIDER_COVERAGE_MANIFEST_FILE="${PROVIDER_COVERAGE_MANIFEST_FILE:-provider-coverage-manifest.json}"
PROVIDER_COVERAGE_MANIFEST_ENABLED="${PROVIDER_COVERAGE_MANIFEST_ENABLED:-1}"
PROVIDER_COVERAGE_MANIFEST_FINALIZED=0
NIGHTLY_TRACE_REFERENCES_FILE="${NIGHTLY_TRACE_REFERENCES_FILE:-nightly-trace-references.jsonl}"
NIGHTLY_TRACE_SUMMARY_FILE="${NIGHTLY_TRACE_SUMMARY_FILE:-nightly-trace-summary.jsonl}"
export DATUS_NIGHTLY_BI_EVIDENCE_DIR="${DATUS_NIGHTLY_BI_EVIDENCE_DIR:-${PWD}/nightly-bi-evidence}"
NIGHTLY_PROCESS_DIAGNOSTICS_FILE="${NIGHTLY_PROCESS_DIAGNOSTICS_FILE:-nightly-process-diagnostics.json}"
NIGHTLY_PROCESS_EVIDENCE_DIR="${NIGHTLY_PROCESS_EVIDENCE_DIR:-nightly-process-evidence}"
NIGHTLY_PROCESS_EVALUATION_FILE="${NIGHTLY_PROCESS_EVALUATION_FILE:-nightly-process-evaluation.jsonl}"
NIGHTLY_PROCESS_SUMMARY_FILE="${NIGHTLY_PROCESS_SUMMARY_FILE:-nightly-process-evaluation-summary.json}"
NIGHTLY_TRACE_DIAGNOSTICS_FINALIZED=0
NIGHTLY_PROCESS_EVALUATION_FINALIZED=0
test_exit_code=0
last_command_exit_code=0
NIGHTLY_GROUP_FILTER="${NIGHTLY_GROUP_FILTER:-}"
GAUSSDB_TLS_HOST_DIR=""
AGENT_TEST_CONFIG="${AGENT_TEST_CONFIG:-tests/conf/agent.yml}"
DATUS_TEST_PROJECT_NAME="${DATUS_TEST_PROJECT_NAME:-datus_agent_nightly}"
export DATUS_TEST_PROJECT_NAME
NIGHTLY_REQUIRE_LANGFUSE_TRACING="${NIGHTLY_REQUIRE_LANGFUSE_TRACING:-0}"
NIGHTLY_STARTED_AT="${NIGHTLY_STARTED_AT:-}"
NIGHTLY_COMPOSE_PROJECT_PREFIX="${NIGHTLY_COMPOSE_PROJECT_PREFIX:-datus-nightly-${GITHUB_RUN_ID:-local}-${GITHUB_RUN_ATTEMPT:-0}-}"
UV_CACHE_DIR="${UV_CACHE_DIR:-$(uv cache dir)}"

WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
EXTERNAL_REPOS_ROOT="${EXTERNAL_REPOS_ROOT:-${REPO_ROOT}/external}"
NIGHTLY_HOME="${DATUS_TEST_HOME:-${REPO_ROOT}/.datus_test_data}"
NIGHTLY_PROJECT_ROOT="${NIGHTLY_PROJECT_ROOT:-${NIGHTLY_HOME}/workspace}"
UNIT_TEST_HOME="${NIGHTLY_UNIT_TEST_HOME:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}/datus-agent-nightly-unit-${GITHUB_RUN_ID:-$$}}"
UNIT_TEST_PROJECT_ROOT="${NIGHTLY_UNIT_TEST_PROJECT_ROOT:-${UNIT_TEST_HOME}/workspace}"
NIGHTLY_PYTEST_BASETEMP="${NIGHTLY_PYTEST_BASETEMP:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}/datus-agent-nightly-pytest-${GITHUB_RUN_ID:-$$}-${GITHUB_RUN_ATTEMPT:-0}}"
AGENT_TEST_CONFIG_BACKUP="${AGENT_TEST_CONFIG_BACKUP:-${TMPDIR:-/tmp}/datus-agent-nightly-config-${GITHUB_RUN_ID:-$$}.bak}"
# Tests change their working directory (e.g. monkeypatch.chdir into a temporary
# project). Resolve diagnostic outputs once so every pytest process writes to
# the same files in the repository root.
nightly_absolute_path() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s\n' "${REPO_ROOT}/$1" ;;
  esac
}
NIGHTLY_TRACE_REFERENCES_FILE="$(nightly_absolute_path "$NIGHTLY_TRACE_REFERENCES_FILE")"
NIGHTLY_TRACE_SUMMARY_FILE="$(nightly_absolute_path "$NIGHTLY_TRACE_SUMMARY_FILE")"
NIGHTLY_PROCESS_DIAGNOSTICS_FILE="$(nightly_absolute_path "$NIGHTLY_PROCESS_DIAGNOSTICS_FILE")"
NIGHTLY_PROCESS_EVIDENCE_DIR="$(nightly_absolute_path "$NIGHTLY_PROCESS_EVIDENCE_DIR")"
NIGHTLY_PROCESS_EVALUATION_FILE="$(nightly_absolute_path "$NIGHTLY_PROCESS_EVALUATION_FILE")"
NIGHTLY_PROCESS_SUMMARY_FILE="$(nightly_absolute_path "$NIGHTLY_PROCESS_SUMMARY_FILE")"
DATUS_NIGHTLY_BI_EVIDENCE_DIR="$(nightly_absolute_path "$DATUS_NIGHTLY_BI_EVIDENCE_DIR")"
# One identifier per nightly execution keys each per-attempt process record.
DATUS_NIGHTLY_RUN_ID="${DATUS_NIGHTLY_RUN_ID:-${GITHUB_RUN_ID:-local-$$}-${GITHUB_RUN_ATTEMPT:-0}}"
export DATUS_NIGHTLY_BI_EVIDENCE_DIR DATUS_NIGHTLY_RUN_ID NIGHTLY_PROCESS_EVIDENCE_DIR NIGHTLY_PROCESS_EVALUATION_FILE NIGHTLY_PROCESS_SUMMARY_FILE
export LOG_FILE NIGHTLY_MANIFEST_FILE NIGHTLY_FAILURE_CLASSIFICATION_FILE PROVIDER_COVERAGE_MANIFEST_FILE NIGHTLY_TRACE_REFERENCES_FILE NIGHTLY_TRACE_SUMMARY_FILE NIGHTLY_PROCESS_DIAGNOSTICS_FILE NIGHTLY_HOME NIGHTLY_PROJECT_ROOT UNIT_TEST_HOME NIGHTLY_PYTEST_BASETEMP NIGHTLY_STARTED_AT EXTERNAL_REPOS_ROOT UV_CACHE_DIR

NIGHTLY_PYTEST_ROOTS=(tests/integration tests/regression)
# Manual services are outside daily coverage. Databricks has a separate weekly step.
NIGHTLY_OPTIONAL_CLOUD_IGNORES=(
  --ignore tests/integration/adapters/test_snowflake_secrets.py
  --ignore tests/integration/adapters/test_external_datasources_live.py
  --ignore tests/integration/cli/test_skill_marketplace_live.py
  --ignore tests/integration/tools/test_live_web_tools.py
  --ignore tests/regression/test_vscode_studio_live.py
  --deselect 'tests/integration/tools/test_live_trace_export.py::test_receiver_accepts_span[langsmith]'
  --deselect 'tests/integration/tools/test_live_trace_export.py::test_receiver_accepts_span[datadog]'
  --ignore tests/integration/adapters/test_databricks.py
)

prepare_nightly_case_scope() {
  local deselected_nodeids
  local nodeid
  NIGHTLY_FREQUENCY_DESELECTS=()
  deselected_nodeids="$(uv run python ci/nightly_manifest.py case-scope --deselected-nodeids)" || return 1
  while IFS= read -r nodeid; do
    if [ -n "$nodeid" ]; then
      if [[ "$nodeid" == *::* ]]; then
        NIGHTLY_FREQUENCY_DESELECTS+=(--deselect "$nodeid")
      else
        # Exclude provider modules before import as well as fixture setup.
        NIGHTLY_FREQUENCY_DESELECTS+=(--ignore "$nodeid")
      fi
    fi
  done <<< "$deselected_nodeids"
}

default_repo_root() {
  local explicit_root="$1"
  local repo_name="$2"

  if [ -n "$explicit_root" ]; then
    echo "$explicit_root"
  elif [ -d "${EXTERNAL_REPOS_ROOT}/${repo_name}" ]; then
    echo "${EXTERNAL_REPOS_ROOT}/${repo_name}"
  elif [ -d "${WORKSPACE_ROOT}/${repo_name}" ]; then
    echo "${WORKSPACE_ROOT}/${repo_name}"
  else
    echo "${EXTERNAL_REPOS_ROOT}/${repo_name}"
  fi
}

DB_ADAPTERS_ROOT="$(default_repo_root "${DB_ADAPTERS_ROOT:-}" datus-db-adapters)"
BI_ADAPTERS_ROOT="$(default_repo_root "${BI_ADAPTERS_ROOT:-}" datus-bi-adapters)"
SCHEDULER_ADAPTERS_ROOT="$(default_repo_root "${SCHEDULER_ADAPTERS_ROOT:-}" datus-scheduler-adapters)"
STORAGE_ADAPTERS_ROOT="$(default_repo_root "${STORAGE_ADAPTERS_ROOT:-}" datus-storage-adapters)"

POSTGRES_COMPOSE="${POSTGRES_COMPOSE:-${DB_ADAPTERS_ROOT}/datus-postgresql/docker-compose.yml}"
MYSQL_COMPOSE="${MYSQL_COMPOSE:-${DB_ADAPTERS_ROOT}/datus-mysql/docker-compose.yml}"
CLICKHOUSE_COMPOSE="${CLICKHOUSE_COMPOSE:-${DB_ADAPTERS_ROOT}/datus-clickhouse/docker-compose.yml}"
STARROCKS_COMPOSE="${STARROCKS_COMPOSE:-${DB_ADAPTERS_ROOT}/datus-starrocks/docker-compose.yml}"
DORIS_COMPOSE="${DORIS_COMPOSE:-${DB_ADAPTERS_ROOT}/datus-doris/docker-compose.yml}"
TIDB_COMPOSE="${TIDB_COMPOSE:-${DB_ADAPTERS_ROOT}/datus-tidb/docker-compose.yml}"
TRINO_COMPOSE="${TRINO_COMPOSE:-${DB_ADAPTERS_ROOT}/datus-trino/docker-compose.yml}"
GREENPLUM_COMPOSE="${GREENPLUM_COMPOSE:-${DB_ADAPTERS_ROOT}/datus-greenplum/docker-compose.yml}"
HIVE_COMPOSE="${HIVE_COMPOSE:-${DB_ADAPTERS_ROOT}/datus-hive/docker-compose.yml}"
SPARK_COMPOSE="${SPARK_COMPOSE:-${DB_ADAPTERS_ROOT}/datus-spark/docker-compose.yml}"
GAUSSDB_COMPOSE="${GAUSSDB_COMPOSE:-${DB_ADAPTERS_ROOT}/datus-gaussdb/docker-compose.yml}"
HANA_COMPOSE="${HANA_COMPOSE:-${DB_ADAPTERS_ROOT}/datus-hana/docker-compose.yml}"
SUPERSET_COMPOSE="${SUPERSET_COMPOSE:-${BI_ADAPTERS_ROOT}/datus-bi-superset/tests/integration/docker-compose.yml}"
GRAFANA_COMPOSE="${GRAFANA_COMPOSE:-${BI_ADAPTERS_ROOT}/datus-bi-grafana/tests/integration/docker-compose.yml}"
AIRFLOW_COMPOSE="${AIRFLOW_COMPOSE:-${SCHEDULER_ADAPTERS_ROOT}/datus-scheduler-airflow/tests/integration/docker-compose.yml}"

COMPOSE_FILES=(
  "$POSTGRES_COMPOSE"
  "$MYSQL_COMPOSE"
  "$CLICKHOUSE_COMPOSE"
  "$STARROCKS_COMPOSE"
  "$DORIS_COMPOSE"
  "$TRINO_COMPOSE"
  "$GREENPLUM_COMPOSE"
  "$HIVE_COMPOSE"
  "$SPARK_COMPOSE"
  "$GAUSSDB_COMPOSE"
  "$SUPERSET_COMPOSE"
  "$GRAFANA_COMPOSE"
  "$AIRFLOW_COMPOSE"
)

COMPOSE_GROUPS=(
  "Superset Product Tests"
  "Superset Product Tests - Chart Lifecycle"
  "Superset Product Tests - Bootstrap"
  "Superset Product Tests - Shortcut"
  "Superset Product Tests - Dashboard"
  "BI Orchestration Contracts"
  "Grafana Nightly Tests"
  "Airflow Nightly Tests"
  "PostgreSQL Adapter Tests"
  "MySQL Adapter Tests"
  "ClickHouse Adapter Tests"
  "StarRocks Adapter Tests"
  "Doris Adapter Tests"
  "TiDB Adapter Tests"
  "Trino Adapter Tests"
  "Greenplum Adapter Tests"
  "Hive Adapter Tests"
  "Spark Adapter Tests"
  "GaussDB Adapter Tests"
  "HANA Agent Tests"
)

DOCKER_GROUPS=(
  "PostgreSQL Agent Storage Tests"
  "PostgreSQL Storage Adapter Tests"
  "Self-hosted Vision Tests"
  "${COMPOSE_GROUPS[@]}"
)

log() {
  echo "$@" | tee -a "$LOG_FILE"
}

utc_now() {
  date -u +"%Y-%m-%dT%H:%M:%SZ"
}

manifest_command_json() {
  python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@"
}

manifest_update() {
  if [ "$NIGHTLY_MANIFEST_ENABLED" != "1" ]; then
    return 0
  fi

  if [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
    "${REPO_ROOT}/.venv/bin/python" ci/nightly_manifest.py "$@" 2>>"$LOG_FILE"
  elif command -v uv >/dev/null 2>&1; then
    uv run python ci/nightly_manifest.py "$@" 2>>"$LOG_FILE"
  else
    python3 ci/nightly_manifest.py "$@" 2>>"$LOG_FILE"
  fi
  local status=$?
  if [ "$status" -ne 0 ]; then
    echo "WARNING: nightly manifest update failed: ci/nightly_manifest.py $*" | tee -a "$LOG_FILE" >&2
    test_exit_code=1
    return 0
  fi
}

manifest_init() {
  manifest_update init \
    --output "$NIGHTLY_MANIFEST_FILE" \
    --repo-root "$REPO_ROOT" \
    --external-repos-root "$EXTERNAL_REPOS_ROOT"
}

manifest_record_suite() {
  local group_name="$1"
  local mode="$2"
  local kind="$3"
  local status="$4"
  local exit_code="$5"
  local started_at="$6"
  local ended_at="$7"
  shift 7

  local command_json
  command_json="$(manifest_command_json "$@")"

  manifest_update record-suite \
    --output "$NIGHTLY_MANIFEST_FILE" \
    --name "$group_name" \
    --mode "$mode" \
    --kind "$kind" \
    --status "$status" \
    --exit-code "$exit_code" \
    --started-at "$started_at" \
    --ended-at "$ended_at" \
    --command-json "$command_json" \
    --compose-file "${NIGHTLY_CURRENT_COMPOSE_FILE:-}" \
    --compose-project "${NIGHTLY_CURRENT_COMPOSE_PROJECT:-}" \
    --host-ports "${NIGHTLY_CURRENT_HOST_PORTS:-}"
}

manifest_record_collection() {
  local group_name="$1"
  local exit_code="$2"
  local output_file="$3"

  manifest_update record-collection \
    --output "$NIGHTLY_MANIFEST_FILE" \
    --name "$group_name" \
    --exit-code "$exit_code" \
    --collection-output "$output_file"
}

manifest_record_compose_project() {
  local group_name="$1"
  local project_name="$2"
  local compose_file="$3"
  local host_ports="$4"

  manifest_update record-compose-project \
    --output "$NIGHTLY_MANIFEST_FILE" \
    --group "$group_name" \
    --project "$project_name" \
    --compose-file "$compose_file" \
    --host-ports "$host_ports"
}

manifest_finalize() {
  if [ "$NIGHTLY_MANIFEST_FINALIZED" = "1" ]; then
    return 0
  fi
  NIGHTLY_MANIFEST_FINALIZED=1
  manifest_update finalize --output "$NIGHTLY_MANIFEST_FILE" --exit-code "$test_exit_code"
}

failure_classification_update() {
  if [ "$NIGHTLY_FAILURE_CLASSIFICATION_ENABLED" != "1" ]; then
    return 0
  fi

  if [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
    "${REPO_ROOT}/.venv/bin/python" ci/classify_nightly_failures.py "$@" 2>>"$LOG_FILE"
  elif command -v uv >/dev/null 2>&1; then
    uv run python ci/classify_nightly_failures.py "$@" 2>>"$LOG_FILE"
  else
    python3 ci/classify_nightly_failures.py "$@" 2>>"$LOG_FILE"
  fi
  local status=$?
  if [ "$status" -ne 0 ]; then
    echo "WARNING: nightly failure classification update failed: ci/classify_nightly_failures.py $*" | tee -a "$LOG_FILE" >&2
    return "$status"
  fi
  return 0
}

failure_classification_finalize() {
  if [ "$NIGHTLY_FAILURE_CLASSIFICATION_FINALIZED" = "1" ]; then
    return 0
  fi
  if failure_classification_update \
    --manifest "$NIGHTLY_MANIFEST_FILE" \
    --log-file "$LOG_FILE" \
    --registry ci/flaky-registry.yml \
    --output "$NIGHTLY_FAILURE_CLASSIFICATION_FILE" \
    --exit-code "$test_exit_code" &&
    [ -s "$NIGHTLY_FAILURE_CLASSIFICATION_FILE" ]; then
    NIGHTLY_FAILURE_CLASSIFICATION_FINALIZED=1
  else
    echo "WARNING: nightly failure classification artifact was not written; will retry if cleanup runs again." | tee -a "$LOG_FILE" >&2
  fi
  return 0
}

provider_coverage_update() {
  if [ "$PROVIDER_COVERAGE_MANIFEST_ENABLED" != "1" ]; then
    return 0
  fi

  if [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
    "${REPO_ROOT}/.venv/bin/python" ci/provider_coverage_manifest.py "$@" 2>>"$LOG_FILE"
  elif command -v uv >/dev/null 2>&1; then
    uv run python ci/provider_coverage_manifest.py "$@" 2>>"$LOG_FILE"
  else
    python3 ci/provider_coverage_manifest.py "$@" 2>>"$LOG_FILE"
  fi
  local status=$?
  if [ "$status" -ne 0 ]; then
    echo "WARNING: provider coverage manifest update failed: ci/provider_coverage_manifest.py $*" | tee -a "$LOG_FILE" >&2
    return "$status"
  fi
  return 0
}

provider_coverage_finalize() {
  if [ "$PROVIDER_COVERAGE_MANIFEST_FINALIZED" = "1" ]; then
    return 0
  fi
  if provider_coverage_update \
    --repo-root "$REPO_ROOT" \
    --provider-catalog conf/providers.yml \
    --coverage-config ci/provider-coverage.yml \
    --nightly-manifest "$NIGHTLY_MANIFEST_FILE" \
    --output "$PROVIDER_COVERAGE_MANIFEST_FILE" &&
    [ -s "$PROVIDER_COVERAGE_MANIFEST_FILE" ]; then
    PROVIDER_COVERAGE_MANIFEST_FINALIZED=1
  else
    echo "WARNING: provider coverage manifest artifact was not written; will retry if cleanup runs again." | tee -a "$LOG_FILE" >&2
  fi
  return 0
}

command_contains_pytest() {
  local arg
  for arg in "$@"; do
    if [ "$arg" = "pytest" ]; then
      return 0
    fi
  done
  return 1
}

collect_pytest_suite() {
  local group_name="$1"
  shift

  if ! command_contains_pytest "$@"; then
    return 0
  fi

  local output_file="${NIGHTLY_PYTEST_BASETEMP}/manifest-collect-${group_name//[^A-Za-z0-9_-]/_}.log"
  mkdir -p "$NIGHTLY_PYTEST_BASETEMP"
  PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}" "$@" -p ci.pytest_manifest_plugin --collect-only >"$output_file" 2>&1
  local collect_status=$?
  manifest_record_collection "$group_name" "$collect_status" "$output_file"
  if [ "$collect_status" -ne 0 ]; then
    log "WARNING: collection failed for ${group_name}; continuing and preserving failure in manifest."
  fi
  return 0
}

should_run_group() {
  local group_name="$1"

  if [ -z "$NIGHTLY_GROUP_FILTER" ]; then
    return 0
  fi

  if [[ "$group_name" =~ $NIGHTLY_GROUP_FILTER ]]; then
    return 0
  fi
  # Preserve parent filters (including an anchored exact name) for the full
  # nightly's isolated children, without broadening other profile selection.
  [[ "$group_name" == "Superset Product Tests - "* && "Superset Product Tests" =~ $NIGHTLY_GROUP_FILTER ]]
}

validate_nightly_group_filter() {
  if [ -z "$NIGHTLY_GROUP_FILTER" ]; then
    return 0
  fi

  [[ "__datus_filter_probe__" =~ $NIGHTLY_GROUP_FILTER ]]
  local status=$?
  if [ "$status" -eq 2 ]; then
    echo "Invalid NIGHTLY_GROUP_FILTER regex: $NIGHTLY_GROUP_FILTER" | tee -a "$LOG_FILE" >&2
    return 1
  fi
  local matched=0 group_name
  while IFS= read -r group_name; do
    if [[ "$group_name" =~ $NIGHTLY_GROUP_FILTER ]]; then
      matched=1
    fi
  done < <(uv run python - <<'GROUPS'
import re
from pathlib import Path
source = Path("ci/run-nightly-tests.sh").read_text()
groups = set(re.findall(r'^\s*run_(?:logged(?:_warn_only)?|compose_suite) "([^"]+)"', source, re.M))
print("\n".join(sorted(groups)))
GROUPS
  )
  if [ "$matched" -ne 1 ]; then
    echo "NIGHTLY_GROUP_FILTER selected no test groups: $NIGHTLY_GROUP_FILTER" >&2
    return 1
  fi
  return 0
}

is_under_dir() {
  local path="${1%/}"
  local parent="${2%/}"

  if [ -z "$parent" ] || [ "$parent" = "/" ]; then
    return 1
  fi

  [[ "$path" == "$parent"/* ]]
}

validate_unit_test_home() {
  local path="${1%/}"
  local user_home="${HOME:-}"
  local tmp_root="${TMPDIR:-/tmp}"
  tmp_root="${tmp_root%/}"
  local runner_temp="${RUNNER_TEMP:-}"
  runner_temp="${runner_temp%/}"

  case "$path" in
    "" | "." | "/" | "$user_home" | "$REPO_ROOT" | "$WORKSPACE_ROOT" | *"/.."* | *"/../"* | "../"* | *"/."* | *"/./"*)
      echo "Refusing to remove unsafe UNIT_TEST_HOME: $UNIT_TEST_HOME" | tee -a "$LOG_FILE" >&2
      return 1
      ;;
  esac

  case "$path" in
    /*) ;;
    *)
      echo "Refusing to remove non-absolute UNIT_TEST_HOME: $UNIT_TEST_HOME" | tee -a "$LOG_FILE" >&2
      return 1
      ;;
  esac

  if is_under_dir "$path" "$runner_temp" || is_under_dir "$path" "$tmp_root" || is_under_dir "$path" "/tmp"; then
    return 0
  fi

  echo "Refusing to remove UNIT_TEST_HOME outside temp directories: $UNIT_TEST_HOME" | tee -a "$LOG_FILE" >&2
  return 1
}

validate_pytest_basetemp() {
  local path="${1%/}"
  local user_home="${HOME:-}"
  local tmp_root="${TMPDIR:-/tmp}"
  tmp_root="${tmp_root%/}"
  local runner_temp="${RUNNER_TEMP:-}"
  runner_temp="${runner_temp%/}"

  case "$path" in
    "" | "." | "/" | "$user_home" | "$REPO_ROOT" | "$WORKSPACE_ROOT" | *"/.."* | *"/../"* | "../"* | *"/."* | *"/./"*)
      echo "Refusing to remove unsafe NIGHTLY_PYTEST_BASETEMP: $NIGHTLY_PYTEST_BASETEMP" | tee -a "$LOG_FILE" >&2
      return 1
      ;;
  esac

  case "$path" in
    /*) ;;
    *)
      echo "Refusing to remove non-absolute NIGHTLY_PYTEST_BASETEMP: $NIGHTLY_PYTEST_BASETEMP" | tee -a "$LOG_FILE" >&2
      return 1
      ;;
  esac

  if is_under_dir "$path" "$runner_temp" || is_under_dir "$path" "$tmp_root" || is_under_dir "$path" "/tmp"; then
    return 0
  fi

  echo "Refusing to remove NIGHTLY_PYTEST_BASETEMP outside temp directories: $NIGHTLY_PYTEST_BASETEMP" | tee -a "$LOG_FILE" >&2
  return 1
}

has_docker_compose() {
  docker compose version >/dev/null 2>&1 || command -v docker-compose >/dev/null 2>&1
}

will_run_any_compose_suite() {
  local group_name
  for group_name in "${COMPOSE_GROUPS[@]}"; do
    if should_run_group "$group_name"; then
      return 0
    fi
  done
  return 1
}

will_run_any_docker_suite() {
  local group_name
  for group_name in "${DOCKER_GROUPS[@]}"; do
    if should_run_group "$group_name"; then
      return 0
    fi
  done
  return 1
}

require_docker_runtime() {
  if ! will_run_any_docker_suite; then
    return 0
  fi

  if ! command -v docker >/dev/null 2>&1; then
    echo "Docker is required for Docker-backed nightly suites" | tee -a "$LOG_FILE" >&2
    test_exit_code=127
    return 1
  fi

  if ! docker info >/dev/null 2>&1; then
    echo "Docker daemon is not available for Docker-backed nightly suites" | tee -a "$LOG_FILE" >&2
    test_exit_code=127
    return 1
  fi

  if will_run_any_compose_suite && ! has_docker_compose; then
    echo "Docker Compose is required for nightly compose-backed suites" | tee -a "$LOG_FILE" >&2
    test_exit_code=127
    return 1
  fi
}

docker_compose() {
  if docker compose version >/dev/null 2>&1; then
    docker compose "$@"
  elif command -v docker-compose >/dev/null 2>&1; then
    docker-compose "$@"
  else
    echo "Docker Compose is not available" >&2
    return 127
  fi
}

compose_project_slug() {
  local group_name="$1"

  case "$group_name" in
    "Superset Product Tests - Chart Lifecycle") echo "superset-chart-lifecycle" ;;
    "Superset Product Tests - Bootstrap") echo "superset-bootstrap" ;;
    "Superset Product Tests - Shortcut") echo "superset-shortcut" ;;
    "Superset Product Tests - Dashboard") echo "superset-dashboard" ;;
    "Superset Product Tests" | "BI Orchestration Contracts") echo "superset" ;;
    "Grafana Nightly Tests") echo "grafana" ;;
    "Airflow Nightly Tests") echo "airflow" ;;
    "PostgreSQL Adapter Tests") echo "postgresql" ;;
    "MySQL Adapter Tests") echo "mysql" ;;
    "ClickHouse Adapter Tests") echo "clickhouse" ;;
    "StarRocks Adapter Tests") echo "starrocks" ;;
    "Doris Adapter Tests") echo "doris" ;;
    "TiDB Adapter Tests") echo "tidb" ;;
    "Trino Adapter Tests") echo "trino" ;;
    "Greenplum Adapter Tests") echo "greenplum" ;;
    "Hive Adapter Tests") echo "hive" ;;
    "Spark Adapter Tests") echo "spark" ;;
    "GaussDB Adapter Tests") echo "gaussdb" ;;
    "HANA Agent Tests") echo "hana-${GITHUB_RUN_ID:-local}-${GITHUB_RUN_ATTEMPT:-0}" ;;
    *)
      echo "$group_name" \
        | tr '[:upper:]' '[:lower:]' \
        | sed -E 's/[^a-z0-9_-]+/-/g; s/^-+//; s/-+$//'
      ;;
  esac
}

compose_project_name() {
  local group_name="$1"
  local slug
  slug="$(compose_project_slug "$group_name")"
  local project_name="${NIGHTLY_COMPOSE_PROJECT_PREFIX}${slug}"

  echo "$project_name" \
    | tr '[:upper:]' '[:lower:]' \
    | sed -E 's/[^a-z0-9_-]+/-/g; s/^-+//'
}

compose_cmd() {
  local project_name="$1"
  local compose_file="$2"
  shift 2

  local -a files=(-f "$compose_file")
  if [ "$compose_file" = "$AIRFLOW_COMPOSE" ]; then
    files+=(-f "$REPO_ROOT/ci/nightly-airflow.compose.yml")
  elif [ "$compose_file" = "${HANA_COMPOSE:-}" ]; then
    files+=(-f "$REPO_ROOT/ci/nightly-hana.compose.yml")
  fi
  if [ "$compose_file" = "${TRINO_COMPOSE:-}" ] && [ "${NIGHTLY_FORCE_ADAPTER_ENV:-1}" = "1" ]; then
    TRINO_HOST_PORT="127.0.0.1:${TRINO_HOST_PORT:-0}" docker_compose -p "$project_name" "${files[@]}" "$@"
  else
    docker_compose -p "$project_name" "${files[@]}" "$@"
  fi
}

compose_down() {
  local compose_file="$1"
  local project_name="$2"
  compose_cmd "$project_name" "$compose_file" down -v --remove-orphans
}

cleanup_all_compose() {
  set +e
  if ! has_docker_compose; then
    echo "Docker Compose is not available; skipping compose cleanup"
    return 0
  fi
  local group_name
  local compose_file
  local project_name
  local cleanup_status=0
  for group_name in "${COMPOSE_GROUPS[@]}"; do
    if [ "$group_name" = "HANA Agent Tests" ]; then
      cleanup_hana_nightly_environment || cleanup_status=1
      continue
    fi
    case "$group_name" in
      "Superset Product Tests" | "Superset Product Tests - "* | "BI Orchestration Contracts") compose_file="$SUPERSET_COMPOSE" ;;
      "Grafana Nightly Tests") compose_file="$GRAFANA_COMPOSE" ;;
      "Airflow Nightly Tests") compose_file="$AIRFLOW_COMPOSE" ;;
      "PostgreSQL Adapter Tests") compose_file="$POSTGRES_COMPOSE" ;;
      "MySQL Adapter Tests") compose_file="$MYSQL_COMPOSE" ;;
      "ClickHouse Adapter Tests") compose_file="$CLICKHOUSE_COMPOSE" ;;
      "StarRocks Adapter Tests") compose_file="$STARROCKS_COMPOSE" ;;
      "Doris Adapter Tests") compose_file="$DORIS_COMPOSE" ;;
      "TiDB Adapter Tests") compose_file="$TIDB_COMPOSE" ;;
      "Trino Adapter Tests") compose_file="$TRINO_COMPOSE" ;;
      "Greenplum Adapter Tests") compose_file="$GREENPLUM_COMPOSE" ;;
      "Hive Adapter Tests") compose_file="$HIVE_COMPOSE" ;;
      "Spark Adapter Tests") compose_file="$SPARK_COMPOSE" ;;
      "GaussDB Adapter Tests") compose_file="$GAUSSDB_COMPOSE" ;;
      *) continue ;;
    esac
    if [ -f "$compose_file" ]; then
      project_name="$(compose_project_name "$group_name")"
      echo "Stopping services from $compose_file (project=$project_name)"
      compose_down "$compose_file" "$project_name" || cleanup_status=1
    fi
  done
  return "$cleanup_status"
}

backup_agent_test_config() {
  if [ ! -f "$AGENT_TEST_CONFIG_BACKUP" ]; then
    cp "$AGENT_TEST_CONFIG" "$AGENT_TEST_CONFIG_BACKUP"
  fi
}

restore_agent_test_config() {
  if [ -n "$AGENT_TEST_CONFIG_BACKUP" ] && [ -f "$AGENT_TEST_CONFIG_BACKUP" ]; then
    cp "$AGENT_TEST_CONFIG_BACKUP" "$AGENT_TEST_CONFIG"
  fi
}

set_agent_test_config_paths() {
  local home="$1"
  local project_root="$2"
  local project_name="${3:-$DATUS_TEST_PROJECT_NAME}"

  python3 - "$AGENT_TEST_CONFIG" "$home" "$project_root" "$project_name" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
home = sys.argv[2]
project_root = sys.argv[3]
project_name = sys.argv[4]

updated = []
updated_home = False
updated_project_root = False
updated_project_name = False
for line in path.read_text(encoding="utf-8").splitlines():
    stripped = line.strip()
    if line == "agent:":
        updated.append(line)
        updated.append(f"  project_name: {project_name}")
        updated_project_name = True
    elif line.startswith("  project_name: ") and stripped.startswith("project_name:"):
        if not updated_project_name:
            updated.append(f"  project_name: {project_name}")
            updated_project_name = True
    elif line.startswith("  home: ") and stripped.startswith("home:"):
        updated.append(f"  home: {home}")
        updated_home = True
    elif line.startswith("  project_root: ") and stripped.startswith("project_root:"):
        updated.append(f"  project_root: {project_root}")
        updated_project_root = True
    else:
        updated.append(line)

if not updated_home or not updated_project_root or not updated_project_name:
    missing = []
    if not updated_home:
        missing.append("home")
    if not updated_project_root:
        missing.append("project_root")
    if not updated_project_name:
        missing.append("project_name")
    print(f"Failed to rewrite required keys in {path}: {', '.join(missing)}", file=sys.stderr)
    sys.exit(1)

path.write_text("\n".join(updated) + "\n", encoding="utf-8")
PY
}

run_with_agent_home() {
  local home="$1"
  local project_root="$2"
  shift 2

  if ! backup_agent_test_config; then
    echo "Failed to back up $AGENT_TEST_CONFIG to $AGENT_TEST_CONFIG_BACKUP" >&2
    return 1
  fi
  mkdir -p "$home" "$project_root" || return 1
  if ! set_agent_test_config_paths "$home" "$project_root" "$DATUS_TEST_PROJECT_NAME"; then
    restore_agent_test_config
    return 1
  fi
  DATUS_TEST_HOME="$home" DATUS_TEST_PROJECT_NAME="$DATUS_TEST_PROJECT_NAME" DATUS_TUI=0 "$@"
  local status=$?
  restore_agent_test_config
  return "$status"
}

nightly_requires_langfuse_tracing() {
  case "$(printf '%s' "$NIGHTLY_REQUIRE_LANGFUSE_TRACING" | tr '[:upper:]' '[:lower:]')" in
    1 | true | yes | on) return 0 ;;
    *) return 1 ;;
  esac
}

prepare_nightly_langfuse_tracing() {
  if ! nightly_requires_langfuse_tracing; then
    return 0
  fi

  export LANGFUSE_BASE_URL="${LANGFUSE_BASE_URL:-https://us.cloud.langfuse.com}"

  local missing=()
  if [ -z "${LANGFUSE_PUBLIC_KEY:-}" ]; then
    missing+=(LANGFUSE_PUBLIC_KEY)
  fi
  if [ -z "${LANGFUSE_SECRET_KEY:-}" ]; then
    missing+=(LANGFUSE_SECRET_KEY)
  fi

  if [ "${#missing[@]}" -gt 0 ]; then
    echo "Langfuse tracing requested for nightly suites, but missing: ${missing[*]}" | tee -a "$LOG_FILE" >&2
    return 1
  fi

  log "Langfuse tracing enabled for nightly suites: base_url=$LANGFUSE_BASE_URL"
}

# Core Real Model Tests is intentionally absent: its fixtures build AgentConfig
# without observability (local telemetry only), so it never exports a trace.
nightly_trace_expected_for_group() {
  case "$1" in
    "Gen Agent Tests" | \
      "Semantic Modeling Product Tests" | \
      "Reference Template Nightly Tests" | \
      "Web UI Nightly Tests" | \
      "Product E2E Nightly Tests" | \
      "Superset Product Tests" | \
      "Superset Product Tests - "* | \
      "Grafana Nightly Tests" | \
      "Airflow Nightly Tests" | \
      "HANA Agent Tests" | \
      "Self-hosted Vision Tests" | \
      "Provider Health Tests")
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

collect_nightly_trace_diagnostics() {
  if [ "$NIGHTLY_TRACE_DIAGNOSTICS_FINALIZED" = "1" ]; then
    return 0
  fi
  NIGHTLY_TRACE_DIAGNOSTICS_FINALIZED=1

  local ended_at
  ended_at="$(utc_now)"

  if [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
    "${REPO_ROOT}/.venv/bin/python" ci/collect_nightly_trace_summary.py \
      --trace-references-jsonl "$NIGHTLY_TRACE_REFERENCES_FILE" \
      --output-jsonl "$NIGHTLY_TRACE_SUMMARY_FILE" \
      --diagnostics-json "$NIGHTLY_PROCESS_DIAGNOSTICS_FILE" \
      --from-start-time "${NIGHTLY_STARTED_AT:-}" \
      --to-start-time "$ended_at" 2>>"$LOG_FILE"
  elif command -v uv >/dev/null 2>&1; then
    uv run python ci/collect_nightly_trace_summary.py \
      --trace-references-jsonl "$NIGHTLY_TRACE_REFERENCES_FILE" \
      --output-jsonl "$NIGHTLY_TRACE_SUMMARY_FILE" \
      --diagnostics-json "$NIGHTLY_PROCESS_DIAGNOSTICS_FILE" \
      --from-start-time "${NIGHTLY_STARTED_AT:-}" \
      --to-start-time "$ended_at" 2>>"$LOG_FILE"
  else
    python3 ci/collect_nightly_trace_summary.py \
      --trace-references-jsonl "$NIGHTLY_TRACE_REFERENCES_FILE" \
      --output-jsonl "$NIGHTLY_TRACE_SUMMARY_FILE" \
      --diagnostics-json "$NIGHTLY_PROCESS_DIAGNOSTICS_FILE" \
      --from-start-time "${NIGHTLY_STARTED_AT:-}" \
      --to-start-time "$ended_at" 2>>"$LOG_FILE"
  fi

  local status=$?
  if [ "$status" -ne 0 ]; then
    echo "WARNING: nightly trace diagnostics collection failed; continuing because trace diagnostics are non-blocking." | tee -a "$LOG_FILE" >&2
    return 0
  fi
}

# Refuse to recursively delete a configured evidence directory that could hold
# unrelated files: relative or ".." paths, "/", and the home, repository or
# workspace roots or any of their ancestors. Paths are compared after resolving
# symlinks and repeated separators; on success the resolved path is printed and
# must be the one that is deleted.
canonical_path() {
  python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$1"
}

validate_process_evidence_dir() {
  local target protected
  case "$1" in
    /*) ;;
    *) echo "Refusing to clean relative process evidence directory: '${1}'" >&2; return 1 ;;
  esac
  case "/${1}/" in
    */../* | */./*) echo "Refusing to clean process evidence directory with '.' or '..': $1" >&2; return 1 ;;
  esac
  target="$(canonical_path "$1")" || return 1
  if [ "$target" = "/" ]; then
    echo "Refusing to clean process evidence directory: $1" >&2
    return 1
  fi
  for protected in "${HOME:-}" "${REPO_ROOT:-}" "${WORKSPACE_ROOT:-}"; do
    [ -n "$protected" ] || continue
    protected="$(canonical_path "$protected")" || return 1
    if [ "$protected" = "$target" ] || [[ "$protected" == "$target"/* ]]; then
      echo "Refusing to clean process evidence directory that contains $protected: $1" >&2
      return 1
    fi
  done
  printf '%s\n' "$target"
}

collect_nightly_process_evaluation() {
  if [ "$NIGHTLY_PROCESS_EVALUATION_FINALIZED" = "1" ]; then
    return 0
  fi
  NIGHTLY_PROCESS_EVALUATION_FINALIZED=1
  if [ -z "${NIGHTLY_PROCESS_EVIDENCE_DIR:-}" ]; then
    log "Process evaluation skipped: no process evidence directory."
    return 0
  fi

  local python_cmd=(python3)
  if [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
    python_cmd=("${REPO_ROOT}/.venv/bin/python")
  fi
  # Independent of the trace summary: a missing trace file only drops the
  # "observed" signal, and failures here never change the nightly result.
  (cd "$REPO_ROOT" && "${python_cmd[@]}" ci/collect_nightly_process_evaluation.py \
    --evidence-dir "$NIGHTLY_PROCESS_EVIDENCE_DIR" \
    --trace-summary-jsonl "$NIGHTLY_TRACE_SUMMARY_FILE" \
    --output-jsonl "$NIGHTLY_PROCESS_EVALUATION_FILE" \
    --summary-json "$NIGHTLY_PROCESS_SUMMARY_FILE") 2>>"$LOG_FILE" | tee -a "$LOG_FILE"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "WARNING: nightly process evaluation failed; continuing because process diagnostics are non-blocking." | tee -a "$LOG_FILE" >&2
  fi
  return 0
}

nightly_kb_ready_dir() {
  echo "${NIGHTLY_HOME}/data/${DATUS_TEST_PROJECT_NAME}/datus_db"
}

nightly_kb_dataset_ready() {
  local dataset_dir="$1"

  [ -d "${dataset_dir}/data" ] || return 1
  find "${dataset_dir}/data" -type f -size +0 -print -quit | grep -q .
}

nightly_kb_data_ready() {
  local ready_dir
  ready_dir="$(nightly_kb_ready_dir)"

  local dataset
  for dataset in schema_metadata.lance schema_value.lance metrics.lance reference_sql.lance reference_template.lance; do
    nightly_kb_dataset_ready "${ready_dir}/${dataset}" || return 1
  done
}

will_run_kb_dependent_suite() {
  local group_name
  for group_name in \
    "Gen Agent Tests" \
    "Reference Template Nightly Tests" \
    "Web UI Nightly Tests" \
    "Main Nightly Tests" \
    "Product E2E Nightly Tests"; do
    if should_run_group "$group_name"; then
      return 0
    fi
  done
  return 1
}

ensure_nightly_kb_data() {
  if ! will_run_kb_dependent_suite; then
    return 0
  fi

  local ready_dir
  ready_dir="$(nightly_kb_ready_dir)"
  if nightly_kb_data_ready; then
    log "Knowledge base test data ready: ${ready_dir}"
    return 0
  fi

  log "Knowledge base test data missing or incomplete at ${ready_dir}; rebuilding before nightly tests"
  run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" bash ./build_scripts/build_test_data.sh 2>&1 | tee -a "$LOG_FILE"
  local status=${PIPESTATUS[0]}
  if [ "$status" -ne 0 ]; then
    test_exit_code="$status"
    return "$status"
  fi

  if ! nightly_kb_data_ready; then
    echo "Knowledge base test data build completed but required datasets are still missing under ${ready_dir}" | tee -a "$LOG_FILE" >&2
    test_exit_code=1
    return 1
  fi
  return 0
}

cleanup_gaussdb_tls_host_artifacts() {
  if [ -n "$GAUSSDB_TLS_HOST_DIR" ] && [ -d "$GAUSSDB_TLS_HOST_DIR" ]; then
    rm -f -- "$GAUSSDB_TLS_HOST_DIR/ca.crt"
    rmdir "$GAUSSDB_TLS_HOST_DIR" 2>/dev/null || true
  fi
  GAUSSDB_TLS_HOST_DIR=""
}

hana_nightly_state_root() {
  local project_name
  project_name="$(compose_project_name "HANA Agent Tests")" || return 1
  printf '%s/datus-agent-hana-%s\n' "${RUNNER_TEMP:-${TMPDIR:-/tmp}}" "$project_name"
}

cleanup_hana_nightly_environment() {
  local state_root
  local project_name
  local marker
  state_root="$(hana_nightly_state_root)" || return 1
  project_name="$(compose_project_name "HANA Agent Tests")" || return 1
  if [ ! -e "$state_root" ] && [ ! -L "$state_root" ]; then
    return 0
  fi
  marker="$state_root/.nightly-project"
  if [ -L "$state_root" ] || [ ! -d "$state_root" ] || [ ! -f "$marker" ] || [ -L "$marker" ] || [ "$(cat "$marker")" != "$project_name" ]; then
    log "Refusing to clean unowned HANA nightly state: $state_root"
    test_exit_code=1
    return 1
  fi
  if [ -f "$state_root/docker-compose.yml" ]; then
    if ! DATUS_TEST_HANA_PASSWORD=unused-for-compose-down compose_cmd "$project_name" "$state_root/docker-compose.yml" down -v --remove-orphans; then
      log "HANA service cleanup failed; preserving private state for recovery: $state_root"
      test_exit_code=1
      return 1
    fi
  fi
  if [ -e "$state_root/.express" ] || [ -L "$state_root/.express" ]; then
    if ! sudo -n python3 "$state_root/scripts/prepare_express.py" --cleanup; then
      log "HANA bootstrap cleanup failed; preserving private state for recovery: $state_root"
      test_exit_code=1
      return 1
    fi
  fi
  rm -f -- "$state_root/libodbcHDB.so" "$state_root/docker-compose.yml" "$state_root/scripts/prepare_express.py" "$state_root/scripts/wait_for_hana.py"
  if [ -d "$state_root/scripts" ] && ! rmdir "$state_root/scripts"; then
    log "HANA private state contains unexpected files; preserving it for inspection: $state_root"
    test_exit_code=1
    return 1
  fi
  if [ -n "$(find "$state_root" -mindepth 1 -maxdepth 1 ! -name .nightly-project -print -quit)" ]; then
    log "HANA private state contains unexpected files; preserving it for inspection: $state_root"
    test_exit_code=1
    return 1
  fi
  rm -f -- "$marker"
  if ! rmdir "$state_root"; then
    (umask 077; printf '%s\n' "$project_name" > "$marker")
    test_exit_code=1
    return 1
  fi
  if [ "${HANA_NIGHTLY_GENERATED_PASSWORD:-0}" = "1" ]; then
    unset DATUS_TEST_HANA_PASSWORD HANA_PASSWORD
    HANA_NIGHTLY_GENERATED_PASSWORD=0
  fi
  return 0
}

prepare_hana_nightly_environment() {
  local state_root
  local source_root="${DB_ADAPTERS_ROOT}/datus-hana"
  local project_name
  state_root="$(hana_nightly_state_root)" || return 1
  project_name="$(compose_project_name "HANA Agent Tests")" || return 1
  # Stop only the same run's stale project before touching its private data.
  cleanup_hana_nightly_environment || return 1
  mkdir -m 700 "$state_root" || return 1
  (umask 077; printf '%s\n' "$project_name" > "$state_root/.nightly-project") || return 1
  mkdir -m 700 "$state_root/scripts" || return 1
  cp "$source_root/docker-compose.yml" "$state_root/docker-compose.yml" || return 1
  cp "$source_root/scripts/prepare_express.py" "$source_root/scripts/wait_for_hana.py" "$state_root/scripts/" || return 1
  HANA_COMPOSE="$state_root/docker-compose.yml"

  if [ -z "${DATUS_TEST_HANA_PASSWORD:-}" ]; then
    DATUS_TEST_HANA_PASSWORD="$(python3 -c 'import secrets; print("Datus9_" + secrets.token_hex(18))')" || return 1
    HANA_NIGHTLY_GENERATED_PASSWORD=1
  fi
  export DATUS_TEST_HANA_PASSWORD
  if [ "${GITHUB_ACTIONS:-false}" = "true" ]; then
    printf '::add-mask::%s\n' "$DATUS_TEST_HANA_PASSWORD"
  fi
  export HANA_HOST_PORT="${HANA_HOST_PORT:-23942}"
  export HANA_HOST=127.0.0.1 HANA_PORT="$HANA_HOST_PORT"
  export HANA_USER=DATUS_TEST HANA_SCHEMA=DATUS_TEST
  export HANA_PASSWORD="$DATUS_TEST_HANA_PASSWORD" HANA_ENCRYPT=false
  export HANA_REQUIRE_AGENT_E2E=1
  export HANA_AGENT_E2E_ARTIFACT_DIR="${REPO_ROOT}/test-results/hana"
  unset HANA_USERKEY HANA_DATABASE
  # Reuse the adapter's Linux/x86_64, RAM/disk and kernel prerequisite checks.
  # The helper only stages this run's bootstrap files; it never changes sysctls.
  sudo -n --preserve-env=DATUS_TEST_HANA_PASSWORD,HANA_MEMORY_LIMIT_GIB,HANA_MIN_FREE_DISK_GIB \
    python3 "$state_root/scripts/prepare_express.py"
}

vision_nightly_state_root() {
  local project_name
  project_name="$(compose_project_name "Self-hosted Vision Tests")" || return 1
  printf '%s/datus-agent-nightly-vision-%s-%s-%s\n' "${RUNNER_TEMP:-${TMPDIR:-/tmp}}" "$project_name" "${GITHUB_RUN_ID:-local}" "${GITHUB_RUN_ATTEMPT:-0}"
}

cleanup_vision_nightly_environment() {
  local state_root artifact_root cleanup_status=0
  state_root="$(vision_nightly_state_root)" || return 1
  [ -f "$state_root/evidence.json" ] || return 0
  uv run python ci/self_hosted_vision.py cleanup --work "$state_root" >>"$LOG_FILE" 2>&1 || cleanup_status=1
  artifact_root="${REPO_ROOT}/nightly-vision-evidence/$(compose_project_name "Self-hosted Vision Tests")"
  mkdir -p "$artifact_root" || return 1
  cp "$state_root/evidence.json" "$artifact_root/evidence.json" || cleanup_status=1
  if [ -f "$state_root/server.log" ]; then
    cp "$state_root/server.log" "$artifact_root/server.log" || cleanup_status=1
  fi
  # Runtime configuration may contain an externally supplied authenticated URL.
  rm -f "$state_root/environment.sh" || cleanup_status=1
  return "$cleanup_status"
}

run_self_hosted_vision_suite() {
  local state_root started_at prepare_status
  if ! should_run_group "Self-hosted Vision Tests"; then
    started_at="$(utc_now)"
    manifest_record_suite "Self-hosted Vision Tests" blocking command skipped 0 "$started_at" "$started_at"
    return 0
  fi
  state_root="$(vision_nightly_state_root)" || { test_exit_code=1; return 0; }
  started_at="$(utc_now)"
  # Provision before run_logged performs collection: absent configuration must
  # never turn this required real-model case into a collection-time skip.
  (umask 077; uv run python ci/self_hosted_vision.py prepare --work "$state_root" \
    --cache "${NIGHTLY_HOME}/vision-models" --memory "${DATUS_NIGHTLY_VISION_MEMORY:-8g}" \
    --cpus "${DATUS_NIGHTLY_VISION_CPUS:-4}" --ready-timeout "${DATUS_NIGHTLY_VISION_READY_TIMEOUT:-600}") 2>&1 | tee -a "$LOG_FILE"
  prepare_status=${PIPESTATUS[0]}
  if [ "$prepare_status" -ne 0 ] || [ ! -f "$state_root/environment.sh" ]; then
    test_exit_code=1
    manifest_record_suite "Self-hosted Vision Tests" blocking provisioning failed 1 "$started_at" "$(utc_now)"
    cleanup_vision_nightly_environment || test_exit_code=1
    return 0
  fi
  # shellcheck source=/dev/null
  source "$state_root/environment.sh"
  run_logged "Self-hosted Vision Tests" run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest tests/integration/models/test_custom_model_preflight.py::test_self_hosted_model_reads_code_from_image -p ci.pytest_fail_on_skip_plugin --fail-on-skip --tb=short --verbose --timeout=600 --timeout-method=thread
  cleanup_vision_nightly_environment || test_exit_code=1
}

finish_compose_suite() {
  local group_name="$1"
  local compose_file="$2"
  local project_name="$3"
  local previous_test_exit_code="$test_exit_code"
  local cleanup_status
  if [ "$group_name" = "HANA Agent Tests" ]; then
    cleanup_hana_nightly_environment
    cleanup_status=$?
  else
    compose_down "$compose_file" "$project_name"
    cleanup_status=$?
  fi
  if [ "$previous_test_exit_code" -ne 0 ]; then
    test_exit_code="$previous_test_exit_code"
  fi
  return "$cleanup_status"
}

cleanup_all() {
  set +e
  if [ "${NIGHTLY_SKIP_MANIFEST_FINALIZE:-0}" != "1" ]; then
    manifest_finalize
    provider_coverage_finalize
    failure_classification_finalize
    collect_nightly_trace_diagnostics
    collect_nightly_process_evaluation
  fi
  restore_agent_test_config
  rm -f "$AGENT_TEST_CONFIG_BACKUP"
  cleanup_gaussdb_tls_host_artifacts
  if validate_pytest_basetemp "$NIGHTLY_PYTEST_BASETEMP"; then
    rm -rf "$NIGHTLY_PYTEST_BASETEMP"
  fi
  cleanup_all_compose
  local compose_cleanup_status=$?
  cleanup_vision_nightly_environment
  local vision_cleanup_status=$?
  "$REPO_ROOT/ci/cleanup-run-testcontainers.sh"
  local containers_cleanup_status=$?
  if [ "$compose_cleanup_status" -ne 0 ]; then
    return "$compose_cleanup_status"
  fi
  if [ "$vision_cleanup_status" -ne 0 ]; then
    return "$vision_cleanup_status"
  fi
  return "$containers_cleanup_status"
}

if [ "${1:-}" = "--cleanup-only" ]; then
  NIGHTLY_SKIP_MANIFEST_FINALIZE=1
  cleanup_all
  cleanup_status=$?
  exit "$cleanup_status"
fi

handle_interrupt() {
  cleanup_all
  exit 130
}

finalize_nightly_exit() {
  local initial_status="$1" cleanup_status final_status
  # cleanup_all records this value in the manifest before teardown, and teardown
  # (e.g. HANA cleanup) may change test_exit_code; compare against the recorded one.
  local recorded_exit_code="${test_exit_code:-$initial_status}"
  trap - EXIT
  cleanup_all
  cleanup_status=$?
  final_status="$initial_status"
  # Preserve the original failing code; a cleanup failure can only turn success
  # into failure, never replace the first failure or make it green.
  if [ "$final_status" -eq 0 ] && [ "$cleanup_status" -ne 0 ]; then
    final_status="$cleanup_status"
  fi
  # cleanup_all finalized the evidence before tearing resources down. When the
  # outcome changed afterwards, rewrite the manifest and its derived reports so
  # they carry the final exit code instead of the pre-cleanup one.
  if [ "${NIGHTLY_SKIP_MANIFEST_FINALIZE:-0}" != "1" ] && [ "$final_status" -ne "$recorded_exit_code" ]; then
    test_exit_code="$final_status"
    NIGHTLY_MANIFEST_FINALIZED=0
    PROVIDER_COVERAGE_MANIFEST_FINALIZED=0
    NIGHTLY_FAILURE_CLASSIFICATION_FINALIZED=0
    manifest_finalize
    provider_coverage_finalize
    failure_classification_finalize
  fi
  python3 - "${NIGHTLY_CLEANUP_STATUS_FILE:-${REPO_ROOT}/nightly-cleanup-status.json}" \
    "$initial_status" "$cleanup_status" "$final_status" <<'CLEANUP_STATUS'
import json
import sys
from pathlib import Path

initial, cleanup, final = map(int, sys.argv[2:])
Path(sys.argv[1]).write_text(json.dumps({
    "status": "passed" if final == 0 else "failed",
    "cleanup_status": "passed" if cleanup == 0 else "failed",
    "initial_exit_code": initial,
    "cleanup_exit_code": cleanup,
    "final_exit_code": final,
}, indent=2) + "\n")
CLEANUP_STATUS
  if [ "$?" -ne 0 ] && [ "$final_status" -eq 0 ]; then
    final_status=1
  fi
  if [ -n "${GITHUB_OUTPUT:-}" ]; then
    # This final value supersedes the pre-cleanup result written by main.
    printf 'test_exit_code=%s\n' "$final_status" >> "$GITHUB_OUTPUT" || {
      if [ "$final_status" -eq 0 ]; then final_status=1; fi
    }
  fi
  exit "$final_status"
}

trap 'finalize_nightly_exit "$?"' EXIT
trap handle_interrupt INT TERM
rm -f "$AGENT_TEST_CONFIG_BACKUP"

export DATUS_STRICT_NIGHTLY_REQUIREMENTS="${DATUS_STRICT_NIGHTLY_REQUIREMENTS:-1}"
export ADAPTERS_PG="${ADAPTERS_PG:-1}"
export ADAPTERS_MYSQL="${ADAPTERS_MYSQL:-1}"
export ADAPTERS_CH="${ADAPTERS_CH:-1}"
export ADAPTERS_SR="${ADAPTERS_SR:-1}"
export ADAPTERS_DORIS="${ADAPTERS_DORIS:-1}"
export ADAPTERS_TRINO="${ADAPTERS_TRINO:-1}"
export ADAPTERS_GP="${ADAPTERS_GP:-1}"
export ADAPTERS_HIVE="${ADAPTERS_HIVE:-1}"
export ADAPTERS_SPARK="${ADAPTERS_SPARK:-1}"
export ADAPTERS_GAUSSDB="${ADAPTERS_GAUSSDB:-1}"
export SUPERSET_PORT="${SUPERSET_PORT:-18088}"
export SUPERSET_POSTGRES_HOST="${SUPERSET_POSTGRES_HOST:-127.0.0.1}"
export SUPERSET_POSTGRES_PORT="${SUPERSET_POSTGRES_PORT:-15433}"
export SUPERSET_URL="${SUPERSET_URL:-http://127.0.0.1:${SUPERSET_PORT}}"
export SUPERSET_USER="${SUPERSET_USER:-admin}"
export SUPERSET_PASS="${SUPERSET_PASS:-admin}"
export GRAFANA_PORT="${GRAFANA_PORT:-13000}"
export GRAFANA_POSTGRES_HOST="${GRAFANA_POSTGRES_HOST:-127.0.0.1}"
export GRAFANA_POSTGRES_PORT="${GRAFANA_POSTGRES_PORT:-15435}"
export GRAFANA_URL="${GRAFANA_URL:-http://127.0.0.1:${GRAFANA_PORT}}"
export GRAFANA_USER="${GRAFANA_USER:-admin}"
export GRAFANA_PASS="${GRAFANA_PASS:-admin123}"
export AIRFLOW_HOST_PORT="${AIRFLOW_HOST_PORT:-18080}"
export AIRFLOW_URL="${AIRFLOW_URL:-http://127.0.0.1:${AIRFLOW_HOST_PORT}/api/v1}"
export AIRFLOW_USER="${AIRFLOW_USER:-admin}"
export AIRFLOW_USERNAME="${AIRFLOW_USERNAME:-$AIRFLOW_USER}"
export AIRFLOW_PASSWORD="${AIRFLOW_PASSWORD:-admin}"

if [ "${NIGHTLY_FORCE_ADAPTER_ENV:-1}" = "1" ]; then
  export POSTGRESQL_HOST=localhost
  export POSTGRESQL_HOST_PORT="${POSTGRESQL_HOST_PORT:-25432}"
  export POSTGRESQL_PORT="$POSTGRESQL_HOST_PORT"
  export POSTGRESQL_USER=test_user
  export POSTGRESQL_PASSWORD=test_password
  export POSTGRESQL_DATABASE=test
  export POSTGRESQL_SCHEMA=public

  export MYSQL_HOST=localhost
  export MYSQL_HOST_PORT="${MYSQL_HOST_PORT:-23306}"
  export MYSQL_PORT="$MYSQL_HOST_PORT"
  export MYSQL_USER=test_user
  export MYSQL_PASSWORD=test_password
  export MYSQL_DATABASE=test

  export CLICKHOUSE_HTTP_HOST_PORT="${CLICKHOUSE_HTTP_HOST_PORT:-28123}"
  export CLICKHOUSE_NATIVE_HOST_PORT="${CLICKHOUSE_NATIVE_HOST_PORT:-29000}"
  export CLICKHOUSE_HOST=127.0.0.1
  export CLICKHOUSE_PORT="$CLICKHOUSE_HTTP_HOST_PORT"
  export CLICKHOUSE_USER=default_user
  export CLICKHOUSE_PASSWORD=default_test
  export CLICKHOUSE_DATABASE=default_test
  # Compose uses HTTP; let the adapter's HTTP defaults apply.
  unset CLICKHOUSE_PROTOCOL CLICKHOUSE_VERIFY CLICKHOUSE_CA_CERT

  export STARROCKS_QUERY_HOST_PORT="${STARROCKS_QUERY_HOST_PORT:-29030}"
  export STARROCKS_HTTP_HOST_PORT="${STARROCKS_HTTP_HOST_PORT:-28030}"
  export STARROCKS_HOST=127.0.0.1
  export STARROCKS_PORT="$STARROCKS_QUERY_HOST_PORT"
  export STARROCKS_USER=root
  export STARROCKS_PASSWORD=
  export STARROCKS_CATALOG=default_catalog
  export STARROCKS_DATABASE=test

  export DORIS_QUERY_HOST_PORT="${DORIS_QUERY_HOST_PORT:-29031}"
  export DORIS_HTTP_HOST_PORT="${DORIS_HTTP_HOST_PORT:-28031}"
  export DORIS_HOST=127.0.0.1
  export DORIS_PORT="$DORIS_QUERY_HOST_PORT"
  export DORIS_USER=root
  export DORIS_PASSWORD=
  export DORIS_CATALOG=internal
  export DORIS_DATABASE=test

  export TIDB_HOST_PORT="${TIDB_HOST_PORT:-24000}"
  export TIDB_STATUS_HOST_PORT="${TIDB_STATUS_HOST_PORT:-20080}"
  export TIDB_HOST=127.0.0.1
  export TIDB_PORT="$TIDB_HOST_PORT"
  export TIDB_USER=root
  export TIDB_PASSWORD=
  export TIDB_DATABASE=test

  export TRINO_HOST_PORT="${TRINO_HOST_PORT:-0}"
  export TRINO_HOST=127.0.0.1
  export TRINO_PORT="$TRINO_HOST_PORT"
  export TRINO_USER=trino
  export TRINO_PASSWORD=
  export TRINO_HTTP_SCHEME=http
  unset TRINO_VERIFY TRINO_CA_CERT

  export GREENPLUM_HOST_PORT="${GREENPLUM_HOST_PORT:-15434}"
  export GREENPLUM_HOST=localhost
  export GREENPLUM_PORT="$GREENPLUM_HOST_PORT"
  export GREENPLUM_USER=gpadmin
  export GREENPLUM_PASSWORD=pivotal
  export GREENPLUM_DATABASE=postgres
  export GREENPLUM_SCHEMA=public

  export HIVE_METASTORE_HOST_PORT="${HIVE_METASTORE_HOST_PORT:-29083}"
  export HIVE_THRIFT_HOST_PORT="${HIVE_THRIFT_HOST_PORT:-21000}"
  export HIVE_WEBUI_HOST_PORT="${HIVE_WEBUI_HOST_PORT:-21002}"
  export HIVE_HOST=localhost
  export HIVE_PORT="$HIVE_THRIFT_HOST_PORT"
  export HIVE_USERNAME=hive
  export HIVE_PASSWORD=
  export HIVE_DATABASE=default

  export SPARK_THRIFT_HOST_PORT="${SPARK_THRIFT_HOST_PORT:-31000}"
  export SPARK_UI_HOST_PORT="${SPARK_UI_HOST_PORT:-24040}"
  export SPARK_HOST=localhost
  export SPARK_PORT="$SPARK_THRIFT_HOST_PORT"
  export SPARK_USER=spark
  export SPARK_PASSWORD=
  export SPARK_DATABASE=default
  export SPARK_AUTH_MECHANISM=NONE
fi

run_logged_unfiltered() {
  local group_name="$1"
  shift

  log ""
  log "=== ${group_name} ==="
  local started_at
  started_at="$(utc_now)"
  collect_pytest_suite "$group_name" "$@"
  local execution_report=""
  if command_contains_pytest "$@"; then
    local execution_dir="${PRODUCT_EXECUTION_DIR:-${NIGHTLY_MANIFEST_FILE}.execution}"
    mkdir -p "$execution_dir"
    execution_report="${execution_dir}/${group_name//[^A-Za-z0-9_-]/_}.json"
    rm -f "$execution_report"
    set -- "$@" -p ci.pytest_gate_plugin --gate-report "$execution_report"
    # Unit suites include deliberately platform/optional-dependency gated tests.
    # Every selected nightly integration/product case is required to execute.
    if [ "$group_name" != "Full Unit Tests" ]; then
      # Dedicated groups may already carry this explicit option.
      if [[ " $* " != *" --fail-on-skip "* ]]; then
        set -- "$@" -p ci.pytest_fail_on_skip_plugin --fail-on-skip
      fi
    fi
  fi
  local trace_expected=0
  if nightly_trace_expected_for_group "$group_name"; then
    trace_expected=1
  fi
  PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}" \
    DATUS_NIGHTLY_SUITE_NAME="$group_name" \
    DATUS_NIGHTLY_TRACE_EXPECTED="$trace_expected" \
    DATUS_NIGHTLY_TRACE_REFERENCES_FILE="$NIGHTLY_TRACE_REFERENCES_FILE" \
    DATUS_NIGHTLY_PROCESS_EVIDENCE_DIR="${NIGHTLY_PROCESS_EVIDENCE_DIR:-}" \
    "$@" 2>&1 | tee -a "$LOG_FILE"
  local cmd_status=${PIPESTATUS[0]}
  local ended_at
  ended_at="$(utc_now)"
  last_command_exit_code="$cmd_status"
  if [ "$cmd_status" -ne 0 ]; then
    test_exit_code="$cmd_status"
  fi
  local status="passed"
  if [ "$cmd_status" -ne 0 ]; then
    status="failed"
  fi
  manifest_record_suite "$group_name" "blocking" "command" "$status" "$cmd_status" "$started_at" "$ended_at" "$@"
  if [ -n "$execution_report" ]; then
    if [ ! -s "$execution_report" ]; then
      log "ERROR: missing execution evidence for ${group_name}"
      test_exit_code=1
    else
      manifest_update record-execution --output "$NIGHTLY_MANIFEST_FILE" --name "$group_name" --execution-report "$execution_report"
    fi
  fi
  return 0
}

run_postgresql_storage_tests() {
  # The adapter labels its pgvector container with this run ID. cleanup_all
  # removes those containers on exit, including interrupted runs. Starting a
  # second cleanup container makes the whole session depend on Ryuk startup.
  if [ -n "${DATUS_TEST_RUN_ID:-}" ]; then
    TESTCONTAINERS_RYUK_DISABLED=true "$@"
  else
    "$@"
  fi
}

run_logged() {
  local group_name="$1"
  shift
  if ! should_run_group "$group_name"; then
    log ""
    log "=== Skipping ${group_name} (NIGHTLY_GROUP_FILTER=${NIGHTLY_GROUP_FILTER}) ==="
    last_command_exit_code=0
    local now
    now="$(utc_now)"
    manifest_record_suite "$group_name" "blocking" "command" "skipped" 0 "$now" "$now" "$@"
    return 0
  fi

  run_logged_unfiltered "$group_name" "$@"
}

run_logged_warn_only_unfiltered() {
  local group_name="$1"
  shift

  log ""
  log "=== ${group_name} (warn-only) ==="
  local started_at
  started_at="$(utc_now)"
  collect_pytest_suite "$group_name" "$@"
  local execution_report=""
  if command_contains_pytest "$@"; then
    local execution_dir="${NIGHTLY_MANIFEST_FILE}.execution"
    mkdir -p "$execution_dir"
    execution_report="${execution_dir}/${group_name//[^A-Za-z0-9_-]/_}.json"
    rm -f "$execution_report"
    set -- "$@" -p ci.pytest_gate_plugin --gate-report "$execution_report"
  fi
  local trace_expected=0
  if nightly_trace_expected_for_group "$group_name"; then
    trace_expected=1
  fi
  PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}" \
    DATUS_NIGHTLY_SUITE_NAME="$group_name" \
    DATUS_NIGHTLY_TRACE_EXPECTED="$trace_expected" \
    DATUS_NIGHTLY_TRACE_REFERENCES_FILE="$NIGHTLY_TRACE_REFERENCES_FILE" \
    DATUS_NIGHTLY_PROCESS_EVIDENCE_DIR="${NIGHTLY_PROCESS_EVIDENCE_DIR:-}" \
    "$@" 2>&1 | tee -a "$LOG_FILE"
  local cmd_status=${PIPESTATUS[0]}
  local ended_at
  ended_at="$(utc_now)"
  last_command_exit_code="$cmd_status"
  if [ "$cmd_status" -ne 0 ]; then
    log "WARNING: ${group_name} failed with exit code ${cmd_status}; continuing because this group is non-blocking."
  fi
  local status="passed"
  if [ "$cmd_status" -ne 0 ]; then
    status="failed"
  fi
  manifest_record_suite "$group_name" "warn-only" "command" "$status" "$cmd_status" "$started_at" "$ended_at" "$@"
  if [ -s "$execution_report" ]; then
    manifest_update record-execution --output "$NIGHTLY_MANIFEST_FILE" --name "$group_name" --execution-report "$execution_report"
  fi
  return 0
}

run_logged_warn_only() {
  local group_name="$1"
  shift
  if ! should_run_group "$group_name"; then
    log ""
    log "=== Skipping ${group_name} (NIGHTLY_GROUP_FILTER=${NIGHTLY_GROUP_FILTER}) ==="
    last_command_exit_code=0
    local now
    now="$(utc_now)"
    manifest_record_suite "$group_name" "warn-only" "command" "skipped" 0 "$now" "$now" "$@"
    return 0
  fi

  run_logged_warn_only_unfiltered "$group_name" "$@"
}

compose_up() {
  local project_name="$1"
  local compose_file="$2"
  shift 2
  if [ ! -f "$compose_file" ]; then
    echo "Missing compose file: $compose_file" | tee -a "$LOG_FILE" >&2
    test_exit_code=1
    return 1
  fi
  compose_cmd "$project_name" "$compose_file" up -d --build "$@" 2>&1 | tee -a "$LOG_FILE"
  local cmd_status=${PIPESTATUS[0]}
  if [ "$cmd_status" -ne 0 ]; then
    test_exit_code="$cmd_status"
    return 1
  fi
  return 0
}

wait_for_service_health() {
  local project_name="$1"
  local compose_file="$2"
  local service_name="$3"
  local timeout_seconds="$4"
  local container_id=""
  local has_health=""
  local status=""
  local deadline=$((SECONDS + timeout_seconds))

  container_id="$(compose_cmd "$project_name" "$compose_file" ps -q "$service_name")"
  if [ -z "$container_id" ]; then
    echo "No container found for service '$service_name' in $compose_file (project=$project_name)" | tee -a "$LOG_FILE" >&2
    compose_cmd "$project_name" "$compose_file" ps 2>&1 | tee -a "$LOG_FILE" || true
    test_exit_code=1
    return 1
  fi
  has_health="$(docker inspect --format '{{if .State.Health}}1{{else}}0{{end}}' "$container_id" 2>/dev/null || echo 0)"

  while [ "$SECONDS" -lt "$deadline" ]; do
    status="$(docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "$container_id" 2>/dev/null || echo unknown)"
    if [ "$status" = "healthy" ]; then
      log "Service '$service_name' is $status"
      return 0
    fi
    if [ "$has_health" != "1" ] && [ "$status" = "running" ]; then
      log "Service '$service_name' is running and has no container healthcheck"
      return 0
    fi
    sleep 5
  done

  echo "Timed out waiting for service '$service_name' from $compose_file (project=$project_name)" | tee -a "$LOG_FILE" >&2
  compose_cmd "$project_name" "$compose_file" ps 2>&1 | tee -a "$LOG_FILE" || true
  compose_cmd "$project_name" "$compose_file" logs --tail=200 2>&1 | tee -a "$LOG_FILE" || true
  test_exit_code=1
  return 1
}

dump_compose_diagnostics() {
  local project_name="$1"
  local compose_file="$2"
  local group_name="$3"

  log ""
  log "=== ${group_name} Service Diagnostics (project=${project_name}) ==="
  compose_cmd "$project_name" "$compose_file" ps 2>&1 | tee -a "$LOG_FILE" || true
  compose_cmd "$project_name" "$compose_file" logs --tail=200 2>&1 | tee -a "$LOG_FILE" || true
}

can_bind_host_port() {
  local port="$1"

  python3 - "$port" "${2:-0.0.0.0}" <<'PY'
import socket
import sys

port = int(sys.argv[1])
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((sys.argv[2], port))
finally:
    sock.close()
PY
}

log_host_port_owner() {
  local port="$1"

  if command -v lsof >/dev/null 2>&1; then
    lsof -nP -iTCP:"$port" -sTCP:LISTEN 2>&1 | tee -a "$LOG_FILE" || true
  fi
  if command -v ss >/dev/null 2>&1; then
    ss -H -ltnp "sport = :$port" 2>&1 | tee -a "$LOG_FILE" || true
  fi
  if ! command -v lsof >/dev/null 2>&1 && ! command -v ss >/dev/null 2>&1; then
    netstat -an 2>/dev/null | grep "[.:]${port}[[:space:]].*LISTEN" | tee -a "$LOG_FILE" || true
  fi
}

compose_host_port_specs() {
  local group_name="$1"

  case "$group_name" in
    "Superset Product Tests" | "Superset Product Tests - "* | "BI Orchestration Contracts")
      printf 'Superset web:%s\nSuperset PostgreSQL:%s\n' "${SUPERSET_PORT:-18088}" "${SUPERSET_POSTGRES_PORT:-15433}"
      ;;
    "Grafana Nightly Tests")
      printf 'Grafana web:%s\nGrafana PostgreSQL:%s\n' "${GRAFANA_PORT:-13000}" "${GRAFANA_POSTGRES_PORT:-15435}"
      ;;
    "Airflow Nightly Tests")
      printf 'Airflow web:%s\n' "${AIRFLOW_HOST_PORT:-18080}"
      ;;
    "PostgreSQL Adapter Tests")
      printf 'PostgreSQL:%s\n' "${POSTGRESQL_HOST_PORT:-${POSTGRESQL_PORT:-25432}}"
      ;;
    "MySQL Adapter Tests")
      printf 'MySQL:%s\n' "${MYSQL_HOST_PORT:-${MYSQL_PORT:-23306}}"
      ;;
    "ClickHouse Adapter Tests")
      printf 'ClickHouse HTTP:%s\nClickHouse native:%s\n' "${CLICKHOUSE_HTTP_HOST_PORT:-28123}" "${CLICKHOUSE_NATIVE_HOST_PORT:-29000}"
      ;;
    "StarRocks Adapter Tests")
      printf 'StarRocks query:%s\nStarRocks HTTP:%s\n' "${STARROCKS_QUERY_HOST_PORT:-29030}" "${STARROCKS_HTTP_HOST_PORT:-28030}"
      ;;
    "Doris Adapter Tests")
      printf 'Doris query:%s\nDoris HTTP:%s\n' "${DORIS_QUERY_HOST_PORT:-29031}" "${DORIS_HTTP_HOST_PORT:-28031}"
      ;;
    "TiDB Adapter Tests")
      printf 'TiDB query:%s\nTiDB status:%s\n' "${TIDB_HOST_PORT:-24000}" "${TIDB_STATUS_HOST_PORT:-20080}"
      ;;
    "Trino Adapter Tests")
      printf 'Trino HTTP:%s\n' "${TRINO_HOST_PORT:-0}"
      ;;
    "Greenplum Adapter Tests")
      printf 'Greenplum:%s\n' "${GREENPLUM_HOST_PORT:-15434}"
      ;;
    "Hive Adapter Tests")
      printf 'Hive metastore:%s\nHive thrift:%s\nHive web UI:%s\n' "${HIVE_METASTORE_HOST_PORT:-29083}" "${HIVE_THRIFT_HOST_PORT:-21000}" "${HIVE_WEBUI_HOST_PORT:-21002}"
      ;;
    "Spark Adapter Tests")
      printf 'Spark thrift:%s\nSpark UI:%s\n' "${SPARK_THRIFT_HOST_PORT:-31000}" "${SPARK_UI_HOST_PORT:-24040}"
      ;;
    "HANA Agent Tests")
      printf 'HANA SQL:%s\n' "${HANA_HOST_PORT:-23942}"
      ;;
  esac
}

check_compose_host_ports_available() {
  local group_name="$1"
  local failed=0
  local spec
  local label
  local port

  local bind_address=0.0.0.0
  if [ "$group_name" = "Trino Adapter Tests" ] && [ "${NIGHTLY_FORCE_ADAPTER_ENV:-1}" = "1" ]; then
    bind_address=127.0.0.1
  fi

  while IFS= read -r spec; do
    [ -n "$spec" ] || continue
    label="${spec%%:*}"
    port="${spec##*:}"
    if [ -z "$port" ]; then
      continue
    fi
    if ! can_bind_host_port "$port" "$bind_address"; then
      echo "Host port is already in use for ${group_name}: ${label} port ${port}" | tee -a "$LOG_FILE" >&2
      log_host_port_owner "$port"
      failed=1
    fi
  done < <(compose_host_port_specs "$group_name")

  if [ "$failed" -ne 0 ]; then
    test_exit_code=1
    return 1
  fi
  return 0
}

wait_for_tcp_readiness() {
  local label="$1"
  local host="$2"
  local port="$3"
  local timeout_seconds="${4:-300}"
  local deadline=$((SECONDS + timeout_seconds))
  local probe_output="${RUNNER_TEMP:-${TMPDIR:-/tmp}}/datus-${label//[^A-Za-z0-9_-]/_}-tcp-readiness-${GITHUB_RUN_ID:-$$}.log"

  log "Waiting for ${label} TCP readiness at ${host}:${port}"
  while [ "$SECONDS" -lt "$deadline" ]; do
    if python3 - "$host" "$port" >"$probe_output" 2>&1 <<'PY'; then
import socket
import sys

host = sys.argv[1]
port = int(sys.argv[2])
with socket.create_connection((host, port), timeout=5):
    pass
PY
      log "${label} TCP readiness probe succeeded"
      return 0
    fi
    sleep 5
  done

  echo "Timed out waiting for ${label} TCP readiness at ${host}:${port}" | tee -a "$LOG_FILE" >&2
  if [ -s "$probe_output" ]; then
    log "Last ${label} TCP readiness probe output:"
    sed 's/^/  /' "$probe_output" | tee -a "$LOG_FILE"
  fi
  test_exit_code=1
  return 1
}

wait_for_http_readiness() {
  local label="$1"
  local url="$2"
  local timeout_seconds="${3:-300}"
  local deadline=$((SECONDS + timeout_seconds))
  local probe_output="${RUNNER_TEMP:-${TMPDIR:-/tmp}}/datus-${label//[^A-Za-z0-9_-]/_}-http-readiness-${GITHUB_RUN_ID:-$$}.log"

  log "Waiting for ${label} HTTP readiness at ${url}"
  while [ "$SECONDS" -lt "$deadline" ]; do
    if python3 - "$url" >"$probe_output" 2>&1 <<'PY'; then
import sys
import urllib.request

url = sys.argv[1]
request = urllib.request.Request(url, headers={"User-Agent": "datus-nightly-readiness"})
with urllib.request.urlopen(request, timeout=10) as response:
    status = response.getcode()
    if status < 200 or status >= 400:
        raise RuntimeError(f"unexpected HTTP status {status}")
PY
      log "${label} HTTP readiness probe succeeded"
      return 0
    fi
    sleep 5
  done

  echo "Timed out waiting for ${label} HTTP readiness at ${url}" | tee -a "$LOG_FILE" >&2
  if [ -s "$probe_output" ]; then
    log "Last ${label} HTTP readiness probe output:"
    sed 's/^/  /' "$probe_output" | tee -a "$LOG_FILE"
  fi
  test_exit_code=1
  return 1
}

wait_for_mysql_client_readiness() {
  local timeout_seconds="${1:-300}"
  local deadline=$((SECONDS + timeout_seconds))
  local probe_output="${RUNNER_TEMP:-${TMPDIR:-/tmp}}/datus-mysql-readiness-${GITHUB_RUN_ID:-$$}.log"

  log "Waiting for MySQL client readiness at ${MYSQL_HOST:-localhost}:${MYSQL_PORT:-3306}/${MYSQL_DATABASE:-test}"
  while [ "$SECONDS" -lt "$deadline" ]; do
    if uv run python - <<'PY' >"$probe_output" 2>&1; then
import os

import pymysql

conn = pymysql.connect(
    host=os.getenv("MYSQL_HOST", "localhost"),
    port=int(os.getenv("MYSQL_PORT", "3306")),
    user=os.getenv("MYSQL_USER", "test_user"),
    password=os.getenv("MYSQL_PASSWORD", "test_password"),
    database=os.getenv("MYSQL_DATABASE", "test"),
    charset="utf8mb4",
    autocommit=True,
    connect_timeout=5,
    read_timeout=5,
    write_timeout=5,
)
try:
    with conn.cursor() as cursor:
        cursor.execute("SELECT 1")
        row = cursor.fetchone()
        if not row or row[0] != 1:
            raise RuntimeError(f"unexpected readiness result: {row!r}")
finally:
    conn.close()
PY
      log "MySQL client readiness probe succeeded"
      return 0
    fi
    sleep 5
  done

  echo "Timed out waiting for MySQL client readiness" | tee -a "$LOG_FILE" >&2
  if [ -s "$probe_output" ]; then
    log "Last MySQL readiness probe output:"
    sed 's/^/  /' "$probe_output" | tee -a "$LOG_FILE"
  fi
  test_exit_code=1
  return 1
}

wait_for_starrocks_client_readiness() {
  local timeout_seconds="${1:-300}"
  local deadline=$((SECONDS + timeout_seconds))
  local probe_output="${RUNNER_TEMP:-${TMPDIR:-/tmp}}/datus-starrocks-readiness-${GITHUB_RUN_ID:-$$}.log"

  log "Waiting for StarRocks client readiness at ${STARROCKS_HOST:-127.0.0.1}:${STARROCKS_PORT:-9030}/${STARROCKS_DATABASE:-test}"
  while [ "$SECONDS" -lt "$deadline" ]; do
    if uv run python - <<'PY' >"$probe_output" 2>&1; then
import os

import pymysql


def quote_identifier(identifier: str) -> str:
    return "`" + identifier.replace("`", "``") + "`"


def is_alive(value) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


ACCESS_DENIED_ERROR_CODES = {1045, 1227, 5203}
database = os.getenv("STARROCKS_DATABASE", "test")
probe_table = f"__datus_starrocks_readiness_probe_{os.getpid()}"
conn = pymysql.connect(
    host=os.getenv("STARROCKS_HOST", "127.0.0.1"),
    port=int(os.getenv("STARROCKS_PORT", "9030")),
    user=os.getenv("STARROCKS_USER", "root"),
    password=os.getenv("STARROCKS_PASSWORD", ""),
    charset="utf8mb4",
    autocommit=True,
    connect_timeout=5,
    read_timeout=5,
    write_timeout=5,
)
try:
    with conn.cursor() as cursor:
        cursor.execute("SELECT 1")
        row = cursor.fetchone()
        if not row or row[0] != 1:
            raise RuntimeError(f"unexpected SELECT 1 result: {row!r}")

        try:
            cursor.execute("SHOW BACKENDS")
        except pymysql.err.OperationalError as exc:
            # StarRocks 5203 is the privilege-denied error seen when SHOW BACKENDS
            # lacks SYSTEM OPERATE/NODE privileges; MySQL 1045/1227 are equivalent
            # access-denied signals for this optional backend-status probe.
            error_code = exc.args[0] if exc.args else None
            if error_code not in ACCESS_DENIED_ERROR_CODES:
                raise
        else:
            rows = cursor.fetchall()
            columns = [description[0] for description in cursor.description or []]
            alive_index = next((index for index, column in enumerate(columns) if column.lower() == "alive"), None)
            if alive_index is None:
                raise RuntimeError(f"SHOW BACKENDS did not return an Alive column: {columns!r}")
            alive_rows = [row for row in rows if is_alive(row[alive_index])]
            if not alive_rows:
                raise RuntimeError(f"SHOW BACKENDS has no alive backend: columns={columns!r} rows={rows!r}")

        if database:
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS {quote_identifier(database)}")
            cursor.execute(f"USE {quote_identifier(database)}")
            cursor.execute(
                f"""
                CREATE TABLE {quote_identifier(probe_table)} (
                    `id` INT
                )
                ENGINE=OLAP
                DUPLICATE KEY(`id`)
                DISTRIBUTED BY HASH(`id`) BUCKETS 1
                PROPERTIES ("replication_num" = "1")
                """
            )
            cursor.execute(f"DROP TABLE IF EXISTS {quote_identifier(probe_table)}")
finally:
    conn.close()
PY
      log "StarRocks client readiness probe succeeded"
      return 0
    fi
    sleep 5
  done

  echo "Timed out waiting for StarRocks client readiness" | tee -a "$LOG_FILE" >&2
  if [ -s "$probe_output" ]; then
    log "Last StarRocks readiness probe output:"
    sed 's/^/  /' "$probe_output" | tee -a "$LOG_FILE"
  fi
  test_exit_code=1
  return 1
}

wait_for_doris_client_readiness() {
  local timeout_seconds="${1:-600}"

  uv run --no-sync python "$DB_ADAPTERS_ROOT/datus-doris/scripts/wait_for_doris.py" \
    --timeout "$timeout_seconds" 2>&1 | tee -a "$LOG_FILE"
  local status=${PIPESTATUS[0]}
  if [ "$status" -ne 0 ]; then
    test_exit_code="$status"
    return "$status"
  fi
  return 0
}

resolve_trino_published_port() {
  local group="Trino Adapter Tests" project binding
  project="$(compose_project_name "$group")" || return 1
  binding="$(compose_cmd "$project" "$TRINO_COMPOSE" port trino 8080)" || return 1
  if [[ ! "$binding" =~ ^127\.0\.0\.1:([0-9]+)$ ]] || [ "${BASH_REMATCH[1]}" -le 0 ] || [ "${BASH_REMATCH[1]}" -gt 65535 ]; then
    log "Invalid published Trino port for $project: $binding"
    return 1
  fi
  export TRINO_PORT="${BASH_REMATCH[1]}"
  log "Trino client will use $binding"
}

wait_for_trino_client_readiness() {
  local timeout_seconds="${1:-300}"
  local deadline=$((SECONDS + timeout_seconds))
  local probe_output="${RUNNER_TEMP:-${TMPDIR:-/tmp}}/datus-trino-readiness-${GITHUB_RUN_ID:-$$}.log"
  local remaining_seconds

  while [ "$SECONDS" -lt "$deadline" ]; do
    remaining_seconds=$((deadline - SECONDS))
    if python3 - "$remaining_seconds" <<'PYTRINO' >"$probe_output" 2>&1; then
import os
import signal
import subprocess
import sys

probe = """
from datus_trino import TrinoConnector
from datus_trino.testing import config_from_env

conn = TrinoConnector(config_from_env())
try:
    if not conn.test_connection():
        raise RuntimeError("Trino readiness query failed")
finally:
    conn.close()
"""
# Bound uv startup, the driver query and cleanup together. A separate process
# group lets expiry stop both uv and its Python child on Linux and macOS.
process = subprocess.Popen(["uv", "run", "--no-sync", "python", "-c", probe], start_new_session=True)
try:
    status = process.wait(timeout=float(sys.argv[1]))
except subprocess.TimeoutExpired:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()
    print("Trino readiness attempt exceeded the remaining deadline", file=sys.stderr)
    status = 124
sys.exit(status)
PYTRINO
      log "Trino client readiness probe succeeded"
      return 0
    fi
    remaining_seconds=$((deadline - SECONDS))
    if [ "$remaining_seconds" -gt 0 ]; then
      sleep "$((remaining_seconds < 5 ? remaining_seconds : 5))"
    fi
  done

  echo "Timed out waiting for Trino client readiness" | tee -a "$LOG_FILE" >&2
  if [ -s "$probe_output" ]; then
    sed 's/^/  /' "$probe_output" | tee -a "$LOG_FILE"
  fi
  test_exit_code=1
  return 1
}

wait_for_compose_client_readiness() {
  local group_name="$1"
  local airflow_base

  case "$group_name" in
    "Superset Product Tests" | "Superset Product Tests - "* | "BI Orchestration Contracts")
      wait_for_http_readiness "Superset" "${SUPERSET_URL%/}/health" 300
      ;;
    "Grafana Nightly Tests")
      wait_for_http_readiness "Grafana" "${GRAFANA_URL%/}/api/health" 300
      ;;
    "Airflow Nightly Tests")
      airflow_base="${AIRFLOW_URL%/}"
      airflow_base="${airflow_base%/api/v1}"
      wait_for_http_readiness "Airflow" "${airflow_base}/api/v1/health" 300
      ;;
    "PostgreSQL Adapter Tests")
      wait_for_tcp_readiness "PostgreSQL" "${POSTGRESQL_HOST:-localhost}" "${POSTGRESQL_PORT:-5432}" 300
      ;;
    "MySQL Adapter Tests")
      wait_for_mysql_client_readiness 300
      ;;
    "ClickHouse Adapter Tests")
      wait_for_tcp_readiness "ClickHouse" "${CLICKHOUSE_HOST:-127.0.0.1}" "${CLICKHOUSE_PORT:-8123}" 300
      ;;
    "StarRocks Adapter Tests")
      wait_for_starrocks_client_readiness 300
      ;;
    "Doris Adapter Tests")
      wait_for_doris_client_readiness "${DORIS_READY_TIMEOUT:-600}"
      ;;
    "TiDB Adapter Tests")
      wait_for_http_readiness "TiDB" "http://${TIDB_HOST:-127.0.0.1}:${TIDB_STATUS_HOST_PORT:-20080}/status" 300
      ;;
    "Trino Adapter Tests")
      if [ "${NIGHTLY_FORCE_ADAPTER_ENV:-1}" = "1" ]; then
        resolve_trino_published_port || return 1
      fi
      wait_for_trino_client_readiness 300
      ;;
    "Greenplum Adapter Tests")
      wait_for_tcp_readiness "Greenplum" "${GREENPLUM_HOST:-localhost}" "${GREENPLUM_PORT:-5432}" 300
      ;;
    "Hive Adapter Tests")
      wait_for_tcp_readiness "HiveServer2" "${HIVE_HOST:-localhost}" "${HIVE_PORT:-10000}" 300
      ;;
    "Spark Adapter Tests")
      wait_for_tcp_readiness "Spark Thrift" "${SPARK_HOST:-localhost}" "${SPARK_PORT:-10000}" 300
      ;;
    "HANA Agent Tests")
      local hana_state
      hana_state="$(hana_nightly_state_root)" || return 1
      uv run --no-sync python - "$hana_state/scripts/wait_for_hana.py" <<'PYHANA' || return 1
import runpy
import sys

from datus_db_core import DatusDbException

try:
    runpy.run_path(sys.argv[1], run_name="__main__")
except DatusDbException as exc:
    # The helper uses hdbcli for SYSTEM provisioning. Its final SELECT through
    # the dedicated user's connector can time out even after Docker reports healthy.
    detail = str(exc)
    if "HANA connection failed (code=-10807)" not in detail or "[89012] Socket recv timeout" not in detail:
        raise
    from datus_hana import HanaConnector
    from datus_hana.testing import config_from_env

    print("HANA dedicated-user SQL probe timed out after provisioning; checking it once more", flush=True)
    if not HanaConnector(config_from_env()).test_connection():
        raise RuntimeError("HANA readiness query did not return 1") from exc
PYHANA
      # The reference query uses datus-hana/hdbcli. The native metric query
      # needs the SAP ODBC library in the pytest process on the Docker host.
      if [ -z "${DOSI_HANA_ODBC_DRIVER:-}" ]; then
        compose_cmd "$(compose_project_name "$group_name")" "$HANA_COMPOSE" exec -T --user hxeadm hana \
          cat /usr/sap/HXE/HDB90/exe/libodbcHDB.so > "$hana_state/libodbcHDB.so" || return 1
        test -s "$hana_state/libodbcHDB.so" || return 1
        export HANA_TEST_ODBC_DRIVER="$hana_state/libodbcHDB.so"
      fi
      ;;
  esac
}


run_hive_adapter_tests() {
  local connections_file
  local suite_status

  connections_file="$(mktemp "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/datus-agent-hive-connections.XXXXXX")" || return 1
  # JSON is valid YAML and avoids interpolating connection values into shell code.
  if ! python3 - "$connections_file" <<'PYHIVE'
import json
import os
import sys
from pathlib import Path

profile = {
    "type": "hive",
    "server_type": "hive",
    "host": os.environ.get("HIVE_HOST", "localhost"),
    "port": int(os.environ.get("HIVE_PORT", "10000")),
    "username": os.environ.get("HIVE_USERNAME", "hive"),
    "password": os.environ.get("HIVE_PASSWORD", ""),
    "database": os.environ.get("HIVE_DATABASE", "default"),
}
Path(sys.argv[1]).write_text(json.dumps({"datasources": {"hive": profile}}), encoding="utf-8")
PYHIVE
  then
    rm -f -- "$connections_file"
    return 1
  fi

  run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env \
    DOSI_TEST_HIVE_CONNECTIONS="$connections_file" DOSI_TEST_HIVE_CONNECTION=hive \
    "$@"
  suite_status=$?
  rm -f -- "$connections_file"
  return "$suite_status"
}

run_gaussdb_adapter_tests() {
  local project_name
  local tls_rootcert
  local suite_status

  project_name="$(compose_project_name "GaussDB Adapter Tests")"
  cleanup_gaussdb_tls_host_artifacts
  GAUSSDB_TLS_HOST_DIR="$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/datus-agent-gaussdb-tls.XXXXXX")" || return 1
  tls_rootcert="$GAUSSDB_TLS_HOST_DIR/ca.crt"

  if ! compose_cmd "$project_name" "$GAUSSDB_COMPOSE" cp gaussdb:/gaussdb-tls/ca.crt "$tls_rootcert"; then
    cleanup_gaussdb_tls_host_artifacts
    return 1
  fi
  # `docker compose cp` preserves the container file's mode (644); the GaussDB
  # libpq refuses a root cert unless it is u=rw(600) or tighter.
  chmod 600 "$tls_rootcert"

  run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env \
    DATUS_TEST_LAYER=nightly \
    GAUSSDB_SSLMODE=verify-ca \
    GAUSSDB_SSLROOTCERT="$tls_rootcert" \
    "$@"
  suite_status=$?

  cleanup_gaussdb_tls_host_artifacts
  return "$suite_status"
}

run_compose_suite() {
  local group_name="$1"
  local compose_file="$2"
  shift 2
  local service_specs=()
  local project_name
  local started_at
  started_at="$(utc_now)"

  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
    service_specs+=("$1")
    shift
  done
  if [ "${1:-}" != "--" ]; then
    echo "Internal error: missing -- before command for ${group_name}" | tee -a "$LOG_FILE" >&2
    test_exit_code=1
    return 0
  fi
  shift

  if ! should_run_group "$group_name"; then
    log ""
    log "=== Skipping ${group_name} (NIGHTLY_GROUP_FILTER=${NIGHTLY_GROUP_FILTER}) ==="
    local now
    now="$(utc_now)"
    manifest_record_suite "$group_name" "blocking" "compose" "skipped" 0 "$now" "$now" "$@"
    return 0
  fi

  if [ "$group_name" = "HANA Agent Tests" ]; then
    local HANA_TEST_ODBC_DRIVER=""
    if ! prepare_hana_nightly_environment; then
      log "HANA Docker prerequisites or bootstrap preparation failed"
      test_exit_code=1
      manifest_record_suite "$group_name" "blocking" "compose" "failed" 1 "$started_at" "$(utc_now)" "$@"
      cleanup_hana_nightly_environment || test_exit_code=1
      return 0
    fi
    compose_file="$HANA_COMPOSE"
  fi

  project_name="$(compose_project_name "$group_name")"
  local host_ports
  host_ports="$(compose_host_port_specs "$group_name")"
  manifest_record_compose_project "$group_name" "$project_name" "$compose_file" "$host_ports"
  log ""
  log "=== Starting ${group_name} Services (project=${project_name}) ==="
  log "Compose file: ${compose_file}"
  log "Host ports:"
  printf '%s\n' "$host_ports" | sed 's/^/  /' | tee -a "$LOG_FILE"

  if ! compose_down "$compose_file" "$project_name"; then
    if [ "$test_exit_code" -eq 0 ]; then test_exit_code=1; fi
    manifest_record_suite "$group_name" "blocking" "compose" "failed" 1 "$started_at" "$(utc_now)" "$@"
    return 0
  fi
  if [ "$group_name" = "Trino Adapter Tests" ] && [ "${NIGHTLY_FORCE_ADAPTER_ENV:-1}" = "1" ] &&
    [ "${TRINO_HOST_PORT:-0}" != "0" ] && ! can_bind_host_port "$TRINO_HOST_PORT" 127.0.0.1 2>/dev/null; then
    log "Trino port $TRINO_HOST_PORT is occupied; Docker will allocate a port for $project_name"
    export TRINO_HOST_PORT=0
  fi
  if ! check_compose_host_ports_available "$group_name"; then
    log "Skipping ${group_name} startup because required host ports are unavailable"
    manifest_record_suite "$group_name" "blocking" "compose" "failed" "$test_exit_code" "$started_at" "$(utc_now)" "$@"
    finish_compose_suite "$group_name" "$compose_file" "$project_name" || {
      if [ "$test_exit_code" -eq 0 ]; then test_exit_code=1; fi
    }
    return 0
  fi

  if ! compose_up "$project_name" "$compose_file"; then
    finish_compose_suite "$group_name" "$compose_file" "$project_name" || {
      if [ "$test_exit_code" -eq 0 ]; then test_exit_code=1; fi
    }
    manifest_record_suite "$group_name" "blocking" "compose" "failed" "$test_exit_code" "$started_at" "$(utc_now)" "$@"
    return 0
  fi

  local spec
  for spec in "${service_specs[@]}"; do
    local service_name="${spec%%:*}"
    local timeout_seconds="${spec##*:}"
    if ! wait_for_service_health "$project_name" "$compose_file" "$service_name" "$timeout_seconds"; then
      finish_compose_suite "$group_name" "$compose_file" "$project_name" || {
        if [ "$test_exit_code" -eq 0 ]; then test_exit_code=1; fi
      }
      manifest_record_suite "$group_name" "blocking" "compose" "failed" "$test_exit_code" "$started_at" "$(utc_now)" "$@"
      return 0
    fi
  done

  if ! wait_for_compose_client_readiness "$group_name"; then
    dump_compose_diagnostics "$project_name" "$compose_file" "$group_name"
    test_exit_code=1
    finish_compose_suite "$group_name" "$compose_file" "$project_name" || {
      if [ "$test_exit_code" -eq 0 ]; then test_exit_code=1; fi
    }
    manifest_record_suite "$group_name" "blocking" "compose" "failed" "$test_exit_code" "$started_at" "$(utc_now)" "$@"
    return 0
  fi

  if [ "$group_name" = "Trino Adapter Tests" ] && [ "${NIGHTLY_FORCE_ADAPTER_ENV:-1}" = "1" ]; then
    host_ports="Trino HTTP:$TRINO_PORT"
    manifest_record_compose_project "$group_name" "$project_name" "$compose_file" "$host_ports"
  fi
  NIGHTLY_CURRENT_COMPOSE_FILE="$compose_file"
  NIGHTLY_CURRENT_COMPOSE_PROJECT="$project_name"
  NIGHTLY_CURRENT_HOST_PORTS="$host_ports"
  run_logged "$group_name" "$@"
  NIGHTLY_CURRENT_COMPOSE_FILE=""
  NIGHTLY_CURRENT_COMPOSE_PROJECT=""
  NIGHTLY_CURRENT_HOST_PORTS=""
  if [ "$last_command_exit_code" -ne 0 ]; then
    dump_compose_diagnostics "$project_name" "$compose_file" "$group_name"
  fi

  log ""
  log "=== Stopping ${group_name} Services (project=${project_name}) ==="
  if ! finish_compose_suite "$group_name" "$compose_file" "$project_name"; then
    if [ "$test_exit_code" -eq 0 ]; then test_exit_code=1; fi
    manifest_record_suite "$group_name" "blocking" "compose" "failed" 1 "$started_at" "$(utc_now)" "$@"
  fi
  return 0
}

# Reuse the normal Nightly environments for an explicit branch evaluation.
# Dedicated node suites must retain their service setup instead of being
# silently deselected from the broad product group.
PRODUCT_E2E_ROOTS=("${NIGHTLY_PYTEST_ROOTS[@]}")
PRODUCT_REQUIRED_ARGS=()
PRODUCT_EXECUTION_DIR=""
DASHBOARD_MARK_EXPR="nightly and not product_e2e"
if [ -n "${PRODUCT_TEST_BASE_REF:-}" ]; then
  uv run python ci/plan-product-tests.py --base-ref "$PRODUCT_TEST_BASE_REF" --output ci/product-test-plan.json || exit 1
  mapfile -t PRODUCT_E2E_ROOTS < <(uv run python -c 'import json,sys; sys.stdout.write("\n".join(json.load(open("ci/product-test-plan.json"))["live_targets"]))')
  PRODUCT_EXECUTION_DIR=$(mktemp -d "${REPO_ROOT}/ci/product-execution.XXXXXX") || exit 1
  NIGHTLY_GROUP_FILTER=$(uv run python -c 'import json; from ci.harness.test_plan import product_group_filter; print(product_group_filter(json.load(open("ci/product-test-plan.json"))))') || exit 1
  PRODUCT_REQUIRED_ARGS=(-p ci.pytest_fail_on_skip_plugin --fail-on-skip)
  if [[ "Superset Product Tests" =~ $NIGHTLY_GROUP_FILTER ]]; then
    DASHBOARD_MARK_EXPR="nightly"
  fi
  log "Required product evaluation groups: $NIGHTLY_GROUP_FILTER"
fi

NIGHTLY_STARTED_AT="$(utc_now)"
export NIGHTLY_STARTED_AT
rm -f "$NIGHTLY_TRACE_REFERENCES_FILE" "$NIGHTLY_TRACE_SUMMARY_FILE" "$NIGHTLY_PROCESS_DIAGNOSTICS_FILE" \
  "$NIGHTLY_PROCESS_EVALUATION_FILE" "$NIGHTLY_PROCESS_SUMMARY_FILE"
# Process evidence is diagnostic: an unsafe directory disables it instead of
# stopping the nightly run.
if validated_process_evidence_dir="$(validate_process_evidence_dir "$NIGHTLY_PROCESS_EVIDENCE_DIR")"; then
  NIGHTLY_PROCESS_EVIDENCE_DIR="$validated_process_evidence_dir"
  rm -rf "$NIGHTLY_PROCESS_EVIDENCE_DIR"
else
  log "WARNING: process evidence disabled; refusing to use NIGHTLY_PROCESS_EVIDENCE_DIR=$NIGHTLY_PROCESS_EVIDENCE_DIR"
  NIGHTLY_PROCESS_EVIDENCE_DIR=""
fi
export NIGHTLY_PROCESS_EVIDENCE_DIR

prepare_nightly_case_scope || exit 1
manifest_init

log "Nightly log: $LOG_FILE"
log "Nightly manifest: $NIGHTLY_MANIFEST_FILE"
log "Nightly failure classification: $NIGHTLY_FAILURE_CLASSIFICATION_FILE"
log "Nightly trace references: $NIGHTLY_TRACE_REFERENCES_FILE"
log "Nightly trace summary: $NIGHTLY_TRACE_SUMMARY_FILE"
log "Nightly process diagnostics: $NIGHTLY_PROCESS_DIAGNOSTICS_FILE"
log "Nightly process evaluation: $NIGHTLY_PROCESS_EVALUATION_FILE ($NIGHTLY_PROCESS_SUMMARY_FILE)"
log "DB_ADAPTERS_ROOT=$DB_ADAPTERS_ROOT"
log "BI_ADAPTERS_ROOT=$BI_ADAPTERS_ROOT"
log "SCHEDULER_ADAPTERS_ROOT=$SCHEDULER_ADAPTERS_ROOT"
log "STORAGE_ADAPTERS_ROOT=$STORAGE_ADAPTERS_ROOT"
log "NIGHTLY_HOME=$NIGHTLY_HOME"
log "DATUS_TEST_PROJECT_NAME=$DATUS_TEST_PROJECT_NAME"
log "UNIT_TEST_HOME=$UNIT_TEST_HOME"
log "NIGHTLY_PYTEST_BASETEMP=$NIGHTLY_PYTEST_BASETEMP"
log "NIGHTLY_PYTEST_ROOTS=${NIGHTLY_PYTEST_ROOTS[*]}"
log "NIGHTLY_COMPOSE_PROJECT_PREFIX=$NIGHTLY_COMPOSE_PROJECT_PREFIX"
log "SUPERSET_URL=$SUPERSET_URL SUPERSET_PORT=$SUPERSET_PORT SUPERSET_POSTGRES_HOST=$SUPERSET_POSTGRES_HOST SUPERSET_POSTGRES_PORT=$SUPERSET_POSTGRES_PORT"
log "GRAFANA_URL=$GRAFANA_URL GRAFANA_PORT=$GRAFANA_PORT GRAFANA_POSTGRES_HOST=$GRAFANA_POSTGRES_HOST GRAFANA_POSTGRES_PORT=$GRAFANA_POSTGRES_PORT"
log "AIRFLOW_URL=$AIRFLOW_URL AIRFLOW_HOST_PORT=$AIRFLOW_HOST_PORT"
log "POSTGRESQL_HOST=${POSTGRESQL_HOST:-} POSTGRESQL_PORT=${POSTGRESQL_PORT:-} POSTGRESQL_HOST_PORT=${POSTGRESQL_HOST_PORT:-}"
log "MYSQL_HOST=${MYSQL_HOST:-} MYSQL_PORT=${MYSQL_PORT:-} MYSQL_HOST_PORT=${MYSQL_HOST_PORT:-}"
log "CLICKHOUSE_HOST=${CLICKHOUSE_HOST:-} CLICKHOUSE_PORT=${CLICKHOUSE_PORT:-} CLICKHOUSE_HTTP_HOST_PORT=${CLICKHOUSE_HTTP_HOST_PORT:-} CLICKHOUSE_NATIVE_HOST_PORT=${CLICKHOUSE_NATIVE_HOST_PORT:-}"
log "STARROCKS_HOST=${STARROCKS_HOST:-} STARROCKS_PORT=${STARROCKS_PORT:-} STARROCKS_QUERY_HOST_PORT=${STARROCKS_QUERY_HOST_PORT:-} STARROCKS_HTTP_HOST_PORT=${STARROCKS_HTTP_HOST_PORT:-}"
log "TIDB_HOST=${TIDB_HOST:-} TIDB_PORT=${TIDB_PORT:-} TIDB_STATUS_HOST_PORT=${TIDB_STATUS_HOST_PORT:-}"
log "DORIS_HOST=${DORIS_HOST:-} DORIS_PORT=${DORIS_PORT:-} DORIS_QUERY_HOST_PORT=${DORIS_QUERY_HOST_PORT:-} DORIS_HTTP_HOST_PORT=${DORIS_HTTP_HOST_PORT:-}"
log "TRINO_HOST=${TRINO_HOST:-} TRINO_PORT=${TRINO_PORT:-}"
log "GREENPLUM_HOST=${GREENPLUM_HOST:-} GREENPLUM_PORT=${GREENPLUM_PORT:-} GREENPLUM_HOST_PORT=${GREENPLUM_HOST_PORT:-}"
log "HIVE_HOST=${HIVE_HOST:-} HIVE_PORT=${HIVE_PORT:-} HIVE_METASTORE_HOST_PORT=${HIVE_METASTORE_HOST_PORT:-} HIVE_THRIFT_HOST_PORT=${HIVE_THRIFT_HOST_PORT:-} HIVE_WEBUI_HOST_PORT=${HIVE_WEBUI_HOST_PORT:-}"
log "SPARK_HOST=${SPARK_HOST:-} SPARK_PORT=${SPARK_PORT:-} SPARK_THRIFT_HOST_PORT=${SPARK_THRIFT_HOST_PORT:-} SPARK_UI_HOST_PORT=${SPARK_UI_HOST_PORT:-}"
if [ -n "$NIGHTLY_GROUP_FILTER" ]; then
  log "NIGHTLY_GROUP_FILTER=$NIGHTLY_GROUP_FILTER"
fi

if ! prepare_nightly_langfuse_tracing; then
  test_exit_code=1
  exit "$test_exit_code"
fi

validate_nightly_group_filter || exit 1
validate_pytest_basetemp "$NIGHTLY_PYTEST_BASETEMP" || exit 1
rm -rf "$NIGHTLY_PYTEST_BASETEMP"
if [ -n "${PYTEST_ADDOPTS:-}" ]; then
  export PYTEST_ADDOPTS="${PYTEST_ADDOPTS} --basetemp=$NIGHTLY_PYTEST_BASETEMP -p ci.pytest_trace_reference_plugin --no-showlocals"
else
  export PYTEST_ADDOPTS="--basetemp=$NIGHTLY_PYTEST_BASETEMP -p ci.pytest_trace_reference_plugin --no-showlocals"
fi
require_docker_runtime || exit "$test_exit_code"

run_logged_unfiltered "Flaky Registry Check" uv run python ci/check_flaky_registry.py --registry ci/flaky-registry.yml --strict

validate_unit_test_home "$UNIT_TEST_HOME" || exit 1
rm -rf "$UNIT_TEST_HOME"
UNIT_TEST_TARGETS=(tests/unit_tests/)
if should_run_group "Core Acceptance Tests"; then
  # Core Acceptance checks this same source-tree snapshot with strict skip handling.
  UNIT_TEST_TARGETS+=(--deselect tests/unit_tests/tools/registry/test_capabilities.py::test_generated_catalog_matches_source)
fi
# This host also runs other repositories and database containers. CPU-based
# auto workers exhausted RAM; keep the limit with the suite on every runner.
run_logged "Full Unit Tests" run_with_agent_home "$UNIT_TEST_HOME" "$UNIT_TEST_PROJECT_ROOT" env DATUS_TEST_LAYER=unit uv run pytest "${UNIT_TEST_TARGETS[@]}" -m "not nightly and not quarantine" --tb=short --verbose --timeout=300 --dist=loadscope -n "${NIGHTLY_UNIT_WORKERS:-2}"

ensure_nightly_kb_data

run_logged "MCP Server Tests" run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/integration/tools/test_mcp_server.py --tb=short --verbose --timeout=60 --timeout-method=thread

run_logged "Gen Agent Tests" run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/integration/agent/test_semantic_modeling_agentic.py \
  --deselect tests/integration/agent/test_semantic_modeling_agentic.py::test_dosi_authoring_validates_reconciles_and_queries_without_llm \
  --deselect tests/integration/agent/test_semantic_modeling_agentic.py::test_semantic_modeling_authors_one_queryable_dosi_model_with_real_llm \
  --tb=short --verbose --timeout=600 --timeout-method=thread --reruns 1 --reruns-delay 5

if [ -n "${PRODUCT_TEST_BASE_REF:-}" ]; then
  # These local decision contracts are deterministic and have no live-model markers.
  run_logged "Project Decision Tests" run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run python -m pytest -m "not nightly and not quarantine" tests/integration/agent/test_project_decision_tools.py tests/unit_tests/agent/node/test_decision_analysis_agentic_node.py "${PRODUCT_REQUIRED_ARGS[@]}" --tb=short --verbose --timeout=300 --timeout-method=thread
fi

run_logged "Core Acceptance Tests" run_with_agent_home "${NIGHTLY_HOME}/core-acceptance/home" "${NIGHTLY_HOME}/core-acceptance/workspace" env DATUS_TEST_LAYER=nightly uv run python -m pytest tests/unit_tests/tools/registry/test_capabilities.py::test_generated_catalog_matches_source tests/integration/storage/test_platform_doc_acceptance.py tests/integration/agent/test_core_acceptance.py tests/integration/agent/test_datasource_switch_acceptance.py tests/integration/api/test_chat_acceptance.py tests/integration/api/test_semantic_session_acceptance.py tests/integration/agent/test_semantic_modeling_agentic.py::test_dosi_authoring_validates_reconciles_and_queries_without_llm -p ci.pytest_fail_on_skip_plugin --fail-on-skip --tb=short --verbose --timeout=600 --timeout-method=thread "--basetemp=${NIGHTLY_PYTEST_BASETEMP}/core-acceptance"
run_logged "Core Real Model Tests" run_with_agent_home "${NIGHTLY_HOME}/core-real-model/home" "${NIGHTLY_HOME}/core-real-model/workspace" env DATUS_TEST_LAYER=nightly uv run python -m pytest tests/integration/agent/test_core_live.py -p ci.pytest_fail_on_skip_plugin --fail-on-skip --tb=short --verbose --timeout=600 --timeout-method=thread "--basetemp=${NIGHTLY_PYTEST_BASETEMP}/core-real-model"
run_logged "PostgreSQL Agent Storage Tests" run_with_agent_home "${NIGHTLY_HOME}/postgresql-agent-storage/home" "${NIGHTLY_HOME}/postgresql-agent-storage/workspace" env DATUS_TEST_LAYER=nightly uv run python -m pytest tests/integration/storage/test_postgresql_semantic_kb.py tests/integration/storage/test_postgresql_feedback_store.py -p ci.pytest_fail_on_skip_plugin --fail-on-skip --tb=short --verbose --timeout=600 --timeout-method=thread "--basetemp=${NIGHTLY_PYTEST_BASETEMP}/postgresql-agent-storage"
run_logged "SQL Policy Plugin Tests" run_with_agent_home "${NIGHTLY_HOME}/sql-policy-plugin/home" "${NIGHTLY_HOME}/sql-policy-plugin/workspace" env DATUS_TEST_LAYER=nightly uv run python -m pytest tests/integration/plugins/test_sql_policy_plugin.py::test_managed_sql_policy_enforces_sql_semantic_and_api_reads tests/integration/plugins/test_sql_policy_plugin.py::test_deepseek_http_chat_returns_only_policy_scoped_rows -p ci.pytest_fail_on_skip_plugin --fail-on-skip --tb=short --verbose --timeout=600 --timeout-method=thread "--basetemp=${NIGHTLY_PYTEST_BASETEMP}/sql-policy-plugin"
run_logged "Semantic Modeling Product Tests" run_with_agent_home "${NIGHTLY_HOME}/semantic-modeling-product/home" "${NIGHTLY_HOME}/semantic-modeling-product/workspace" env DATUS_TEST_LAYER=nightly uv run python -m pytest tests/integration/agent/test_semantic_modeling_agentic.py::test_semantic_modeling_authors_one_queryable_dosi_model_with_real_llm -p ci.pytest_fail_on_skip_plugin --fail-on-skip --tb=short --verbose --timeout=600 --timeout-method=thread "--basetemp=${NIGHTLY_PYTEST_BASETEMP}/semantic-modeling-product"

run_logged "Reference Template Nightly Tests" run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/integration/tools/test_reference_template.py --tb=short --verbose --timeout=600 --timeout-method=thread --reruns 1 --reruns-delay 5

run_logged "Web UI Nightly Tests" run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/regression/test_regression_web_e2e.py --tb=short --verbose --timeout=300 --timeout-method=thread --reruns 1 --reruns-delay 5

# These suites are not skipped. They are run by dedicated groups above/below
# so the broad "tests/" collection used by Main/Product E2E does not duplicate
# them before their required server/compose setup is ready.
NIGHTLY_DEDICATED_SUITE_DESELECTS=(
  --deselect tests/integration/cli/test_init_live.py
  --deselect tests/integration/models/test_deepseek_capacity_live.py
  --deselect tests/integration/tools/test_mcp_server.py
  --deselect tests/integration/agent/test_semantic_modeling_agentic.py
  --deselect tests/integration/agent/test_gen_dashboard_agentic.py
  --deselect tests/integration/agent/test_scheduler_agentic.py
  --deselect tests/integration/tools/test_bi_dashboard.py
  --deselect tests/integration/tools/test_bi_chart_lifecycle.py
  --deselect tests/integration/plugins/test_dashboard_bootstrap_plugin.py
  --deselect tests/integration/plugins/test_sql_policy_plugin.py
  --deselect tests/integration/storage/test_postgresql_semantic_kb.py
  --deselect tests/integration/storage/test_postgresql_feedback_store.py
  --deselect tests/integration/tools/test_bi_grafana.py
  --deselect tests/integration/tools/test_reference_template.py
  --deselect tests/integration/adapters/test_postgresql.py
  --deselect tests/integration/adapters/test_mysql.py
  --deselect tests/integration/adapters/test_clickhouse.py
  --deselect tests/integration/adapters/test_starrocks.py
  --deselect tests/integration/adapters/test_doris.py
  --deselect tests/integration/adapters/test_tidb.py
  --deselect tests/integration/adapters/test_trino.py
  --deselect tests/integration/adapters/test_greenplum.py
  --deselect tests/integration/adapters/test_hive.py
  --deselect tests/integration/tools/test_dosi_hive.py
  --deselect tests/integration/tools/test_hana_semantic_verification.py
  --deselect tests/integration/agent/test_hana_chat_agentic.py
  --deselect tests/integration/models/test_custom_model_preflight.py::test_self_hosted_model_reads_code_from_image
  --deselect tests/integration/adapters/test_spark.py
  --deselect tests/integration/adapters/test_gaussdb.py
  --deselect tests/regression/test_regression_web_e2e.py
)

if [ -z "${PRODUCT_TEST_BASE_REF:-}" ]; then
  NIGHTLY_DEDICATED_SUITE_DESELECTS+=(--deselect tests/integration/agent/test_core_live.py)
fi

run_logged "Main Nightly Tests" run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m "nightly and not provider_health and not product_e2e" "${NIGHTLY_PYTEST_ROOTS[@]}" "${NIGHTLY_DEDICATED_SUITE_DESELECTS[@]}" "${NIGHTLY_FREQUENCY_DESELECTS[@]}" "${NIGHTLY_OPTIONAL_CLOUD_IGNORES[@]}" --tb=short --verbose --timeout=300 --timeout-method=thread --reruns 1 --reruns-delay 5 --dist=loadscope -n auto

run_logged "Product E2E Nightly Tests" run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m "nightly and product_e2e and not provider_health" "${PRODUCT_E2E_ROOTS[@]}" "${PRODUCT_REQUIRED_ARGS[@]}" "${NIGHTLY_DEDICATED_SUITE_DESELECTS[@]}" "${NIGHTLY_FREQUENCY_DESELECTS[@]}" "${NIGHTLY_OPTIONAL_CLOUD_IGNORES[@]}" --tb=short --verbose --timeout=600 --timeout-method=thread --reruns 1 --reruns-delay 5

# Scheduled Nightly runs the explicit Superset export/bootstrap
# contracts. A targeted evaluation also retains the other affected node cases.
if [ -n "${PRODUCT_TEST_BASE_REF:-}" ]; then
  run_compose_suite "Superset Product Tests" "$SUPERSET_COMPOSE" "postgres:300" "superset:1200" -- run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run python -m pytest -m "$DASHBOARD_MARK_EXPR" tests/integration/tools/test_bi_chart_lifecycle.py tests/integration/plugins/test_dashboard_bootstrap_plugin.py tests/integration/agent/test_gen_dashboard_agentic.py tests/integration/tools/test_bi_dashboard.py -p ci.pytest_fail_on_skip_plugin --fail-on-skip --tb=short --verbose --timeout=600 --timeout-method=thread
else
  # Each contract gets a fresh global limiter bucket, metadata DB and volumes.
  # Keep Superset's production 50/s limit; earlier contracts must not consume
  # the next contract's budget or leak persisted dashboard/plugin state.
  run_compose_suite "Superset Product Tests - Chart Lifecycle" "$SUPERSET_COMPOSE" "postgres:300" "superset:1200" -- run_with_agent_home "${NIGHTLY_HOME}/superset-chart-lifecycle/home" "${NIGHTLY_HOME}/superset-chart-lifecycle/workspace" env DATUS_TEST_LAYER=nightly uv run python -m pytest tests/integration/tools/test_bi_chart_lifecycle.py::test_table_grouping_repair_and_deleted_chart_validation -p ci.pytest_fail_on_skip_plugin --fail-on-skip --tb=short --verbose --timeout=600 --timeout-method=thread "--basetemp=${NIGHTLY_PYTEST_BASETEMP}/superset-chart-lifecycle"
  run_compose_suite "Superset Product Tests - Bootstrap" "$SUPERSET_COMPOSE" "postgres:300" "superset:1200" -- run_with_agent_home "${NIGHTLY_HOME}/superset-bootstrap/home" "${NIGHTLY_HOME}/superset-bootstrap/workspace" env DATUS_TEST_LAYER=nightly uv run python -m pytest tests/integration/plugins/test_dashboard_bootstrap_plugin.py::test_dashboard_bootstrap_installs_plugin_and_exports_verified_superset_queries -p ci.pytest_fail_on_skip_plugin --fail-on-skip --tb=short --verbose --timeout=600 --timeout-method=thread "--basetemp=${NIGHTLY_PYTEST_BASETEMP}/superset-bootstrap"
  run_compose_suite "Superset Product Tests - Shortcut" "$SUPERSET_COMPOSE" "postgres:300" "superset:1200" -- run_with_agent_home "${NIGHTLY_HOME}/superset-shortcut/home" "${NIGHTLY_HOME}/superset-shortcut/workspace" env DATUS_TEST_LAYER=nightly uv run python -m pytest tests/integration/plugins/test_dashboard_bootstrap_plugin.py::test_bootstrap_bi_shortcut_persists_queryable_agent_pair -p ci.pytest_fail_on_skip_plugin --fail-on-skip --tb=short --verbose --timeout=600 --timeout-method=thread "--basetemp=${NIGHTLY_PYTEST_BASETEMP}/superset-shortcut"
  run_compose_suite "Superset Product Tests - Dashboard" "$SUPERSET_COMPOSE" "postgres:300" "superset:1200" -- run_with_agent_home "${NIGHTLY_HOME}/superset-dashboard/home" "${NIGHTLY_HOME}/superset-dashboard/workspace" env DATUS_TEST_LAYER=nightly uv run python -m pytest tests/integration/agent/test_gen_dashboard_agentic.py::TestGenDashboardAgenticExecution::test_creates_a_persisted_queryable_dashboard -p ci.pytest_fail_on_skip_plugin --fail-on-skip --tb=short --verbose --timeout=600 --timeout-method=thread "--basetemp=${NIGHTLY_PYTEST_BASETEMP}/superset-dashboard"
fi
run_compose_suite "BI Orchestration Contracts" "$SUPERSET_COMPOSE" "postgres:300" "superset:1200" -- run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run python -m pytest tests/integration/tools/test_bi_dashboard.py::TestPartialIntegration::test_workflow_without_llm --tb=short --verbose --timeout=600 --timeout-method=thread

run_compose_suite "Grafana Nightly Tests" "$GRAFANA_COMPOSE" "postgres:300" "grafana:600" -- run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/integration/tools/test_bi_grafana.py --tb=short --verbose --timeout=300 --timeout-method=thread --reruns 1 --reruns-delay 5

run_compose_suite "Airflow Nightly Tests" "$AIRFLOW_COMPOSE" "airflow:900" -- run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/integration/agent/test_scheduler_agentic.py "${PRODUCT_REQUIRED_ARGS[@]}" --tb=short --verbose --timeout=600 --timeout-method=thread --reruns 1 --reruns-delay 5

run_logged "PostgreSQL Storage Adapter Tests" run_postgresql_storage_tests env DATUS_TEST_LAYER=nightly uv run --no-sync pytest "$STORAGE_ADAPTERS_ROOT/datus-storage-postgresql/tests" --tb=short --verbose --timeout=300 --timeout-method=thread
run_compose_suite "PostgreSQL Adapter Tests" "$POSTGRES_COMPOSE" "postgres:300" -- run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/integration/adapters/test_postgresql.py --tb=short --verbose --timeout=300 --timeout-method=thread
run_compose_suite "MySQL Adapter Tests" "$MYSQL_COMPOSE" "mysql:300" -- run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/integration/adapters/test_mysql.py --tb=short --verbose --timeout=300 --timeout-method=thread
run_compose_suite "ClickHouse Adapter Tests" "$CLICKHOUSE_COMPOSE" "clickhouse:300" -- run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/integration/adapters/test_clickhouse.py --tb=short --verbose --timeout=300 --timeout-method=thread
run_compose_suite "StarRocks Adapter Tests" "$STARROCKS_COMPOSE" "starrocks:600" -- run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/integration/adapters/test_starrocks.py --tb=short --verbose --timeout=300 --timeout-method=thread
run_compose_suite "Doris Adapter Tests" "$DORIS_COMPOSE" "doris:600" -- run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/integration/adapters/test_doris.py --tb=short --verbose --timeout=300 --timeout-method=thread
run_compose_suite "TiDB Adapter Tests" "$TIDB_COMPOSE" "tidb:120" -- run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/integration/adapters/test_tidb.py --tb=short --verbose --timeout=300 --timeout-method=thread
run_compose_suite "Trino Adapter Tests" "$TRINO_COMPOSE" "trino:300" -- run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/integration/adapters/test_trino.py --tb=short --verbose --timeout=300 --timeout-method=thread
run_compose_suite "Greenplum Adapter Tests" "$GREENPLUM_COMPOSE" "greenplum:600" -- run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/integration/adapters/test_greenplum.py --tb=short --verbose --timeout=300 --timeout-method=thread
run_compose_suite "Hive Adapter Tests" "$HIVE_COMPOSE" "hive-metastore:600" "hive-server:900" -- run_hive_adapter_tests env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/integration/adapters/test_hive.py tests/integration/tools/test_dosi_hive.py --deselect tests/integration/tools/test_dosi_hive.py::test_native_inceptor_system_varchar2_metrics --tb=short --verbose --timeout=300 --timeout-method=thread
run_compose_suite "Spark Adapter Tests" "$SPARK_COMPOSE" "spark-thrift:900" -- run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/integration/adapters/test_spark.py --tb=short --verbose --timeout=300 --timeout-method=thread
run_compose_suite "GaussDB Adapter Tests" "$GAUSSDB_COMPOSE" "gaussdb:600" -- run_gaussdb_adapter_tests env DATUS_TEST_LAYER=nightly uv run pytest -m nightly tests/integration/adapters/test_gaussdb.py --tb=short --verbose --timeout=300 --timeout-method=thread

# Express has a dedicated memory budget and starts after other heavy services stop.
run_compose_suite "HANA Agent Tests" "$HANA_COMPOSE" "hana:1200" -- run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest tests/integration/tools/test_hana_semantic_verification.py tests/integration/agent/test_hana_chat_agentic.py -p ci.pytest_fail_on_skip_plugin --fail-on-skip --tb=short --verbose --timeout=600 --timeout-method=thread


run_logged "DeepSeek Init and Capacity Tests" run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly DATUS_RUN_LIVE_INIT=1 DATUS_RUN_LIVE_INIT_SCALE=1 DATUS_RUN_LIVE_CAPACITY=1 uv run pytest tests/integration/cli/test_init_live.py tests/integration/models/test_deepseek_capacity_live.py --tb=short --timeout=1200 --timeout-method=thread

run_logged "Provider Health Tests" run_with_agent_home "$NIGHTLY_HOME" "$NIGHTLY_PROJECT_ROOT" env DATUS_TEST_LAYER=nightly uv run pytest -m "nightly and provider_health" "${NIGHTLY_PYTEST_ROOTS[@]}" "${NIGHTLY_FREQUENCY_DESELECTS[@]}" "${NIGHTLY_OPTIONAL_CLOUD_IGNORES[@]}" --tb=short --verbose --timeout=300 --timeout-method=thread --reruns 1 --reruns-delay 5

run_logged_unfiltered "Flaky Log Classification" uv run python ci/check_flaky_registry.py --registry ci/flaky-registry.yml --log-file "$LOG_FILE" --warn-only

if [ -n "${PRODUCT_EXECUTION_DIR:-}" ]; then
  run_logged_unfiltered "Product Execution Evidence" uv run python ci/plan-product-tests.py --verify-execution "$PRODUCT_EXECUTION_DIR"
fi

collect_nightly_trace_diagnostics
collect_nightly_process_evaluation
if [ -z "$NIGHTLY_GROUP_FILTER" ] && [ -z "${PRODUCT_TEST_BASE_REF:-}" ]; then
  run_logged_unfiltered "Required E2E Evidence" uv run --no-sync python ci/harness/verify_nightly_e2e.py --manifest "$NIGHTLY_MANIFEST_FILE" --traces "$NIGHTLY_TRACE_SUMMARY_FILE"
fi
manifest_finalize
provider_coverage_finalize
failure_classification_finalize

if [ -n "${GITHUB_OUTPUT:-}" ]; then
  echo "log_file=$LOG_FILE" >> "$GITHUB_OUTPUT"
  echo "manifest_file=$NIGHTLY_MANIFEST_FILE" >> "$GITHUB_OUTPUT"
  echo "failure_classification_file=$NIGHTLY_FAILURE_CLASSIFICATION_FILE" >> "$GITHUB_OUTPUT"
  echo "provider_coverage_manifest_file=$PROVIDER_COVERAGE_MANIFEST_FILE" >> "$GITHUB_OUTPUT"
  echo "nightly_trace_references_file=$NIGHTLY_TRACE_REFERENCES_FILE" >> "$GITHUB_OUTPUT"
  echo "nightly_trace_summary_file=$NIGHTLY_TRACE_SUMMARY_FILE" >> "$GITHUB_OUTPUT"
  echo "nightly_process_diagnostics_file=$NIGHTLY_PROCESS_DIAGNOSTICS_FILE" >> "$GITHUB_OUTPUT"
  echo "nightly_process_evaluation_file=$NIGHTLY_PROCESS_EVALUATION_FILE" >> "$GITHUB_OUTPUT"
  echo "nightly_process_summary_file=$NIGHTLY_PROCESS_SUMMARY_FILE" >> "$GITHUB_OUTPUT"
  echo "test_exit_code=$test_exit_code" >> "$GITHUB_OUTPUT"
fi

exit "$test_exit_code"
