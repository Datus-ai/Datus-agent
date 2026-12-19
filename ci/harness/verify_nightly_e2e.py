"""Require successful, completed execution of each documented nightly E2E case."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci.harness.coverage_map import load_map  # noqa: E402


def verify(coverage, manifest, trace_rows):
    passing_executions = set()
    for suite in manifest.get("suites", []):
        if suite.get("mode") != "blocking":
            continue
        execution = suite.get("execution") or {}
        # A completed pytest session can contain both passes and failures.
        # Ignore interrupted sessions and failures outside pytest's case reports.
        outcomes = execution.get("outcomes", {})
        status = (suite.get("status"), execution.get("exit_code"))
        if execution.get("completed") is not True:
            continue
        if status != ("passed", 0) and not (status == ("failed", 1) and "failed" in outcomes.values()):
            continue
        passing_executions.update(
            (suite["name"], case)
            for case in set(execution.get("executed", [])) & set(execution.get("collected", []))
            if outcomes.get(case) == "passed"
        )

    passed = {case for _, case in passing_executions}
    failures = []
    checked = set()
    for group in coverage["flow_groups"].values():
        for flow in group["flows"]:
            flow_id = flow["id"]
            nightly = flow["coverage"]["nightly"]
            required = nightly.get("required_e2e", [])
            if not required and nightly.get("status") != "manual":
                failures.append(f"{flow_id}: no required E2E declared")
            for case in required:
                if not case.startswith(("tests/integration/", "tests/regression/")) or "::test_" not in case:
                    failures.append(f"{flow_id}: expected a concrete integration or regression test: {case}")
                elif case not in passed:
                    failures.append(f"{flow_id}: missing successful execution: {case}")
                checked.add(case)
    if not checked:
        failures.append("No E2E cases in the coverage map")
    if not any(
        row.get("outcome") == "passed"
        and row.get("trace_fetch_status") == "fetched"
        and row.get("trace_id")
        and row.get("observation_count", 0) > 0
        and row.get("nodeid") in checked
        and (row.get("suite"), row.get("nodeid")) in passing_executions
        for row in trace_rows
    ):
        failures.append("quality_and_ops.observability: no required passing E2E has a retrievable Langfuse trace")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    args = parser.parse_args()
    coverage = load_map()
    manifest = json.loads(args.manifest.read_text())
    traces = [json.loads(line) for line in args.traces.read_text().splitlines() if line.strip()]
    failures = verify(coverage, manifest, traces)
    for failure in failures:
        print(failure, file=sys.stderr)
    if failures:
        return 1
    print("All required nightly E2E cases passed with trace evidence.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
