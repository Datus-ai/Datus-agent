#!/usr/bin/env python3
"""Summarize nightly agent process evidence into JSONL details and a summary.

Inputs are the per-attempt JSON files written by ``ci.pytest_trace_reference_plugin``.
Each attempt is re-evaluated with the current judge, so attempts interrupted by
timeouts (still ``running``) are reported with an explicit evidence gap.

The summary is additive: ``--history-summary`` merges earlier summaries so a
multi-day view can be built from daily artifacts. This script is diagnostic
only and always exits successfully.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ci.nightly_process_judge import (  # noqa: E402
    DETERMINISTIC_ERROR_CATEGORIES,
    FINDING_TYPES,
    INLINE_READ,
    SCHEMA_VERSION,
    evaluate_attempt,
)

SUMMARY_SCHEMA_VERSION = 1
_KEY_FIELDS = ("run_id", "suite", "nodeid", "worker", "attempt")
_STEP_FIELDS = ("step", "run", "tool", "status", "pairing", "sql_scope", "input", "target", "error_category", "batch")
_FINDING_FIELDS = (
    "type",
    "reason",
    "reasons",
    "steps",
    "step",
    "run",
    "tool",
    "error_category",
    "same_input",
    "batches",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--trace-summary-jsonl", default="")
    parser.add_argument("--history-summary", action="append", default=[])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        rows = build_rows(
            load_attempts(Path(args.evidence_dir)),
            load_trace_rows(Path(args.trace_summary_jsonl)) if args.trace_summary_jsonl else [],
        )
        summary = build_summary(rows)
        for history in args.history_summary:
            previous = _load_json(Path(history))
            if previous is None:
                print(f"WARNING: skipping unreadable history summary: {history}", file=sys.stderr)
                continue
            try:
                summary = merge_summaries(summary, previous)
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                # A malformed history must not drop the current night's artifacts.
                print(f"WARNING: skipping invalid history summary {history}: {exc!r}", file=sys.stderr)
        write_jsonl(Path(args.output_jsonl), rows)
        write_json(Path(args.summary_json), summary)
    except Exception as exc:  # noqa: BLE001 - process diagnostics are non-blocking.
        print(f"WARNING: nightly process evaluation failed: {exc}", file=sys.stderr)
        return 0
    print(f"Generated nightly process evaluation: {args.output_jsonl} ({len(rows)} attempts), {args.summary_json}")
    return 0


def load_attempts(directory: Path) -> list[dict[str, Any]]:
    if not directory.is_dir():
        return []
    attempts = []
    for path in sorted(directory.glob("*.json")):
        payload = _load_json(path)
        if payload and payload.get("schema_version") == SCHEMA_VERSION:
            attempts.append(payload)
    return attempts


def load_trace_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def build_rows(attempts: list[dict[str, Any]], trace_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    observed = _observed_traces(trace_rows)
    rows = []
    for attempt in attempts:
        row = sanitize_attempt(attempt)
        row["evaluation"] = sanitize_evaluation(evaluate_attempt(row))
        trace = row["trace"]
        trace["observed"] = (
            any(observed.get(trace_id) for trace_id in trace["trace_ids"]) if trace["trace_ids"] else False
        )
        rows.append(row)
    return sorted(rows, key=lambda row: tuple(str(row.get(field)) for field in _KEY_FIELDS))


def sanitize_attempt(attempt: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the record from whitelisted fields only."""

    trace = attempt.get("trace") if isinstance(attempt.get("trace"), dict) else {}
    return {
        "schema_version": SCHEMA_VERSION,
        **{field: attempt.get(field) for field in _KEY_FIELDS},
        "status": attempt.get("status"),
        "outcome": attempt.get("outcome"),
        "duration_seconds": attempt.get("duration_seconds"),
        "applicable": bool(attempt.get("applicable")),
        "not_applicable_reason": attempt.get("not_applicable_reason"),
        "node_runs": [
            {key: run.get(key) for key in ("run", "node", "status")} for run in attempt.get("node_runs") or []
        ],
        "model_calls": [
            {
                "batch": call.get("batch"),
                "run": call.get("run"),
                "fed_steps": [step for step in call.get("fed_steps") or [] if isinstance(step, int)],
            }
            for call in attempt.get("model_calls") or []
        ],
        "model_call_count": attempt.get("model_call_count") or 0,
        "steps": [{key: step.get(key) for key in _STEP_FIELDS} for step in attempt.get("steps") or []],
        "truncated": bool(attempt.get("truncated")),
        "checkpoints": attempt.get("checkpoints") or 0,
        "trace": {
            "applicable": bool(trace.get("applicable")),
            "reference_captured": bool(trace.get("reference_captured")),
            "trace_ids": [str(value) for value in trace.get("trace_ids") or []],
        },
    }


def sanitize_evaluation(evaluation: dict[str, Any]) -> dict[str, Any]:
    return {
        **evaluation,
        "findings": [
            {key: finding[key] for key in _FINDING_FIELDS if key in finding} for finding in evaluation["findings"]
        ],
    }


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    suites: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        suites.setdefault(str(row.get("suite") or "unknown"), []).append(row)
    return {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "run_ids": sorted({str(row.get("run_id")) for row in rows}),
        "totals": summarize(rows),
        "suites": {name: summarize(items) for name, items in sorted(suites.items())},
        "fingerprints": fingerprints(rows),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    completeness = Counter(row["evaluation"]["capture_completeness"] for row in rows)
    findings: Counter[str] = Counter()
    gaps: Counter[str] = Counter()
    for row in rows:
        for finding in row["evaluation"]["findings"]:
            findings[finding["type"]] += 1
            if finding.get("reason"):
                gaps[finding["reason"]] += 1
    applicable = [row for row in rows if row["applicable"]]
    return {
        "attempt_count": len(rows),
        "applicable_count": len(applicable),
        "complete_count": completeness.get("complete", 0),
        "partial_count": completeness.get("partial", 0),
        "not_applicable_count": completeness.get("not_applicable", 0),
        "judgeable_failure_count": sum(_judgeable_failures(row) for row in applicable),
        "finding_type_counts": {kind: findings.get(kind, 0) for kind in FINDING_TYPES},
        "evidence_gap_counts": dict(sorted(gaps.items())),
        "outcome_counts": dict(sorted(Counter(str(row.get("outcome")) for row in rows).items())),
        "trace": {
            "applicable_count": sum(row["trace"]["applicable"] for row in rows),
            "reference_captured_count": sum(row["trace"]["reference_captured"] for row in rows),
            "observed_count": sum(bool(row["trace"].get("observed")) for row in rows),
        },
    }


def fingerprints(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stable keys for repeated failures, so daily summaries can be merged."""

    counts: Counter[tuple[str, str, str, str]] = Counter()
    runs: dict[tuple[str, str, str, str], set[str]] = {}
    for row in rows:
        for finding in row["evaluation"]["findings"]:
            if finding["type"] == "insufficient_evidence":
                continue
            key = (
                str(row.get("nodeid")),
                finding["type"],
                str(finding.get("tool")),
                str(finding.get("error_category")),
            )
            counts[key] += 1
            runs.setdefault(key, set()).add(str(row.get("run_id")))
    return [
        {
            "nodeid": key[0],
            "finding_type": key[1],
            "tool": key[2],
            "error_category": key[3],
            "count": count,
            "run_ids": sorted(runs[key]),
        }
        for key, count in sorted(counts.items())
    ]


def validate_summary(summary: Any) -> None:
    """Reject a history summary whose counts or fingerprints have the wrong types."""

    if not isinstance(summary, dict):
        raise ValueError("summary must be an object")
    _check_counts(summary.get("totals", {}), "totals")
    suites = summary.get("suites", {})
    if not isinstance(suites, dict):
        raise ValueError("suites must be an object")
    for name, values in suites.items():
        _check_counts(values, f"suites.{name}")
    if not _is_string_list(summary.get("run_ids", [])):
        raise ValueError("run_ids must be a list of strings")
    fingerprints = summary.get("fingerprints", [])
    if not isinstance(fingerprints, list):
        raise ValueError("fingerprints must be a list")
    for item in fingerprints:
        if (
            not isinstance(item, dict)
            or not all(isinstance(item.get(key), str) for key in ("nodeid", "finding_type", "tool", "error_category"))
            or not _is_count(item.get("count"))
            or not _is_string_list(item.get("run_ids", []))
        ):
            raise ValueError(f"invalid fingerprint: {item!r}")


def _check_counts(value: Any, path: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _check_counts(item, f"{path}.{key}")
    elif value is not None and not _is_count(value):
        raise ValueError(f"{path} must be a non-negative number, got {value!r}")


def _is_count(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


def _is_string_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def merge_summaries(current: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    """Add an earlier summary into the current one (cross-day aggregation)."""

    validate_summary(previous)
    merged = dict(current)
    merged["run_ids"] = sorted(set(current.get("run_ids", [])) | set(previous.get("run_ids", [])))
    merged["totals"] = _add(current.get("totals", {}), previous.get("totals", {}))
    suites = dict(current.get("suites", {}))
    for name, values in (previous.get("suites") or {}).items():
        suites[name] = _add(suites.get(name, {}), values)
    merged["suites"] = dict(sorted(suites.items()))
    combined: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for item in [*(current.get("fingerprints") or []), *(previous.get("fingerprints") or [])]:
        key = (item["nodeid"], item["finding_type"], item["tool"], item["error_category"])
        entry = combined.setdefault(key, {**item, "count": 0, "run_ids": []})
        entry["count"] += item.get("count", 0)
        entry["run_ids"] = sorted(set(entry["run_ids"]) | set(item.get("run_ids", [])))
    merged["fingerprints"] = [combined[key] for key in sorted(combined)]
    return merged


def _add(first: Any, second: Any) -> Any:
    if isinstance(first, dict) or isinstance(second, dict):
        first, second = first or {}, second or {}
        return {key: _add(first.get(key), second.get(key)) for key in sorted(set(first) | set(second))}
    if isinstance(first, (int, float)) or isinstance(second, (int, float)):
        return (first or 0) + (second or 0)
    return first if first is not None else second


def _judgeable_failures(row: dict[str, Any]) -> int:
    return sum(
        step.get("sql_scope") == INLINE_READ
        and step.get("status") == "failed"
        and step.get("error_category") in DETERMINISTIC_ERROR_CATEGORIES
        for step in row["steps"]
    )


def _observed_traces(trace_rows: list[dict[str, Any]]) -> dict[str, bool]:
    observed: dict[str, bool] = {}
    for row in trace_rows:
        trace_id = row.get("trace_id")
        if trace_id:
            seen = row.get("trace_fetch_status") == "fetched" and int(row.get("observation_count") or 0) > 0
            observed[str(trace_id)] = observed.get(str(trace_id), False) or seen
    return observed


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
