"""Nightly function evidence. Only the base revision of this file may download artifacts."""

import io
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NAME = "nightly-function-index-v1"
LIMIT = 32 * 1024 * 1024
MAX_AGE = 7 * 86400


def build(directory: Path) -> dict:
    """Invert the successful suite reports. Keep exact pytest variants."""
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if revision != os.environ["GITHUB_SHA"]:
        raise ValueError("Nightly checkout does not match workflow revision")
    functions = {}
    for suite in directory.glob("*.json"):
        if suite.name == "function-index.json":
            continue
        for case, sources in json.loads(suite.read_bytes()).items():
            for source in sources:
                functions.setdefault(source, set()).add(case)
    if not functions:
        raise ValueError("No successful test calls recorded")
    return {
        "schema": 1,
        "revision": revision,
        "created": int(time.time()),
        "run": int(os.environ["GITHUB_RUN_ID"]),
        "attempt": int(os.environ["GITHUB_RUN_ATTEMPT"]),
        "functions": {source: sorted(cases) for source, cases in sorted(functions.items())},
    }


def parse(raw: bytes) -> dict:
    if len(raw) > LIMIT:
        raise ValueError("Oversized function index")
    data = json.loads(raw)
    if not (
        isinstance(data, dict)
        and data.get("schema") == 1
        and re.fullmatch("[0-9a-f]{40}", data.get("revision", ""))
        and isinstance(data.get("created"), int)
        and -300 <= time.time() - data["created"] <= MAX_AGE
        and isinstance(data.get("functions"), dict)
        and data["functions"]
    ):
        raise ValueError("Stale or invalid function index")
    return data


def api(path: str) -> bytes:
    return subprocess.check_output(["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/{path}"], timeout=4)


def fetch() -> bytes:
    """Match the artifact to a successful full main workflow, never just a name."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(
            api, "workflows/run-nightly.yml/runs?branch=main&event=workflow_dispatch&status=success&per_page=20"
        )
        artifacts = json.loads(api(f"artifacts?name={NAME}&per_page=50"))["artifacts"]
        runs = json.loads(pending.result())
    trusted = {
        run["id"]: run
        for run in runs["workflow_runs"]
        if run["head_branch"] == "main"
        and run["event"] == "workflow_dispatch"
        and run["conclusion"] == "success"
        and run["head_repository"]["full_name"] == os.environ["GITHUB_REPOSITORY"]
    }
    for item in artifacts:
        run = trusted.get(item["workflow_run"]["id"])
        if not run or item["expired"] or item["name"] != NAME or item["size_in_bytes"] > LIMIT:
            continue
        raw = api(f"artifacts/{int(item['id'])}/zip")
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entry = archive.getinfo("function-index.json")
            if entry.file_size > LIMIT:
                raise ValueError("Oversized artifact")
            body = archive.read(entry)
        index = parse(body)
        if (index["run"], index["attempt"], index["revision"]) == (run["id"], run["run_attempt"], run["head_sha"]):
            return body
    raise ValueError("No matching successful Nightly")


def lookup(base: str, changed: dict, rows: list) -> dict[str, set[str]]:
    """Use only unchanged product and test files between the run and this PR's base."""
    if not changed:
        return {}
    try:
        path = os.getenv("NIGHTLY_FUNCTION_INDEX")
        if not path:
            raise ValueError("No index")
        index = parse(Path(path).read_bytes())
        revision = index["revision"]
        stale = set()
        if revision != base:
            subprocess.run(
                ["git", "merge-base", "--is-ancestor", revision, base], check=True, stderr=subprocess.DEVNULL
            )
            stale = set(
                subprocess.check_output(
                    ["git", "diff", "--name-only", "--no-renames", "-z", revision, base, "--", "datus", "tests"],
                    text=True,
                ).split("\0")
            )
        result = {}
        skipped = set()
        for file, names in changed.items():
            for name in names:
                key = f"{file}::{name}"
                cases = index["functions"].get(key, [])
                if not isinstance(cases, list) or not all(isinstance(c, str) and "::" in c for c in cases):
                    raise ValueError("Invalid cases")
                current = {c for c in cases if file not in stale and c.partition("::")[0] not in stale}
                if cases and not current:
                    skipped.add(key)
                if current:
                    result[key] = current
        if skipped:
            for key in sorted(skipped):
                rows.append((*key.split("::", 1), "Source or test changed on the base", "Not checked"))
        rows.append(("Nightly", revision[:12], f"{len(result)} changed functions with history", "Index"))
        return result
    except (OSError, subprocess.SubprocessError, TypeError, ValueError, RecursionError):
        rows.append(
            ("Nightly", "Missing, expired or invalid index", "Review affected functions manually", "Not checked")
        )
        return {}


if __name__ == "__main__":
    output = Path(sys.argv[2])
    if sys.argv[1] == "build":
        payload = json.dumps(build(Path(os.environ["NIGHTLY_FUNCTION_DIR"])), separators=(",", ":")).encode()
        parse(payload)
    elif sys.argv[1] == "fetch":
        payload = fetch()
    else:
        raise SystemExit("Expected build or fetch")
    temporary = output.with_suffix(".tmp")
    temporary.write_bytes(payload)
    temporary.replace(output)
