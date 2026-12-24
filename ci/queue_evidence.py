"""Reuse executed PR evidence only for an identical single-PR merge tree and test plan."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def git(*args):
    return subprocess.check_output(["git", *args], text=True, timeout=45).strip()


def declaration_range(base, head):
    # Squash queue commits can lose per-commit trailers. Only read original
    # declarations when merging that PR on the queue base reproduces this tree.
    if os.getenv("GITHUB_EVENT_NAME") != "merge_group":
        return base, head
    match = re.fullmatch(r"(?:refs/heads/)?gh-readonly-queue/.+/pr-([1-9]\d*)-[a-f0-9]+", os.getenv("QUEUE_REF", ""))
    if not match:
        return base, head
    number = match[1]
    try:
        git("fetch", "--no-tags", "origin", f"refs/pull/{number}/head")
        pr_head = git("rev-parse", "FETCH_HEAD")
        if git("merge-tree", "--write-tree", base, pr_head) != git("rev-parse", head + "^{tree}"):
            return base, head
        ancestor = git("merge-base", base, pr_head)
    except (OSError, subprocess.SubprocessError):
        print("Could not reproduce the queued tree. Checking the queue commit directly.")
        return base, head
    if output := os.getenv("GITHUB_OUTPUT"):
        with Path(output).open("a") as stream:
            print(f"pr_number={number}\npr_head={pr_head}", file=stream)
    return ancestor, pr_head


def proof_name(base, tree, plan):
    digest = hashlib.sha256(plan).hexdigest()
    return f"e2e-{base}-{tree}-{digest}"


def verified_run(api, number, head, branch, proof):
    runs = api(f"workflows/code-quality.yml/runs?event=pull_request&head_sha={head}&per_page=50")["workflow_runs"]
    for run in runs:
        if (
            run["event"] != "pull_request"
            or run["head_sha"] != head
            or not (run["display_title"] or "").startswith(f"Validate PR #{number} {head} base:{branch}@")
        ):
            continue
        # Never look past a newer failure/pending validation for the same PR.
        if run["conclusion"] != "success":
            return None
        source = f"runs/{run['id']}"
        jobs = api(source + "/jobs?filter=latest&per_page=100")["jobs"]
        executed = any(
            job["name"] == "e2e / E2E admission"
            and job["conclusion"] == "success"
            and any(s["name"] == "Execute the selected cases" and s["conclusion"] == "success" for s in job["steps"])
            for job in jobs
        )
        if not executed:
            return None
        artifacts = api(source + "/artifacts?per_page=100")["artifacts"]
        if any(a["name"] == f"{proof}-{run['run_attempt']}" and not a["expired"] for a in artifacts):
            return run["id"]
        return None
    return None


def lookup(path):
    return json.loads(
        subprocess.check_output(
            ["gh", "api", "repos/" + os.environ["GITHUB_REPOSITORY"] + "/actions/" + path], timeout=12
        )
    )


def main(path):
    queue = os.environ["GITHUB_EVENT_NAME"] == "merge_group"
    base = os.environ["QUEUE_BASE"] if queue else git("rev-parse", "HEAD^1")
    proof = proof_name(base, git("rev-parse", "HEAD^{tree}"), Path(path).read_bytes())
    reused = None
    if queue and os.getenv("PR_NUMBER") and os.getenv("PR_HEAD"):
        try:
            reused = verified_run(
                lookup,
                os.environ["PR_NUMBER"],
                os.environ["PR_HEAD"],
                os.environ["QUEUE_BRANCH"].removeprefix("refs/heads/"),
                proof,
            )
        except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError):
            print("No verifiable PR evidence. Running the selected cases.")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
        print(f"proof={proof}\nreuse={'true' if reused else 'false'}", file=out)
    if queue:
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
            print(
                f"Reused successful PR execution from run {reused} for the identical tree and plan."
                if reused
                else "Running the selected local cases on the queue tree.",
                file=summary,
            )


if __name__ == "__main__":
    main(sys.argv[1])
