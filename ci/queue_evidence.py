"""Reuse executed PR evidence only for an identical single-PR merge tree and test plan."""

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True, timeout=45).strip()


def declaration_range(base: str, head: str) -> tuple[str, str]:
    # Squash queue commits can lose per-commit trailers. Only read original
    # declarations when merging that PR on the queue base reproduces this tree.
    if os.getenv("GITHUB_EVENT_NAME") != "merge_group":
        return base, head
    pr_head = os.getenv("QUEUED_PR_HEAD", "")
    if not re.fullmatch(r"[a-f0-9]{40}", pr_head):
        return base, head
    try:
        git("fetch", "--no-tags", "origin", pr_head)
        if git("merge-tree", "--write-tree", base, pr_head) != git("rev-parse", head + "^{tree}"):
            return base, head
        ancestor = git("merge-base", base, pr_head)
    except (OSError, subprocess.SubprocessError):
        print("Could not reproduce the queued tree. Checking the queue commit directly.")
        return base, head
    if output := os.getenv("GITHUB_OUTPUT"):
        with Path(output).open("a") as stream:
            print(f"pr_head={pr_head}", file=stream)
    return ancestor, pr_head


def proof_name(base: str, tree: str, plan: bytes) -> str:
    digest = hashlib.sha256(plan).hexdigest()
    return f"e2e-{base}-{tree}-{digest}"


def verified_run(api: Callable[[str], dict], number: str | int, head: str, branch: str) -> str | None:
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
        for artifact in artifacts:
            name = artifact["name"]
            if not artifact["expired"] and re.fullmatch(
                r"e2e-[a-f0-9]{40}-[a-f0-9]{40}-[a-f0-9]{64}-" + str(int(run["run_attempt"])), name
            ):
                return name.rsplit("-", 1)[0]
        return None
    return None


def lookup(path: str) -> dict:
    return json.loads(
        subprocess.check_output(
            ["gh", "api", "repos/" + os.environ["GITHUB_REPOSITORY"] + "/actions/" + path], timeout=12
        )
    )


def pinned_head(repository: dict, base: str, head: str) -> str | None:
    # The queue ref suffix is the base SHA. Only trust the active entry for
    # this exact queue commit, never a later revision of the same PR.
    pr = repository["pullRequest"]
    entry = pr["mergeQueueEntry"]
    if not entry or repository["ref"]["target"]["oid"] != head:
        return None
    if entry["baseCommit"]["oid"] != base or entry["headCommit"]["oid"] != pr["headRefOid"]:
        return None
    return entry["headCommit"]["oid"]


def lookup_evidence() -> None:
    if os.environ["GITHUB_EVENT_NAME"] == "pull_request":
        pr = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["pull_request"]
        proof = verified_run(lookup, pr["number"], pr["head"]["sha"], pr["base"]["ref"])
        if proof:
            with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
                print(f"verified={proof}", file=out)
        return
    queue_lookup()


def queue_lookup() -> None:
    ref = os.environ["QUEUE_REF"].removeprefix("refs/heads/")
    base = os.environ["QUEUE_BASE"]
    branch = os.environ["QUEUE_BRANCH"].removeprefix("refs/heads/")
    match = re.fullmatch(r"gh-readonly-queue/" + re.escape(branch) + r"/pr-([1-9]\d*)-" + base, ref)
    if not match:
        return
    number = match[1]
    query = """
    query($owner:String!, $repo:String!, $ref:String!, $number:Int!) {
      repository(owner:$owner, name:$repo) {
        ref(qualifiedName:$ref) { target { oid } }
        pullRequest(number:$number) {
          body
          headRefOid
          mergeQueueEntry { baseCommit { oid } headCommit { oid } }
        }
      }
    }
    """
    owner, repo = os.environ["GITHUB_REPOSITORY"].split("/")
    command = [
        "gh",
        "api",
        "graphql",
        "-f",
        "query=" + query,
        "-f",
        "owner=" + owner,
        "-f",
        "repo=" + repo,
        "-f",
        "ref=refs/heads/" + ref,
        "-F",
        "number=" + number,
    ]
    data = json.loads(subprocess.check_output(command, timeout=12))
    pinned = pinned_head(data["data"]["repository"], base, os.environ["GITHUB_SHA"])
    if not pinned or not re.fullmatch(r"[a-f0-9]{40}", pinned):
        return
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
        # Transport untrusted Markdown as one opaque output, never shell code.
        body = data["data"]["repository"]["pullRequest"]["body"] or ""
        print("body=" + base64.b64encode(body.encode()).decode(), file=out)
        print(f"head={pinned}", file=out, flush=True)
        proof = verified_run(lookup, number, pinned, branch)
        if proof:
            print(f"verified={proof}", file=out)


def main(path: str | Path) -> None:
    queue = os.environ["GITHUB_EVENT_NAME"] == "merge_group"
    base = os.environ["QUEUE_BASE"] if queue else git("rev-parse", "HEAD^1")
    proof = proof_name(base, git("rev-parse", "HEAD^{tree}"), Path(path).read_bytes())
    reused = (not queue or os.getenv("PR_HEAD")) and os.getenv("VERIFIED_PROOF") == proof
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
        print(f"proof={proof}\nreuse={'true' if reused else 'false'}", file=out)
    if queue or reused:
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
            print(
                "Reused successful PR execution for the identical tree and plan."
                if reused
                else "Running the selected local cases on the queue tree.",
                file=summary,
            )


if __name__ == "__main__":
    if sys.argv[1] == "--lookup":
        try:
            lookup_evidence()
        except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError):
            print("No verifiable PR evidence. Checking the queued declarations and running local cases.")
    else:
        main(sys.argv[1])
