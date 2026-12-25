"""Recover a PR exemption only for the exact single-PR queue tree."""

import base64
import json
import os
import re
import subprocess
from pathlib import Path


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True, timeout=45).strip()


def queued_body(base: str, head: str) -> str:
    pr_head = os.getenv("QUEUED_PR_HEAD", "")
    if not re.fullmatch(r"[a-f0-9]{40}", pr_head) or not os.getenv("QUEUED_PR_BODY"):
        return ""
    try:
        if subprocess.call(["git", "cat-file", "-e", pr_head], stderr=subprocess.DEVNULL):
            git("fetch", "--no-tags", "origin", pr_head)
        if git("merge-tree", "--write-tree", base, pr_head) == git("rev-parse", head + "^{tree}"):
            return base64.b64decode(os.environ["QUEUED_PR_BODY"], validate=True).decode()
        print("PR merge tree differs from the queue tree. Ignoring its exemption.")
    except (OSError, ValueError, subprocess.SubprocessError):
        print("Could not reproduce the queued PR. Ignoring its exemption.")
    return ""


def pinned_head(repository: dict, base: str, head: str) -> str | None:
    # The entry and live ref identify the synthetic queue commit. Rebuild its
    # tree from the original PR head in queued_body before using the exemption.
    pr = repository.get("pullRequest") or {}
    entry = pr.get("mergeQueueEntry")
    if not entry:
        print("No active merge queue entry for this PR.")
        return None
    ref = repository.get("ref") or {}
    if (ref.get("target") or {}).get("oid") != head:
        print("Live queue ref is missing or no longer matches the event.")
        return None
    if (entry.get("baseCommit") or {}).get("oid") != base:
        print("Queue entry base is missing or differs from the event base.")
        return None
    if (entry.get("headCommit") or {}).get("oid") != head:
        print("Queue entry head is missing or differs from the event queue commit.")
        return None
    if not pr.get("headRefOid"):
        print("PR head is missing from the queue lookup.")
        return None
    return pr["headRefOid"]


def queue_lookup() -> None:
    ref = os.environ["QUEUE_REF"].removeprefix("refs/heads/")
    base = os.environ["QUEUE_BASE"]
    branch = os.environ["QUEUE_BRANCH"].removeprefix("refs/heads/")
    match = re.fullmatch(r"gh-readonly-queue/" + re.escape(branch) + r"/pr-([1-9]\d*)-" + base, ref)
    if not match:
        print("Queue ref does not identify a single PR on the event base.")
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
    repository = data["data"]["repository"] or {}
    pinned = pinned_head(repository, base, os.environ["GITHUB_SHA"])
    if pinned is None:
        return
    if not re.fullmatch(r"[a-f0-9]{40}", pinned):
        print("PR head is not a valid commit ID.")
        return
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
        # Transport untrusted Markdown as one opaque output, never shell code.
        body = repository["pullRequest"]["body"] or ""
        print("body=" + base64.b64encode(body.encode()).decode(), file=out)
        print(f"head={pinned}", file=out, flush=True)


if __name__ == "__main__":
    queue_lookup()
