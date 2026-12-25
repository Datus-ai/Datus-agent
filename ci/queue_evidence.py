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
    except (OSError, ValueError, subprocess.SubprocessError):
        print("Could not reproduce the queued PR. Ignoring its exemption.")
    return ""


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


if __name__ == "__main__":
    queue_lookup()
