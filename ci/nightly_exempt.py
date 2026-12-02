"""Resolve per-commit Nightly coverage exemptions without exempting a whole merge group."""

import json
import subprocess
import sys


def git(*args):
    return subprocess.check_output(["git", *args]).decode()


def exempt_paths(base, head):
    commits = git(
        "log", "--no-merges", "--format=%H%x00%(trailers:key=Nightly-Exempt,valueonly,separator=%x20)%x00",
        f"{base}..{head}",
    ).split("\0")
    reasons = {sha.strip(): reason.strip() for sha, reason in zip(commits[::2], commits[1::2])}
    if not any(reasons.values()):
        return set()
    exempt = set()
    required = set()
    for sha, reason in reasons.items():
        paths = git("diff-tree", "--root", "--no-commit-id", "--no-renames", "-r", "--name-only", "-z", sha)
        (exempt if reason else required).update(filter(None, paths.split("\0")))
        if reason:
            print(f"Nightly-Exempt {sha[:12]}: {json.dumps(reason, ensure_ascii=False)}", file=sys.stderr)
    return exempt - required


if __name__ == "__main__":
    print(json.dumps(sorted(exempt_paths(*sys.argv[1:]))))
