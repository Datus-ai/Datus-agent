"""Resolve per-commit Nightly coverage exemptions without exempting a whole merge group."""

import json
import subprocess
import sys
from collections import defaultdict


def git(*args):
    return subprocess.check_output(["git", *args]).decode()


def exempt_paths(base, head, *, details=None):
    commits = git(
        "log",
        "--no-merges",
        "--format=%H%x00%(trailers:key=Nightly-Exempt,valueonly,separator=%x20)%x00",
        f"{base}..{head}",
    ).split("\0")
    reasons = {sha.strip(): reason.strip() for sha, reason in zip(commits[::2], commits[1::2], strict=False)}
    if not any(reasons.values()):
        return set()
    changes = defaultdict(list)
    for sha, reason in reasons.items():
        paths = git("diff-tree", "--root", "--no-commit-id", "--no-renames", "-r", "--name-only", "-z", sha)
        for path in filter(None, paths.split("\0")):
            changes[path].append((sha, bool(reason)))
            if reason and details is not None:
                details.setdefault(path, []).append((sha, reason))
        if reason:
            print(f"Nightly-Exempt {sha[:12]}: {json.dumps(reason, ensure_ascii=False)}", file=sys.stderr)
    exempt = set()
    for path, commits in changes.items():
        if all(flag for _, flag in commits):
            exempt.add(path)
    return exempt


if __name__ == "__main__":
    print(json.dumps(sorted(exempt_paths(*sys.argv[1:]))))
