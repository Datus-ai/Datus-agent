"""Parse PR declarations and resolve legacy per-commit exemptions."""

import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def declaration_lines(body):
    """Read standalone lines only. Template comments and fenced examples are inert."""
    fields = set()
    fence = ""
    # A multi-line HTML example must not turn into a live waiver or citation.
    html = []
    tags = re.compile(r"<!--|--!?>|</?(?:pre|code)(?=[\s/>])[^>]*>")
    for line in (body or "").splitlines():
        if fence:
            if re.fullmatch(r" {0,3}" + fence[0] + "{" + str(len(fence)) + r",}\s*", line):
                fence = ""
            continue
        if not html and (match := re.match(r" {0,3}(`{3,}|~{3,})", line)):
            fence = match[1]
            continue
        tokens = tags.findall(line.lower())
        for tag in tokens:
            if html and html[-1] == "<!--":
                if tag in {"-->", "--!>"}:
                    html.pop()
            elif tag == "<!--":
                html.append(tag)
            elif tag not in {"-->", "--!>"}:
                name = tag.strip("</>").split()[0]
                if tag.startswith("</"):
                    if html and html[-1] == name:
                        html.pop()
                elif not tag.endswith("/>"):
                    html.append(name)
        if html or tokens:
            continue
        match = re.fullmatch(r" {0,3}(Nightly-Exempt|E2E-Covers):[ \t]*(.*)", line, re.I)
        if match:
            fields.add((match[1].lower(), match[2].strip()))
    return sorted(fields)


def relevant_edit(event):
    changes = event["changes"]
    if "base" in changes:
        return True
    return "body" in changes and declaration_lines(changes["body"]["from"]) != declaration_lines(
        event["pull_request"]["body"]
    )


def declarations(body):
    fields = declaration_lines(body)
    reasons = [text for key, text in fields if key == "nightly-exempt"]
    claims = [text for key, text in fields if key == "e2e-covers"]
    if len(reasons) > 1 or "" in reasons:
        raise ValueError("Use one Nightly-Exempt line with a specific reason")
    if "" in claims:
        raise ValueError("E2E-Covers requires one exact existing case ID per line")
    return {"reason": next(iter(reasons), None), "claims": claims}


def event_body():
    if os.getenv("GITHUB_EVENT_NAME") == "pull_request" and os.getenv("NIGHTLY_PR_EVENT"):
        return json.loads(Path(os.environ["NIGHTLY_PR_EVENT"]).read_text())["pull_request"]["body"]
    return None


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


if __name__ == "__main__" and sys.argv[1:] == ["--edited"]:
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    print("check=" + str(relevant_edit(event)).lower())
elif __name__ == "__main__":
    print(json.dumps(sorted(exempt_paths(*sys.argv[1:]))))
