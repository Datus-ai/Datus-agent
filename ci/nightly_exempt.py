"""Parse PR declarations and resolve legacy per-commit exemptions."""

import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from difflib import get_close_matches
from pathlib import Path


def format_hint(line):
    """Only diagnose likely attempts. These hints never grant an exemption."""
    text = line.strip()
    if re.match(r"nightly-exempt\s*：", text, re.I):
        return "Use the ASCII colon (:) instead of the full-width colon (：)."
    if re.match(r"nightly-exempt\s+:", text, re.I):
        return "Remove the space before the colon in Nightly-Exempt:."
    if re.match(r"nightly-exempt\b", text, re.I) and not text.lower().startswith("nightly-exempt:"):
        return "Insert the missing colon (:) after Nightly-Exempt."
    if re.match(r"[-*+>#`0-9.()\[\]\s]*nightly-exempt\b", text, re.I):
        return "Use a standalone line starting with Nightly-Exempt: without list markers, indentation or Markdown."
    key = re.match(r"([a-z_-]{8,22})\s*[:：]", text, re.I)
    if key and get_close_matches(key[1].lower(), ["nightly-exempt"], cutoff=0.8):
        return "Check the spelling of Nightly-Exempt: including the hyphen."
    return ""


def declaration_lines(body):
    """Read standalone lines only. Template comments and fenced examples are inert."""
    fields = set()
    hint = hidden = ""
    fence = ""
    # A multi-line HTML example must not turn into a live waiver.
    html = []
    tags = re.compile(r"<!--|--!?>|</?(?:pre|code)(?=[\s/>])[^>]*>")
    for line in (body or "").splitlines():
        if fence:
            if "nightly-exempt:" in line.lower():
                hidden = "Move the declaration outside the fenced code block."
            if re.fullmatch(r" {0,3}" + fence[0] + "{" + str(len(fence)) + r",}\s*", line):
                fence = ""
            continue
        if not html and (match := re.match(r" {0,3}(`{3,}|~{3,})", line)):
            fence = match[1]
            continue
        enclosing_tag = html[-1] if html else None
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
        match = re.fullmatch(r" {0,3}Nightly-Exempt:[ \t]*(.*)", line, re.I)
        if html or tokens:
            if (
                not enclosing_tag
                and match
                and any(tag.startswith(("<code", "</code", "<pre", "</pre")) for tag in tokens)
            ):
                hint = "Remove HTML tags (code or pre). They invalidate the line even inside backticks."
            elif match and enclosing_tag in {"code", "pre"}:
                hidden = (
                    "Move the declaration outside the HTML code block. "
                    "Check earlier text for an unclosed code or pre tag."
                )
            elif "nightly-exempt:" in line.lower() and not hidden:
                hidden = "Move the declaration outside HTML comments and HTML code blocks."
            continue
        if match:
            fields.add(match[1].strip())
        elif not hint:
            if line.startswith(("    ", "\t")) or line.lstrip().startswith(">"):
                hidden = format_hint(line) or hidden
            else:
                hint = format_hint(line)
    return sorted(fields), hint, hidden


def edit_decision(event):
    """Return whether to run admission and any standalone format guidance."""
    changes = event["changes"]
    if "base" in changes:
        return True, ""
    if "body" not in changes:
        return False, ""
    before, old_hint, _ = declaration_lines(changes["body"]["from"])
    after, new_hint, _ = declaration_lines(event["pull_request"]["body"])
    if before != after:
        return True, ""
    # A hint-only edit must not replace a gate result if the Nightly index is unavailable.
    return False, new_hint if not after and old_hint != new_hint else ""


def exemption(body):
    reasons, hint, hidden = declaration_lines(body)
    if not reasons:
        return None, hint or hidden
    if len(reasons) > 1:
        raise ValueError("Found different reasons. Combine them into one specific Nightly-Exempt line.")
    reason = reasons[0]
    if not reason:
        raise ValueError("The reason is empty. Put a specific reason on the same line after the colon.")
    return reason, ""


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
    check, hint = edit_decision(event)
    print("check=" + str(check).lower(), flush=True)
    if hint:
        guidance = (
            "### Nightly-Exempt format\n\n"
            f"{hint} The coverage gate was not rerun.\n\n"
            "If eligible, adapt this example in the PR description:\n\n"
            "```text\nNightly-Exempt: Rename local variables without changing session lookup.\n```"
        )
        try:
            with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as summary:
                print(guidance, file=summary)
        except (KeyError, OSError):
            # A missing or unwritable summary must not fail the routing step.
            print(guidance, file=sys.stderr)
elif __name__ == "__main__":
    print(json.dumps(sorted(exempt_paths(*sys.argv[1:]))))
