"""Review the PR's operation evidence without importing product or test modules."""

import ast
import os
import re
from pathlib import Path


def symbols(tree):
    """Track bodies, decorators and defaults, ignoring whitespace and moved lines."""
    result = {}

    def visit(items, prefix):
        for node in items:
            if isinstance(node, ast.ClassDef):
                visit(node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                result[prefix + node.name] = ast.dump(node)

    visit(tree.body, "")
    return result


def changed_symbols(before, after):
    left, right = symbols(before), symbols(after)
    return {name for name in left.keys() | right.keys() if left.get(name) != right.get(name)}


def valid_reason(reason):
    letters = [c for c in reason if c.isalnum()]
    return (
        len(letters) >= (5 if re.search(r"[\u4e00-\u9fff]", reason) else 10)
        and len(set(letters)) >= 4
        and reason.lower().strip(" .!") not in {"no behavior change", "refactor only", "not applicable", "skip nightly"}
    )


def protected(path, patch):
    if re.search(
        r"(?:^|[./_-])(?:auth\w*|rbac|acl|permissions?|tenant|security|gate|guards?|polic\w*|scope\w*)(?:[./_-]|$)",
        path,
        re.I,
    ):
        return True
    return any(
        re.search(
            r"permission|authoriz|require_.*token|allow_write|is_admin|tenant_id|user_scope|access_control|read_only|check_access",
            line,
            re.I,
        )
        for line in patch.splitlines()
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
    )


def publish(rows, error=None):
    def cell(value):
        safe = " ".join(str(value).split()).replace("|", "¦").replace("`", "′")
        return "`" + safe[:500] + "`"

    lines = [
        "### E2E coverage review",
        "",
        "Static plan only. PR-local cases require execution. Scheduled cases await Nightly.",
        "",
        "| Source | Operation or owner | Case or reason | Decision |",
        "| --- | --- | --- | --- |",
    ]
    if error:
        rows.append(("Admission", "Coverage gap", str(error), "Blocked"))
    if not rows:
        rows.append(("No relevant changes", "—", "—", "No cases"))
    lines.extend("| " + " | ".join(map(cell, row)) + " |" for row in rows)
    if target := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(target).open("a", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")


def operation_map(groups, source_dir):
    result = {}
    for owner, group in groups.items():
        operations = group.get("pr_operations", {})
        if not isinstance(operations, dict):
            raise ValueError(f"{owner}: expected a pr_operations mapping")
        for name, operation in operations.items():
            if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
                raise ValueError(f"{owner}: invalid operation name {name}")
            key = f"{owner}.{name}"
            if not isinstance(operation, dict) or set(operation) != {"sources", "cases"}:
                raise ValueError(f"{key}: expected sources and cases")
            for items in operation.values():
                if not isinstance(items, list) or not items or not all(isinstance(s, str) and s.strip() for s in items):
                    raise ValueError(f"{key}: expected nonempty lists of strings")
                if len(set(items)) != len(items):
                    raise ValueError(f"{key}: duplicate binding")
            for source in operation["sources"]:
                path, sep, symbol = source.partition("::")
                if (
                    not sep
                    or not symbol
                    or not path.startswith(source_dir)
                    or not path.endswith(".py")
                    or ".." in Path(path).parts
                ):
                    raise ValueError(f"{key}: expected source.py::function or source.py::Class.method")
                result[source, key] = set(operation["cases"])
    return result


def case_marks(case, definitions, variants):
    """A reused ID must denote a test function or an actual literal variant, never a suite."""
    name, bracket, value = case.partition("[")
    if name not in definitions:
        raise ValueError(f"{case}: missing exact pytest ID")
    marks, params = definitions[name]
    if marks & {"skip", "quarantine", "xfail"}:
        raise ValueError(f"{case}: skipped, quarantined or expected-failure evidence")
    if bracket:
        if not params or not value.endswith("]") or value[:-1] not in variants(params):
            raise ValueError(f"{case}: unknown parameter ID")
    return marks


def require_assertion(case, tree):
    """Require a concrete witness in a mapped test, including pytest.raises."""
    parts = case.partition("[")[0].split("::")[1:]
    node = tree
    for name in parts:
        matches = [
            n
            for n in node.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name
        ]
        if len(matches) != 1:
            raise ValueError(f"{case}: ambiguous or missing test declaration")
        node = matches[0]
    for child in ast.walk(node):
        if isinstance(child, ast.Assert) and not isinstance(child.test, ast.Constant):
            return
        if isinstance(child, ast.Call) and ast.unparse(child.func).startswith(("pytest.raises", "self.assert")):
            return
    raise ValueError(f"{case}: mapped operation needs an assertion in the test body")


def review_sources(changed, old, current, evidence, owners, exempt, rows, retired, moved):
    errors = []
    for source, operation in old:
        path, _, symbol = source.partition("::")
        destination = moved.get(path, path)
        if (source, operation) in current:
            continue
        if path in moved and (f"{destination}::{symbol}", operation) in current:
            continue
        # A renamed method must keep its operation and also appear in the diff.
        replacements = [new for new, key in current if key == operation and (new, key) not in old]
        if not (
            symbol in changed.get(path, set())
            and any(ref.split("::")[1] in changed.get(ref.split("::")[0], set()) for ref in replacements)
        ):
            errors.append(f"{source}: lost operation binding {operation}")
    # All sources of an operation share its cases. A moved source must
    # satisfy the current binding even when the old test ID was retired.
    current_cases = {key: cases for (_, key), cases in current.items()}
    for path, names in changed.items():
        if path in exempt:
            continue
        required = {}
        for (source, key), cases in {**old, **current}.items():
            file, _, symbol = source.partition("::")
            if file == path and symbol in names:
                required[key] = current_cases.get(key, cases)
        if required:
            for key, cases in required.items():
                matches = sorted(ref for ref in evidence if ref in cases or ref.partition("[")[0] in cases)
                rows.append((path, key, ", ".join(matches or sorted(cases)), "Operation" if matches else "Missing"))
                if not matches:
                    errors.append(f"{path}: {key} needs E2E-Covers or a new case from {sorted(cases)}")
        else:
            matches = sorted(case for case in evidence if owners(path, case))
            rows.append((path, "Owner match", ", ".join(matches), "Review behavior" if matches else "Missing"))
            if not matches:
                errors.append(f"{path}: missing owner-matched E2E-Covers or new E2E evidence")
    for ref, alternatives in retired.items():
        if not alternatives:
            errors.append(f"{ref}: removed case needs a replacement under the same owner")
        rows.append((ref, "Retired", ", ".join(sorted(alternatives)), "Replaced" if alternatives else "Missing"))
    if errors:
        raise ValueError("\n".join(errors))
