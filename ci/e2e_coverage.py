"""Review the PR's operation evidence without importing product or test modules."""

import ast
import copy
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
                result[prefix + node.name] = node

    visit(tree.body, "")
    return result


def _log_shape(node):
    # Only the literal part of a standalone logger call may differ. Preserve the
    # level, formatting directives, positional values, keywords and expressions.
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        return None
    call = node.value
    method = call.func
    if not (
        isinstance(method, ast.Attribute)
        and isinstance(method.value, ast.Name)
        and method.value.id == "logger"
        and method.attr in {"debug", "info", "warning", "error", "exception", "critical"}
        and call.args
    ):
        return None
    msg = call.args[0]
    if not isinstance(msg, ast.Constant) or not isinstance(msg.value, str):
        return None
    if protected("", "+" + msg.value) or re.search(r"[{}\r\n]|token|mask|audit|tenant", msg.value, re.I):
        return None
    directives = re.findall(r"%(?:%|(?:\(\w+\))?[-+#0 ]*\d*(?:\.\d+)?[diouxXeEfFgGcrsa])", msg.value)
    if sum(item.count("%") for item in directives) != msg.value.count("%"):
        return None
    return method.attr, directives, tuple(map(ast.dump, call.args[1:])), tuple(map(ast.dump, call.keywords))


def automatic_reason(before, after):
    """Ignore only literal log wording when comparing a function."""
    reasons = set()

    def same(left, right):
        if type(left) is not type(right):
            return False
        if isinstance(left, list):
            return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right, strict=True))
        if not isinstance(left, ast.AST):
            return repr(left) == repr(right)
        if isinstance(left, ast.Expr) and isinstance(left.value, ast.Call):
            shape = _log_shape(left)
            if shape and shape == _log_shape(right) and left.value.args[0].value != right.value.args[0].value:
                reasons.add("log wording")
                return True
        # Preserve order even in a single from-import. Names can initialize submodules.
        return all(same(value, getattr(right, field)) for field, value in ast.iter_fields(left))

    return ", ".join(sorted(reasons)) if same(before, after) else ""


def reason_error(reason):
    if reason.lower().strip(" .!。") in {
        "no behavior change",
        "refactor only",
        "not applicable",
        "skip nightly",
        "no tests needed",
        "no test needed",
        "specific reason",
        "<specific reason>",
        "<short reason>",
    }:
        return "Replace the placeholder with a specific explanation of what stays unchanged or why coverage can retire."
    letters = [c for c in reason if c.isalnum()]
    minimum = 5 if re.search(r"[\u4e00-\u9fff]", reason) else 10
    if len(letters) < minimum:
        return f"The reason is too short. Give a specific explanation with at least {minimum} letters or digits."
    if len(set(letters)) < 4:
        return "Give a specific reason with at least four distinct letters or digits."
    return ""


class ExemptionError(ValueError):
    """Only fixed guidance is rendered as Markdown or a workflow annotation."""

    def __init__(self, problem, errors, *, retirement):
        self.problem = problem
        self.example = (
            "Nightly-Exempt: Remove v1 session tests because the v1 API has been retired."
            if retirement
            else "Nightly-Exempt: Extract title formatting while preserving empty titles and whitespace handling."
        )
        self.instruction = (
            "If eligible, edit the PR description and adapt this one-line example outside comments or code blocks."
        )
        super().__init__("\n".join([f"Nightly-Exempt — {problem}", self.instruction, self.example, *errors]))


def protected(path, patch):
    if re.search(
        r"(?:^|[./_-])(?:auth\w*|rbac|acl|permissions?|tenant|security|secrets?|credentials?|redaction|encryption|gate|guards?|polic\w*|scope\w*)(?:[./_-]|$)",
        path,
        re.I,
    ):
        return True
    return any(
        re.search(
            r"(?:project|user|workspace|org|organization|account)[_-]?id\b|tool_contract|\baccess\s*=|role_key|"
            r"permission|authoriz|require_.*token|allow_write|is_admin|tenant_id|user_scope|access_control|read_only|"
            r"check_access|redact|encrypt|decrypt|password|credential|secret|has_role|grant_access|revoke_access|"
            r"\breturn\s+(?:True|False)\b",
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

    lines = ["### E2E coverage review", ""]
    if isinstance(error, ExemptionError):
        lines += [
            f"**Nightly-Exempt** — {error.problem}",
            "",
            error.instruction,
            "",
            "```text",
            error.example,
            "```",
            "",
        ]
    elif error:
        rows.append(("Admission", "Coverage gap", str(error), "Blocked"))
    lines += [
        "Static review of existing coverage. Verify each waiver against the entire diff.",
        "",
        "| Source | Function or case | Case or reason | Decision |",
        "| --- | --- | --- | --- |",
    ]
    if not rows:
        rows.append(("No relevant changes", "—", "—", "No affected functions"))
    lines.extend("| " + " | ".join(map(cell, row)) + " |" for row in rows)
    if target := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(target).open("a", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")


def _inherited_markers(scope: ast.Module | ast.ClassDef) -> tuple[str, ...]:
    """Keep decorator order and the complete pytestmark declarations in each scope."""
    markers: list[ast.AST] = list(scope.decorator_list) if isinstance(scope, ast.ClassDef) else []
    for stmt in scope.body:
        if isinstance(stmt, ast.Assign):
            targets = stmt.targets
        elif isinstance(stmt, ast.AnnAssign):
            targets = [stmt.target]
        else:
            continue
        if any(isinstance(target, ast.Name) and target.id == "pytestmark" for target in targets):
            markers.append(stmt)
    return tuple(map(ast.dump, markers))


def case_node(
    case: str, tree: ast.Module, *, inherited: list[tuple[str, ...]] | None = None
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    parts = case.partition("[")[0].split("::")[1:]
    node: ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef = tree
    for name in parts:
        if not isinstance(node, (ast.Module, ast.ClassDef)):
            raise ValueError(f"{case}: expected a module or test class")
        if inherited is not None and (markers := _inherited_markers(node)):
            inherited.append((type(node).__name__, *markers))
        matches = [
            n
            for n in node.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name
        ]
        if len(matches) != 1:
            raise ValueError(f"{case}: ambiguous or missing test declaration")
        node = matches[0]
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ValueError(f"{case}: expected a test function")
    return node


def case_signature(case: str, tree: ast.Module, definition: tuple) -> tuple:
    """Ignore only the name and location when checking a moved test."""
    inherited: list[tuple[str, ...]] = []
    node = copy.copy(case_node(case, tree, inherited=inherited))
    node.name = "test"
    marks, params = definition
    return ast.dump(node), tuple(inherited), marks, tuple(map(ast.dump, params)), case.partition("[")[1:]


def executable_body(body: list[ast.stmt]) -> list[ast.stmt]:
    """Discard declarations and dead statements, keeping runtime guards conditional."""
    live = []
    pending = list(reversed(body))
    while pending:
        stmt = pending.pop()
        if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Constant):
            pending.extend(reversed(stmt.body if stmt.test.value else stmt.orelse))
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Pass)):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        if isinstance(stmt, ast.Raise):
            return []
        if isinstance(stmt, ast.Return):
            # A bare terminal return after a real test is harmless.
            if pending or stmt.value is not None:
                return []
            break
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            func = stmt.value.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if (func.value.id, func.attr) in {("pytest", "skip"), ("pytest", "xfail"), ("self", "skipTest")}:
                    return []
        live.append(stmt)
    return live


def require_assertion(case: str, tree: ast.Module) -> None:
    """Look for a reachable witness in the mapped test's own scope."""
    pending = list(executable_body(case_node(case, tree).body))
    while pending:
        child = pending.pop()
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(child, ast.Assert) and not isinstance(child.test, ast.Constant):
            return
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
            owner = child.func.value
            if isinstance(owner, ast.Name) and (
                (owner.id == "pytest" and child.func.attr == "raises")
                or (owner.id == "self" and child.func.attr.startswith("assert"))
            ):
                return
        for _, field in ast.iter_fields(child):
            if isinstance(field, list) and field and isinstance(field[0], ast.stmt):
                pending.extend(executable_body(field))
            elif isinstance(field, ast.AST):
                pending.append(field)
            elif isinstance(field, list):
                pending.extend(item for item in field if isinstance(item, ast.AST))
    raise ValueError(f"{case}: mapped operation needs an assertion in the test body")
