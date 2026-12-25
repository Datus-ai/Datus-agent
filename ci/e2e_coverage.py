"""Review the PR's operation evidence without importing product or test modules."""

import ast
import copy
import os
import re
from collections.abc import Callable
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


def automatic_reason(before, after, *, allow_docstrings=False):
    """Compare complete trees, so a second behavioral edit in the file wins."""
    reasons = set()

    def same(left, right):
        if type(left) is not type(right):
            return False
        if isinstance(left, list):
            return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right, strict=True))
        if not isinstance(left, ast.AST):
            return repr(left) == repr(right)
        if allow_docstrings and isinstance(left, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            # Compare the remaining AST exactly. A docstring is only the first
            # literal statement, never a default, a return value or an argument.
            for field, value in ast.iter_fields(left):
                other = getattr(right, field)
                if field == "body":
                    value = value[int(ast.get_docstring(left, clean=False) is not None) :]
                    other = other[int(ast.get_docstring(right, clean=False) is not None) :]
                if not same(value, other):
                    return False
            reasons.add("documentation")
            return True
        if isinstance(left, ast.Expr) and isinstance(left.value, ast.Call):
            shape = _log_shape(left)
            if shape and shape == _log_shape(right) and left.value.args[0].value != right.value.args[0].value:
                reasons.add("log wording")
                return True
        # Preserve order even in a single from-import. Names can initialize submodules.
        return all(same(value, getattr(right, field)) for field, value in ast.iter_fields(left))

    return ", ".join(sorted(reasons)) if same(before, after) else ""


def valid_reason(reason):
    letters = [c for c in reason if c.isalnum()]
    return (
        len(letters) >= (5 if re.search(r"[\u4e00-\u9fff]", reason) else 10)
        and len(set(letters)) >= 4
        and reason.lower().strip(" .!。")
        not in {
            "no behavior change",
            "refactor only",
            "not applicable",
            "skip nightly",
            "no tests needed",
            "no test needed",
            "specific reason",
            "<specific reason>",
            "<short reason>",
        }
    )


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


def reject_placeholder(case: str, tree: ast.Module) -> None:
    if not executable_body(case_node(case, tree).body):
        raise ValueError(f"{case}: empty test or disabled body cannot supply coverage evidence")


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


def mapped_changes(changed: dict, bindings: dict) -> set[str]:
    paths = set()
    for source, _ in bindings:
        path, _, symbol = source.partition("::")
        if symbol in changed.get(path, ()):
            paths.add(path)
    return paths


def pin_operations(old: dict, current: dict, equivalent: Callable[[str, str], bool], rows: list) -> dict:
    """Keep the base contract for this PR, even if the PR also expands it."""
    before = {key: refs for (_, key), refs in old.items()}
    after = {key: refs for (_, key), refs in current.items()}
    required = {}
    for key, refs in after.items():
        prior = before.get(key, set())
        added = refs - prior
        required[key] = prior & refs if prior else refs
        for ref in sorted(prior - refs):
            moves = [new for new in added if equivalent(ref, new)]
            if len(moves) != 1:
                rows.append((ref, key, ", ".join(sorted(refs)), "Removed"))
                raise ValueError(f"{key}: lost baseline case {ref}. Keep it or move the same test.")
            replacement = moves[0]
            required[key].add(replacement)
            added.remove(replacement)
            rows.append((ref, key, replacement, "Moved"))
        for ref in sorted(added):
            rows.append((ref.partition("::")[0], key, ref, "Added"))
    return {(source, key): required[key] for source, key in current}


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
