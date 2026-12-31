"""Check whether PRs update tests already observed calling changed product functions."""

import argparse
import ast
import os
import subprocess
import sys
from functools import cache
from itertools import product
from pathlib import Path

from e2e_coverage import (
    ExemptionError,
    automatic_reason,
    case_node,
    case_signature,
    executable_body,
    protected,
    publish,
    reason_error,
    require_assertion,
    symbols,
)
from function_index import lookup as function_history
from nightly_exempt import event_body, exemption
from queue_evidence import queued_body

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.harness.coverage_map import load_git_map  # noqa: E402

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
DISABLED = {"skip", "xfail", "quarantine", "disabled"}


def git(*args):
    return subprocess.check_output(["git", *args])


def file_at(revision, path):
    # One lookup per blob instead of ls-tree followed by show. A path may
    # legitimately be absent on either side of the diff.
    ref = f"{revision}:{path}".encode()
    if b"\n" in ref:
        raise ValueError("Unsupported newline in Git path")
    data = subprocess.check_output(["git", "cat-file", "--batch"], input=ref + b"\n")
    header, _, body = data.partition(b"\n")
    if header == ref + b" missing":
        return ""
    _, kind, size = header.split()
    if kind != b"blob" or len(body) != int(size) + 1:
        raise ValueError(f"Invalid source blob for {path}")
    return body[:-1].decode()


def truthy_skip_literal(condition):
    """Recognize literal skip conditions without executing test expressions."""
    try:
        value = ast.literal_eval(condition)
        # pytest treats a string as an expression, so "False" must not skip.
        if isinstance(value, str):
            value = ast.literal_eval(value)
    except (ValueError, SyntaxError, RecursionError):
        return False
    return bool(value)


def pytest_marks(nodes):
    marks = {
        part.attr
        for node in nodes
        for part in ast.walk(node)
        if isinstance(part, ast.Attribute) and ast.unparse(part.value) == "pytest.mark"
    }
    for node in nodes:
        if not isinstance(node, ast.Call) or ast.unparse(node.func) != "pytest.mark.skipif":
            continue
        # pytest gives the condition keyword precedence over positional conditions.
        conditions = [kw.value for kw in node.keywords if kw.arg == "condition"] or node.args
        if any(truthy_skip_literal(cond) for cond in conditions):
            marks.add("skip")
    return marks


def parametrizations(decorators):
    return [
        d
        for d in decorators
        if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "parametrize"
    ]


def literal_ids(decorator):
    """Read pytest's stable explicit IDs or scalar defaults, without importing PR code."""
    kwargs = {k.arg: k.value for k in decorator.keywords}
    if len(decorator.args) < 2:
        raise ValueError("expected positional argnames and argvalues")
    if "ids" in kwargs:
        ids = ast.literal_eval(kwargs["ids"])
        if not isinstance(ids, (list, tuple)) or not all(isinstance(i, str) and i.isascii() for i in ids):
            raise ValueError("expected explicit ASCII string IDs")
        if isinstance(decorator.args[1], (ast.List, ast.Tuple)) and len(ids) != len(decorator.args[1].elts):
            raise ValueError("number of ids does not match parameter rows")
        return ids
    names, values = decorator.args[:2]
    multi = len(ast.literal_eval(names).split(",")) > 1 if isinstance(names, ast.Constant) else len(names.elts) > 1
    if not isinstance(values, (ast.List, ast.Tuple)):
        raise ValueError("dynamic parameter list")
    ids = []
    for row in values.elts:
        if isinstance(row, ast.Call):
            if ast.unparse(row.func) != "pytest.param":
                raise ValueError("use pytest.param(..., id=...) or explicit literal ids= for call rows")
            explicit = next((k.value for k in row.keywords if k.arg == "id"), None)
            if explicit is not None:
                val = ast.literal_eval(explicit)
                if not isinstance(val, str) or not val.isascii():
                    raise ValueError("expected an ASCII string ID")
                ids.append(val)
                continue
            parts = row.args
        else:
            parts = row.elts if multi else [row]
        vals = [ast.literal_eval(x) for x in parts]
        if any(not isinstance(v, (str, int, float, type(None))) or not str(v).isascii() for v in vals):
            raise ValueError("parameter requires a stable explicit ID")
        ids.append("-".join(map(str, vals)))
    return ids


def variant_ids(params):
    # Pytest applies stacked decorators from bottom to top.
    values = [literal_ids(d) for d in params]
    variants = ["-".join(parts) for parts in product(*values)]
    if len(variants) != len(set(variants)):
        raise ValueError("duplicate parameter IDs")
    return set(variants)


def _include_inherited_tests(tree):
    """Resolve pytest's subclass IDs on the same AST used for assertion and scenario checks."""
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    for cls in classes.values():
        if not cls.name.startswith("Test") or len(cls.bases) != 1 or not isinstance(cls.bases[0], ast.Name):
            continue
        base = classes.get(cls.bases[0].id)
        if not base or base.bases or base.decorator_list or base.lineno >= cls.lineno:
            continue
        # Only plain local method containers. Assignments can shadow a test or
        # change its marks, and arbitrary class bodies require Python execution.
        if any(
            not isinstance(stmt, (*FUNCTIONS, ast.Pass))
            and not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))
            for stmt in base.body + cls.body
        ):
            continue
        local = {stmt.name for stmt in cls.body if isinstance(stmt, FUNCTIONS)}
        cls.body.extend(
            stmt
            for stmt in base.body
            if isinstance(stmt, FUNCTIONS) and stmt.name.startswith("test_") and stmt.name not in local
        )


def test_definitions(tree, path):
    _include_inherited_tests(tree)
    result = {}
    module_marks = [
        n.value
        for n in tree.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in n.targets)
    ]

    def visit(items, prefix, inherited):
        for node in items:
            if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                visit(node.body, prefix + node.name + "::", node.decorator_list[::-1] + inherited)
            if isinstance(node, FUNCTIONS) and node.name.startswith("test_"):
                marks = node.decorator_list[::-1] + inherited
                ref = path + "::" + prefix + node.name
                flags = pytest_marks(marks)
                if not executable_body(node.body):
                    flags.add("disabled")
                result[ref] = flags, parametrizations(marks)

    module_marks = [
        child for mark in module_marks for child in (mark.elts if isinstance(mark, (ast.Tuple, ast.List)) else [mark])
    ]
    visit(tree.body, "", module_marks)
    constants = {
        target.id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }

    class ParameterConstants(ast.NodeTransformer):
        def visit_Name(self, node):
            return constants.get(node.id, node) if isinstance(node.ctx, ast.Load) else node

    result = {
        case: (marks, [ParameterConstants().visit(param) for param in params])
        for case, (marks, params) in result.items()
    }
    return result


def registered(case, refs):
    return any(ref == case or case.startswith(ref + "::") or case.startswith(ref + "[") for ref in refs)


TEST_DIRS = ("tests/integration/", "tests/integration_tests/", "tests/regression/")
SOURCE_DIR = "datus/"


def flows(mapping):
    return {f["id"]: f for group in mapping["flow_groups"].values() for f in group["flows"]}


def flow_refs(flow, layer):
    coverage = flow.get("coverage", {}).get(layer, {})
    return coverage.get("nodeids", []) + coverage.get("required_e2e", [])


def rules_for(mapping):
    return mapping["execution"]["integration_rules"] + mapping["execution"]["impact_rules"]


def targets(rule):
    return [ref for key in ("targets", "required_targets", "live_targets") for ref in rule.get(key, [])]


def case_owners(mapping, case):
    return {
        key
        for key, flow in flows(mapping).items()
        if registered(case, flow_refs(flow, "pr_acceptance") + flow_refs(flow, "nightly"))
    }


def same_owner(previous, current, ref, case):
    return bool(case_owners(previous, ref) & case_owners(current, case)) or (
        ref.partition("::")[0] == case.partition("::")[0] and registered_test(current, case)
    )


def registered_test(mapping, case):
    return (
        bool(case_owners(mapping, case))
        or registered(case, mapping["execution"]["core_nodeids"])
        or any(registered(case, targets(rule)) for rule in rules_for(mapping))
    )


def removed_cases(prior, current):
    removed = {ref: "Deleted" for ref in prior.keys() - current.keys()}
    for ref in prior.keys() & current.keys():
        old_marks, old = prior[ref]
        marks, params = current[ref]
        if (marks - old_marks) & DISABLED:
            removed[ref] = "Disabled"
        elif "nightly" in old_marks and "nightly" not in marks:
            removed[ref] = "Nightly marker removed"
        if ref not in removed and old and [ast.dump(p) for p in old] != [ast.dump(p) for p in params]:
            try:
                removed.update({f"{ref}[{v}]": "Variant removed" for v in variant_ids(old) - variant_ids(params)})
            except (ValueError, TypeError, AttributeError, IndexError):
                removed[ref] = "Parameter coverage changed"
    return removed


def scenario(body):
    """Compare the exercised calls and assertions, including their local inputs."""
    live = executable_body(body)
    relevant = []
    names = set()
    for stmt in reversed(live):
        if isinstance(stmt, ast.Assert):
            stmt = stmt.test  # changing the failure message is cosmetic
            if isinstance(stmt, ast.Constant):
                continue
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            # A new unused variable alone cannot count as a test change.
            if not any(
                isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id in names for n in ast.walk(stmt)
            ):
                if not any(isinstance(n, ast.Call) for n in ast.walk(stmt)):
                    continue
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            fn = ast.unparse(stmt.value.func)
            if fn == "print" or fn.startswith(("logger.", "logging.")):
                continue
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            continue
        names.update(n.id for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))
        relevant.append(ast.dump(stmt))
    return relevant


def parameter_rows(params):
    """Associate literal inputs with their exact pytest ID, ignoring sibling variants."""
    groups = []
    for decorator in params:
        values = decorator.args[1]
        if not isinstance(values, (ast.List, ast.Tuple)):
            raise ValueError("Dynamic cases")
        groups.append(list(zip(literal_ids(decorator), values.elts, strict=True)))
    return {
        "-".join(key for key, _ in group): tuple(ast.dump(value) for _, value in group) for group in product(*groups)
    }


def updated(ref, before, after, trees):
    name, _, variant = ref.partition("[")
    if name not in before or name not in after:
        return False
    old_marks, old_params = before[name]
    marks, params = after[name]
    if marks & DISABLED or ("nightly" in old_marks and "nightly" not in marks):
        return False
    try:
        require_assertion(ref, trees[1])
    except ValueError:
        return False
    changed_row = False
    if variant and [ast.dump(p) for p in old_params] != [ast.dump(p) for p in params]:
        try:
            key = variant.removesuffix("]")
            changed_row = parameter_rows(old_params)[key] != parameter_rows(params)[key]
        except (KeyError, ValueError, TypeError, IndexError, AttributeError):
            return False
    return changed_row or scenario(case_node(ref, trees[0]).body) != scenario(case_node(ref, trees[1]).body)


def affected_cases(mapping, ref, params):
    """Whole-test retirement can affect several independently registered variants."""
    if params and "[" not in ref:
        try:
            variants = {f"{ref}[{key}]" for key in variant_ids(params)}
        except (ValueError, TypeError, AttributeError, IndexError):
            # Dynamic parameters cannot be evaluated from the PR. Use explicit base registrations.
            refs = set(mapping["execution"]["core_nodeids"])
            for flow in flows(mapping).values():
                refs.update(flow_refs(flow, "pr_acceptance") + flow_refs(flow, "nightly"))
            for rule in rules_for(mapping):
                refs.update(targets(rule))
            variants = {case for case in refs if case.startswith(ref + "[")}
        if variants:
            if registered_test(mapping, ref):
                return sorted(variants)
            return sorted(case for case in variants if registered_test(mapping, case))
    return [ref] if registered_test(mapping, ref) else []


def check_retirements(base, head, tests, retired, added, reason, rows, errors):
    """Prefer a registered replacement, then report each remaining waiver separately."""
    previous, current = load_git_map(base), load_git_map(head)
    replacements = set()
    for candidate in sorted(added):
        _, definitions, (_, tree) = tests[candidate.partition("::")[0]]
        if definitions[candidate][0] & DISABLED or not registered_test(current, candidate):
            continue
        try:
            require_assertion(candidate, tree)
        except ValueError:
            continue
        replacements.add(candidate)
    for ref, change in sorted(retired.items()):
        old, _, (before, _) = tests[ref.partition("::")[0]]
        prior = old[ref.partition("[")[0]]
        affected = affected_cases(previous, ref, prior[1])
        if not affected:
            continue
        for candidate in sorted(replacements):
            _, definitions, (_, after) = tests[candidate.partition("::")[0]]
            if not all(same_owner(previous, current, case, candidate) for case in affected):
                continue
            if "nightly" in prior[0] and "nightly" not in definitions[candidate][0]:
                continue
            old_signature = case_signature(ref, before, prior)
            new_signature = case_signature(candidate, after, definitions[candidate])
            if old_signature[0] == new_signature[0] and old_signature != new_signature:
                continue
            replacements.remove(candidate)
            rows.extend((case, change, candidate, "Replaced") for case in affected)
            break
        else:
            for case in affected:
                if reason:
                    rows.append((case, change, reason, "Exempt — reviewer verification required"))
                else:
                    rows.append((case, change, "No replacement or Nightly-Exempt reason", "Blocked"))
                    errors.append(
                        f"{case}: provide a registered replacement or explain the removal with Nightly-Exempt"
                    )


def review(base, head, rows):
    diff = git("diff", "--name-only", "--no-renames", "-z", base, head, "--", "datus", "tests").decode().split("\0")
    sources, tests, retired, added = {}, {}, {}, set()
    for path in filter(None, diff):
        source = path.startswith(SOURCE_DIR) and path.endswith(".py")
        if not source and not (path.startswith(TEST_DIRS) and Path(path).match("test_*.py")):
            continue
        before, after = (ast.parse(file_at(revision, path), filename=path) for revision in (base, head))
        if source:
            previous, current = symbols(before), symbols(after)
            for name, old in previous.items():
                new = current.get(name)
                if new and ast.dump(old) == ast.dump(new):
                    continue
                if new and automatic_reason(old, new):
                    rows.append((path, name, "Log wording only", "Automatic"))
                    continue
                sources.setdefault(path, set()).add(name)
        else:
            old, new = test_definitions(before, path), test_definitions(after, path)
            tests[path] = old, new, (before, after)
            retired.update(removed_cases(old, new))
            added.update(new.keys() - old.keys())

    errors = []
    history = function_history(base, sources, rows)
    reason = None
    problem = hint = ""
    if history or retired:
        queued = os.getenv("GITHUB_EVENT_NAME") == "merge_group"
        body = queued_body(base, head) if queued else event_body()
        if queued and not body:
            hint = "Queue admission could not verify a non-empty PR description. Check the queue lookup logs."
        else:
            try:
                reason, hint = exemption(body)
            except ValueError as exc:
                problem = str(exc)
            if reason and (problem := reason_error(reason)):
                reason = None
    if retired:
        check_retirements(base, head, tests, retired, added, reason, rows, errors)
    missing_replacement = bool(errors)
    eligible_gap = missing_replacement
    sensitive_gap = False

    @cache
    def changed_case(case):
        path = case.partition("::")[0]
        return path in tests and updated(case, *tests[path])

    @cache
    def sensitive(path):
        return protected(path, git("--literal-pathspecs", "diff", "-U0", base, head, "--", path).decode())

    for key, cases in sorted(history.items()):
        path, name = key.split("::", 1)
        hits = sorted(case for case in cases if changed_case(case))
        if hits:
            rows.append((path, name, ", ".join(hits), "Updated"))
            continue
        restricted = protected(name, "") or sensitive(path)
        if reason and not restricted:
            rows.append((path, name, reason, "Exempt — reviewer verification required"))
            continue
        choices = ", ".join(sorted(cases)[:8])
        decision = "Missing — sensitive change cannot be exempted" if restricted else "Missing"
        rows.append((path, name, choices, decision))
        eligible_gap |= not restricted
        sensitive_gap |= restricted
        note = " A sensitive change cannot be exempted." if restricted else ""
        errors.append(f"{key}: update a corresponding E2E test ({choices}).{note}")
    if problem or eligible_gap:
        message = problem or hint or "No standalone declaration found. Update the tests or explain the exemption."
        if sensitive_gap:
            message += " Sensitive changes still require a matching test update."
        raise ExemptionError(message, errors, retirement=missing_replacement)
    if errors:
        raise ValueError("\n".join(errors))


def check(base, head):
    rows = []
    try:
        review(base, head, rows)
    except (ValueError, SyntaxError) as exc:
        publish(rows, exc)
        raise
    publish(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base")
    parser.add_argument("--head", required=True)
    parser.add_argument("--pr-head", help="Expected second parent of a GitHub PR test merge")
    args = parser.parse_args()
    if args.pr_head:
        parents = git("show", "-s", "--format=%P", args.head).decode().split()
        if len(parents) != 2 or parents[1] != args.pr_head:
            raise ValueError("Expected a test merge with the PR head as its second parent")
        args.base = parents[0]
    if not args.base:
        parser.error("provide --base or --pr-head")
    rows = check(args.base, args.head)
    if any(row[-1] == "Not checked" for row in rows):
        print("::warning::Nightly index unavailable or stale. Review the unchecked scope in the E2E summary.")
    print(f"Static E2E review complete ({len(rows)} entries).")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        if isinstance(error, ExemptionError) and os.getenv("GITHUB_ACTIONS"):
            print(f"::error title=Nightly-Exempt::{error.problem} See the job summary for an example.", flush=True)
        sys.exit(str(error))
