"""Review operation coverage and select exact pytest cases between two Git trees."""

import argparse
import ast
import base64
import json
import os
import shlex
import subprocess
import sys
from functools import cache
from itertools import product
from pathlib import Path

from e2e_coverage import (
    automatic_reason,
    case_marks,
    case_signature,
    changed_symbols,
    direct_evidence,
    executable_body,
    protected,
    publish,
    reject_placeholder,
    require_assertion,
    review_sources,
    valid_reason,
)
from function_index import lookup as function_history
from nightly_exempt import declarations, event_body, exempt_paths
from nightly_manifest import nightly_case_scope
from queue_evidence import declaration_range

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.harness.coverage_map import GROUPS_PATH, is_map_path, load_git_map  # noqa: E402

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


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


def test_definitions(tree, path, *, disabled=None):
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
                if disabled is not None and not executable_body(node.body):
                    disabled.add(ref)
                result[ref] = (
                    pytest_marks(marks),
                    parametrizations(marks),
                )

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


def new_cases(path, before, after):
    old = test_definitions(before, path)
    result = {}
    for case, (marks, params) in test_definitions(after, path).items():
        if case not in old:
            result[case] = marks
            continue
        previous = old[case][1]
        if previous and not params:
            # The bare node ID replaces the old bracketed variants.
            result[case] = marks
            continue
        if [ast.dump(x) for x in params] == [ast.dump(x) for x in previous]:
            continue
        resolution_errors = (ValueError, TypeError, AttributeError, IndexError)
        try:
            added = variant_ids(params)
        except resolution_errors as exc:
            raise ValueError(f"{case}: could not isolate new parameter IDs; use explicit literal ids=: {exc}") from exc
        try:
            old_ids = variant_ids(previous)
        except resolution_errors:
            # A dynamic baseline cannot narrow the resolvable candidate selection.
            old_ids = set()
        added -= old_ids
        if params:
            result.update({f"{case}[{key}]": marks for key in added})
    return result


def registered(case, refs):
    return any(ref == case or case.startswith(ref + "::") or case.startswith(ref + "[") for ref in refs)


TEST_DIRS = ("tests/integration/", "tests/integration_tests/", "tests/regression/")
SOURCE_DIR = "datus/"
SURFACE_MARKS = {"mcp_tool", "tool_contract", "function_tool"}
ROUTE_MARKS = {"get", "post", "put", "patch", "delete", "websocket", "api_route", "options", "head", "route"}


def flows(mapping):
    return {f["id"]: f for group in mapping["flow_groups"].values() for f in group["flows"]}


def flow_refs(flow, layer):
    coverage = flow.get("coverage", {}).get(layer, {})
    return coverage.get("nodeids", []) + coverage.get("required_e2e", [])


def bind(current, previous, new, surfaces):
    head_flows = flows(current)
    run, nightly = [], []
    errors = []
    exe = current["execution"]
    rules = exe["integration_rules"] + exe["impact_rules"]
    mapped = set()
    external = set()
    for flow in head_flows.values():
        mapped.update(flow_refs(flow, "pr_acceptance"))
        mapped.update(flow_refs(flow, "nightly"))
        external.update(flow_refs(flow, "nightly"))
    for rule in rules:
        external.update(rule.get("live_targets", []))
        for key in ("targets", "required_targets", "live_targets"):
            mapped.update(rule.get(key, []))
    mapped.update(exe["core_nodeids"])
    for case, marks in new.items():
        if not registered(case, mapped):
            errors.append(f"{case}: register the test under its flow or integration rule in {GROUPS_PATH}/")
        if marks & {"skip", "quarantine", "xfail"}:
            errors.append(f"{case}: a permanently skipped/quarantined addition cannot supply E2E evidence")
        elif (
            marks & {"nightly", "product_e2e", "provider_health"}
            or registered(case, external)
            and not marks & {"component", "llm_harness", "acceptance", "ci"}
        ):
            if not registered(case, external):
                errors.append(f"{case}: add the external case to nightly.nodeids or live_targets")
            nightly.append(case)
        elif marks & {"component", "llm_harness", "acceptance", "ci"}:
            run.append(case)
        else:
            errors.append(f"{case}: mark deterministic PR tests or explicitly register the Nightly tier")
    for flow_id in head_flows.keys() - flows(previous).keys():
        refs = flow_refs(head_flows[flow_id], "nightly") + flow_refs(head_flows[flow_id], "pr_acceptance")
        if not any(registered(c, refs) for c in new):
            errors.append(f"New flow {flow_id} needs a newly added integration/E2E case in its coverage mapping")
    for path, additions in surfaces.items():
        refs = set()
        for rule in rules:
            if any(path == p or (p.endswith("/") and path.startswith(p)) for p in rule["paths"]):
                for key in ("targets", "required_targets", "live_targets"):
                    refs.update(rule.get(key, []))
        if not any(registered(case, refs) for case in new):
            errors.append(f"{path}: new product surface {additions} needs an added case owned by a matching rule")
    if errors:
        raise ValueError("\n".join(errors))
    return {"run": sorted(run), "nightly": sorted(nightly)}


def surface_definitions(tree):
    surfaces = {}
    for fn in ast.walk(tree):
        if not isinstance(fn, FUNCTIONS):
            continue
        for d in fn.decorator_list:
            call = d.func if isinstance(d, ast.Call) else d
            key = ast.unparse(call)
            route = (
                isinstance(call, ast.Attribute)
                and call.attr in ROUTE_MARKS
                and any(tag in ast.unparse(call.value).lower() for tag in ("router", "app"))
            )
            if route or key.split(".")[-1] in SURFACE_MARKS:
                route = ast.unparse(d.args[0]) if isinstance(d, ast.Call) and d.args else fn.name
                surfaces.setdefault(f"{key}:{route}", []).append(ast.dump(fn))
    return surfaces


def rules_for(mapping):
    return mapping["execution"]["integration_rules"] + mapping["execution"]["impact_rules"]


def targets(rule):
    return [ref for key in ("targets", "required_targets", "live_targets") for ref in rule.get(key, [])]


def matches_source(mapping, path, case):
    return any(
        any(path == p or (p.endswith("/") and path.startswith(p)) for p in rule["paths"])
        and registered(case, targets(rule))
        for rule in rules_for(mapping)
    )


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


def validate_case(mapping, case, marks):
    if not registered_test(mapping, case):
        raise ValueError(f"{case}: not registered")
    if marks & {"acceptance", "component", "llm_harness", "ci"} and not marks & {
        "nightly",
        "provider_health",
        "product_e2e",
    }:
        return
    if not any(registered(case, flow_refs(flow, "nightly")) for flow in flows(mapping).values()) and not any(
        registered(case, rule.get("live_targets", [])) for rule in rules_for(mapping)
    ):
        raise ValueError(f"{case}: missing Nightly registration")
    if not ("nightly" in marks and case.startswith(("tests/integration/", "tests/regression/"))):
        raise ValueError(f"{case}: no scheduled Nightly marker or root")
    if registered(case, daily_exclusions()):
        raise ValueError(f"{case}: scheduled out of daily Nightly")
    dedicated, commands = dedicated_selection()
    if "provider_health" not in marks and registered(case, dedicated):
        if not any(registered(case, selected) and not registered(case, omitted) for selected, omitted in commands):
            raise ValueError(f"{case}: not selected by a dedicated daily Nightly command")


@cache
def dedicated_selection():
    """Inspect the same dedicated pytest targets that replace broad collection."""
    script = Path(__file__).with_name("run-nightly-tests.sh").read_text()
    block = script.split("NIGHTLY_DEDICATED_SUITE_DESELECTS=(", 1)[1].split("\n)", 1)[0]
    options = shlex.split(block, comments=True)
    dedicated = {path for flag, path in zip(options, options[1:], strict=False) if flag == "--deselect"}
    commands = []
    for line in script.replace("\\\n", " ").splitlines():
        if not line.lstrip().startswith(("run_logged ", "run_compose_suite ")) or " pytest " not in line:
            continue
        # The filtered Superset command runs only in targeted product validation.
        if "$DASHBOARD_MARK_EXPR" in line:
            continue
        tokens = shlex.split(line, comments=True)
        args = tokens[tokens.index("pytest") + 1 :]
        selected, omitted = set(), set()
        for previous, arg in zip(["pytest", *args], args, strict=False):
            if arg.startswith(("tests/integration/", "tests/regression/")):
                (omitted if previous in {"--deselect", "--ignore"} else selected).add(arg)
        if selected:
            commands.append((selected, omitted))
    return dedicated, commands


@cache
def daily_exclusions():
    excluded = {row["nodeid"] for row in nightly_case_scope() if row["status"] in {"scheduled_out", "not_applicable"}}
    script = Path(__file__).with_name("run-nightly-tests.sh").read_text()
    options = script.split("NIGHTLY_OPTIONAL_CLOUD_IGNORES=(", 1)[1].split("\n)", 1)[0]
    for line in options.splitlines():
        parts = shlex.split(line, comments=True)
        if parts and parts[0] in {"--ignore", "--deselect"}:
            excluded.add(parts[1])
    return excluded


def _plan(base, head, rows):
    base = git("merge-base", base, head).decode().strip()
    head = git("rev-parse", "--verify", f"{head}^{{commit}}").decode().strip()
    trailer_base, trailer_head = declaration_range(base, head)
    body = event_body()
    # Only a reproduced single-PR tree can inherit its current description.
    if os.getenv("GITHUB_EVENT_NAME") == "merge_group" and trailer_head != head:
        body = base64.b64decode(os.environ.get("QUEUED_PR_BODY", ""), validate=True).decode()
    pr = declarations(body)
    if pr["reason"] and not valid_reason(pr["reason"]):
        raise ValueError("Nightly-Exempt needs a specific reason in the PR description")
    diff = git("diff", "--name-only", "--no-renames", "-z", base, head, "--").decode().split("\0")

    @cache
    def tree(revision, path):
        return ast.parse(file_at(revision, path), filename=path)

    new, retired, surfaces, changed = {}, set(), {}, {}
    automatic = {}
    for path in sorted(filter(None, diff)):
        test = path.startswith(TEST_DIRS) and Path(path).match("test_*.py")
        source = path.startswith(SOURCE_DIR) and path.endswith(".py")
        if not (source or test):
            continue
        before, after = tree(base, path), tree(head, path)
        if test:
            new.update(new_cases(path, before, after))
            retired.update(removed_cases(path, before, after))
        else:
            extra = surface_definitions(after).keys() - surface_definitions(before).keys()
            if extra:
                surfaces[path] = sorted(extra)
            if ast.dump(before) == ast.dump(after):
                rows.append((path, "Python AST", "Unchanged syntax", "Automatic"))
                continue
            changed[path] = changed_symbols(before, after)
            if not extra and not protected(path, "") and not any(protected(name, "") for name in changed[path]):
                if reason := automatic_reason(before, after):
                    automatic[path] = reason
    map_changed = any(is_map_path(path) for path in diff)
    if not (
        pr["claims"] or changed or new or retired or map_changed or any(path.startswith(TEST_DIRS) for path in diff)
    ):
        return {"run": [], "nightly": []}
    owners = {}
    current = load_git_map(head, owners=owners)
    # The full no-renames diff includes removed groups and moved tests.
    previous = load_git_map(base) if map_changed else current
    history = function_history(base, changed, rows)
    claims = set(
        filter(
            None,
            (
                s.strip()
                for s in git(
                    "log",
                    "--no-merges",
                    "--format=%(trailers:key=E2E-Covers,valueonly)",
                    f"{trailer_base}..{trailer_head}",
                )
                .decode()
                .splitlines()
            ),
        )
    )
    claims.update(pr["claims"])
    bound_paths = {key.partition("::")[0] for key in history}
    requests = {}
    if pr["reason"]:
        exempt = set(changed) | set(owners.values()).intersection(diff)
        requests = {path: [("PR body", pr["reason"])] for path in sorted(exempt)}
    else:
        exempt = exempt_paths(trailer_base, trailer_head, details=requests)
    for path, reason in automatic.items():
        if path not in bound_paths:
            exempt.add(path)
            requests.pop(path, None)
            rows.append((path, "Python AST", reason, "Automatic"))
    for path, reasons in requests.items():
        if path not in changed and path not in owners.values():
            continue
        reason = " / ".join(f"{sha[:12]} {text}" for sha, text in reasons)
        if path in exempt and not all(valid_reason(text) for _, text in reasons):
            raise ValueError(f"{path}: Nightly-Exempt needs a specific reason, got {reason}")
        if (
            path in surfaces
            or path in bound_paths
            or path in owners.values()
            or any(protected(name, "") for name in changed.get(path, ()))
            or path not in changed
            or not automatic_reason(tree(base, path), tree(head, path), allow_docstrings=True)
            or protected(path, git("--literal-pathspecs", "diff", "-U0", base, head, "--", path).decode())
        ):
            exempt.discard(path)
        rows.append((path, "Nightly-Exempt", reason, "Exempt" if path in exempt else "Evidence required"))

    @cache
    def definitions(revision, path):
        return test_definitions(tree(revision, path), path)

    def marks(revision, ref):
        path = ref.partition("::")[0]
        if not path.startswith(TEST_DIRS) or not Path(path).match("test_*.py") or ".." in Path(path).parts:
            raise ValueError(f"{ref}: expected a registered E2E test path and exact pytest ID")
        return case_marks(ref, definitions(revision, path), variant_ids)

    def equivalent(old_ref: str, new_ref: str) -> bool:
        old_name = old_ref.partition("[")[0]
        new_name = new_ref.partition("[")[0]
        old_path = old_name.partition("::")[0]
        new_path = new_name.partition("::")[0]
        if (
            old_name not in definitions(base, old_path)
            or old_name in definitions(head, old_path)
            or new_name in definitions(base, new_path)
            or new_name not in definitions(head, new_path)
        ):
            return False
        return case_signature(old_ref, tree(base, old_path), definitions(base, old_path)[old_name]) == case_signature(
            new_ref, tree(head, new_path), definitions(head, new_path)[new_name]
        )

    # A trailer cannot make a newly introduced case look like existing coverage.
    for ref in sorted(claims):
        marks(base, ref)
    claimed = {ref: marks(head, ref) for ref in sorted(claims)}
    selected = bind(current, previous, new, surfaces)
    reused = bind(current, current, claimed, {})
    for tier in selected:
        selected[tier] = sorted(set(selected[tier]) | set(reused[tier]))
        for ref in selected[tier]:
            if any(ref in cases for cases in history.values()):
                require_assertion(ref, tree(head, ref.partition("::")[0]))
            reject_placeholder(ref, tree(head, ref.partition("::")[0]))
            validate_case(current, ref, marks(head, ref))
            rows.append(
                (
                    ref.partition("::")[0],
                    "Existing" if ref in claims else "New",
                    ref,
                    "PR execution" if tier == "run" else "Nightly",
                )
            )
    evidence = set(new) | claims

    @cache
    def preserved(ref: str, candidate: str) -> bool:
        # A PR cannot transfer historical calls to a rewritten test. Read the
        # two test declarations only for cited/selected IDs, never the suite.
        path = ref.partition("::")[0]
        if ref != candidate:
            return candidate in new and equivalent(ref, candidate)
        if path not in diff:
            return True
        name = ref.partition("[")[0]
        return case_signature(ref, tree(base, path), definitions(base, path)[name]) == case_signature(
            ref, tree(head, path), definitions(head, path)[name]
        )

    def matches(candidate: str, observed: set[str]) -> bool:
        path = candidate.partition("::")[0]
        if candidate in observed:
            return preserved(candidate, candidate)
        if candidate in new:
            for ref in observed:
                if ref.partition("::")[0] in diff and preserved(ref, candidate):
                    require_assertion(candidate, tree(head, path))
                    return True
        return False

    replacements = {}
    for ref in sorted(retired):
        if not registered_test(previous, ref):
            continue
        path = ref.partition("::")[0]
        old_marks, _ = definitions(base, path)[ref.partition("[")[0]]
        # A local-only citation cannot replace a retired daily test.
        candidates = selected["nightly"] if "nightly" in old_marks else evidence
        replacements[ref] = {case for case in candidates if case != ref and same_owner(previous, current, ref, case)}

    def fallback(path: str, name: str, ref: str) -> bool:
        if not (
            matches_source(current, path, ref) or (path not in current_paths and matches_source(previous, path, ref))
        ):
            return False
        test = tree(head, ref.partition("::")[0])
        if name and ref not in new:
            source = tree(head, path) if path in current_paths else tree(base, path)
            if not direct_evidence(name, source, ref, test):
                return False
        require_assertion(ref, test)
        return True

    current_paths = {path for path in changed if tree(head, path).body}
    review_sources(
        changed,
        history,
        evidence,
        fallback,
        exempt,
        rows,
        replacements,
        matches,
    )
    return selected


def removed_cases(path, before, after):
    was_disabled, disabled = set(), set()
    prior = test_definitions(before, path, disabled=was_disabled)
    current = test_definitions(after, path, disabled=disabled)
    removed = (prior.keys() - current.keys()) | ((disabled - was_disabled) & prior.keys())
    for ref in prior.keys() & current.keys():
        old_marks, old = prior[ref]
        marks, params = current[ref]
        if ("nightly" in old_marks and "nightly" not in marks) or (marks - old_marks) & {"skip", "quarantine", "xfail"}:
            removed.add(ref)
        if old and [ast.dump(p) for p in old] != [ast.dump(p) for p in params]:
            try:
                removed.update(f"{ref}[{v}]" for v in variant_ids(old) - variant_ids(params))
            except (ValueError, TypeError, AttributeError, IndexError):
                removed.add(ref)
    return removed


def plan(base, head):
    rows = []
    try:
        selected = _plan(base, head, rows)
    except (ValueError, SyntaxError) as exc:
        publish(rows, exc)
        raise
    publish(rows)
    return selected


def execute(plan_path):
    cases = json.loads(plan_path.read_text())["run"]
    if not cases:
        print("No added runnable E2E cases.")
        return
    import pytest

    class Evidence:
        def __init__(self):
            self.collected = set()
            self.passed = set()

        def pytest_collection_finish(self, session):
            self.collected = {item.nodeid for item in session.items}

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed and not hasattr(report, "wasxfail"):
                self.passed.add(report.nodeid)

    results = Evidence()
    code = pytest.main(["--rootdir=.", "-q", *cases], plugins=[results])
    if code:
        raise SystemExit(code)
    missed = [ref for ref in cases if not any(registered(node, [ref]) for node in results.collected)]
    if missed or results.collected != results.passed:
        raise SystemExit(f"E2E execution incomplete: {missed + sorted(results.collected - results.passed)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", type=Path)
    parser.add_argument("--base")
    parser.add_argument("--head")
    parser.add_argument("--pr-head", help="Expected second parent of a GitHub PR test merge")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.execute:
        execute(args.execute)
        return
    if not args.head or not args.out or not (args.base or args.pr_head):
        parser.error("planning requires --head, --out and either --base or --pr-head")
    if args.pr_head:
        # The event base can predate the actual test merge. Compare the same
        # tree and first parent used to generate the queue execution proof.
        parents = git("show", "-s", "--format=%P", args.head).decode().split()
        if len(parents) != 2 or parents[1] != args.pr_head:
            raise ValueError("Expected a test merge with the PR head as its second parent")
        args.base = parents[0]
    selected = plan(args.base, args.head)
    args.out.write_text(json.dumps(selected, indent=2) + "\n")
    print(json.dumps(selected, indent=2))
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
            print(f"run={'true' if selected['run'] else 'false'}", file=stream)
    if selected["nightly"]:
        print("Registered for Nightly; dependency-backed cases were not run by this PR check.")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        sys.exit(str(error))
