"""Select newly introduced pytest cases between two Git trees; never fall back to a suite."""

import argparse
import ast
import json
import os
import subprocess
import sys
from itertools import product
from pathlib import Path

from nightly_exempt import exempt_paths

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.harness.coverage_map import GROUPS_PATH, MAP_PATH, is_map_path, load_git_map  # noqa: E402

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def git(*args):
    return subprocess.check_output(["git", *args])


def file_at(revision, path):
    # A missing path can be expected for additions and deletions; other Git errors must surface.
    if not git("ls-tree", "-z", revision, "--", path):
        return ""
    return git("show", f"{revision}:{path}").decode()


def pytest_marks(nodes):
    return {
        part.attr
        for node in nodes
        for part in ast.walk(node)
        if isinstance(part, ast.Attribute) and ast.unparse(part.value) == "pytest.mark"
    }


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


def test_definitions(tree, path):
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
                result[path + "::" + prefix + node.name] = (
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
ROUTE_MARKS = {"get", "post", "put", "patch", "delete", "websocket", "api_route"}


def flows(mapping):
    return {f["id"]: f for group in mapping["flow_groups"].values() for f in group["flows"]}


def flow_refs(flow, layer):
    return flow.get("coverage", {}).get(layer, {}).get("nodeids", [])


def bind(current, previous, new, surfaces, exempt=(), *, owners=None):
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
        if "quarantine" in marks or "skip" in marks:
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
        if (owners or {}).get(flow_id, MAP_PATH) in exempt:
            continue
        refs = flow_refs(head_flows[flow_id], "nightly") + flow_refs(head_flows[flow_id], "pr_acceptance")
        if not any(registered(c, refs) for c in new):
            errors.append(f"New flow {flow_id} needs a newly added integration/E2E case in its coverage mapping")
    for path, additions in surfaces.items():
        if path in exempt:
            continue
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


def unchanged_exempt_surfaces(path, changes, head, additions):
    """Keep a merge-group exemption only for handlers introduced intact by exempt commits."""
    if not additions:
        return False

    def definitions(revision):
        return surface_definitions(ast.parse(file_at(revision, path), filename=path))

    introduced = set()
    try:
        final = definitions(head)
        for sha, exempt in changes:
            before, after = definitions(sha + "^"), definitions(sha)
            for key in additions:
                if before.get(key) == after.get(key):
                    continue
                if not exempt:
                    return False
                if key not in before and after.get(key) == final[key] and len(final[key]) == 1:
                    introduced.add(key)
    except SyntaxError:
        # Intermediate commits need not parse. Fall back to requiring evidence.
        return False
    return introduced == set(additions)


def plan(base, head):
    # Require real Git commits before interpreting any empty diff as success.
    base = git("merge-base", base, head).decode().strip()
    head = git("rev-parse", "--verify", f"{head}^{{commit}}").decode().strip()
    diff = git("diff", "--name-only", "--no-renames", "-z", base, head, "--").decode().split("\0")
    new = {}
    surfaces = {}
    for path in sorted(filter(None, diff)):
        test = path.startswith(TEST_DIRS) and Path(path).match("test_*.py")
        source = path.startswith(SOURCE_DIR) and path.endswith(".py")
        if not (source or test):
            continue
        before = ast.parse(file_at(base, path), filename=path)
        after = ast.parse(file_at(head, path), filename=path)
        if test:
            new.update(new_cases(path, before, after))
        else:
            extra = surface_definitions(after).keys() - surface_definitions(before).keys()
            if extra:
                surfaces[path] = sorted(extra)
    if not new and not surfaces and not any(map(is_map_path, diff)):
        return {"run": [], "nightly": []}
    owners = {}
    current = load_git_map(head, owners=owners)
    previous = load_git_map(base)

    def allow_mixed(path, changes):
        return unchanged_exempt_surfaces(path, changes, head, surfaces.get(path))

    queue = os.environ.get("GITHUB_EVENT_NAME") == "merge_group"
    exempt = exempt_paths(base, head, allow_mixed=allow_mixed if queue else None)
    return bind(current, previous, new, surfaces, exempt, owners=owners)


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
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.execute:
        execute(args.execute)
        return
    if not args.base or not args.head or not args.out:
        parser.error("--base, --head, and --out are required when planning")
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
