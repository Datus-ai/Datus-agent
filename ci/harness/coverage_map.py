"""One coverage registry for PR, merge queue and Nightly checks."""

from __future__ import annotations

import re
import subprocess
from io import BytesIO
from pathlib import Path

import yaml

MAP_PATH = "ci/harness/coverage-map.yml"
MAP = Path(__file__).resolve().parents[2] / MAP_PATH
GROUPS_PATH = "ci/harness/coverage-groups"
SECTIONS = ("core_nodeids", "integration_rules", "unit_rules", "impact_rules")


def is_map_path(path: str) -> bool:
    return path == MAP_PATH or path.startswith(GROUPS_PATH + "/")


class _UniqueKeySafeLoader(yaml.SafeLoader):
    def construct_document(self, node: yaml.Node) -> dict:
        self._check_unique_keys(node, set())
        return super().construct_document(node)

    def _check_unique_keys(self, node: yaml.Node, visited: set[int]) -> None:
        if id(node) in visited:
            return
        visited.add(id(node))
        if isinstance(node, yaml.MappingNode):
            keys = set()
            for key_node, value_node in node.value:
                # Check explicit keys before SafeLoader flattens YAML merges, so
                # an override of an inherited key remains valid.
                key = "<<" if key_node.tag == "tag:yaml.org,2002:merge" else self.construct_object(key_node, deep=True)
                try:
                    duplicate = key in keys
                    keys.add(key)
                except TypeError as exc:
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping", node.start_mark, "found unhashable key", key_node.start_mark
                    ) from exc
                if duplicate:
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        f"found duplicate key {key!r}",
                        key_node.start_mark,
                    )
                self._check_unique_keys(value_node, visited)
        elif isinstance(node, yaml.SequenceNode):
            for child in node.value:
                self._check_unique_keys(child, visited)


def _parse(text: str, source: str) -> dict:
    try:
        data = yaml.load(text, Loader=_UniqueKeySafeLoader)  # noqa: S506 - custom safe loader.
    except yaml.YAMLError as error:
        error.add_note(source)
        raise
    if not isinstance(data, dict):
        raise ValueError(f"{source} must contain a YAML mapping")
    return data


def _mapping(value, source: str) -> dict:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{source}: expected a non-empty mapping")
    return value


def _list(value, source: str) -> list:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{source}: expected a non-empty list")
    return value


def _assemble(root: dict, files: dict[str, str], owners: dict[str, str]) -> dict:
    """Assemble the same logical map from the checkout or a specific Git tree."""
    if root.pop("grouped", None) is not True or not files:
        raise ValueError(f"Expected grouped: true and a non-empty {GROUPS_PATH}/ directory")
    execution = root.setdefault("execution", {})
    if not isinstance(execution, dict) or "flow_groups" in root or any(k in execution for k in SECTIONS):
        raise ValueError("Move flow_groups and execution rules into coverage-groups/")
    groups = root["flow_groups"] = {}
    for key in SECTIONS:
        execution[key] = []
    sources = {}
    additions = []

    def claim(kind, key, source):
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{source}: missing {kind} ID")
        previous = sources.get((kind, key))
        if previous:
            raise ValueError(f"Duplicate {kind} {key} in {previous} and {source}")
        sources[kind, key] = source

    for name, text in sorted(files.items()):
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*\.ya?ml", name):
            raise ValueError(f"Invalid coverage group filename: {name}")
        source = f"{GROUPS_PATH}/{name}"
        part = _mapping(_parse(text, source), source)
        unknown = part.keys() - {"flow_groups", "execution", "unit_targets"}
        if unknown:
            raise ValueError(f"{source}: unknown coverage sections {unknown}")
        if "flow_groups" in part:
            for key, group in _mapping(part["flow_groups"], source).items():
                claim("group", key, source)
                groups[key] = group
                for flow in _list(_mapping(group, source).get("flows"), source):
                    flow_id = _mapping(flow, source).get("id")
                    claim("flow", flow_id, source)
                    owners[flow_id] = source
        if "execution" in part:
            for field, rows in _mapping(part["execution"], source).items():
                if field not in SECTIONS:
                    raise ValueError(f"{source}: unknown execution section {field}")
                for row in _list(rows, source):
                    key = row if field == "core_nodeids" else _mapping(row, source).get("id")
                    claim(field, key, source)
                    execution[field].append(row)
        if "unit_targets" in part:
            for target, rules in _mapping(part["unit_targets"], source).items():
                if not isinstance(target, str) or not target.strip():
                    raise ValueError(f"{source}: expected a unit test path")
                for rule in _list(rules, source):
                    additions.append((source, rule, target))

    if not groups or any(not execution[k] for k in SECTIONS):
        raise ValueError("Grouped coverage map is missing flows or required execution sections")
    # Resolve contributions only after reading every file, regardless of filename order.
    units = {rule["id"]: rule for rule in execution["unit_rules"]}
    for source, rule, target in additions:
        if not isinstance(rule, str) or rule not in units:
            raise ValueError(f"{source}: unknown unit rule {rule!r}")
        targets = _list(units[rule].get("targets"), sources["unit_rules", rule])
        if target not in targets:
            units[rule]["targets"] = [*targets, target]
    return root


def load_map(path: Path = MAP) -> dict:
    root = _parse(path.read_text(encoding="utf-8"), str(path))
    directory = path.with_name("coverage-groups")
    if "grouped" not in root and (path.name != MAP.name or not directory.exists()):
        return root
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError(f"Expected coverage group directory: {directory}")
    files = {}
    for file in directory.iterdir():
        if file.is_symlink() or not file.is_file():
            raise ValueError(f"Expected a regular coverage group file: {file}")
        files[file.name] = file.read_text(encoding="utf-8")
    return _assemble(root, files, {})


def load_git_map(revision: str, *, root: Path = Path("."), owners: dict[str, str] | None = None) -> dict:
    """Read tracked files only. A pre-migration base still contains the entire map."""

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, timeout=60).decode("utf-8")

    data = _parse(git("show", f"{revision}:{MAP_PATH}"), MAP_PATH)
    blobs = {}
    for record in git("ls-tree", "-rz", revision, "--", GROUPS_PATH).split("\0"):
        if not record:
            continue
        meta, path = record.split("\t", 1)
        mode, _, oid = meta.split()
        if mode not in {"100644", "100755"} or not path.startswith(GROUPS_PATH + "/"):
            raise ValueError(f"Expected a regular coverage group file: {path}")
        blobs[path.removeprefix(GROUPS_PATH + "/")] = oid
    if "grouped" not in data and not blobs:
        return data

    # Read the whole directory in a single Git process. Byte lengths preserve
    # arbitrary YAML text, including multibyte characters and missing final newlines.
    request = "".join(f"{oid}\n" for oid in blobs.values()).encode()
    stream = BytesIO(subprocess.check_output(["git", "cat-file", "--batch"], input=request, cwd=root, timeout=60))
    files = {}
    for name, oid in blobs.items():
        actual, kind, size = stream.readline().decode().split()
        content = stream.read(int(size))
        if actual != oid or kind != "blob" or stream.read(1) != b"\n":
            raise ValueError(f"Invalid Git blob for {name}")
        files[name] = content.decode("utf-8")
    return _assemble(data, files, owners if owners is not None else {})
