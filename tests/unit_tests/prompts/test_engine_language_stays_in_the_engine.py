"""What an agent reads from Datus must not explain the Dosi engine's language.

The engine's tools and skills say how a query and a model are written, and change with
the engine. A second account in a prompt, a built-in skill or a tool description goes
stale. The names looked for are read from the installed engine, not listed here.
"""

import ast
import re
from functools import cache
from pathlib import Path

import dosi_engine

import datus
from datus.schemas.metric_artifact_query import MetricQueryRequest
from datus.tools.registry.dosi_catalog import dosi_tools

PACKAGE = Path(datus.__file__).parent
REFERENCES = Path(dosi_engine.__file__).parent / "skills/dosi-modeling/references"


@cache
def _tool_functions():
    """The model-visible methods Datus declares itself, with the file that has them."""
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and any(
                isinstance(call, ast.Call) and getattr(call.func, "id", "") == "tool_contract"
                for call in node.decorator_list
            ):
                found.append((path, node))
    return found


def _properties(schema):
    """The names of a JSON schema's properties, at every depth."""
    if isinstance(schema, dict):
        yield from schema.get("properties", {})
        for value in schema.values():
            yield from _properties(value)
    elif isinstance(schema, list):
        for value in schema:
            yield from _properties(value)


@cache
def _names():
    """The engine's query parameters, model extension keys and expression options.

    Exclude Datus arguments and saved query fields. Single words also occur in ordinary prose.
    """
    names = {name for tool in dosi_tools().values() for name in _properties(tool.input_schema)}
    names |= {entry["key"] for entry in dosi_engine.DATUS_EXT["keys"]}
    names |= set(re.findall(r"(\w+) =>", (REFERENCES / "metric-expressions.md").read_text()))
    own = {arg.arg for _, node in _tool_functions() for arg in [*node.args.args, *node.args.kwonlyargs]}
    own |= set(MetricQueryRequest.model_fields) | set(dosi_engine.DATUS_EXT["ignored_keys"])
    return {name for name in names - own if "_" in name}


@cache
def _functions():
    """The functions of a metric expression that SQL does not have."""

    def functions(file):
        return set(re.findall(r"\b([A-Z][A-Z_]+)\(", (REFERENCES / file).read_text()))

    return functions("metric-expressions.md") - functions("expression.md")


def _texts():
    for path in sorted((PACKAGE / "prompts/prompt_templates").glob("*.j2")):
        yield path.name, path.read_text(encoding="utf-8")
    for path in sorted((PACKAGE / "resources/skills").rglob("*.md")):
        yield str(path.relative_to(PACKAGE / "resources/skills")), path.read_text(encoding="utf-8")
    for path, node in _tool_functions():
        strings = [
            value.value
            for part in [*node.args.args, *node.args.kwonlyargs]
            for value in ast.walk(part)
            if isinstance(value, ast.Constant) and isinstance(value.value, str)
        ]
        yield f"{path.name}:{node.name}", "\n".join([ast.get_docstring(node) or "", *strings])


#: Keys of Datus's own results and files that share an engine name without being it.
OWN_KEYS = {
    "database.py:describe_table": {"is_dimension", "join_type"},
    "semantic_plan_file_tools.py:write_semantic_model_plan_file": {"group_by"},
}


def _engine_language(text):
    return set(re.findall(rf"\b(?:{'|'.join(_names())})\b|\b(?:{'|'.join(_functions())})(?=\()", text))


def test_the_names_looked_for_come_from_the_engine():
    assert len(_functions()) == 7
    assert _engine_language(" ".join(_names())) == _names()
    assert _engine_language(" ".join(f"{name}(x)" for name in _functions())) == _functions()


def test_no_prompt_skill_or_tool_explains_the_engines_language():
    texts = dict(_texts())
    assert {"ask_metrics_system_1.0.j2", "decision-authoring/SKILL.md", *OWN_KEYS} <= texts.keys()
    found = {name: _engine_language(text) - OWN_KEYS.get(name, set()) for name, text in texts.items()}
    assert {name: sorted(hits) for name, hits in found.items() if hits} == {}
