"""Validate built-in skill instructions against the available tool contracts."""

import re
from pathlib import Path

import pytest
from markdown_it import MarkdownIt

from datus.agent.node.node_factory import create_interactive_node
from datus.tools.func_tool.sub_agent_task_tool import BUILTIN_SUBAGENT_DESCRIPTIONS
from datus.tools.registry.capabilities import TOOL_CAPABILITIES

SKILL_ROOT = Path(__file__).resolve().parents[3] / "datus" / "resources" / "skills"
TOOL_TOKEN = re.compile(r"([a-z][a-z_0-9]*)(?:\((.*)\))?")
INVENTORY = re.compile(r"\btools?\s*\(([^)]*)\)|\b(?:may call|(?:read-only )?access to:)\s*([^\n.;]+)", re.I)
TOOL_CONTEXT = re.compile(
    r"(?:\b(?:call|retrieve(?:[^.;]*?) with|cross-check with)\s+"
    r"|\bcount \+\s+)$",
    re.I,
)
NAMED_ARGUMENT = re.compile(r"(?:^|,)\s*[a-z][a-z_0-9]*\s*=")


def _tool_references(markdown: MarkdownIt, source: str, known: set[str]):
    lines = source.splitlines()
    in_inventory = False
    for block in markdown.parse(source):
        if block.type != "inline" or block.map is None:
            continue
        start, end = block.map
        if re.match(r"\s*#{1,6}\s+", lines[start]):
            in_inventory = bool(re.match(r"^Tools\b", block.content, re.I))
        for token in block.children or ():
            if token.type != "code_inline":
                continue
            match = TOOL_TOKEN.fullmatch(token.content)
            if not match:
                continue
            name, arguments = match.groups()
            # Inline tokens have no line offsets. Find the parsed code span
            # within its source block, including Markdown table cells.
            code_span = chr(96) + token.content + chr(96)
            for index in range(start, end):
                line = lines[index]
                before, marker, _ = line.partition(code_span)
                if not marker:
                    continue
                in_tool_list = any(code_span in item.group(0) for item in INVENTORY.finditer(line))
                if (
                    name in known
                    or in_tool_list
                    or TOOL_CONTEXT.search(before)
                    or (in_inventory and re.fullmatch(r"\s*[-*]\s+", before))
                    or (
                        arguments
                        and NAMED_ARGUMENT.search(arguments)
                        and re.search(r"\b(?:use|invoke|run|built-in)\s+$", before, re.I)
                    )
                ):
                    yield index + 1, name


def test_builtin_skill_tool_references_resolve(real_agent_config, mock_llm_create):
    known = {key.split(".", 1)[1] for key in TOOL_CAPABILITIES}
    # Include tools supplied directly by a node, outside the generated catalog.
    for name in (None, "gen_sql_summary", "analytics_builder"):
        node = create_interactive_node(name, real_agent_config, execution_mode="interactive")
        known.update(tool.name for tool in node.tools)

    markdown = MarkdownIt("commonmark").enable("table")
    paths = sorted(SKILL_ROOT.rglob("SKILL.md")) + sorted(SKILL_ROOT.rglob("references/*.md"))
    assert paths, "No packaged skill documentation was found"
    unknown = sorted(
        {
            (path.relative_to(SKILL_ROOT).as_posix(), line, name)
            for path in paths
            for line, name in _tool_references(markdown, path.read_text(encoding="utf-8"), known)
            if name not in known
        }
    )
    assert unknown == [], f"Unknown tool references across {len(paths)} built-in Markdown files: {unknown}"


@pytest.mark.parametrize(
    ("subagent", "metric_tool"),
    [("gen_visual_report", "save_metric_query"), ("gen_visual_dashboard", "save_metric_query_template")],
)
def test_visual_delegation_guides_metric_recipes_and_source_neutral_rendering(subagent, metric_tool):
    description = BUILTIN_SUBAGENT_DESCRIPTIONS[subagent]
    metric_guidance = re.search(r"When the user wants (.*?)For external dashboard conversion", description)
    assert metric_guidance, f"{subagent} needs explicit guidance for requests driven by metrics"
    observed = {
        "metric save tool": bool(re.search(rf"\b{metric_tool}\b", metric_guidance[1])),
        "source-neutral hook": bool(re.search(r"\buseQuery\b", description)),
        "dry-run canonical SQL baseline": bool(
            re.search(r"dry[- ]runs?.*canonical metric SQL.*baseline", metric_guidance[1], re.I)
        ),
    }
    assert observed == {"metric save tool": True, "source-neutral hook": True, "dry-run canonical SQL baseline": False}
