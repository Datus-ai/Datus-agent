"""Agent configuration must refer to installed tools and discovered skills."""

from types import SimpleNamespace

import pytest
import yaml

from datus.configuration.agent_config import AgentConfig
from datus.configuration.agent_config_loader import load_agent_config
from datus.configuration.agent_names import invalid_agent_names, validate_agent_names, validate_selected_agent
from datus.utils.exceptions import DatusException


def test_yaml_reports_all_agents_and_deny_rules(tmp_path, monkeypatch):
    monkeypatch.setattr("datus.configuration.agent_config_loader.CONFIGURATION_MANAGER", None)
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "agent.yml"
    config.write_text("""agent:
  permissions:
    rules:
      - {tool: semantic_tools, pattern: invalid*, permission: deny}
  agentic_nodes:
    sales:
      tools: semantic_tools.validate_semantic, db_tools.*
      skills: [dosi-semantic-authoring]
    returns:
      tools: [semantic_tools.attribution_analyze]
      permissions:
        rules:
          - {tool: semantic_tools, pattern: old_query, permission: deny}
          - {tool: "*", pattern: semantic_tools.query_metrics, permission: deny}
          - {tool: skills, pattern: dosi-semantic-authoring, permission: deny}
""")
    with pytest.raises(DatusException) as error:
        load_agent_config(config=str(config), reload=True)
    message = str(error.value)
    for agent, reference in (
        ("sales", "semantic_tools.validate_semantic"),
        ("sales", "dosi-semantic-authoring"),
        ("returns", "semantic_tools.attribution_analyze"),
        ("returns", "semantic_tools.old_query"),
        ("returns", "semantic_tools.query_metrics"),
        ("returns", "skills.dosi-semantic-authoring"),
        ("agent.permissions", "semantic_tools.invalid*"),
    ):
        assert any(agent in item and reference in item for item in message.split(";"))


def test_startup_accepts_catalog_without_ontology_or_plugins(tmp_path, monkeypatch):
    monkeypatch.setattr("datus.configuration.agent_config_loader.CONFIGURATION_MANAGER", None)
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "agent.yml"
    node = {
        "tools": ["semantic_tools.describe_concept", "db_tools, filesystem_tools.read_*", "mcp.example.run"],
        "skills": "dosi-query, dosi-attrib*",
        "permissions": {
            "rules": [
                {"tool": "mcp.example", "pattern": "*", "permission": "deny"},
                {"tool": "mcp.*", "pattern": "query", "permission": "deny"},
                {"tool": "semantic_tools", "pattern": "describe_*", "permission": "deny"},
            ]
        },
    }
    config.write_text(yaml.safe_dump({"agent": {"plugins_enabled": False, "agentic_nodes": {"reader": node}}}))
    loaded = load_agent_config(config=str(config), reload=True)
    assert "semantic_tools.describe_concept" in loaded.agentic_nodes["reader"]["tools"]


def test_stored_agents_are_checked_only_on_open(tmp_path):
    config = AgentConfig(
        nodes={},
        home=str(tmp_path),
        agentic_nodes={"good": {"tools": "db_tools.*"}, "bad": {"tools": "semantic_tools.validate_semantic"}},
    )
    validate_selected_agent(config, "good")
    with pytest.raises(DatusException, match="bad.*validate_semantic"):
        validate_selected_agent(config, "bad")


def test_active_plugin_tool_inventory(monkeypatch, real_agent_config):
    definitions = {"extra": SimpleNamespace(tool_definitions=[SimpleNamespace(tool_id="extra.inspect")])}
    monkeypatch.setattr("datus.plugins.registry.collect_plugin_agents", lambda config, strict: definitions)
    node = {"reader": {"tools": "extra.inspect"}}
    validate_agent_names(real_agent_config, node)
    definitions.clear()
    with pytest.raises(DatusException, match="reader.*extra.inspect"):
        validate_agent_names(real_agent_config, node)


def test_configurable_skills_without_agent_config():
    nodes = {"agent": {"type": "configurable", "skills": ["missing-review-skill"]}}
    assert invalid_agent_names(None, nodes) == ["agent unknown skill missing-review-skill"]


def test_dynamic_skill_patterns_can_precede_skill_installation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    reader = {
        "skills": "sql-*, report-*, chart-?, dosi-semantic-authoring",
        "permissions": {
            "rules": [
                {"tool": "skills", "pattern": "admin-*", "permission": "deny"},
                {"tool": "skill?", "pattern": "private-?", "permission": "deny"},
                {"tool": "skills", "pattern": "dosi-semantic-authoring", "permission": "deny"},
            ]
        },
    }
    assert invalid_agent_names(None, {"reader": reader}) == [
        "reader unknown skill dosi-semantic-authoring",
        "reader unknown permission rule skills.dosi-semantic-authoring",
    ]


def test_configurable_skill_patterns_require_exact_names_even_with_matches():
    custom = {
        "node_class": "configurable",
        "skills": ["dosi-query", "dosi-quer?"],
        "permissions": {"rules": [{"tool": "skills", "pattern": "dosi-*", "permission": "deny"}]},
    }
    assert invalid_agent_names(None, {"custom": custom}) == [
        "custom unknown skill dosi-quer?",
        "custom unknown permission rule skills.dosi-*",
    ]


def test_only_skill_creator_accepts_the_obsolete_guide():
    nodes = {
        "gen_skill": {"skills": "optimize-skill"},
        "editor": {"node_class": "gen_skill", "skills": "optimize-skill, dosi-semantic-authoring"},
        "chat": {"skills": "optimize-skill"},
    }
    assert invalid_agent_names(None, nodes) == [
        "editor unknown skill dosi-semantic-authoring",
        "chat unknown skill optimize-skill",
    ]
    nodes["gen_skill"]["node_class"] = "chat"
    assert invalid_agent_names(None, {"gen_skill": nodes["gen_skill"]}) == ["gen_skill unknown skill optimize-skill"]


@pytest.mark.parametrize("category", ["mcp", "mcp.", "mcp__example"])
def test_rejects_unmatchable_mcp_rule(category):
    rule = {"tool": category, "pattern": "query", "permission": "deny"}
    assert invalid_agent_names(None, {"reader": {"permissions": {"rules": [rule]}}}) == [
        f"reader unknown permission rule {category}.query"
    ]


def test_selections_follow_runtime_matching(real_agent_config):
    nodes = {
        "reader": {
            "tools": "semantic_tools, semantic_tools.*, semantic_tools.query_*, semantic_tools.query_metrics, query_metrics"
        },
        "custom": {
            "type": "configurable",
            "tools": [
                "semantic_tools.*",
                "semantic_tools",
                "query_metrics",
                "semantic_tools.describe_concept",
                "mcp.example.run",
            ],
            "skills": ["dosi-query", "dosi-*", "*"],
        },
    }
    assert invalid_agent_names(real_agent_config, nodes) == [
        "reader unknown tool semantic_tools.query_*",
        "reader unknown tool query_metrics",
        "custom unknown tool semantic_tools.*",
        "custom unknown tool semantic_tools",
        "custom unknown skill dosi-*",
        "custom unknown skill *",
    ]
