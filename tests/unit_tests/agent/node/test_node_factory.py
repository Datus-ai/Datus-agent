# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Unit tests for datus/agent/node/node_factory.py
"""

import logging
from unittest.mock import MagicMock, patch

import pytest

from datus.agent.node.node import Node
from datus.agent.node.node_factory import (
    _configured_agentic_node_names,
    _resolve_node_class_type,
    _visible_subagent_names,
    create_interactive_node,
    create_node_input,
    supports_interactive_plan_mode,
    supports_plan_mode,
)
from datus.configuration.node_type import NodeType
from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeInput, AskMetricsNodeResult
from tests.unit_tests.plugins.conftest import plugin_env as plugin_env

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_agent_config(**kwargs):
    config = MagicMock()
    config.agentic_nodes = kwargs.get("agentic_nodes", None)
    config.current_datasource = kwargs.get("current_datasource", None)
    return config


class _DumpableConfig:
    def __init__(self, payload):
        self.payload = payload

    def model_dump(self):
        return self.payload


# ---------------------------------------------------------------------------
# Tests: _resolve_node_class_type
# ---------------------------------------------------------------------------


class TestResolveNodeClassType:
    def test_no_agentic_nodes(self):
        config = _mock_agent_config(agentic_nodes=None)
        assert _resolve_node_class_type("my_agent", config) is None

    def test_missing_subagent(self):
        config = _mock_agent_config(agentic_nodes={"other": {}})
        assert _resolve_node_class_type("my_agent", config) is None

    def test_returns_node_class(self):
        config = _mock_agent_config(agentic_nodes={"my_agent": {"node_class": "gen_visual_report"}})
        assert _resolve_node_class_type("my_agent", config) == "gen_visual_report"

    def test_returns_type_when_node_class_missing(self):
        config = _mock_agent_config(agentic_nodes={"my_agent": {"type": "ask_metrics"}})
        assert _resolve_node_class_type("my_agent", config) == "ask_metrics"

    def test_node_class_takes_precedence_over_type(self):
        config = _mock_agent_config(
            agentic_nodes={"my_agent": {"node_class": "gen_visual_report", "type": "ask_metrics"}}
        )
        assert _resolve_node_class_type("my_agent", config) == "gen_visual_report"

    def test_pydantic_model_dump(self):
        node_config = MagicMock()
        node_config.model_dump.return_value = {"node_class": "gen_visual_report"}
        config = _mock_agent_config(agentic_nodes={"my_agent": node_config})
        assert _resolve_node_class_type("my_agent", config) == "gen_visual_report"


class TestSubagentValidationHelpers:
    def test_configured_agentic_node_names_normalizes_keys(self):
        config = _mock_agent_config(agentic_nodes={"my_agent": {}, 42: {}})

        assert _configured_agentic_node_names(config) == frozenset({"my_agent", "42"})

    def test_configured_agentic_node_names_handles_non_mapping(self):
        config = _mock_agent_config(agentic_nodes=["my_agent"])

        assert _configured_agentic_node_names(config) == frozenset()

    def test_visible_subagent_names_filters_hidden_and_foreign_datasource_agents(self):
        config = _mock_agent_config(
            current_datasource="warehouse",
            agentic_nodes={
                "chat": {},
                "feedback": {},
                "warehouse_agent": {"scoped_context": {"datasource": "warehouse"}},
                "sales_agent": _DumpableConfig({"scoped_context": _DumpableConfig({"datasource": "sales"})}),
                "global_agent": {"scoped_context": {}},
                42: {"scoped_context": {"datasource": "warehouse"}},
                "object_config_agent": object(),
            },
        )

        names = _visible_subagent_names(config)

        assert "ask_metrics" in names
        assert "feedback" not in names
        assert "chat" not in names
        assert "warehouse_agent" in names
        assert "global_agent" in names
        assert "42" in names
        assert "object_config_agent" in names
        assert "sales_agent" not in names


# ---------------------------------------------------------------------------
# Tests: create_interactive_node
# ---------------------------------------------------------------------------


class TestCreateInteractiveNode:
    @pytest.mark.parametrize("type_field", ["node_class", "type"])
    def test_configured_unknown_type_does_not_fall_back_to_sql(self, type_field):
        config = _mock_agent_config(agentic_nodes={"custom_agent": {type_field: "unknown_type"}})

        with pytest.raises(ValueError, match="Unknown subagent type 'unknown_type' configured for 'custom_agent'"):
            create_interactive_node("custom_agent", config)

    @patch(
        "datus.agent.node.semantic_modeling_agentic_node.SemanticModelingAgenticNode.__init__",
        return_value=None,
    )
    def test_semantic_modeling(self, mock_init):
        config = _mock_agent_config()
        create_interactive_node("semantic_modeling", config)
        mock_init.assert_called_once_with(
            agent_config=config, execution_mode="interactive", scope=None, session_id=None
        )

    @patch("datus.agent.node.chat_agentic_node.ChatAgenticNode.__init__", return_value=None)
    def test_default_chat_node(self, mock_init):
        config = _mock_agent_config()
        create_interactive_node(None, config, node_id_suffix="_test")
        mock_init.assert_called_once()
        call_kwargs = mock_init.call_args[1]
        assert call_kwargs["node_id"] == "chat_test"
        assert call_kwargs["node_type"] == "chat"

    @patch("datus.agent.node.sql_summary_agentic_node.SqlSummaryAgenticNode.__init__", return_value=None)
    def test_gen_sql_summary(self, mock_init):
        config = _mock_agent_config()
        create_interactive_node("gen_sql_summary", config)
        mock_init.assert_called_once_with(
            node_name="gen_sql_summary",
            agent_config=config,
            execution_mode="interactive",
            scope=None,
            session_id=None,
        )

    @patch("datus.agent.node.gen_visual_report_agentic_node.GenVisualReportAgenticNode.__init__", return_value=None)
    def test_gen_visual_report(self, mock_init):
        config = _mock_agent_config()
        create_interactive_node("gen_visual_report", config, node_id_suffix="_cli")
        mock_init.assert_called_once()
        call_kwargs = mock_init.call_args[1]
        assert call_kwargs["node_id"] == "gen_visual_report_cli"
        assert call_kwargs["node_type"] == "gen_visual_report"

    @patch("datus.agent.node.ask_metrics_agentic_node.AskMetricsAgenticNode.__init__", return_value=None)
    def test_ask_metrics(self, mock_init):
        config = _mock_agent_config()
        create_interactive_node("ask_metrics", config, node_id_suffix="_cli")
        mock_init.assert_called_once()
        call_kwargs = mock_init.call_args[1]
        assert call_kwargs["node_id"] == "ask_metrics_cli"
        assert call_kwargs["node_type"] == "ask_metrics"
        assert call_kwargs["node_name"] == "ask_metrics"

    @patch("datus.agent.node.ask_metrics_agentic_node.AskMetricsAgenticNode.__init__", return_value=None)
    @patch("datus.agent.node.node_factory._resolve_node_class_type", return_value="ask_metrics")
    def test_config_driven_ask_metrics(self, mock_resolve, mock_init):
        config = _mock_agent_config()
        create_interactive_node("custom_metric_agent", config)
        mock_init.assert_called_once()
        assert mock_init.call_args[1]["node_name"] == "custom_metric_agent"

    @patch(
        "datus.agent.node.ontology_analyst_agentic_node.OntologyAnalystAgenticNode.__init__",
        return_value=None,
    )
    def test_ontology_analyst(self, mock_init):
        config = _mock_agent_config()
        create_interactive_node("ontology_analyst", config, node_id_suffix="_cli")
        mock_init.assert_called_once()
        call_kwargs = mock_init.call_args[1]
        assert call_kwargs["node_id"] == "ontology_analyst_cli"
        assert call_kwargs["node_type"] == NodeType.TYPE_ONTOLOGY_ANALYST
        assert call_kwargs["node_name"] == "ontology_analyst"

    @patch(
        "datus.agent.node.ontology_analyst_agentic_node.OntologyAnalystAgenticNode.__init__",
        return_value=None,
    )
    def test_type_driven_custom_ontology_analyst(self, mock_init):
        config = _mock_agent_config(agentic_nodes={"flight_ops": {"type": "ontology_analyst"}})
        create_interactive_node("flight_ops", config)
        mock_init.assert_called_once()
        assert mock_init.call_args[1]["node_name"] == "flight_ops"

    @patch("datus.agent.node.ask_metrics_agentic_node.AskMetricsAgenticNode.__init__", return_value=None)
    def test_type_driven_custom_ask_metrics(self, mock_init):
        config = _mock_agent_config(agentic_nodes={"custom_metric_agent": {"type": "ask_metrics"}})
        create_interactive_node("custom_metric_agent", config)
        mock_init.assert_called_once()
        call_kwargs = mock_init.call_args[1]
        assert call_kwargs["node_type"] == "ask_metrics"
        assert call_kwargs["node_name"] == "custom_metric_agent"

    @patch("datus.agent.node.gen_visual_report_agentic_node.GenVisualReportAgenticNode.__init__", return_value=None)
    @patch("datus.agent.node.node_factory._resolve_node_class_type", return_value="gen_visual_report")
    def test_config_driven_gen_visual_report(self, mock_resolve, mock_init):
        config = _mock_agent_config()
        create_interactive_node("custom_agent", config)
        mock_init.assert_called_once()
        assert mock_init.call_args[1]["node_name"] == "custom_agent"

    @patch("datus.agent.node.gen_table_agentic_node.GenTableAgenticNode.__init__", return_value=None)
    def test_gen_table(self, mock_init):
        config = _mock_agent_config()
        create_interactive_node("gen_table", config)
        mock_init.assert_called_once_with(
            agent_config=config, execution_mode="interactive", node_name=None, scope=None, session_id=None
        )

    @patch("datus.agent.node.gen_sql_agentic_node.GenSQLAgenticNode.__init__", return_value=None)
    def test_default_subagent_is_gen_sql(self, mock_init):
        config = _mock_agent_config(agentic_nodes={"my_custom_sql": {}})
        create_interactive_node("my_custom_sql", config, node_id_suffix="_cli")
        mock_init.assert_called_once()
        call_kwargs = mock_init.call_args[1]
        assert call_kwargs["node_id"] == "my_custom_sql_cli"
        assert call_kwargs["node_type"] == "gen_sql"

    @patch("datus.agent.node.gen_table_agentic_node.GenTableAgenticNode.__init__", return_value=None)
    @patch("datus.agent.node.node_factory._resolve_node_class_type", return_value="gen_table")
    def test_config_driven_gen_table(self, mock_resolve, mock_init):
        config = _mock_agent_config()
        create_interactive_node("wide_table_builder", config)
        mock_init.assert_called_once_with(
            agent_config=config,
            execution_mode="interactive",
            node_name="wide_table_builder",
            scope=None,
            session_id=None,
        )

    @patch("datus.agent.node.gen_skill_agentic_node.SkillCreatorAgenticNode.__init__", return_value=None)
    @patch("datus.agent.node.node_factory._resolve_node_class_type", return_value="gen_skill")
    def test_config_driven_gen_skill(self, mock_resolve, mock_init):
        config = _mock_agent_config()
        create_interactive_node("skill_designer", config, node_id_suffix="_cli")
        mock_init.assert_called_once()
        call_kwargs = mock_init.call_args[1]
        assert call_kwargs["node_id"] == "skill_designer_cli"
        assert call_kwargs["node_name"] == "skill_designer"
        assert call_kwargs["node_type"] == "gen_skill"

    @patch("datus.agent.node.feedback_agentic_node.FeedbackAgenticNode.__init__", return_value=None)
    def test_feedback_routes_to_feedback_node(self, mock_init):
        """`/feedback` must land on FeedbackAgenticNode, not the gen_sql fallback."""
        config = _mock_agent_config()
        create_interactive_node("feedback", config)
        mock_init.assert_called_once_with(
            agent_config=config, execution_mode="interactive", scope=None, session_id=None
        )

    @patch("datus.agent.node.gen_sql_agentic_node.GenSQLAgenticNode.__init__", return_value=None)
    def test_execution_mode_workflow_propagates(self, mock_init):
        """API workflow callers pass execution_mode="workflow"; factory must forward it."""
        config = _mock_agent_config(agentic_nodes={"my_custom_sql": {}})
        create_interactive_node("my_custom_sql", config, execution_mode="workflow")
        mock_init.assert_called_once()
        assert mock_init.call_args[1]["execution_mode"] == "workflow"

    @patch("datus.agent.node.feedback_agentic_node.FeedbackAgenticNode.__init__", return_value=None)
    def test_execution_mode_workflow_for_feedback(self, mock_init):
        """Workflow flag also propagates to nodes that take agent_config-only signatures."""
        config = _mock_agent_config()
        create_interactive_node("feedback", config, execution_mode="workflow")
        mock_init.assert_called_once_with(agent_config=config, execution_mode="workflow", scope=None, session_id=None)

    @patch("datus.agent.node.gen_sql_agentic_node.GenSQLAgenticNode.__init__", return_value=None)
    def test_node_id_override(self, mock_init):
        """node_id kwarg must take precedence over the auto-generated suffix."""
        config = _mock_agent_config(agentic_nodes={"my_custom_sql": {}})
        create_interactive_node("my_custom_sql", config, node_id_suffix="_cli", node_id="api-session-42")
        assert mock_init.call_args[1]["node_id"] == "api-session-42"

    @patch("datus.agent.node.chat_agentic_node.ChatAgenticNode.__init__", return_value=None)
    def test_node_id_override_for_chat(self, mock_init):
        """Default chat node honours the node_id override (used by the API path)."""
        config = _mock_agent_config()
        create_interactive_node(None, config, node_id="api-session-7")
        assert mock_init.call_args[1]["node_id"] == "api-session-7"

    @patch("datus.agent.node.gen_table_agentic_node.GenTableAgenticNode.__init__", return_value=None)
    def test_gen_table_scope_propagates(self, mock_init):
        """API path passes user_id as scope; gen_table must isolate session by user."""
        config = _mock_agent_config()
        create_interactive_node("gen_table", config, scope="user-42")
        assert mock_init.call_args[1]["scope"] == "user-42"

    @patch("datus.agent.node.gen_job_agentic_node.GenJobAgenticNode.__init__", return_value=None)
    def test_gen_job_scope_propagates(self, mock_init):
        """gen_job session files must land under the per-user shard on the API path."""
        config = _mock_agent_config()
        create_interactive_node("gen_job", config, scope="user-42")
        mock_init.assert_called_once_with(
            agent_config=config, execution_mode="interactive", scope="user-42", session_id=None
        )

    @patch("datus.agent.node.gen_skill_agentic_node.SkillCreatorAgenticNode.__init__", return_value=None)
    def test_gen_skill_scope_propagates(self, mock_init):
        """gen_skill must accept and forward scope so user-scoped skill drafts are isolated."""
        config = _mock_agent_config()
        create_interactive_node("gen_skill", config, scope="user-42")
        assert mock_init.call_args[1]["scope"] == "user-42"

    @patch("datus.agent.node.explore_agentic_node.ExploreAgenticNode.__init__", return_value=None)
    def test_explore_execution_mode_propagates(self, mock_init):
        """explore must receive execution_mode so workflow callers don't trip the
        interactive permission-hook ASK path (which would block on a missing
        broker listener in API / gateway runs)."""
        config = _mock_agent_config()
        create_interactive_node("explore", config, execution_mode="workflow")
        assert mock_init.call_args[1]["execution_mode"] == "workflow"


class TestUnknownSubagentWarning:
    LOGGER_NAME = "datus.agent.node.node_factory"

    @staticmethod
    def _unknown_subagent_warnings(caplog):
        return [
            record.getMessage()
            for record in caplog.records
            if record.name == TestUnknownSubagentWarning.LOGGER_NAME and "Unknown subagent" in record.getMessage()
        ]

    @patch("datus.agent.node.gen_sql_agentic_node.GenSQLAgenticNode.__init__", return_value=None)
    def test_known_builtin_gen_sql_does_not_warn(self, mock_init, caplog):
        config = _mock_agent_config()

        with caplog.at_level(logging.WARNING, logger=self.LOGGER_NAME):
            create_interactive_node("gen_sql", config)

        mock_init.assert_called_once()
        assert self._unknown_subagent_warnings(caplog) == []

    @patch("datus.agent.node.gen_sql_agentic_node.GenSQLAgenticNode.__init__", return_value=None)
    def test_configured_agentic_node_key_does_not_warn(self, mock_init, caplog):
        config = _mock_agent_config(agentic_nodes={"my_custom": {}})

        with caplog.at_level(logging.WARNING, logger=self.LOGGER_NAME):
            create_interactive_node("my_custom", config)

        mock_init.assert_called_once()
        assert self._unknown_subagent_warnings(caplog) == []

    @patch("datus.agent.node.gen_sql_agentic_node.GenSQLAgenticNode.__init__", return_value=None)
    def test_unknown_subagent_warns_and_falls_back_to_gen_sql(self, mock_init, caplog):
        config = _mock_agent_config()

        with caplog.at_level(logging.WARNING, logger=self.LOGGER_NAME):
            create_interactive_node("totally_bogus_name_xyz", config)

        mock_init.assert_called_once()
        warning_messages = self._unknown_subagent_warnings(caplog)
        assert len(warning_messages) == 1
        assert "totally_bogus_name_xyz" in warning_messages[0]
        assert "gen_sql" in warning_messages[0]
        assert "Available subagents:" in warning_messages[0]

    @patch("datus.agent.node.gen_sql_agentic_node.GenSQLAgenticNode.__init__", return_value=None)
    def test_unknown_subagent_warning_reaches_caller(self, mock_init, caplog):
        config = _mock_agent_config()
        warnings = []

        with caplog.at_level(logging.WARNING, logger=self.LOGGER_NAME):
            create_interactive_node("totally_bogus_name_xyz", config, on_warning=warnings.append)

        assert len(self._unknown_subagent_warnings(caplog)) == 1
        assert len(warnings) == 1
        assert warnings[0].startswith("Unknown subagent 'totally_bogus_name_xyz'; falling back to gen_sql.")
        assert "Available subagents:" in warnings[0]

    @patch("datus.agent.node.gen_sql_agentic_node.GenSQLAgenticNode.__init__", return_value=None)
    def test_known_subagent_does_not_call_on_warning(self, mock_init):
        warnings = []

        create_interactive_node("gen_sql", _mock_agent_config(), on_warning=warnings.append)

        assert warnings == []

    @patch("datus.agent.node.gen_sql_agentic_node.GenSQLAgenticNode.__init__", return_value=None)
    def test_stale_generate_sql_name_warns(self, mock_init, caplog):
        config = _mock_agent_config()

        with caplog.at_level(logging.WARNING, logger=self.LOGGER_NAME):
            create_interactive_node("generate_sql", config)

        mock_init.assert_called_once()
        warning_messages = self._unknown_subagent_warnings(caplog)
        assert len(warning_messages) == 1
        assert "generate_sql" in warning_messages[0]

    @patch("datus.agent.node.gen_sql_agentic_node.GenSQLAgenticNode.__init__", return_value=None)
    def test_warning_available_names_include_builtins_and_configured_agents(self, mock_init, caplog):
        config = _mock_agent_config(agentic_nodes={"my_custom": {}})

        with caplog.at_level(logging.WARNING, logger=self.LOGGER_NAME):
            create_interactive_node("not_configured", config)

        mock_init.assert_called_once()
        warning_messages = self._unknown_subagent_warnings(caplog)
        assert len(warning_messages) == 1
        assert "ask_metrics" in warning_messages[0]
        assert "my_custom" in warning_messages[0]

    @patch("datus.agent.node.gen_sql_agentic_node.GenSQLAgenticNode.__init__", return_value=None)
    def test_warning_available_names_filter_hidden_and_datasource_scoped_agents(self, mock_init, caplog):
        config = _mock_agent_config(
            current_datasource="warehouse",
            agentic_nodes={
                "feedback": {},
                "warehouse_agent": {"scoped_context": {"datasource": "warehouse"}},
                "sales_agent": {"scoped_context": {"datasource": "sales"}},
            },
        )

        with caplog.at_level(logging.WARNING, logger=self.LOGGER_NAME):
            create_interactive_node("not_configured", config)

        mock_init.assert_called_once()
        warning_messages = self._unknown_subagent_warnings(caplog)
        assert len(warning_messages) == 1
        assert "warehouse_agent" in warning_messages[0]
        assert "sales_agent" not in warning_messages[0]
        assert "feedback" not in warning_messages[0]

    @patch("datus.agent.node.gen_sql_agentic_node.GenSQLAgenticNode.__init__", return_value=None)
    def test_agent_scoped_to_another_datasource_is_reported_unknown(self, mock_init, caplog):
        config = _mock_agent_config(
            current_datasource="warehouse",
            agentic_nodes={"sales_agent": {"scoped_context": {"datasource": "sales"}}},
        )

        with caplog.at_level(logging.WARNING, logger=self.LOGGER_NAME):
            create_interactive_node("sales_agent", config)

        mock_init.assert_called_once()
        warning_messages = self._unknown_subagent_warnings(caplog)
        assert len(warning_messages) == 1
        assert "'sales_agent'" in warning_messages[0]


# ---------------------------------------------------------------------------
# Tests: Node / NodeType ask_metrics wiring
# ---------------------------------------------------------------------------


class TestNodeSemanticWiring:
    def test_new_instance_defaults_to_semantic_modeling(self):
        config = _mock_agent_config()

        with patch(
            "datus.agent.node.semantic_modeling_agentic_node.SemanticModelingAgenticNode.__init__",
            return_value=None,
        ):
            node = Node.new_instance(
                node_id="semantic_node",
                description="semantic authoring",
                node_type=NodeType.TYPE_SEMANTIC,
                agent_config=config,
            )

        assert node.__class__.__name__ == "SemanticModelingAgenticNode"

    def test_new_instance_routes_semantic_modeling(self):
        config = _mock_agent_config()

        with patch(
            "datus.agent.node.semantic_modeling_agentic_node.SemanticModelingAgenticNode.__init__",
            return_value=None,
        ) as mock_init:
            node = Node.new_instance(
                node_id="semantic_node",
                description="semantic authoring",
                node_type=NodeType.TYPE_SEMANTIC,
                agent_config=config,
                node_name="semantic_modeling",
                is_subagent=True,
                session_id="session-1",
            )

        assert node.__class__.__name__ == "SemanticModelingAgenticNode"
        mock_init.assert_called_once_with(
            agent_config=config,
            execution_mode="workflow",
            authoring_scope="full",
            is_subagent=True,
            session_id="session-1",
        )

    def test_new_instance_propagates_datasets_only_scope_before_setup(self):
        from datus.schemas.semantic_agentic_node_models import SemanticNodeInput

        config = _mock_agent_config()
        input_data = SemanticNodeInput(user_message="Model the orders dataset", authoring_scope="datasets")

        with patch(
            "datus.agent.node.semantic_modeling_agentic_node.SemanticModelingAgenticNode.__init__",
            return_value=None,
        ) as mock_init:
            node = Node.new_instance(
                node_id="semantic_node",
                description="dataset authoring",
                node_type=NodeType.TYPE_SEMANTIC,
                input_data=input_data,
                agent_config=config,
                node_name="semantic_modeling",
            )

        mock_init.assert_called_once_with(
            agent_config=config,
            execution_mode="workflow",
            authoring_scope="datasets",
            is_subagent=False,
            session_id=None,
        )
        assert node.input is input_data


class TestNodeAskMetricsWiring:
    @patch("datus.agent.node.ask_metrics_agentic_node.AskMetricsAgenticNode.__init__", return_value=None)
    def test_new_instance_routes_ask_metrics(self, mock_init):
        config = _mock_agent_config()

        node = Node.new_instance(
            node_id="metric_node",
            description="metric QA",
            node_type=NodeType.TYPE_ASK_METRICS,
            input_data=None,
            agent_config=config,
            tools=[],
            node_name="custom_metric_agent",
            is_subagent=True,
            session_id="session-1",
        )

        assert node.__class__.__name__ == "AskMetricsAgenticNode"
        mock_init.assert_called_once()
        call_args = mock_init.call_args.args
        call_kwargs = mock_init.call_args.kwargs
        assert call_args[:7] == (
            "metric_node",
            "metric QA",
            NodeType.TYPE_ASK_METRICS,
            None,
            config,
            [],
            "custom_metric_agent",
        )
        assert call_kwargs["execution_mode"] == "workflow"
        assert call_kwargs["is_subagent"] is True
        assert call_kwargs["session_id"] == "session-1"

    @patch("datus.agent.node.ask_metrics_agentic_node.AskMetricsAgenticNode.__init__", return_value=None)
    def test_from_dict_converts_ask_metrics_input_and_result(self, mock_init):
        config = _mock_agent_config()
        node = Node.from_dict(
            {
                "id": "metric_node",
                "description": "metric QA",
                "type": NodeType.TYPE_ASK_METRICS,
                "input": {"user_message": "What was revenue last month?", "database": "warehouse"},
                "status": "completed",
                "result": {"success": True, "response": "Revenue was 10.", "markdown_report": "Revenue was 10."},
                "start_time": None,
                "end_time": None,
                "dependencies": [],
                "metadata": {},
            },
            agent_config=config,
        )

        init_input = mock_init.call_args.args[3]
        assert isinstance(init_input, AskMetricsNodeInput)
        assert init_input.user_message == "What was revenue last month?"
        assert init_input.database == "warehouse"
        assert isinstance(node.result, AskMetricsNodeResult)
        assert node.result.response == "Revenue was 10."

    @patch(
        "datus.agent.node.ontology_analyst_agentic_node.OntologyAnalystAgenticNode.__init__",
        return_value=None,
    )
    def test_new_instance_routes_ontology_analyst(self, mock_init):
        node = Node.new_instance(
            node_id="ontology_node",
            description="ontology QA",
            node_type=NodeType.TYPE_ONTOLOGY_ANALYST,
            input_data=None,
            agent_config=_mock_agent_config(),
            tools=[],
            node_name="flight_ops",
        )
        assert node.__class__.__name__ == "OntologyAnalystAgenticNode"
        assert mock_init.call_args.args[2] == NodeType.TYPE_ONTOLOGY_ANALYST
        assert mock_init.call_args.kwargs["execution_mode"] == "workflow"

    @patch(
        "datus.agent.node.ontology_analyst_agentic_node.OntologyAnalystAgenticNode.__init__",
        return_value=None,
    )
    def test_from_dict_converts_ontology_analyst_input_and_result(self, mock_init):
        from datus.schemas.ontology_analyst_agentic_node_models import (
            OntologyAnalystNodeInput,
            OntologyAnalystNodeResult,
        )

        node = Node.from_dict(
            {
                "id": "ontology_node",
                "description": "ontology QA",
                "type": NodeType.TYPE_ONTOLOGY_ANALYST,
                "input": {"user_message": "Open P1 alerts into JFK?", "database": "flights"},
                "status": "completed",
                "result": {"success": True, "response": "A007, A011"},
                "start_time": None,
                "end_time": None,
                "dependencies": [],
                "metadata": {},
            },
            agent_config=_mock_agent_config(),
        )
        assert isinstance(mock_init.call_args.args[3], OntologyAnalystNodeInput)
        assert isinstance(node.result, OntologyAnalystNodeResult)
        assert node.result.response == "A007, A011"

    def test_node_type_input_uses_ontology_analyst_model(self):
        from datus.schemas.ontology_analyst_agentic_node_models import OntologyAnalystNodeInput

        result = NodeType.type_input(NodeType.TYPE_ONTOLOGY_ANALYST, {"user_message": "Open alerts"})
        assert isinstance(result, OntologyAnalystNodeInput)

    def test_node_type_input_uses_ask_metrics_model(self):
        result = NodeType.type_input(NodeType.TYPE_ASK_METRICS, {"user_message": "Show revenue"})

        assert isinstance(result, AskMetricsNodeInput)
        assert result.user_message == "Show revenue"


# ---------------------------------------------------------------------------
# Tests: create_node_input
# ---------------------------------------------------------------------------


def _load_node_class(module_path, class_name):
    import importlib

    module = importlib.import_module(module_path)
    return getattr(module, class_name)


class TestCreateNodeInput:
    @pytest.mark.parametrize(
        "node_module,node_class_name,message,kwargs,expected_attrs",
        [
            (
                "datus.agent.node.chat_agentic_node",
                "ChatAgenticNode",
                "hello",
                {"catalog": "cat", "database": "db"},
                {"user_message": "hello", "catalog": "cat"},
            ),
            (
                "datus.agent.node.gen_sql_agentic_node",
                "GenSQLAgenticNode",
                "generate SQL",
                {"catalog": "cat", "plan_mode": True},
                {"user_message": "generate SQL", "plan_mode": True},
            ),
            (
                "datus.agent.node.semantic_modeling_agentic_node",
                "SemanticModelingAgenticNode",
                "build model",
                {"catalog": "cat", "prompt_language": "zh"},
                {"user_message": "build model", "prompt_language": "zh"},
            ),
            (
                "datus.agent.node.sql_summary_agentic_node",
                "SqlSummaryAgenticNode",
                "summarize",
                {"database": "mydb"},
                {"user_message": "summarize", "database": "mydb"},
            ),
            (
                "datus.agent.node.gen_table_agentic_node",
                "GenTableAgenticNode",
                "create table",
                {"catalog": "cat", "database": "db"},
                {"user_message": "create table", "catalog": "cat", "database": "db"},
            ),
            (
                "datus.agent.node.gen_visual_report_agentic_node",
                "GenVisualReportAgenticNode",
                "report",
                {"catalog": "cat", "database": "db"},
                {"user_message": "report", "catalog": "cat", "database": "db"},
            ),
            (
                "datus.agent.node.ask_metrics_agentic_node",
                "AskMetricsAgenticNode",
                "metric answer",
                {"catalog": "cat", "database": "db"},
                {"user_message": "metric answer", "catalog": "cat", "database": "db"},
            ),
            (
                "datus.agent.node.ontology_analyst_agentic_node",
                "OntologyAnalystAgenticNode",
                "open alerts",
                {"catalog": "cat", "database": "db"},
                {"user_message": "open alerts", "catalog": "cat", "database": "db"},
            ),
            (
                "datus.agent.node.feedback_agentic_node",
                "FeedbackAgenticNode",
                "analyze and archive",
                {"database": "db"},
                {"user_message": "analyze and archive", "database": "db"},
            ),
        ],
    )
    def test_create_node_input(self, node_module, node_class_name, message, kwargs, expected_attrs):
        node_class = _load_node_class(node_module, node_class_name)
        node = MagicMock(spec=node_class)
        result = create_node_input(message, node, **kwargs)
        for attr, expected_value in expected_attrs.items():
            assert getattr(result, attr) == expected_value, (
                f"{node_class_name}: expected {attr}={expected_value!r}, got {getattr(result, attr)!r}"
            )

    def test_feedback_source_session_id_wired(self):
        """Feedback branch must forward source_session_id to FeedbackNodeInput."""
        node_class = _load_node_class("datus.agent.node.feedback_agentic_node", "FeedbackAgenticNode")
        node = MagicMock(spec=node_class)
        result = create_node_input(
            "analyze and archive",
            node,
            database="db",
            source_session_id="chat_session_abc",
        )
        assert result.source_session_id == "chat_session_abc"
        assert result.database == "db"
        assert result.user_message == "analyze and archive"

    def test_feedback_source_session_id_defaults_to_none(self):
        """CLI callers leave source_session_id unset → FeedbackNodeInput carries None."""
        node_class = _load_node_class("datus.agent.node.feedback_agentic_node", "FeedbackAgenticNode")
        node = MagicMock(spec=node_class)
        result = create_node_input("/feedback", node)
        assert result.source_session_id is None


@pytest.mark.parametrize("name", ["analytics_explorer", "analytics_builder"])
@pytest.mark.parametrize("field", ["node_class", "type"])
@pytest.mark.parametrize("kind", ["ask_metrics", "gen_sql"])
def test_analytics_named_instance_keeps_explicit_type(real_agent_config, mock_llm_create, name, field, kind):
    from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode
    from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

    real_agent_config.agentic_nodes = {name: {field: kind, "tools": "filesystem_tools.read_file"}}
    node = create_interactive_node(name, real_agent_config, execution_mode="workflow")
    expected = AskMetricsAgenticNode if kind == "ask_metrics" else GenSQLAgenticNode
    assert isinstance(node, expected)
    assert node.get_node_name() == name


@pytest.mark.parametrize("kind", ["analytics_explorer", "analytics_builder"])
def test_analytics_builtin_name_without_type_still_resolves(real_agent_config, mock_llm_create, kind):
    from datus.agent.node.analytics_agentic_node import AnalyticsBuilderAgenticNode, AnalyticsExplorerAgenticNode

    real_agent_config.agentic_nodes = {kind: {"tools": "filesystem_tools.read_file"}}
    node = create_interactive_node(kind, real_agent_config, execution_mode="workflow")
    expected = AnalyticsBuilderAgenticNode if kind == "analytics_builder" else AnalyticsExplorerAgenticNode
    assert type(node) is expected
    assert node.get_node_name() == kind


@pytest.mark.parametrize(
    "name,kind",
    [
        ("analytics_builder", "analytics_explorer"),
        ("analytics_explorer", "analytics_builder"),
    ],
)
def test_explicit_analytics_kind_wins_over_the_other_analytics_name(real_agent_config, mock_llm_create, name, kind):
    real_agent_config.agentic_nodes = {name: {"node_class": kind, "tools": "filesystem_tools.read_file"}}
    node = create_interactive_node(name, real_agent_config, execution_mode="workflow")
    assert node.NODE_NAME == kind
    assert node.type == node.NODE_NAME


@pytest.mark.parametrize(
    "node_type, tools, expected",
    [
        ("chat", None, True),
        ("decision_analysis", None, False),
        ("configurable", None, False),
        ("chat", "db_tools.*, filesystem_tools", True),
        ("gen_sql", "db_tools.*", True),
        ("gen_sql", "filesystem_tools.edit_file", False),
        ("gen_sql", ["filesystem_tools.write_file"], True),
        ("analytics_builder", [], False),
        ("analytics_builder", ["filesystem_tools.*"], True),
        ("analytics_explorer", "filesystem_tools.*", False),
        ("ask_report", None, False),
    ],
)
def test_plan_mode_respects_node_defaults_and_host_tool_selection(node_type, tools, expected):
    assert supports_plan_mode(node_type, tools) is expected


@pytest.mark.parametrize(
    "name, declared, expected",
    [("alias", "chat", True), ("semantic_modeling", "gen_sql", False), ("alias", "unknown", False)],
)
def test_named_host_plan_capability_follows_factory_dispatch(name, declared, expected):
    assert supports_plan_mode(declared, "db_tools.*", subagent_name=name) is expected


def test_plugin_plan_capability_respects_local_overrides(real_agent_config, plugin_env):
    plugin_env(
        "research",
        """manifest_version: 1
agents:
  researcher:
    tools: [write_file]
    scoped_context:
      project_files: [".datus/plans/*.md"]
""",
    )
    node = {"type": "configurable", "source": {"plugin": "research", "agent": "researcher"}}
    real_agent_config.agentic_nodes["research_alias"] = node
    assert supports_interactive_plan_mode("research_alias", real_agent_config)

    node["tools"] = []
    assert not supports_interactive_plan_mode("research_alias", real_agent_config)
