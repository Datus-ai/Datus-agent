# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

from typing import Optional, get_type_hints

from pydantic import BaseModel, create_model

from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeInput
from datus.schemas.chat_agentic_node_models import ChatNodeInput
from datus.schemas.compare_node_models import CompareInput
from datus.schemas.configurable_agentic_node_models import ConfigurableNodeInput
from datus.schemas.explore_agentic_node_models import ExploreNodeInput
from datus.schemas.feedback_agentic_node_models import FeedbackNodeInput
from datus.schemas.fix_node_models import FixInput
from datus.schemas.gen_skill_agentic_node_models import SkillCreatorNodeInput
from datus.schemas.gen_sql_agentic_node_models import GenSQLNodeInput
from datus.schemas.gen_visual_dashboard_models import GenVisualDashboardNodeInput
from datus.schemas.gen_visual_report_models import GenVisualReportNodeInput
from datus.schemas.node_models import ExecuteSQLInput, OutputInput
from datus.schemas.ontology_analyst_agentic_node_models import OntologyAnalystNodeInput
from datus.schemas.parallel_node_models import ParallelInput, SelectionInput
from datus.schemas.schema_linking_node_models import SchemaLinkingInput
from datus.schemas.semantic_agentic_node_models import SemanticNodeInput
from datus.schemas.sql_summary_agentic_node_models import SqlSummaryNodeInput
from datus.schemas.subworkflow_node_models import SubworkflowInput


class NodeType:
    # Workflow control node types
    TYPE_BEGIN = "start"
    # TYPE_EVALUATE = "evaluate"
    TYPE_HITL = "hitl"
    TYPE_PARALLEL = "parallel"
    TYPE_SELECTION = "selection"
    TYPE_SUBWORKFLOW = "subworkflow"

    # Control node types list
    CONTROL_TYPES = [TYPE_BEGIN, TYPE_HITL, TYPE_PARALLEL, TYPE_SELECTION, TYPE_SUBWORKFLOW]

    # SQL workflow action types
    TYPE_SCHEMA_LINKING = "schema_linking"  # For database schema analysis
    TYPE_EXECUTE_SQL = "execute_sql"  # For SQL query execution
    TYPE_OUTPUT = "output"  # For result presentation
    TYPE_FIX = "fix"  # For fixing the SQL query
    TYPE_COMPARE = "compare"  # For comparing SQL with expectations

    # Agentic node types
    TYPE_ANALYTICS_EXPLORER = "analytics_explorer"
    TYPE_ANALYTICS_BUILDER = "analytics_builder"
    TYPE_CHAT = "chat"  # For conversational AI interactions
    TYPE_DECISION_ANALYSIS = "decision_analysis"
    TYPE_CONFIGURABLE = "configurable"
    TYPE_GEN_SQL = "gen_sql"  # For SQL generation with conversational AI
    TYPE_SEMANTIC = "semantic"  # For semantic model generation
    TYPE_SQL_SUMMARY = "sql_summary"  # For SQL summary generation
    TYPE_ASK_METRICS = "ask_metrics"  # For fast metric-based question answering
    TYPE_ONTOLOGY_ANALYST = "ontology_analyst"  # Metric and record questions over an Ossie ontology
    TYPE_GEN_VISUAL_REPORT = "gen_visual_report"  # For structured (manifest + queries) report generation
    TYPE_GEN_VISUAL_DASHBOARD = "gen_visual_dashboard"  # For parameterized dashboard generation
    TYPE_EXPLORE = "explore"  # For read-only data exploration and context gathering
    TYPE_GEN_TABLE = "gen_table"  # For wide table generation from JOIN SQL
    TYPE_GEN_JOB = "gen_job"  # For data pipeline jobs: single-database ETL AND cross-database migration
    TYPE_GEN_SKILL = "gen_skill"  # For skill creation, editing, and review
    TYPE_GEN_DASHBOARD = "gen_dashboard"  # For BI dashboard creation and management
    TYPE_SCHEDULER = "scheduler"  # For job scheduler management and monitoring
    TYPE_FEEDBACK = "feedback"  # For conversation feedback analysis and knowledge archival

    CONFIGURABLE_TYPES = frozenset({TYPE_CONFIGURABLE, TYPE_DECISION_ANALYSIS})

    ACTION_TYPES = [
        TYPE_SCHEMA_LINKING,
        TYPE_EXECUTE_SQL,
        TYPE_OUTPUT,
        TYPE_FIX,
        TYPE_COMPARE,
        TYPE_ANALYTICS_EXPLORER,
        TYPE_ANALYTICS_BUILDER,
        TYPE_CHAT,
        TYPE_CONFIGURABLE,
        TYPE_DECISION_ANALYSIS,
        TYPE_GEN_SQL,
        TYPE_SEMANTIC,
        TYPE_SQL_SUMMARY,
        TYPE_ASK_METRICS,
        TYPE_ONTOLOGY_ANALYST,
        TYPE_GEN_VISUAL_REPORT,
        TYPE_GEN_VISUAL_DASHBOARD,
        TYPE_EXPLORE,
        TYPE_GEN_TABLE,
        TYPE_GEN_JOB,
        TYPE_GEN_SKILL,
        TYPE_GEN_DASHBOARD,
        TYPE_SCHEDULER,
        TYPE_FEEDBACK,
    ]

    NODE_TYPE_DESCRIPTIONS = {
        TYPE_BEGIN: "Beginning of the workflow",
        TYPE_SCHEMA_LINKING: "Understand the query and find related schemas",
        TYPE_EXECUTE_SQL: "Execute SQL query",
        TYPE_OUTPUT: "Return the results to the user",
        TYPE_HITL: "Human in the loop",
        TYPE_FIX: "Fix the SQL query",
        TYPE_PARALLEL: "Execute child nodes in parallel",
        TYPE_SELECTION: "Select best result from multiple candidates",
        TYPE_SUBWORKFLOW: "Execute a nested workflow",
        TYPE_COMPARE: "Compare SQL with expectations",
        TYPE_ANALYTICS_EXPLORER: "Read-only analytics with shared context",
        TYPE_ANALYTICS_BUILDER: "Analytics and file-based deliverables",
        TYPE_CHAT: "Conversational AI interactions with tool calling",
        TYPE_DECISION_ANALYSIS: "Analyze a business decision using the task's selected semantic assets",
        TYPE_CONFIGURABLE: "Configured behavior with explicit tools, skills, MCP and resources",
        TYPE_GEN_SQL: "SQL generation with conversational AI and tool calling",
        TYPE_SEMANTIC: "Semantic model generation with conversational AI",
        TYPE_SQL_SUMMARY: "SQL summary generation with conversational AI",
        TYPE_ASK_METRICS: "Fast metric-based question answering with semantic metrics",
        TYPE_ONTOLOGY_ANALYST: "Metric and record question answering over an Apache Ossie ontology",
        TYPE_GEN_VISUAL_REPORT: ("Visualizable report generation producing render/*.jsx + queries/* artifacts"),
        TYPE_GEN_VISUAL_DASHBOARD: (
            "Parameterized dashboard generation producing render/*.jsx + queries/*.sql.j2 artifacts"
        ),
        TYPE_EXPLORE: "Read-only data exploration and context gathering",
        TYPE_GEN_TABLE: "Wide table generation from JOIN SQL with CTAS",
        TYPE_GEN_JOB: (
            "Data pipeline job execution: single-database ETL and cross-database migration "
            "(with type mapping, DDL validation, and reconciliation)"
        ),
        TYPE_GEN_SKILL: "Skill creation, editing, and review",
        TYPE_GEN_DASHBOARD: "BI dashboard creation and management",
        TYPE_SCHEDULER: "Job scheduler management and monitoring",
        TYPE_FEEDBACK: "Conversation feedback analysis and knowledge archival",
    }

    @classmethod
    def get_description(cls, node_type: str) -> str:
        return cls.NODE_TYPE_DESCRIPTIONS.get(node_type, f"Unknown node type: {node_type} for workflow")

    @classmethod
    def type_input(cls, node_type: str, input_data: dict, ignore_require_check: bool = False):
        # TODO: use factory pattern to create the input data
        if node_type == NodeType.TYPE_SCHEMA_LINKING:
            input_data_cls = SchemaLinkingInput
        elif node_type == NodeType.TYPE_EXECUTE_SQL:
            input_data_cls = ExecuteSQLInput
        elif node_type == NodeType.TYPE_OUTPUT:
            input_data_cls = OutputInput
        elif node_type == NodeType.TYPE_FIX:
            input_data_cls = FixInput
        elif node_type == NodeType.TYPE_PARALLEL:
            input_data_cls = ParallelInput
        elif node_type == NodeType.TYPE_SELECTION:
            input_data_cls = SelectionInput
        elif node_type == NodeType.TYPE_SUBWORKFLOW:
            input_data_cls = SubworkflowInput
        elif node_type == NodeType.TYPE_COMPARE:
            input_data_cls = CompareInput
        elif node_type in {NodeType.TYPE_CHAT, NodeType.TYPE_ANALYTICS_EXPLORER, NodeType.TYPE_ANALYTICS_BUILDER}:
            input_data_cls = ChatNodeInput
        elif node_type in NodeType.CONFIGURABLE_TYPES:
            input_data_cls = ConfigurableNodeInput
        elif node_type == NodeType.TYPE_GEN_SQL:
            input_data_cls = GenSQLNodeInput
        elif node_type == NodeType.TYPE_SEMANTIC:
            input_data_cls = SemanticNodeInput
        elif node_type == NodeType.TYPE_SQL_SUMMARY:
            input_data_cls = SqlSummaryNodeInput
        elif node_type == NodeType.TYPE_ASK_METRICS:
            input_data_cls = AskMetricsNodeInput
        elif node_type == NodeType.TYPE_ONTOLOGY_ANALYST:
            input_data_cls = OntologyAnalystNodeInput
        elif node_type == NodeType.TYPE_GEN_VISUAL_REPORT:
            input_data_cls = GenVisualReportNodeInput
        elif node_type == NodeType.TYPE_GEN_VISUAL_DASHBOARD:
            input_data_cls = GenVisualDashboardNodeInput
        elif node_type == NodeType.TYPE_EXPLORE:
            input_data_cls = ExploreNodeInput
        elif node_type == NodeType.TYPE_GEN_TABLE:
            input_data_cls = SemanticNodeInput
        elif node_type == NodeType.TYPE_GEN_JOB:
            input_data_cls = SemanticNodeInput
        elif node_type == NodeType.TYPE_GEN_SKILL:
            input_data_cls = SkillCreatorNodeInput
        elif node_type == NodeType.TYPE_GEN_DASHBOARD:
            from datus.schemas.gen_dashboard_agentic_node_models import GenDashboardNodeInput

            input_data_cls = GenDashboardNodeInput
        elif node_type == NodeType.TYPE_SCHEDULER:
            from datus.schemas.scheduler_agentic_node_models import SchedulerNodeInput

            input_data_cls = SchedulerNodeInput
        elif node_type == NodeType.TYPE_FEEDBACK:
            input_data_cls = FeedbackNodeInput
        else:
            raise NotImplementedError(f"node_type {node_type} not implemented")

        if ignore_require_check:
            input_data_cls = cls.make_optional_model(input_data_cls)
        if input_data:
            return input_data_cls(**input_data)
        return input_data_cls()

    # By default, Pydantic v2 validates required fields, but since we are using it as a config,
    # we don't need that strict validation. Therefore, we introduce this to relax the checks.
    def make_optional_model(base_model: type[BaseModel], name_suffix="_Relaxed"):
        # Get field types from class annotations
        type_hints = get_type_hints(base_model)

        fields = {name: (Optional[typ], None) for name, typ in type_hints.items()}

        new_model = create_model(base_model.__name__ + name_suffix, __base__=base_model, **fields)
        return new_model
