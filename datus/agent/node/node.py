# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, AsyncGenerator, Dict, List, Literal, Optional

from agents import Tool
from datus_db_core import BaseSqlConnector

from datus.configuration.agent_config import AgentConfig
from datus.configuration.node_type import NodeType
from datus.models.base import LLMBaseModel
from datus.schemas.action_history import ActionHistory, ActionHistoryManager
from datus.schemas.chat_agentic_node_models import ChatNodeInput, ChatNodeResult
from datus.schemas.explore_agentic_node_models import ExploreNodeInput, ExploreNodeResult
from datus.schemas.feedback_agentic_node_models import FeedbackNodeInput, FeedbackNodeResult
from datus.schemas.fix_node_models import FixInput
from datus.schemas.gen_sql_agentic_node_models import GenSQLNodeInput, GenSQLNodeResult
from datus.schemas.node_models import (
    BaseInput,
    BaseResult,
    ExecuteSQLInput,
    ExecuteSQLResult,
    OutputInput,
    OutputResult,
)
from datus.schemas.schema_linking_node_models import SchemaLinkingInput, SchemaLinkingResult
from datus.tools.db_tools.db_manager import db_manager_instance
from datus.utils.loggings import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from datus.agent.workflow import Workflow


class Node(ABC):
    """
    Represents a single node in a workflow.
    """

    @classmethod
    def new_instance(
        cls,
        node_id: str,
        description: str,
        node_type: str,
        input_data: BaseInput = None,
        agent_config: Optional[AgentConfig] = None,
        tools: Optional[List[Tool]] = None,
        node_name: Optional[str] = None,
        is_subagent: bool = False,
        session_id: Optional[str] = None,
        execution_mode: Literal["interactive", "workflow"] = "workflow",
    ):
        """Construct a node with workflow defaults or the delegating caller's execution mode."""
        from datus.agent.node import (
            BeginNode,
            ChatAgenticNode,
            CompareNode,
            ExecuteSQLNode,
            FixNode,
            GenSQLAgenticNode,
            HitlNode,
            OutputNode,
            ParallelNode,
            SchemaLinkingNode,
            SelectionNode,
            SubworkflowNode,
        )

        if node_type in {"analytics_explorer", "analytics_builder"}:
            from datus.agent.node.analytics_agentic_node import (
                AnalyticsBuilderAgenticNode,
                AnalyticsExplorerAgenticNode,
            )

            cls = AnalyticsBuilderAgenticNode if node_type == "analytics_builder" else AnalyticsExplorerAgenticNode
            return cls(
                node_id,
                description,
                node_type,
                input_data,
                agent_config,
                tools,
                node_name=node_name,
                execution_mode=execution_mode,
                is_subagent=is_subagent,
                session_id=session_id,
            )
        if node_type == NodeType.TYPE_DECISION_ANALYSIS:
            from datus.agent.node.decision_analysis_agentic_node import DecisionAnalysisAgenticNode

            return DecisionAnalysisAgenticNode(
                node_id,
                description,
                agent_config=agent_config,
                input_data=input_data,
                tools=tools,
                node_name=node_name,
                execution_mode=execution_mode,
                is_subagent=is_subagent,
                session_id=session_id,
            )
        if node_type == NodeType.TYPE_CONFIGURABLE:
            from datus.agent.node.configurable_agentic_node import ConfigurableAgenticNode

            return ConfigurableAgenticNode(
                node_id,
                description,
                node_type,
                input_data,
                agent_config,
                node_name=node_name,
                is_subagent=is_subagent,
                session_id=session_id,
                execution_mode=execution_mode,
            )
        if node_type == NodeType.TYPE_SCHEMA_LINKING:
            return SchemaLinkingNode(node_id, description, node_type, input_data, agent_config)
        elif node_type == NodeType.TYPE_EXECUTE_SQL:
            return ExecuteSQLNode(node_id, description, node_type, input_data, agent_config, tools)
        elif node_type == NodeType.TYPE_OUTPUT:
            return OutputNode(node_id, description, node_type, input_data, agent_config)
        elif node_type == NodeType.TYPE_FIX:
            return FixNode(node_id, description, node_type, input_data, agent_config)
        elif node_type == NodeType.TYPE_HITL:
            return HitlNode(node_id, description, node_type, input_data, agent_config)
        elif node_type == NodeType.TYPE_BEGIN:
            return BeginNode(node_id, description, node_type, input_data, agent_config)
        elif node_type == NodeType.TYPE_PARALLEL:
            return ParallelNode(node_id, description, node_type, input_data, agent_config, tools)
        elif node_type == NodeType.TYPE_SELECTION:
            return SelectionNode(node_id, description, node_type, input_data, agent_config, tools)
        elif node_type == NodeType.TYPE_SUBWORKFLOW:
            return SubworkflowNode(node_id, description, node_type, input_data, agent_config, tools)
        elif node_type == NodeType.TYPE_COMPARE:
            return CompareNode(node_id, description, node_type, input_data, agent_config, tools)
        elif node_type == NodeType.TYPE_CHAT:
            return ChatAgenticNode(
                node_id,
                description,
                node_type,
                input_data,
                agent_config,
                tools,
                execution_mode=execution_mode,
                is_subagent=is_subagent,
                session_id=session_id,
            )
        elif node_type == NodeType.TYPE_GEN_SQL:
            return GenSQLAgenticNode(
                node_id,
                description,
                node_type,
                input_data,
                agent_config,
                tools,
                node_name or NodeType.TYPE_GEN_SQL,
                execution_mode=execution_mode,
                is_subagent=is_subagent,
                session_id=session_id,
            )
        elif node_type == NodeType.TYPE_SEMANTIC:
            semantic_node_name = node_name or "semantic_modeling"
            if semantic_node_name == "semantic_modeling":
                from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

                authoring_scope = getattr(input_data, "authoring_scope", "full") if input_data is not None else "full"
                node = SemanticModelingAgenticNode(
                    agent_config=agent_config,
                    execution_mode=execution_mode,
                    authoring_scope=authoring_scope,
                    is_subagent=is_subagent,
                    session_id=session_id,
                )
            else:  # pragma: no cover - guarded above
                raise AssertionError(f"Unsupported semantic authoring node: {semantic_node_name!r}")
            if input_data is not None:
                node.input = input_data
            return node
        elif node_type == NodeType.TYPE_ASK_METRICS:
            from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode

            return AskMetricsAgenticNode(
                node_id,
                description,
                node_type,
                input_data,
                agent_config,
                tools,
                node_name,
                execution_mode=execution_mode,
                is_subagent=is_subagent,
                session_id=session_id,
            )
        elif node_type == NodeType.TYPE_ONTOLOGY_ANALYST:
            from datus.agent.node.ontology_analyst_agentic_node import OntologyAnalystAgenticNode

            return OntologyAnalystAgenticNode(
                node_id,
                description,
                node_type,
                input_data,
                agent_config,
                tools,
                node_name,
                execution_mode=execution_mode,
                is_subagent=is_subagent,
                session_id=session_id,
            )
        elif node_type == NodeType.TYPE_GEN_VISUAL_REPORT:
            from datus.agent.node.gen_visual_report_agentic_node import GenVisualReportAgenticNode

            return GenVisualReportAgenticNode(
                node_id,
                description,
                node_type,
                input_data,
                agent_config,
                tools,
                node_name,
                execution_mode=execution_mode,
                is_subagent=is_subagent,
                session_id=session_id,
            )
        elif node_type == NodeType.TYPE_EXPLORE:
            from datus.agent.node.explore_agentic_node import ExploreAgenticNode

            return ExploreAgenticNode(
                node_id,
                description,
                node_type,
                input_data,
                agent_config,
                tools,
                node_name,
                execution_mode=execution_mode,
                is_subagent=is_subagent,
                session_id=session_id,
            )
        elif node_type == NodeType.TYPE_GEN_TABLE:
            from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

            node = GenTableAgenticNode(
                agent_config=agent_config,
                execution_mode=execution_mode,
                node_id=node_id,
                node_name=node_name,
                is_subagent=is_subagent,
                session_id=session_id,
            )
            if input_data is not None:
                node.input = input_data
            return node
        elif node_type == NodeType.TYPE_GEN_JOB:
            from datus.agent.node.gen_job_agentic_node import GenJobAgenticNode

            node = GenJobAgenticNode(
                agent_config=agent_config,
                execution_mode=execution_mode,
                is_subagent=is_subagent,
                session_id=session_id,
            )
            if input_data is not None:
                node.input = input_data
            return node
        elif node_type == NodeType.TYPE_GEN_SKILL:
            from datus.agent.node.gen_skill_agentic_node import SkillCreatorAgenticNode

            return SkillCreatorAgenticNode(
                node_id,
                description,
                node_type,
                input_data,
                agent_config,
                tools,
                node_name,
                execution_mode=execution_mode,
                is_subagent=is_subagent,
                session_id=session_id,
            )
        elif node_type == NodeType.TYPE_FEEDBACK:
            from datus.agent.node.feedback_agentic_node import FeedbackAgenticNode

            node = FeedbackAgenticNode(agent_config=agent_config, execution_mode=execution_mode, session_id=session_id)
            if input_data is not None:
                node.input = input_data
            return node
        else:
            raise ValueError(f"Invalid node type: {node_type}")

    def __init__(
        self,
        node_id: str,
        description: str,
        node_type: str,
        input_data: BaseInput = None,
        agent_config: Optional[AgentConfig] = None,
        tools: Optional[List[Tool]] = None,
    ):
        """
        Initialize a node with its metadata.

        Args:
            node_id: Unique identifier for the node
            description: Human-readable description of the node
            node_type: Type of node (e.g., sql_generation, data_validation)
            input_data: Input data for the node
        """
        if node_type not in NodeType.ACTION_TYPES and node_type not in NodeType.CONTROL_TYPES:
            raise ValueError(f"Invalid node type: {node_type}")

        self.id = node_id
        self.description = description
        self.type = node_type
        self.input = input_data
        self.status = "pending"  # pending, running, completed, failed
        self.result = None
        self.start_time = None
        self.end_time = None
        self.dependencies = []  # IDs of nodes that must complete before this one
        self.metadata = {}
        self.agent_config = agent_config
        self.model = None
        self.tools = tools

    def _initialize(self):
        """Initialize the model for this node"""
        model_name = None
        nodes_config = {}

        # Check if model is already initialized (e.g., by AgenticNode or subworkflow config)
        if self.model and isinstance(self.model, LLMBaseModel):
            # Model already initialized, skip re-initialization
            logger.debug(f"Model already initialized for node {self.type}, skipping _initialize")
            return
        elif self.model:
            # self.model contains a model name string
            model_name = self.model
        else:
            # Fall back to agent config
            nodes_config = self.agent_config.nodes
            if self.type in nodes_config:
                node_config = nodes_config[self.type]
                model_name = node_config.model
                node_input = node_config.input
                # If self.input is None, use node_input directly
                if self.input is None:
                    self.input = node_input
                # Otherwise, apply non-None values from node_input as defaults
                elif node_input is not None:
                    for attr, value in node_input.__dict__.items():
                        if value is not None:
                            setattr(self.input, attr, value)

        llm_model = LLMBaseModel.create_model(model_name=model_name, agent_config=self.agent_config)
        logger.info(
            f"Initializing model type: {llm_model.model_config.type}"
            f", model name {llm_model.model_config.model} for node {self.type}"
        )

        if (
            hasattr(llm_model, "set_context")
            and hasattr(self, "workflow")
            and self.workflow
            and llm_model.model_config.save_llm_trace
        ):
            llm_model.set_context(workflow=self.workflow, current_node=self)

        self.model = llm_model

    @abstractmethod
    def update_context(self, workflow: "Workflow") -> Dict:
        pass

    @abstractmethod
    def setup_input(self, workflow: "Workflow") -> Dict:
        pass

    def start(self):
        """
        Mark the node as started.
        """
        self.status = "running"
        self.start_time = time.time()

    def complete(self, result: BaseResult):
        """
        Mark the node as completed with a result.

        Args:
            result: The result of the node execution
        """
        final_status = "completed" if result.success else "failed"
        logger.debug(f"Node.complete: type={self.type}, result.success={result.success}, final_status={final_status}")
        self.status = final_status
        self.result = result
        self.end_time = time.time()

    def fail(self, error: str = None):
        """
        Mark the node as failed with an error message.

        Args:
            error: The error message explaining the failure
        """
        self.status = "failed"
        if error:
            self.result = BaseResult(success=False, error=error)
        self.end_time = time.time()

    @abstractmethod
    def execute(self) -> BaseResult:
        pass

    @abstractmethod
    async def execute_stream(
        self, action_history_manager: Optional[ActionHistoryManager] = None
    ) -> AsyncGenerator[ActionHistory, None]:
        """
        Execute the node with streaming support.

        Each subclass should implement this method to call their corresponding _stream() method.

        Args:
            action_history_manager: Manager for tracking action history

        Yields:
            ActionHistory: Progress updates during node execution
        """

    def run(self):
        """Execute the node based on its type and update status."""
        try:
            self._initialize()
            self.start()

            if self.type in NodeType.ACTION_TYPES or self.type in NodeType.CONTROL_TYPES:
                self.execute()

                logger.debug(
                    f"Node.run checking result: type={self.type}, result_type={type(self.result)}, "
                    f"result_is_not_None={self.result is not None}, "
                    f"result_success={getattr(self.result, 'success', 'N/A')}"
                )
                if self.result is not None and self.result.success:
                    logger.info(f"Node.run calling complete for {self.type}")
                    self.complete(self.result)
                else:
                    logger.error(f"{self.type} node execution failed: {self.result}")
                    self.fail(f"{self.type} node execution failed: {self.result}")
            else:
                raise ValueError(f"Invalid node type: {self.type}")
        except Exception as e:
            logger.error(f"Node execution failed: {str(e)}")
            self.fail(str(e))

        return self.result

    async def run_async(self):
        return self.run()

    async def run_stream(self, action_history_manager: Optional[ActionHistoryManager] = None):
        """Execute the node with streaming support based on its type and update status."""
        try:
            self._initialize()
            self.start()

            if self.type in NodeType.ACTION_TYPES or self.type in NodeType.CONTROL_TYPES:
                # Execute with streaming and collect results
                async for action in self.execute_stream(action_history_manager):
                    yield action

                if self.result is not None and self.result.success:
                    self.complete(self.result)
                else:
                    logger.error(f"{self.type} node execution failed: {self.result}")
                    self.fail(f"{self.type} node execution failed: {self.result}")
            else:
                raise ValueError(f"Invalid node type: {self.type}")
        except Exception as e:
            logger.error(f"Node streaming execution failed: {str(e)}")
            self.fail(str(e))

    def add_dependency(self, node_id: str):
        """
        Add a dependency to this node.

        Args:
            node_id: ID of the node that must complete before this one
        """
        if node_id not in self.dependencies:
            self.dependencies.append(node_id)

    def _sql_connector(self, database_name: str = "") -> BaseSqlConnector:
        # Route by (datasource, database); DBManager binds the connector to the database.
        return db_manager_instance(self.agent_config.datasource_configs).get_conn(
            self.agent_config.current_datasource, database_name
        )

    def to_dict(self) -> Dict:
        """
        Convert the node to a dictionary representation.

        Returns:
            Dictionary representation of the node
        """
        return {
            "id": self.id,
            **({"session_id": self.session_id} if getattr(self, "session_id", None) else {}),
            "description": self.description,
            "type": self.type,
            "input": (
                dict(self.input) if isinstance(self.input, BaseInput) else self.input
            ),  # try to use BaseInput for all input data
            "status": self.status,
            "result": dict(self.result) if isinstance(self.result, BaseResult) else self.result,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "dependencies": self.dependencies,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, node_dict: Dict[str, Any], agent_config: Optional[AgentConfig] = None) -> Node:
        """Create a Node instance from dictionary representation."""
        # Convert input data based on a node type
        input_data = node_dict["input"]
        if isinstance(input_data, dict):
            try:
                if node_dict["type"] == NodeType.TYPE_SCHEMA_LINKING:
                    input_data = SchemaLinkingInput(**input_data)
                elif node_dict["type"] == NodeType.TYPE_EXECUTE_SQL:
                    input_data = ExecuteSQLInput(**input_data)
                elif node_dict["type"] == NodeType.TYPE_OUTPUT:
                    input_data = OutputInput(**input_data)
                elif node_dict["type"] == NodeType.TYPE_FIX:
                    input_data = FixInput(**input_data)
                elif node_dict["type"] in {
                    NodeType.TYPE_CHAT,
                    NodeType.TYPE_ANALYTICS_EXPLORER,
                    NodeType.TYPE_ANALYTICS_BUILDER,
                }:
                    input_data = ChatNodeInput(**input_data)
                elif node_dict["type"] in NodeType.CONFIGURABLE_TYPES:
                    from datus.schemas.configurable_agentic_node_models import ConfigurableNodeInput

                    input_data = ConfigurableNodeInput(**input_data)
                elif node_dict["type"] == NodeType.TYPE_GEN_SQL:
                    input_data = GenSQLNodeInput(**input_data)
                elif node_dict["type"] == NodeType.TYPE_ASK_METRICS:
                    from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeInput

                    input_data = AskMetricsNodeInput(**input_data)
                elif node_dict["type"] == NodeType.TYPE_ONTOLOGY_ANALYST:
                    from datus.schemas.ontology_analyst_agentic_node_models import OntologyAnalystNodeInput

                    input_data = OntologyAnalystNodeInput(**input_data)
                elif node_dict["type"] == NodeType.TYPE_GEN_VISUAL_REPORT:
                    from datus.schemas.gen_visual_report_models import GenVisualReportNodeInput

                    input_data = GenVisualReportNodeInput(**input_data)
                elif node_dict["type"] == NodeType.TYPE_EXPLORE:
                    input_data = ExploreNodeInput(**input_data)
                elif node_dict["type"] == NodeType.TYPE_GEN_TABLE:
                    from datus.schemas.semantic_agentic_node_models import SemanticNodeInput

                    input_data = SemanticNodeInput(**input_data)
                elif node_dict["type"] == NodeType.TYPE_FEEDBACK:
                    input_data = FeedbackNodeInput(**input_data)
            except Exception as e:
                logger.warning(f"Failed to convert input data for {node_dict['type']}: {e}")
                input_data = None

        # Create node instance
        node = cls.new_instance(
            node_id=node_dict["id"],
            session_id=node_dict.get("session_id"),
            description=node_dict["description"],
            node_type=node_dict["type"],
            input_data=input_data,
            agent_config=agent_config,
            node_name=(
                (node_dict.get("metadata") or {}).get("agent_name")
                if node_dict["type"] in NodeType.CONFIGURABLE_TYPES
                else None
            ),
        )

        # Convert result data based on node type
        result_data = node_dict["result"]
        if isinstance(result_data, dict):
            try:
                # TODO: use factory pattern to create the result data
                if node_dict["type"] == NodeType.TYPE_SCHEMA_LINKING:
                    result_data = SchemaLinkingResult(**result_data)
                elif node_dict["type"] == NodeType.TYPE_EXECUTE_SQL:
                    result_data = ExecuteSQLResult(**result_data)
                elif node_dict["type"] == NodeType.TYPE_OUTPUT:
                    result_data = OutputResult(**result_data)
                elif node_dict["type"] == NodeType.TYPE_CHAT:
                    result_data = ChatNodeResult(**result_data)
                elif node_dict["type"] in NodeType.CONFIGURABLE_TYPES:
                    from datus.schemas.configurable_agentic_node_models import ConfigurableNodeResult

                    result_data = ConfigurableNodeResult(**result_data)
                elif node_dict["type"] == NodeType.TYPE_GEN_SQL:
                    result_data = GenSQLNodeResult(**result_data)
                elif node_dict["type"] == NodeType.TYPE_ASK_METRICS:
                    from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeResult

                    result_data = AskMetricsNodeResult(**result_data)
                elif node_dict["type"] == NodeType.TYPE_ONTOLOGY_ANALYST:
                    from datus.schemas.ontology_analyst_agentic_node_models import OntologyAnalystNodeResult

                    result_data = OntologyAnalystNodeResult(**result_data)
                elif node_dict["type"] == NodeType.TYPE_GEN_VISUAL_REPORT:
                    from datus.schemas.gen_visual_report_models import GenVisualReportNodeResult

                    result_data = GenVisualReportNodeResult(**result_data)
                elif node_dict["type"] == NodeType.TYPE_EXPLORE:
                    result_data = ExploreNodeResult(**result_data)
                elif node_dict["type"] == NodeType.TYPE_GEN_TABLE:
                    from datus.schemas.semantic_agentic_node_models import SemanticNodeResult

                    result_data = SemanticNodeResult(**result_data)
                elif node_dict["type"] == NodeType.TYPE_FEEDBACK:
                    result_data = FeedbackNodeResult(**result_data)
                elif "success" in result_data:
                    result_data = BaseResult(**result_data)
            except Exception as e:
                logger.warning(f"Failed to convert result data for {node_dict['type']}: {e}")
                result_data = None

        # Set additional attributes
        node.status = node_dict["status"]
        node.result = result_data
        node.start_time = node_dict["start_time"]
        node.end_time = node_dict["end_time"]
        node.dependencies = node_dict["dependencies"]
        node.metadata = node_dict["metadata"]

        return node
