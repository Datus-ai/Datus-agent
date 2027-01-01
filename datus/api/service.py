# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import argparse
import copy
import csv
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from io import StringIO
from typing import Any, AsyncGenerator, Dict, List
from uuid import uuid4

from fastapi import Depends, FastAPI, Form, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from datus.agent.agent import Agent
from datus.api.auth import load_auth_provider
from datus.api.auth.access import configured_token, install_browser_access, require_api_token
from datus.api.deps import init_deps
from datus.api.services.background_drain import drain_background_tasks
from datus.api.services.datus_service_cache import DatusServiceCache
from datus.configuration.agent_config_loader import load_agent_config, parse_config_path
from datus.schemas.action_history import ActionHistory, ActionHistoryManager, ActionRole, ActionStatus
from datus.schemas.node_models import SqlTask
from datus.storage.task import TaskStore
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.loggings import configure_entrypoint_logging, get_logger

from ..utils.json_utils import to_str
from .legacy_auth import auth_service, get_current_client
from .legacy_models import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    Mode,
    RunWorkflowRequest,
    RunWorkflowResponse,
    TokenResponse,
)

logger = get_logger(__name__)

_form_required = Form(...)
_form_client_id = Form(...)
_form_client_secret = Form(...)
_form_grant_type = Form(...)
_depends_get_current_client = Depends(get_current_client)


class DatusAPIService:
    """Main service class for Datus Agent API."""

    def __init__(self, args: argparse.Namespace):
        self.agents: Dict[str, Agent] = {}
        self.agent_config = None
        self.args = args
        self.task_store = None

    async def initialize(self):
        """Initialize the service with default configurations."""
        configure_entrypoint_logging(self.args, if_unconfigured=True)
        # Load default agent configuration
        self.agent_config = load_agent_config(**vars(self.args))
        logger.info("Agent configuration loaded successfully")

        try:
            am = self.agent_config.active_model()
            logger.info("Active model: %s/%s", am.type, am.model)
        except Exception:
            logger.warning(
                "No active LLM model configured. Chat features will be unavailable "
                "until a model is set up via 'datus' CLI + /model command."
            )

        # Initialize task store
        self.task_store = TaskStore()
        logger.info("Task store initialized successfully")

        # Clean up old tasks on startup
        cleaned_count = self.task_store.cleanup_old_tasks(hours=24)
        if cleaned_count > 0:
            logger.info(f"Cleaned up {cleaned_count} old task records on startup")

    def _parse_csv_to_list(self, csv_string: str) -> List[Dict[str, Any]]:
        """Parse CSV string to list of dictionaries."""
        try:
            if not csv_string or not csv_string.strip():
                return []

            reader = csv.DictReader(StringIO(csv_string.strip()))
            return [dict(row) for row in reader]
        except Exception as e:
            logger.warning(f"Failed to parse CSV data: {e}")
            return []

    def _generate_task_id(self, client_id: str) -> str:
        """Generate task ID using client_id and timestamp."""
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        return f"{client_id}_{timestamp}_{uuid4().hex}"

    def get_agent(self, datasource: str) -> Agent:
        """Get or create an agent for the specified datasource."""
        if datasource not in self.agents:
            if not self.agent_config:
                raise HTTPException(status_code=500, detail="Agent configuration not available")

            # Cached agents can run concurrently. Each owns its datasource selection.
            config = copy.copy(self.agent_config)
            config.current_datasource = datasource
            self.agents[datasource] = Agent(self.args, config)
            logger.info(f"Created new agent for datasource: {datasource}")

        return self.agents[datasource]

    def _create_sql_task(self, request: RunWorkflowRequest, task_id: str, agent: Agent) -> SqlTask:
        """Create SQL task from request parameters."""
        subject_path = request.subject_path
        external_knowledge = request.ext_knowledge or ""

        return SqlTask(
            id=task_id,
            datasource=request.datasource,
            task=request.task,
            catalog_name=request.catalog_name or "",
            database_name=request.database_name or "default",
            schema_name=request.schema_name or "",
            subject_path=subject_path or [],
            external_knowledge=external_knowledge,
            output_dir=agent.global_config.output_dir,
            current_date=request.current_date,
        )

    def _create_response(
        self,
        task_id: str,
        request: RunWorkflowRequest,
        status: str,
        sql_query: str = None,
        query_results: list = None,
        metadata: dict = None,
        error: str = None,
        execution_time: float = None,
    ) -> RunWorkflowResponse:
        """Create standardized workflow response."""
        return RunWorkflowResponse(
            task_id=task_id,
            status=status,
            workflow=request.workflow,
            sql=sql_query,
            result=query_results,
            metadata=metadata,
            error=error,
            execution_time=execution_time,
        )

    async def run_workflow(self, request: RunWorkflowRequest, client_id: str = None) -> RunWorkflowResponse:
        """Execute a workflow synchronously and return results."""
        task_id = request.task_id or self._generate_task_id(client_id or "unknown")
        start_time = time.time()

        try:
            # Initialize task tracking in database
            if self.task_store:
                self.task_store.create_task(task_id, request.task)

            # Get agent for the datasource
            agent = self.get_agent(request.datasource)

            # Create SQL task
            sql_task = self._create_sql_task(request, task_id, agent)

            # Synchronous agentic nodes drive their own event loop. Keep the
            # runner in a worker and task-store operations on the request loop.
            runner = agent.create_workflow_runner()
            result = await run_in_threadpool(runner.run, sql_task)
            workflow = runner.workflow
            execution_time = time.time() - start_time

            if result and result.get("status") == "completed":
                # Extract SQL and results from the workflow
                sql_query = None
                query_results = None

                # Get the last SQL context from workflow using the correct method
                try:
                    if workflow:
                        last_sql_context = workflow.get_last_sqlcontext()
                        sql_query = last_sql_context.sql_query
                        query_results_raw = last_sql_context.sql_return

                        # Convert CSV string to list of dictionaries for API response
                        if query_results_raw and isinstance(query_results_raw, str):
                            query_results = self._parse_csv_to_list(query_results_raw)
                        else:
                            query_results = None

                        # Update task in database (store as string)
                        if self.task_store:
                            self.task_store.update_task(
                                task_id,
                                sql_query=sql_query,
                                sql_result=str(query_results_raw) if query_results_raw else "",
                            )
                except Exception as e:
                    if isinstance(e, DatusException) and e.code == ErrorCode.NODE_NO_SQL_CONTEXT:
                        raise
                    logger.warning(f"Could not extract SQL context for task {task_id}: {e}")
                    # Continue without SQL data

                # Update task status to completed
                if self.task_store:
                    self.task_store.update_task(task_id, status="completed")

                return self._create_response(
                    task_id=task_id,
                    request=request,
                    status="completed",
                    sql_query=sql_query,
                    query_results=query_results,
                    metadata=result,
                    execution_time=execution_time,
                )
            else:
                # Update task status to failed
                if self.task_store:
                    self.task_store.update_task(task_id, status="failed")

                return self._create_response(
                    task_id=task_id,
                    request=request,
                    status="failed",
                    metadata=result,
                    error="Workflow execution failed",
                    execution_time=execution_time,
                )

        except Exception as e:
            logger.error(f"Error executing workflow {task_id}: {e}")
            # Update task status to failed
            if self.task_store:
                self.task_store.update_task(task_id, status="failed")
            return self._create_response(
                task_id=task_id, request=request, status="error", error=str(e), execution_time=time.time() - start_time
            )

    async def run_workflow_stream(
        self, request: RunWorkflowRequest, client_id: str = None
    ) -> AsyncGenerator[ActionHistory, None]:
        """Execute a workflow with streaming support and yield progress updates."""
        task_id = request.task_id or self._generate_task_id(client_id or "unknown")

        try:
            # Get agent for the datasource
            agent = self.get_agent(request.datasource)

            # Create SQL task
            sql_task = self._create_sql_task(request, task_id, agent)

            # Create action history manager for tracking
            action_history_manager = ActionHistoryManager()

            # Execute workflow with streaming
            async for action in agent.run_stream(sql_task, action_history_manager=action_history_manager):
                yield action

        except Exception as e:
            logger.error(f"Error executing streaming workflow {task_id}: {e}")
            # Yield error action
            error_action = ActionHistory(
                action_id="workflow_error",
                role=ActionRole.WORKFLOW,
                messages=f"Workflow execution failed: {str(e)}",
                action_type="error",
                input={"task_id": task_id},
                status=ActionStatus.FAILED,
                output={"error": str(e)},
            )
            yield error_action

    async def record_feedback(self, request: FeedbackRequest) -> FeedbackResponse:
        """Record user feedback for a task."""
        try:
            if not self.task_store:
                raise HTTPException(status_code=500, detail="Task store not initialized")

            # Record the feedback by updating the user_feedback field
            recorded_data = self.task_store.record_feedback(task_id=request.task_id, status=request.status.value)

            return FeedbackResponse(
                task_id=recorded_data["task_id"], acknowledged=True, recorded_at=recorded_data["recorded_at"]
            )

        except Exception as e:
            logger.error(f"Error recording feedback for task {request.task_id}: {e}")
            return FeedbackResponse(
                task_id=request.task_id,
                acknowledged=False,
                recorded_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )

    async def health_check(self) -> HealthResponse:
        """Perform health check on the service."""
        try:
            # Check default agent if available
            database_status = {}
            llm_status = "unknown"

            if self.agent_config:
                # Create a temporary agent for health check using service configuration
                temp_agent = Agent(self.args, self.agent_config)

                # Check database connectivity
                db_check = temp_agent.check_db()
                database_status[self.agent_config.current_datasource] = db_check.get("status", "unknown")

                # Check LLM connectivity
                llm_check = temp_agent.probe_llm()
                llm_status = llm_check.get("status", "unknown")

            return HealthResponse(
                status="healthy", version="1.0.0", database_status=database_status, llm_status=llm_status
            )
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return HealthResponse(
                status="unhealthy", version="1.0.0", database_status={"error": str(e)}, llm_status="error"
            )


# Global service instance - will be initialized with command line args
service = None


async def generate_sse_stream(req: RunWorkflowRequest, current_client: str):
    """Generate Server-Sent Events stream for workflow execution."""
    import json

    task_id = req.task_id or service._generate_task_id(current_client)
    start_time = time.time()

    try:
        # Initialize task tracking in database
        if service.task_store:
            service.task_store.create_task(task_id, req.task)

        # Send started event
        yield f"event: started\ndata: {to_str({'task_id': task_id, 'client': current_client})}\n\n"

        # Execute workflow with streaming
        sql_query = None

        stream_request = req.model_copy(update={"task_id": task_id})
        async for action in service.run_workflow_stream(stream_request, current_client):
            # Map different action types to SSE events
            if action.action_type == "sql_generation" and action.status == "success":
                if action.output and "sql_query" in action.output:
                    sql_query = action.output["sql_query"]
                    # Update task in database
                    if service.task_store:
                        service.task_store.update_task(task_id, sql_query=sql_query)
                    yield f"event: sql_generated\ndata: {to_str({'sql': sql_query})}\n\n"

            elif action.action_type == "sql_execution" and action.status == "success":
                output = action.output or {}
                if output.get("has_results"):
                    sql_result = output.get("sql_result", "")
                    # Update task in database
                    if service.task_store:
                        service.task_store.update_task(task_id, sql_result=str(sql_result))
                    result_data = {"row_count": output.get("row_count", 0), "sql_result": sql_result}
                    yield f"event: execution_complete\ndata: {to_str(result_data)}\n\n"

            elif action.action_type == "output_generation" and action.status == "success":
                output = action.output or {}
                output_data = {
                    "output_generated": output.get("output_generated", True),
                    "sql_query": output.get("sql_query", ""),
                    "sql_result": output.get("sql_result", ""),
                }
                yield f"event: output_ready\ndata: {to_str(output_data)}\n\n"

            elif action.action_type == "workflow_completion":
                logger.info(
                    f"Workflow completion action: {action}, action_type: {action.action_type}, status: {action.status}"
                )
                if action.status == "success":
                    # Update task status to completed
                    if service.task_store:
                        service.task_store.update_task(task_id, status="completed")
                    execution_time_ms = int((time.time() - start_time) * 1000)
                    yield f"event: done\ndata: {json.dumps({'exec_time_ms': execution_time_ms})}\n\n"
                elif action.status == "failed":
                    # Update task status to failed
                    if service.task_store:
                        service.task_store.update_task(task_id, status="failed")
                    error_msg = (action.output or {}).get("error", "Unknown error")
                    yield f"event: error\ndata: {to_str({'error': error_msg})}\n\n"
                # For status="processing", do nothing and wait for final status

            elif action.status == "failed":
                error_msg = (action.output or {}).get("error", "Action failed")
                yield f"event: error\ndata: {to_str({'error': error_msg, 'action_id': action.action_id})}\n\n"

            # Send progress updates for workflow steps and node execution
            elif action.action_id == "workflow_initialization":
                progress_data = {"action": "initialization", "status": action.status, "message": action.messages}
                yield f"event: progress\ndata: {to_str(progress_data)}\n\n"

            elif action.action_id.startswith("node_execution_"):
                node_info = action.input or {}
                node_data = {
                    "action": "node_execution",
                    "status": action.status,
                    "node_type": node_info.get("node_type", ""),
                    "description": node_info.get("description", ""),
                    "message": action.messages,
                }
                yield f"event: node_progress\ndata: {to_str(node_data)}\n\n"

            # Send node-specific progress for streaming operations
            elif action.action_type in [
                "schema_linking",
                "sql_preparation",
                "sql_generation",
                "sql_execution",
                "output_preparation",
                "output_generation",
            ]:
                detail_data = {"action_type": action.action_type, "status": action.status, "message": action.messages}
                yield f"event: node_detail\ndata: {to_str(detail_data)}\n\n"

    except Exception as e:
        logger.error(f"SSE stream error for task {task_id}: {e}")
        yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle application lifecycle."""
    global service
    args = getattr(app.state, "agent_args", None)
    app.state.api_token = configured_token()
    service = DatusAPIService(args)

    # Startup
    await service.initialize()

    # Initialize plugin-based auth and service cache for new API routes
    datasource = getattr(args, "datasource", None) or os.getenv("DATUS_DATASOURCE", "default")
    api_config = getattr(service.agent_config, "api_config", {}) if service.agent_config else {}
    auth_provider = load_auth_provider(api_config, datasource=datasource)
    service_cache = DatusServiceCache(max_size=128)
    init_deps(
        auth_provider,
        service_cache,
        datasource=datasource,
        default_source=getattr(args, "source", None),
        default_interactive=getattr(args, "interactive", True),
        stream_thinking=getattr(args, "stream_thinking", False),
    )

    # Install a SIGUSR1 handler so operators can dump async task stacks from a
    # running (possibly daemonised) server: ``kill -USR1 <pid>`` writes the
    # snapshot to the log. Useful when a request hangs on an interaction that
    # never resolves — the loop is alive but a coroutine is parked.
    from datus.utils.async_debug import install_task_dump_signal_handler

    install_task_dump_signal_handler()

    logger.info("Datus API Service started")
    try:
        yield
    finally:
        logger.info("Datus API Service shutting down")
        try:
            await drain_background_tasks()
        finally:
            try:
                await service_cache.shutdown()
            finally:
                # Shutting the cache down cancels in-flight turns, and each one
                # settles (post_chat / turn stats) as a new background task —
                # drain those too, even if the shutdown itself failed or was
                # cancelled, or a restart drops the billing of every turn it stops.
                await drain_background_tasks()


def create_app(agent_args: argparse.Namespace) -> FastAPI:
    """Create FastAPI app with agent args."""
    app = FastAPI(
        title="Datus Agent API",
        description="FastAPI service for Datus Agent workflow execution",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.agent_args = agent_args

    install_browser_access(app)
    access = [Depends(require_api_token)]

    # Register new API v1 routes from plugin system (with lazy imports)
    _route_modules = [
        ("datus.api.routes.chat_routes", "chat"),
        ("datus.api.routes.cli_routes", "cli"),
        ("datus.api.routes.database_routes", "database"),
        ("datus.api.routes.table_routes", "table"),
        ("datus.api.routes.explorer_routes", "explorer"),
        ("datus.api.routes.config_routes", "config"),
        ("datus.api.routes.models_routes", "models"),
        ("datus.api.routes.mcp_routes", "mcp"),
        ("datus.api.routes.kb_routes", "kb"),
        ("datus.api.routes.agent_routes", "agent"),
        ("datus.api.routes.visualization_routes", "visualization"),
        ("datus.api.routes.tool_routes", "tool"),
        ("datus.api.routes.success_story_routes", "success_story"),
        ("datus.api.routes.dashboard_routes", "dashboard"),
        ("datus.api.routes.report_routes", "report"),
    ]
    import importlib

    for module_path, name in _route_modules:
        try:
            mod = importlib.import_module(module_path)
            app.include_router(mod.router, dependencies=access)
        except ImportError:
            logger.info(f"{name} routes not available (module not found)")
        except Exception:
            logger.exception(f"Failed to load {name} routes from {module_path}")

    # Route handlers with decorators
    @app.get("/", tags=["root"])
    async def root():
        """Root endpoint with API information."""
        return {"message": "Datus Agent API", "version": "1.0.0", "docs": "/docs", "health": "/health"}

    @app.get("/health", response_model=HealthResponse, tags=["health"])
    async def health_check() -> HealthResponse:
        """Health check endpoint (no authentication required)."""
        return await service.health_check()

    @app.head("/api/v1/auth", status_code=204, tags=["auth"], dependencies=access)
    async def check_api_token():
        """Verify API access before opening the web chatbot."""

    @app.post("/auth/token", response_model=TokenResponse, tags=["auth"], dependencies=access)
    async def authenticate(
        client_id: str = _form_client_id, client_secret: str = _form_client_secret, grant_type: str = _form_grant_type
    ) -> TokenResponse:
        """OAuth2 client credentials token endpoint."""
        if grant_type != "client_credentials":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid grant_type. Must be 'client_credentials'"
            )

        if not auth_service.validate_client_credentials(client_id, client_secret):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid client credentials")

        token_data = auth_service.generate_access_token(client_id)
        return TokenResponse(**token_data)

    @app.post("/workflows/run", tags=["workflows"], dependencies=access)
    async def run_workflow(
        req: RunWorkflowRequest, request: Request, current_client: str = _depends_get_current_client
    ):
        """Execute a workflow based on the request parameters."""
        try:
            logger.info(f"Workflow request from client: {current_client}, mode: {req.mode}")

            # Check if client accepts server-sent events for async mode
            if req.mode == Mode.ASYNC:
                accept_header = request.headers.get("accept", "")
                if "text/event-stream" not in accept_header:
                    raise HTTPException(
                        status_code=400, detail="For async mode, Accept header must include 'text/event-stream'"
                    )

                # Return streaming response
                return StreamingResponse(
                    generate_sse_stream(req, current_client),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Accel-Buffering": "no",  # Disable nginx buffering
                    },
                )
            else:
                # Synchronous mode - original behavior
                return await service.run_workflow(req, current_client)

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Workflow execution error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/workflows/feedback", response_model=FeedbackResponse, tags=["workflows"], dependencies=access)
    async def record_feedback(req: FeedbackRequest, current_client: str = _depends_get_current_client):
        """Record user feedback for a task."""
        try:
            logger.info(f"Feedback request from client: {current_client} for task: {req.task_id}")
            return await service.record_feedback(req)
        except Exception as e:
            logger.error(f"Feedback recording error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    return app


# Global app instance for uvicorn to load
# Configuration via environment variables: DATUS_CONFIG, DATUS_DATASOURCE, DATUS_OUTPUT_DIR, DATUS_LOG_LEVEL
_config_file = os.getenv("DATUS_CONFIG", "")  # Empty string uses default resolution
try:
    _config_path = str(parse_config_path(_config_file))
except Exception as e:
    logger.warning(f"Failed to locate config file: {e}, using current directory default")
    _config_path = "conf/agent.yml"

_datasource = os.getenv("DATUS_DATASOURCE", "default")
_output_dir = os.getenv("DATUS_OUTPUT_DIR", "./output")
_log_level = None  # Resolved from environment/config in each worker.

_default_args = argparse.Namespace(
    config=_config_path,
    datasource=_datasource,
    output_dir=_output_dir,
    log_level=_log_level,
)
app = create_app(_default_args)
