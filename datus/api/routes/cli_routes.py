"""
API routes for CLI Command Type endpoints.
"""

from typing import Annotated

from fastapi import APIRouter, Path

from datus.api.deps import AppContextDep, ServiceDep, SubAgentDep
from datus.api.models.base_models import Result
from datus.api.models.cli_models import (
    ExecuteContextData,
    ExecuteContextInput,
    ExecuteSQLData,
    ExecuteSQLInput,
    InternalCommandData,
    InternalCommandInput,
    StopExecuteSQLData,
    StopExecuteSQLInput,
)

router = APIRouter(prefix="/api/v1", tags=["cli"])


@router.post(
    "/sql/execute",
    response_model=Result[ExecuteSQLData],
    summary="Execute SQL Query",
    description="Execute SQL query directly against the database. Returns an execute_task_id that can be used to stop the execution.",
)
async def execute_sql(
    request: ExecuteSQLInput,
    svc: ServiceDep,
    ctx: AppContextDep,
    sub_agent: SubAgentDep,
) -> Result[ExecuteSQLData]:
    """Execute SQL query directly."""
    # The caller's own context, not the service's: DatusService is cached per
    # project and shared across callers, so its AgentConfig carries no
    # per-request policy context.
    return await svc.cli.execute_sql(request, policy_context=ctx.policy_context, sub_agent_name=sub_agent)


@router.post(
    "/sql/stop_execute",
    response_model=Result[StopExecuteSQLData],
    summary="Stop SQL Execution",
    description="Stop a running SQL execution by its execute_task_id",
)
async def stop_execute_sql(
    request: StopExecuteSQLInput,
    svc: ServiceDep,
) -> Result[StopExecuteSQLData]:
    """Stop a running SQL execution."""
    return await svc.cli.stop_execute_sql(request.execute_task_id)


@router.post(
    "/context/{context_type}",
    response_model=Result[ExecuteContextData],
    summary="Execute Context Command",
    description="Execute context-related commands (@ prefix commands)",
)
async def execute_context(
    context_type: Annotated[str, Path(description="Type of context command")],
    svc: ServiceDep,
    request: ExecuteContextInput = None,
) -> Result[ExecuteContextData]:
    """Execute context metadata inside the authenticated service request scope."""
    if request is None:
        request = ExecuteContextInput(context_type="")
    # Update the context_type from path parameter
    request.context_type = context_type
    return svc.cli.execute_context(context_type, request)


@router.post(
    "/internal/{command}",
    response_model=Result[InternalCommandData],
    summary="Execute Internal Command",
    description="Execute internal management commands (. prefix commands)",
)
async def execute_internal_command(
    command: Annotated[str, Path(description="Internal command name")],
    svc: ServiceDep,
    request: InternalCommandInput = None,
) -> Result[InternalCommandData]:
    """Execute the command inside the authenticated service request scope."""
    if request is None:
        request = InternalCommandInput(command="", args="")
    # Update the command from path parameter
    request.command = command
    return svc.cli.execute_internal_command(command, request)
