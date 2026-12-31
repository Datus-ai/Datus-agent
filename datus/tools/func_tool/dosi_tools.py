# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""The Dosi engine's agent tools, called as the agent may.

The engine writes the names, descriptions, parameters and answers of these tools.
This module decides who gets them and what each call is granted: the data source,
the policy bound to its connection, the warehouse identity, the metrics and the
time. Arguments go to the engine and its text goes to the agent as they are.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import threading
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Optional

from agents import FunctionTool

from datus.tools.func_tool.base import FuncToolResult, parse_tool_args, write_back_tool_args
from datus.tools.registry.contracts import registered_function_tool
from datus.tools.registry.dosi_catalog import DOSI_TOOL_FAMILY, DOSI_TOOL_GROUPS, DosiTool, dosi_tools
from datus.tools.semantic_tools.dosi.engine import (
    engine_connection,
    has_model_files,
    load_binding,
    plan_ontologies,
    resolve_dosi_impersonation,
    resolve_model_files,
    resolve_ontology_files,
)
from datus.tools.semantic_tools.exceptions import NoSemanticModelFilesError, SemanticCoreException
from datus.utils.exceptions import DatusException
from datus.utils.loggings import get_logger
from datus.utils.text_utils import redact_connections

if TYPE_CHECKING:
    from datus.tools.func_tool.semantic_tools import SemanticTools
    from datus.tools.semantic_tools.dosi import DosiConfig

logger = get_logger(__name__)

#: The engine reads the ontologies beside ``semantic_models`` unless it is given
#: another folder, and none while the folder it is given is not there. This name
#: never is: the engine passes over what begins with a dot.
_NO_ONTOLOGY = ".no-ontology"

#: The rows a metric query may bring back. The engine shortens what does not fit
#: the text and says how many rows there are.
_MAX_METRIC_ROWS = 100_000

_NOT_CHECKED = "The call was not answered: what this agent may read could not be checked. The log has the reason."

_MAX_WORKSPACES = 128
_workspaces: OrderedDict[str, Any] = OrderedDict()
_workspaces_lock = threading.Lock()


def _shared_workspace(models: str, **options: Any) -> Any:
    """One Workspace for all who read the same files over the same connections.

    A Workspace knows no user, and its connections cannot change: a request on
    another database of a data source gets another Workspace.
    """
    text = json.dumps([models, options], sort_keys=True, default=str)
    key = hashlib.sha256(text.encode()).hexdigest()
    with _workspaces_lock:
        workspace = _workspaces.get(key)
        if workspace is None:
            workspace = load_binding().Workspace(models, **options)
            _workspaces[key] = workspace
            if len(_workspaces) > _MAX_WORKSPACES:
                _workspaces.popitem(last=False)
        _workspaces.move_to_end(key)
        return workspace


class DosiTools:
    """The engine's tools of some groups, for the agent that ``host`` serves.

    ``metrics_only`` marks an agent that answers from metrics even where no metric
    scope is configured. It asks for the metrics its models define and calculations
    over them, and gets a tool that reads other data only by name.
    """

    def __init__(self, host: SemanticTools, groups: Iterable[str], *, metrics_only: bool = False):
        self._host = host
        self.groups = tuple(group for group in groups if group in DOSI_TOOL_GROUPS)
        self.metrics_only = metrics_only

    # ==================== Which tools ====================

    def available_tools(self) -> list[FunctionTool]:
        """The tools of the agent's groups that the project has a use for now."""
        hosts = self._hosts()
        return [
            self._function_tool(tool)
            for tool in self._offered(self.groups)
            if self._withheld_everywhere(tool, hosts) is None
        ]

    def selected_tools(self, selections: Iterable[str]) -> list[FunctionTool]:
        """The tools a configuration selects: ``semantic_tools.*`` for the agent's groups, or
        single ones by name, of whatever group. One that this agent cannot have is left out."""
        wanted = {selection.strip() for selection in selections}
        whole = bool(wanted & {DOSI_TOOL_FAMILY, f"{DOSI_TOOL_FAMILY}.*"})
        tools = []
        hosts = self._hosts()
        groups = set(self.groups) if whole else set()
        groups.update(tool.group for tool in dosi_tools().values() if tool.tool_id in wanted)
        for tool in self._offered(group for group in DOSI_TOOL_GROUPS if group in groups):
            named = tool.tool_id in wanted
            if not named and not (whole and tool.group in self.groups):
                continue
            reason = self._withheld_everywhere(tool, hosts, named=named)
            if reason is None:
                tools.append(self._function_tool(tool, named=named))
            elif named:
                logger.warning("%s is not mounted: %s", tool.tool_id, reason)
        return tools

    def function_tool(self, name: str) -> Optional[FunctionTool]:
        """The tool a configuration names, or ``None`` where this agent cannot have it."""
        return next(iter(self.selected_tools([f"{DOSI_TOOL_FAMILY}.{name}"])), None)

    def _offered(self, groups: Iterable[str]) -> list[DosiTool]:
        try:
            selected = list(groups)
            workspace = self._workspace(self._host, ontology="ontology" in selected)
            tools = workspace.tools(selected, self._visible_datasources(self._host))
        except (DatusException, SemanticCoreException, OSError, ValueError) as exc:
            logger.warning("Dosi tools are not available: %s", redact_connections(str(exc)))
            return []
        return [tool for tool in map(DosiTool.from_engine, tools) if tool.read_only and tool.group in DOSI_TOOL_GROUPS]

    def _hosts(self) -> list[SemanticTools]:
        """What the agent is granted on each data source it can see, the current one first."""
        current = self._host._query_datasource()
        visible = sorted(self._visible_datasources(self._host), key=lambda datasource: datasource != current)
        return [self._host._for_datasource(datasource) for datasource in visible]

    def _withheld_everywhere(self, tool: DosiTool, hosts: list[SemanticTools], *, named: bool = False) -> Optional[str]:
        """Why the agent has no use for ``tool``: it may not use it on any data source. A call is
        held to the data source it is for."""
        reasons = []
        for host in hosts:
            reason = self._withheld(tool, host, named=named)
            if reason is None:
                return None
            reasons.append(reason)
        return reasons[0] if reasons else "no authorized datasource"

    def _withheld(self, tool: DosiTool, host: SemanticTools, *, named: bool = False) -> Optional[str]:
        """Why the agent may not use ``tool`` on the data source of ``host``."""
        if tool.exceeds_metrics:
            if host.limits_metrics():
                return "this agent is granted metrics, and the tool reads other data"
            if host.limits_tables():
                return "this agent is granted tables, and the engine cannot be held to them"
            if self.metrics_only and not named:
                return "this agent answers from metrics; name the tool in its `tools` to allow it"
        if tool.writes_sql and not tool.user_policy and host.requires_bound_read():
            return "the data source requires a policy, which the tool cannot apply"
        return None

    # ==================== Models and connections ====================

    def _visible_datasources(self, host: SemanticTools) -> list[str]:
        if host._path_allowed is not None or host._selected_semantic_model_path():
            return [host._query_datasource()]
        return host.readable_datasources()

    def _workspace(self, target: SemanticTools, *, ontology: bool = False) -> Any:
        """The project's models as ``target`` reads them, over the connections of this agent."""
        config = target._dosi_config(target._runtime_db_context())
        options: dict[str, Any] = {}
        model = config.semantic_model_path
        if not model and len(self._visible_datasources(self._host)) == 1:
            model = _inline_model(target, config)
        if model:
            models, folder = model, os.path.dirname(model)
            options["datasource"] = config.datasource
        else:
            models = folder = os.path.dirname(config.semantic_models_path)
        options["ontology"] = (
            str(target.agent_config.path_manager.ontology_dir)
            if ontology
            else config.ontology_dir or os.path.join(folder, _NO_ONTOLOGY)
        )
        options["connections"] = self._connections()
        return _shared_workspace(models, **options)

    def _connections(self) -> dict[str, dict[str, Any]]:
        connections = {}
        for datasource in self._visible_datasources(self._host):
            config = self._host._for_datasource(datasource).runtime_connection_config()
            if not config.db_config:
                continue
            try:
                connections[datasource] = engine_connection(config.db_config)
            except SemanticCoreException as exc:
                # The others work without it. A call for this one says why it does not.
                logger.warning("Data source %s has no usable connection: %s", datasource, redact_connections(str(exc)))
        return connections

    # ==================== One call ====================

    def _function_tool(self, tool: DosiTool, *, named: bool = False) -> FunctionTool:
        async def invoke(context: Any, arguments: str) -> dict[str, Any]:
            parsed, canonical, error = parse_tool_args(
                arguments, tool_name=tool.name, tool_call_id=getattr(context, "tool_call_id", None)
            )
            write_back_tool_args(context, canonical)
            if error:
                return {"success": 0, "error": error, "result": None}
            cancellation = load_binding().CancellationToken()
            try:
                result = await asyncio.to_thread(self.call, tool.name, parsed, named=named, cancellation=cancellation)
            except asyncio.CancelledError:
                cancellation.cancel()
                raise
            return result.model_dump(mode="json")

        return registered_function_tool(
            definition=tool.definition,
            name=tool.name,
            description=tool.description,
            params_json_schema=copy.deepcopy(tool.input_schema),
            on_invoke_tool=invoke,
            # The engine checks the arguments, and says what is wrong with them.
            strict_json_schema=False,
        )

    def call(
        self, name: str, arguments: dict[str, Any], *, named: bool = False, cancellation: Any = None
    ) -> FuncToolResult:
        """Answer one call, or refuse it before the engine is asked."""
        try:
            tool = dosi_tools()[name]
            answer = self._call(tool, arguments, named=named, cancellation=cancellation)
            return self._host.adapt_engine_result(tool, answer)
        except (DatusException, SemanticCoreException) as exc:
            reason = redact_connections(str(exc))
            logger.warning("%s was refused: %s", name, reason)
            return FuncToolResult(success=0, error=reason)
        except Exception as exc:  # noqa: BLE001 - reading a grant can fail in any way, and then nothing is given
            # Nobody wrote this text for an agent, and nobody knows what is in it.
            details = redact_connections("".join(traceback.format_exception(exc)))
            logger.warning("%s was refused: %s", name, details)
            return FuncToolResult(success=0, error=_NOT_CHECKED)

    def _call(self, tool: DosiTool, arguments: dict[str, Any], *, named: bool, cancellation: Any) -> FuncToolResult:
        binding = load_binding()
        host = self._host
        if not tool.read_only or tool.group not in (DOSI_TOOL_GROUPS if named else self.groups):
            return FuncToolResult(success=0, error=f"This agent does not have the tool {tool.name}.")

        session = host._query_datasource()
        visible = self._visible_datasources(host)
        ontology = named and tool.group == "ontology"
        path = arguments.get("path")
        selector = path if tool.group == "modeling" and isinstance(path, str) else ""
        route = self._workspace(host, ontology=ontology).route(
            tool.name,
            arguments,
            context=binding.ToolContext(policy_required=False, datasource=session, visible_datasources=visible),
        )
        if isinstance(route, binding.ToolResult):
            return host._check_authoring_target(
                tool.name, arguments.get("datasource"), semantic_model_file=selector
            ) or _answer(route)
        datasource = route.datasource or session
        if datasource not in visible:
            return FuncToolResult(success=0, error="Datasource outside the authorized scope.")
        if refused := host._check_authoring_target(tool.name, datasource, semantic_model_file=selector):
            return refused
        target = host._for_datasource(datasource)
        config = target._dosi_config(target._runtime_db_context())
        if reason := self._withheld(tool, target, named=named) or _unreadable(target, config):
            return FuncToolResult(success=0, error=f"{tool.name} was not run: {reason}.")

        granted: dict[str, Any] = {}
        bound = None
        if tool.writes_sql:
            if not config.db_config:
                raise SemanticCoreException(f"Data source {config.datasource!r} has no connection.")
            engine_connection(config.db_config)
            identity = resolve_dosi_impersonation(config)
            if identity is not None:
                granted["impersonation"] = {"mode": identity.mode, "target": identity.target}
            # Raises where the data source requires a policy and none can be bound.
            bound = target._bind_dosi_read()
            if bound is None and target.requires_bound_read():
                return FuncToolResult(success=0, error=_NOT_CHECKED)
        if tool.metric_scope:
            granted.update(default_limit=None, max_rows=_MAX_METRIC_ROWS)
        scope = target.read_scope(bound)
        only_metrics = self._only_metrics(tool, target)
        result = self._workspace(target, ontology=ontology).call_tool(
            tool.name,
            route.arguments,
            context=binding.ToolContext(
                datasource=route.datasource,
                visible_datasources=visible,
                policy_required=bound is not None,
                policy=bound,
                only_metrics=only_metrics,
                timeout_secs=config.timeout_seconds,
                cancellation=cancellation,
                **granted,
            ),
        )
        now = target.read_scope(target._bind_dosi_read() if tool.writes_sql else None)
        if (
            now != scope
            or self._only_metrics(tool, target) != only_metrics
            or datasource not in self._visible_datasources(host)
            or self._withheld(tool, target, named=named)
            or _unreadable(target, config)
        ):
            return FuncToolResult(
                success=0, error="What this agent may read changed while the call was running. Call again."
            )
        answer = _answer(result)
        if tool.writes_sql and answer.success:
            answer.execution_context = target.execution_context(config)
        return answer

    def _only_metrics(self, tool: DosiTool, host: SemanticTools) -> Optional[list[str]]:
        """The metrics ``tool`` may be asked for; ``None`` for all, and for what a query defines itself."""
        metrics = host.granted_metrics()
        if metrics is not None or not tool.writes_sql:
            return metrics
        if not (host.limits_tables() or (self.metrics_only and tool.metric_scope)):
            return None
        # A metric that a query defines itself could read any field of any table.
        try:
            defined = host.metric_datasets()
        except NoSemanticModelFilesError:
            return []  # The engine says that there is no model.
        if defined is None:
            raise SemanticCoreException(f"The metrics of data source {host._query_datasource()!r} cannot be read.")
        return sorted(defined)


def _answer(result: Any) -> FuncToolResult:
    """The engine's text, in the envelope by which the model adapters tell a failed call."""
    if result.is_error:
        return FuncToolResult(success=0, error=result.text)
    return FuncToolResult(result=result.text)


def _inline_model(host: SemanticTools, config: DosiConfig) -> Optional[str]:
    """The mapping that carries the only model of a data source without model files."""
    allowed = host._path_allowed
    if not config.ontology_dir or has_model_files(config, path_allowed=allowed):
        return None
    files = [path for path in resolve_ontology_files(config) if allowed is None or allowed(Path(path).resolve())]
    bindings, _ = plan_ontologies([], files, config.semantic_models_path, path_allowed=allowed)
    return next(iter(bindings)) if len(bindings) == 1 else None


def _unreadable(host: SemanticTools, config: DosiConfig) -> Optional[str]:
    """Why the models of ``config`` cannot be shown: the engine reads all files of a data source, or one."""
    allowed = host._path_allowed
    if allowed is None:
        return None
    if config.semantic_model_path:
        if not allowed(Path(config.semantic_model_path).resolve()):
            return "the selected semantic model is outside the authorized files"
        return None
    try:
        files = resolve_model_files(config)
    except SemanticCoreException:
        return None
    if all(allowed(Path(path).resolve()) for path in files):
        return None
    return (
        f"this agent may read only some of the model files of data source {config.datasource!r}, "
        "and the engine cannot be limited to them"
    )
