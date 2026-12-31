# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Agent-owned semantic authoring shared by built-in nodes and plugin hosts."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
from pathlib import Path
from threading import Condition
from typing import Annotated, Any, Callable, Hashable, Iterator, List, Literal, Optional, TypedDict

import yaml
from agents import FunctionTool
from pydantic import Field
from pydantic.fields import FieldInfo

from datus.configuration.agent_config import AgentConfig
from datus.storage.semantic_model.artifact_file import semantic_artifact_lock
from datus.tools.func_tool.base import FuncToolResult, parse_tool_args, trans_to_function_tool
from datus.tools.func_tool.generation_evidence import GenerationEvidence
from datus.tools.func_tool.generation_tools import GenerationTools
from datus.tools.func_tool.osi_target_tools import OsiSemanticModelTargetState, OsiSemanticModelTargetTools
from datus.tools.func_tool.semantic_model_editing_tools import SemanticModelEditingTools
from datus.tools.func_tool.semantic_plan_file_tools import SemanticPlanFileTools
from datus.tools.func_tool.semantic_tools import SemanticTools
from datus.tools.registry.contracts import tool_contract, tool_definition
from datus.tools.semantic_tools.dosi.model import iter_metrics
from datus.tools.semantic_tools.exceptions import SemanticCoreException
from datus.utils.exceptions import DatusException
from datus.utils.loggings import get_logger
from datus.utils.ossie_format import load_osi_yaml

logger = get_logger(__name__)

SEMANTIC_READ_ONLY_DB_TOOLS = frozenset(
    {"list_databases", "list_schemas", "list_tables", "search_table", "describe_table", "execute_sql"}
)
SEMANTIC_DELIVERY_TOOL = "submit_semantic_delivery"
SEMANTIC_DELIVERY_TOOL_ID = f"semantic_tools.{SEMANTIC_DELIVERY_TOOL}"
SemanticBlockerCode = Literal[
    "semantic_model_required",
    "semantic_model_selection_required",
    "semantic_model_target_invalid",
    "semantic_model_inline_in_mapping",
    "semantic_model_referenced_by_ontology",
]
DeliveryRevision = tuple[str | None, str | None, tuple[str, ...], str | None, bool]
_READ_TOOLS = frozenset({"query_metrics", "get_metric", "list_metrics"})
_TARGET_REQUIRED_TOOLS = frozenset({"validate_semantic", "verify_semantic_outputs"})
_REPEAT_BLOCK_LIMIT = 3
_DETERMINISTIC_CATALOG_CODES = frozenset(
    {"unknown_metric", "no_semantic_model_files", "ambiguous_semantic_catalog", "metric_outside_scope"}
)
_FailureKey = tuple[str, str, Hashable]


class PluginDraftState(TypedDict):
    draft_id: str | None
    has_changes: bool


AUTHORING_TOOL_NAMES = frozenset(
    {
        "list_existing_osi_semantic_models",
        "plan_osi_semantic_model_target",
        "bind_osi_semantic_model_target",
        "upsert_osi_datasets",
        "delete_osi_datasets",
        "upsert_osi_metrics",
        "delete_osi_metrics",
        "delete_osi_semantic_model",
        "verify_semantic_outputs",
    }
)
AUTHORING_MUTATION_TOOL_IDS = frozenset(
    {
        "semantic_tools.upsert_osi_datasets",
        "semantic_tools.delete_osi_datasets",
        "semantic_tools.upsert_osi_metrics",
        "semantic_tools.delete_osi_metrics",
        "semantic_tools.delete_osi_semantic_model",
        "filesystem_tools.edit_file",
    }
)


def requests_semantic_authoring(selections: list[str]) -> bool:
    """Recognize explicit authoring tools, including unambiguous short names."""
    return any(name.rsplit(".", 1)[-1] in AUTHORING_TOOL_NAMES for name in selections)


def missing_semantic_target_guidance(available_tools: set[str], *, for_mutation: bool = False) -> str:
    """Describe the available steps for selecting the turn's semantic model."""
    message = "No semantic model is selected for this turn."
    if for_mutation:
        message = "If this turn requires a mutation, select its target first."
    message += " Supply the exact model path to the authoring tool."
    if "semantic_tools.list_existing_osi_semantic_models" in available_tools:
        message += " Use list_existing_osi_semantic_models to discover model files when needed."
    return message


class SemanticAuthoringSession:
    """One execution owner's target, workspace, tools and completion evidence.

    This class has no model loop. Built-in nodes and configurable plugin hosts
    supply their own filesystem policy and runtime database context.
    """

    permission_category = "semantic_tools"

    def __init__(
        self,
        agent_config: AgentConfig,
        *,
        node_name: str = "semantic_modeling",
        authoring_scope: str = "full",
        target_state: OsiSemanticModelTargetState | None = None,
        generation_evidence: GenerationEvidence | None = None,
        path_allowed: Callable[[Path], bool] | None = None,
        missing_target_guidance: Callable[[], str] | None = None,
        chat_identity: Callable[[], tuple[str | None, str]] | None = None,
        plugin_draft_state: Callable[[], PluginDraftState | None] | None = None,
        host_has_net_changes: Callable[[], bool] | None = None,
    ) -> None:
        if authoring_scope not in {"datasets", "full"}:
            raise ValueError("authoring_scope must be datasets or full")
        self.agent_config = agent_config
        self.node_name = node_name
        self.authoring_scope = authoring_scope
        self.osi_target_state = target_state or OsiSemanticModelTargetState()
        self.generation_evidence = generation_evidence or GenerationEvidence()
        self.path_allowed = path_allowed
        self._missing_target_guidance = missing_target_guidance
        self.osi_target_tools = OsiSemanticModelTargetTools(
            agent_config,
            target_state=self.osi_target_state,
            generation_evidence=self.generation_evidence,
            path_allowed=path_allowed,
        )
        self.semantic_tools = None
        self.db_func_tool = None
        self.generation_tools = None
        self.filesystem_func_tool = None
        self.semantic_model_workspace = None
        self.semantic_model_editing_tools = None
        self.semantic_verification_tools = None
        self.semantic_plan_file_tool = SemanticPlanFileTools(
            agent_config.project_root,
            path_allowed=path_allowed,
            target_state=self.osi_target_state if chat_identity is not None else None,
            chat_identity=chat_identity,
            missing_target_guidance=missing_target_guidance,
            resolve_target=self.resolve_plan_target if chat_identity is not None else None,
        )
        self._runtime_db_context: Callable[[], dict[str, Any]] = lambda: {}
        self._reconciled_sha256 = ""
        self._scope_metric_baseline: bytes | None = None
        self.kb_sync_attempted = False
        self._plugin_draft_state = plugin_draft_state
        self._turn_condition = Condition()
        self._turn_closed = False
        self._active_deletions = 0
        self._active_restores = 0
        self.exhausted = False
        self.resume_target: Callable[[str, str], bool] | None = None
        self.allow_validation_resume: Callable[[], bool] | bool = True
        self.delete_target_allowed = False
        self._host_has_net_changes = host_has_net_changes or self.has_net_changes
        self._submitted_delivery: tuple[dict[str, Any], DeliveryRevision] | None = None
        self._failed_calls: dict[_FailureKey, FuncToolResult] = {}
        self.repeat_limit_failure: FuncToolResult | None = None

    def setup(
        self,
        *,
        filesystem_factory: Callable[..., Any],
        runtime_db_context: Callable[[], dict[str, Any]],
        filesystem_root: str,
        database_config: AgentConfig | None = None,
        artifact_live_path: Callable[[Path], Path] | None = None,
    ) -> None:
        """Compose shared authoring state, optionally keeping DB reads on the live project.

        Isolated model drafts still resolve SQL reference files against the
        caller's real project, matching the permission hook's file resolution.
        """
        from datus.tools.func_tool.database import DBFuncTool
        from datus.tools.func_tool.semantic_verification_tools import SemanticVerificationTools

        self._runtime_db_context = runtime_db_context
        self.delete_target_allowed = (
            self.node_name == "semantic_modeling"
            and self.authoring_scope == "full"
            and self._plugin_draft_state is None
            and artifact_live_path is None
            and database_config is None
        )
        self.osi_target_tools.integrity_config = database_config if database_config is not None else self.agent_config
        try:
            self.semantic_tools = SemanticTools(
                self.agent_config,
                sub_agent_name=self.node_name,
                generation_evidence=self.generation_evidence,
                runtime_db_context_provider=runtime_db_context,
                warehouse_dry_run_provider=self.warehouse_dry_run,
                semantic_model_path_provider=lambda: (
                    None if self.osi_target_state.artifact_deleted else self.osi_target_state.selected_path
                ),
                semantic_metric_names_provider=self.validation_metric_names,
                initialize_runtime=self.path_allowed is None,
                enforce_metric_scope=self.path_allowed is not None,
                path_allowed=self.path_allowed,
                artifact_live_path=artifact_live_path,
                live_project_root=database_config.project_root if database_config is not None else None,
                target_revision_provider=self._target_revision,
                authoring_precondition=self._target_precondition,
            )
        except Exception as exc:
            logger.error("Failed to setup semantic tools: %s", exc)
        try:
            self.db_func_tool = DBFuncTool(
                filesystem_root=filesystem_root,
                agent_config=database_config if database_config is not None else self.agent_config,
                sub_agent_name=self.node_name,
                read_only=True,
            )
        except Exception as exc:
            logger.error("Failed to setup database tools: %s", exc)
        try:
            self.generation_tools = GenerationTools(
                self.agent_config,
                generation_evidence=self.generation_evidence,
                osi_target_state=self.osi_target_state,
                require_bound_osi_target=True,
            )
        except Exception as exc:
            logger.error("Failed to setup semantic-modeling generation tools: %s", exc)
        try:
            self.filesystem_func_tool = filesystem_factory(
                mutation_guard=self.mutation_guard,
                mutation_callback=self.record_mutation,
            )
            self.semantic_model_workspace = self.filesystem_func_tool.workspace
            self.semantic_model_workspace.agent_config = self.agent_config
            self.semantic_model_workspace.path_allowed = self.path_allowed
            self.semantic_model_workspace.delete_precondition = self._require_deletion
            self.semantic_model_workspace.delete_admission = self._delete_admission
            self.semantic_model_workspace.notify_deletion = self._record_deletion
            # Reject before locking a discarded draft path. The artifact lock
            # can create missing directories and load a legacy model.
            self.semantic_model_workspace.resolve_target = self.resolve_edit_target
            self.semantic_model_workspace.write_precondition = self.require_open_mutation
            self.semantic_model_editing_tools = SemanticModelEditingTools(self.semantic_model_workspace)
        except Exception as exc:
            logger.error("Failed to setup semantic-modeling filesystem tools: %s", exc)
        if self.authoring_scope == "full":
            self.semantic_verification_tools = SemanticVerificationTools(
                self.db_func_tool,
                self.semantic_tools,
                self.generation_evidence,
                lambda: self.osi_target_state.selected_path,
                authoring_precondition=lambda path: self._target_precondition(
                    "verify_semantic_outputs", semantic_model_file=path
                ),
            )

    def available_tools(self) -> list[Any]:
        tools = []
        if self.semantic_tools is not None:
            tools.extend(
                t
                for t in self.semantic_tools.available_tools()
                if t.name in {"get_metric", "query_metrics", "validate_semantic"}
            )
        tools.append(trans_to_function_tool(self.list_existing_osi_semantic_models))
        delivery_tool = trans_to_function_tool(self.submit_semantic_delivery)
        delivery_tool.__datus_tool_local_only__ = True
        tools.append(delivery_tool)
        if self.db_func_tool is not None:
            tools.extend(t for t in self.db_func_tool.available_tools() if t.name in SEMANTIC_READ_ONLY_DB_TOOLS)
        if self.filesystem_func_tool is not None:
            tools.extend(self.filesystem_func_tool.available_tools())
        if self.semantic_model_editing_tools is not None:
            tools.extend(
                t
                for t in self.semantic_model_editing_tools.available_tools()
                if (self.authoring_scope != "datasets" or t.name not in {"upsert_osi_metrics", "delete_osi_metrics"})
                and (t.name != "delete_osi_semantic_model" or self.delete_target_allowed)
            )
        tools.extend(self.semantic_plan_file_tool.available_tools())
        if self.semantic_verification_tools is not None:
            tools.extend(self.semantic_verification_tools.available_tools())
        return [self.mount_read_boundary(tool) for tool in tools]

    def _target_revision(self) -> tuple[str, str] | None:
        path = self.osi_target_state.selected_path
        if path and self.osi_target_state.artifact_deleted:
            return path, "<deleted>"
        return (path, self.osi_target_state.artifact_sha256) if path else None

    def mount_read_boundary(self, tool: FunctionTool) -> FunctionTool:
        """Apply the authoring contract to a model-facing tool instance."""
        identity = tool_definition(tool).tool_id
        name = tool.name
        if identity != f"semantic_tools.{name}" or name not in _READ_TOOLS | _TARGET_REQUIRED_TOOLS:
            return tool
        mounted = copy(tool)
        note = (
            "In semantic authoring, before selecting a target this reads existing authorized models in the active "
            "datasource. Once a target is selected, it reads only that target draft. "
            "After whole-file deletion, it reads the remaining live datasource models."
            if name in _READ_TOOLS
            else "Supply semantic_model_file to resolve an existing model, or omit it to use the active target."
        )
        mounted.description = f"{tool.description}\n\n{note}"

        async def invoke(context: Any, arguments: str) -> Any:
            if getattr(context, "_datus_configurable_argument_error", None):
                return await tool.on_invoke_tool(context, arguments)
            args, _, error = parse_tool_args(arguments, tool_name=name, params_schema=tool.params_json_schema)
            if error:
                return await tool.on_invoke_tool(context, arguments)
            if self.repeat_limit_failure is not None:
                return self.repeat_limit_failure.model_dump(mode="json")
            datasource = args.get("datasource")
            key = await asyncio.to_thread(self._failure_key, identity, args, datasource)
            if key is not None and (previous := self._failed_calls.get(key)) is not None:
                return self._record_failure(key, previous).model_dump(mode="json")
            result = await tool.on_invoke_tool(context, arguments)
            if isinstance(result, dict) and not result.get("success"):
                data = result.get("result")
                # A load error can clear without changing the model or catalog revision.
                if (
                    isinstance(data, dict)
                    and data.get("code") != "model_load_error"
                    and (
                        data.get("attempt") == 1
                        or (
                            name in _READ_TOOLS
                            and (
                                data.get("error_type") == "semantic_validation_error"
                                or data.get("code") in _DETERMINISTIC_CATALOG_CODES
                            )
                        )
                    )
                ):
                    failure = FuncToolResult.model_validate(result)
                    return self._record_failure(key, failure).model_dump(mode="json")
            return result

        mounted.on_invoke_tool = invoke
        return mounted

    def _target_precondition(
        self, name: str, datasource: str | None = None, *, semantic_model_file: str = ""
    ) -> FuncToolResult | None:
        state = self.osi_target_state
        selector = semantic_model_file or state.selected_path
        if selector and not state.artifact_deleted:
            try:
                allow_resume = self.allow_validation_resume
                if (
                    name in _TARGET_REQUIRED_TOOLS
                    and self.resume_target
                    and (not datasource or datasource == self.agent_config.current_datasource)
                    and (allow_resume() if callable(allow_resume) else bool(allow_resume))
                ):
                    self.resume_target(selector, "")
                if semantic_model_file:
                    self.osi_target_tools.resolve_target(semantic_model_file)
            except (ValueError, OSError) as exc:
                return FuncToolResult(success=0, error=str(exc), result={"code": "semantic_model_target_invalid"})
        if state.selected is None:
            if name in _READ_TOOLS:
                return None
            code = "semantic_model_required"
            message = self._selection_guidance()
        else:
            active = self._runtime_db_context().get("datasource") or self.agent_config.current_datasource
            if datasource and datasource != active:
                code = "semantic_model_datasource_mismatch"
                message = f"Use the selected semantic model's active datasource {active!r} or omit datasource."
            elif state.artifact_deleted:
                if name in _READ_TOOLS:
                    return None
                code = "semantic_model_target_invalid"
                message = "The model was deleted. Skip validation and verification and submit the delivery."
            else:
                try:
                    self._selected_osi_artifact()
                    return None
                except (RuntimeError, PermissionError) as exc:
                    code = (
                        "semantic_model_target_unwritten"
                        if state.planned is not None and not state.artifact_sha256
                        else "semantic_model_target_invalid"
                    )
                    message = str(exc)
        return FuncToolResult(
            success=0,
            error=message,
            result={"code": code, "attempt": 1, "repeat_blocked": False, "next_steps": [message]},
        )

    def _selection_guidance(self) -> str:
        if self._missing_target_guidance is not None:
            return self._missing_target_guidance()
        return "No semantic model is selected for this turn. Supply the exact semantic model file."

    def _failure_key(self, identity: str, args: dict[str, Any], datasource: str | None) -> _FailureKey | None:
        canonical = json.dumps(args, sort_keys=True, separators=(",", ":"))
        context = json.dumps(self._runtime_db_context(), sort_keys=True)
        catalog_read = identity.rsplit(".", 1)[-1] in _READ_TOOLS
        revision = self._target_revision()
        version: Hashable = (context, revision)
        if revision is not None and not (catalog_read and self.osi_target_state.artifact_deleted):
            path = Path(revision[0]).resolve()
            allowed = self.path_allowed is None or self.path_allowed(path)
            try:
                stat = path.stat() if allowed else None
            except FileNotFoundError:
                stat = None
            except OSError:
                return None
            version = (
                context,
                revision,
                self.osi_target_state.last_error_code,
                allowed,
                (stat.st_mtime_ns, stat.st_size, stat.st_ino, stat.st_ctime_ns) if stat else None,
            )
        elif catalog_read:
            try:
                version = self.semantic_tools.visible_catalog_version(datasource)
            except (DatusException, OSError, SemanticCoreException, TypeError, ValueError):
                # A catalog we cannot inspect cannot establish a stable rejection.
                return None
        if catalog_read:
            version = (version, self.semantic_tools.metric_scope_signature(datasource))
        return identity, canonical, version

    def _record_failure(self, key: _FailureKey | None, failure: FuncToolResult) -> FuncToolResult:
        data = dict(failure.result or {})
        previous = self._failed_calls.get(key) if key is not None else None
        attempt = previous.result["attempt"] + 1 if previous is not None else 1
        cause = data.get("cause_code") or data.get("code") or data.get("error_type") or "semantic_authoring_error"
        repeats = attempt - 1
        message = data.get("original_error") or failure.error
        next_steps = data.get("next_steps") or [
            data.get("hint") or "Check the metric names and arguments against the authorized model catalog."
        ]
        data.update(code=cause, attempt=attempt, repeat_blocked=bool(repeats), next_steps=next_steps)
        if repeats and key is not None:
            data.update(code="semantic_authoring_repeat_blocked", cause_code=cause, original_error=message)
            logger.warning(
                "Blocked repeated semantic authoring failure for %s (%s), attempt %s", key[0], cause, attempt
            )
            error = f"Repeated call blocked. {message}"
        else:
            logger.info("First semantic authoring failure for %s (%s)", key[0] if key else "unversioned call", cause)
            error = message
        result = failure.model_copy(update={"result": data, "error": error})
        if key is not None:
            self._failed_calls[key] = result
        if repeats >= _REPEAT_BLOCK_LIMIT:
            self.repeat_limit_failure = result
        return result

    def repeat_failure_outcome(self, execution_mode: str) -> dict[str, Any] | None:
        failure = self.repeat_limit_failure
        if failure is None:
            return None
        changed = self.has_delivery_work()
        blocked = (
            execution_mode == "workflow" and failure.result["cause_code"] == "semantic_model_required" and not changed
        )
        error = f"Semantic modeling stopped after repeated tool failures. {failure.result['original_error']}"
        if changed:
            error = f"Semantic model delivery did not complete. {error}"
        return {
            "success": False,
            "error": error,
            "response": error,
            "status": "blocked" if blocked else None,
            "blocker_code": "semantic_model_required" if blocked else None,
        }

    def begin_turn(self) -> None:
        self.exhausted = False
        self.semantic_plan_file_tool.reset_turn()
        self.generation_evidence.reset()
        self.osi_target_state.reset()
        self.osi_target_tools.invalidate_inventory()
        self.reset_completion()
        with self._turn_condition:
            self._turn_closed = False

    def reset_completion(self) -> None:
        self._reconciled_sha256 = ""
        self._scope_metric_baseline = None
        self.kb_sync_attempted = False
        self._submitted_delivery = None
        self._failed_calls.clear()
        self.repeat_limit_failure = None

    def discard_cancelled_delivery(self) -> None:
        self._submitted_delivery = None

    def plugin_draft_state(self) -> PluginDraftState:
        state = self._plugin_draft_state() if self._plugin_draft_state is not None else None
        if state is None:
            return {"draft_id": None, "has_changes": False}
        if (
            not isinstance(state, dict)
            or "draft_id" not in state
            or (state["draft_id"] is not None and not isinstance(state["draft_id"], str))
            or not isinstance(state.get("has_changes"), bool)
            or (state["has_changes"] and not state["draft_id"])
        ):
            raise ValueError("Plugin draft_state() must return a draft_id and a boolean has_changes.")
        return {"draft_id": state["draft_id"], "has_changes": state["has_changes"]}

    def _delivery_revision(self, plugin: PluginDraftState) -> DeliveryRevision:
        selected_path = self.osi_target_state.selected_path
        digest = None
        if selected_path:
            path = Path(selected_path)
            if self.path_allowed is not None and not self.path_allowed(path):
                raise PermissionError("Semantic model is outside scoped_context.project_files")
            if self.osi_target_state.artifact_deleted:
                # Never read a concurrent replacement, including a dangling symlink.
                digest = "<recreated>" if path.is_symlink() or path.resolve() != path or path.exists() else "<deleted>"
            else:
                try:
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                except FileNotFoundError:
                    pass  # A planned model may not have been written yet.
        touched_metrics = tuple(sorted(self.osi_target_state.touched_metric_names))
        return selected_path, digest, touched_metrics, plugin["draft_id"], plugin["has_changes"]

    def delivery_state(self) -> dict[str, Any]:
        submitted = self._submitted_delivery
        if submitted is None or self.semantic_plan_file_tool.turn_cancelled:
            return {"delivery": None, "delivery_stale": False}
        payload, revision = submitted
        stale = revision != self._delivery_revision(self.plugin_draft_state())
        return {"delivery": None if stale else deepcopy(payload), "delivery_stale": stale}

    @property
    def delivery_submission(self) -> dict[str, Any] | None:
        return self.delivery_state()["delivery"]

    @tool_contract(access="write", direct_call=False)
    def submit_semantic_delivery(
        self,
        status: Literal["generated", "skipped", "blocked"],
        output: Annotated[str, Field(min_length=1)],
        blocker_code: Optional[SemanticBlockerCode] = None,
        skip_reason: Optional[Literal["no_semantic_change"]] = None,
        knowledge_sources: list[str] = Field(default_factory=list),  # noqa: B008
        decisions: list[str] = Field(default_factory=list),  # noqa: B008
    ) -> FuncToolResult:
        """Submit the formal outcome for the current draft after the last edit and validation.

        Args:
            status: Use generated for validated work ready to publish, skipped for no change, or blocked for a target issue.
            output: User-facing summary, skip explanation, or guidance for resolving the blocker.
            blocker_code: Required only for a blocked target outcome.
            skip_reason: Required only for a skipped outcome.
            knowledge_sources: Sources used to make the modeling decisions.
            decisions: Modeling decisions made in this turn.
        """
        if not output.strip():
            return FuncToolResult(success=0, error="Provide a non-empty output describing the delivery outcome.")
        if (status == "blocked") != (blocker_code is not None):
            return FuncToolResult(success=0, error="Provide blocker_code for blocked only.")
        if (status == "skipped") != (skip_reason is not None):
            return FuncToolResult(success=0, error="Provide skip_reason=no_semantic_change for skipped only.")
        try:
            self.semantic_plan_file_tool.require_open_turn()
            selected_path = self.osi_target_state.selected_path
            path = Path(selected_path) if selected_path else None
            if path is not None and self.path_allowed is not None and not self.path_allowed(path):
                raise PermissionError("Semantic model is outside scoped_context.project_files")
            if self.osi_target_state.artifact_deleted:
                self._selected_deleted_osi_artifact()
            with semantic_artifact_lock(path, load_before_lock=False) if path is not None else nullcontext():
                self.semantic_plan_file_tool.require_open_turn()
                plugin = self.plugin_draft_state()
                if status == "generated":
                    if not self.has_delivery_work(plugin):
                        return FuncToolResult(
                            success=0,
                            error="No semantic draft changes or pending KB reconciliation. "
                            "Finish and validate the edits first, or submit skipped with skip_reason=no_semantic_change.",
                        )
                elif self.has_delivery_work(plugin):
                    return FuncToolResult(
                        success=0,
                        error="The current draft has changes. Submit generated once validated, or explain the draft in Markdown.",
                    )
                revision = self._delivery_revision(plugin)
                payload = {
                    "status": status,
                    "output": output,
                    "blocker_code": blocker_code,
                    "skip_reason": skip_reason,
                    "knowledge_sources": [] if isinstance(knowledge_sources, FieldInfo) else list(knowledge_sources),
                    "decisions": [] if isinstance(decisions, FieldInfo) else list(decisions),
                }
                self.semantic_plan_file_tool.require_open_turn()
                self._submitted_delivery = (payload, revision)
        except (OSError, ValueError, RuntimeError) as exc:
            return FuncToolResult(success=0, error=f"Cannot bind delivery to the current draft: {exc}")
        return FuncToolResult(result={"status": status})

    def require_open_mutation(self) -> None:
        self.semantic_plan_file_tool.require_open_turn()
        if self.exhausted:
            raise ValueError("Semantic authoring is closed for this turn.")

    def mutation_guard(self, path: Path) -> None:
        self.require_open_mutation()
        if self._reconciled_sha256:
            raise ValueError("Semantic authoring has reached KB reconciliation; start a new turn to edit")
        if self.osi_target_state.selected is None and self._missing_target_guidance is not None:
            raise ValueError(self._missing_target_guidance())
        self.osi_target_state.require_selected_path(path)

    def record_mutation(self, path: str | Path | None = None) -> None:
        self.generation_evidence.record_artifact_mutation(path)
        self.osi_target_state.record_selected_write()
        self._reconciled_sha256 = ""

    def _require_deletion(self) -> None:
        self.semantic_plan_file_tool.require_open_turn()
        if not self.delete_target_allowed or self.authoring_scope != "full":
            raise ValueError("Whole-model deletion requires full built-in semantic_modeling.")
        if self._turn_closed or self._reconciled_sha256:
            raise ValueError("Semantic authoring is closed for this turn.")
        if self.semantic_plan_file_tool.saved_plan_path:
            raise ValueError("Cannot delete a model with an accepted plan.")
        state = self.osi_target_state
        state.require_editable()
        if state.artifact_snapshot_path and not state.artifact_snapshot_existed:
            raise ValueError("Cannot delete a model created in this turn.")

    @contextmanager
    def _delete_admission(self) -> Iterator[None]:
        with self._turn_condition:
            self._require_deletion()
            self._active_deletions += 1
        try:
            yield
        finally:
            with self._turn_condition:
                self._active_deletions -= 1
                self._turn_condition.notify_all()

    @contextmanager
    def restore_admission(self) -> Iterator[None]:
        with self._turn_condition:
            self.require_open_mutation()
            if self._turn_closed or self._reconciled_sha256:
                raise ValueError("Semantic authoring is closed for this turn.")
            self._active_restores += 1
        try:
            yield
        finally:
            with self._turn_condition:
                self._active_restores -= 1
                self._turn_condition.notify_all()

    def close_turn_for_rollback(self) -> None:
        # Cancelling asyncio.to_thread does not stop its worker.
        with self._turn_condition:
            self._turn_closed = True
            self._turn_condition.wait_for(lambda: not self._active_deletions and not self._active_restores)

    def _invalidate_catalog(self) -> None:
        self.osi_target_tools.invalidate_inventory()
        if self.semantic_tools is not None:
            self.semantic_tools.invalidate_runtime()

    def _record_deletion(self, path: Path) -> None:
        from datus.tools.semantic_tools.dosi.engine import evict_shared_engine_handles

        self.osi_target_state.record_selected_delete(path)
        self.generation_evidence.record_artifact_mutation(path)
        evict_shared_engine_handles(path)
        self._invalidate_catalog()

    def rollback(self) -> bool:
        self.close_turn_for_rollback()
        # After successful KB reconciliation, retain the matching artifact if a
        # later plugin step fails. Restoring only YAML would diverge from the KB.
        if self._reconciled_sha256:
            return False
        self._reconciled_sha256 = ""
        if self.semantic_model_workspace is None:
            return False
        selected = self.osi_target_state.selected_path
        target = Path(selected) if selected else None
        # An editor already inside its artifact lock can still be recording the snapshot.
        lock = (
            semantic_artifact_lock(target, load_before_lock=False)
            if self.semantic_plan_file_tool.turn_cancelled
            and not self.osi_target_state.artifact_deleted
            and target is not None
            and target.parent.is_dir()
            else nullcontext()
        )
        with lock:
            try:
                restored = self.semantic_model_workspace.rollback_failed_authoring()
            finally:
                self._invalidate_catalog()
            if self.semantic_plan_file_tool.turn_cancelled and self.osi_target_state.artifact_snapshot_path:
                raise RuntimeError("Could not restore the semantic model snapshot after cancelling the plan.")
            return restored

    def validation_metric_names(self) -> list[str]:
        path = self.osi_target_state.selected_path
        if not path or not self.osi_target_state.touched_metric_names or not self.generation_tools:
            return []
        names = self.generation_tools.extract_osi_metric_names(path)
        present, _ = self.osi_target_state.partition_touched_metrics(names)
        return present

    def warehouse_dry_run(self, sql: str) -> dict[str, Any]:
        if self.db_func_tool is None:
            return {"status": "failed", "error": "Database connection is unavailable."}
        runtime = self._runtime_db_context()
        result = self.db_func_tool.read_query(
            f"EXPLAIN {sql.rstrip(';')}", datasource=runtime.get("datasource", ""), database=runtime.get("database", "")
        )
        if not result.success:
            return {"status": "failed", "error": str(result.error or "Warehouse EXPLAIN failed.")}
        return {
            "status": "success",
            "datasource": runtime.get("datasource", ""),
            "database": runtime.get("database", ""),
        }

    @staticmethod
    def _tool_succeeded(result: Any) -> bool:
        return (
            result.get("success", 1) in (1, True)
            if isinstance(result, dict)
            else getattr(result, "success", False) in (1, True)
        )

    @staticmethod
    def _tool_error(result: Any) -> str:
        return (
            str(result.get("error") or result.get("result") or "unknown error")
            if isinstance(result, dict)
            else str(getattr(result, "error", None) or getattr(result, "result", None) or "unknown error")
        )

    @tool_contract(access="read", direct_call=True, category="semantic_tools")
    def list_existing_osi_semantic_models(self) -> FuncToolResult:
        """Discover authorized OSI model files and diagnostics when the target is unknown."""
        return self.osi_target_tools.list_existing_osi_semantic_models()

    def resolve_edit_target(self, path: Path, create_model_name: str = "") -> None:
        self.require_open_mutation()
        if self._reconciled_sha256:
            raise ValueError("Semantic authoring has reached KB reconciliation; start a new turn to edit")
        if self.resume_target and not self._active_deletions and (not create_model_name or not path.exists()):
            self.resume_target(str(path), create_model_name)
        creating = bool(create_model_name) and not self.osi_target_state.is_resumed_creation(path, create_model_name)
        self.osi_target_tools.resolve_target(str(path), model_name=create_model_name, creating=creating)

    def resolve_plan_target(self, semantic_model_file: str, model_name: str) -> None:
        self.osi_target_tools.resolve_target(semantic_model_file, model_name=model_name, allow_new=True)

    def _target_already_selected(self) -> Optional[FuncToolResult]:
        selected = self.osi_target_state.selected
        if selected is None:
            return None
        return FuncToolResult(
            success=0,
            error=("A semantic-model target is already selected for this run. Continue authoring against that target."),
            result={
                "code": "semantic_model_target_already_selected",
                "semantic_model_name": selected.get("semantic_model_name"),
                "semantic_model_file": selected.get("semantic_model_file"),
            },
        )

    @tool_contract(access="restricted", direct_call=True, category="semantic_tools")
    def plan_osi_semantic_model_target(
        self,
        semantic_model_name: str = "",
        business_domain: str = "",
        fact_tables: Optional[List[str]] = None,
        dimension_tables: Optional[List[str]] = None,
    ) -> FuncToolResult:
        """Select a reused or new target for a legacy authoring workflow.

        Success selects the target for this run; continue authoring without calling bind.

        Args:
            semantic_model_name: Exact existing name to reuse/repair, or the new model name.
            business_domain: Business domain used to find a suitable existing model.
            fact_tables: Physical fact tables needed by the requested outputs.
            dimension_tables: Physical dimension tables needed by the requested outputs.
        """
        with self.osi_target_tools.selection_lock:
            selected = self._target_already_selected()
            if selected is not None:
                return selected
            return self.osi_target_tools.plan_osi_semantic_model_target(
                semantic_model_name=semantic_model_name,
                business_domain=business_domain,
                fact_tables=fact_tables,
                dimension_tables=dimension_tables,
            )

    @tool_contract(access="write", direct_call=False, category="semantic_tools")
    def bind_osi_semantic_model_target(
        self,
        semantic_model_file: str = "",
        semantic_model_name: str = "",
    ) -> FuncToolResult:
        """Select an existing target for a legacy authoring workflow.

        Args:
            semantic_model_file: Exact existing model path. Supply this or semantic_model_name.
            semantic_model_name: Exact existing name; when both selectors are supplied they must agree.
        """
        if (
            self.resume_target
            and self.osi_target_state.selected is None
            and (semantic_model_file or semantic_model_name)
        ):
            try:
                if self.resume_target(semantic_model_file, semantic_model_name):
                    return FuncToolResult(
                        result={
                            "status": "bound",
                            "semantic_model_file": self.osi_target_state.selected["semantic_model_file"],
                            "semantic_model_name": self.osi_target_state.selected["semantic_model_name"],
                        }
                    )
            except (ValueError, OSError) as exc:
                return FuncToolResult(success=0, error=str(exc))
        with self.osi_target_tools.selection_lock:
            selected = self._target_already_selected()
            if selected is not None:
                return selected
            return self.osi_target_tools.bind_osi_semantic_model_target(
                semantic_model_file=semantic_model_file,
                semantic_model_name=semantic_model_name,
            )

    def _target_was_mutated(self) -> bool:
        state = self.osi_target_state
        return bool(
            state.target_mutated
            or state.touched_metric_names
            or state.touched_dataset_names
            or state.planned_dataset_names
            or state.artifact_snapshot_path
        )

    def has_pending_kb_reconcile(self) -> bool:
        """Metric touches can need KB cleanup even when the YAML already matches."""
        return bool(self.osi_target_state.touched_metric_names) and not self._reconciled_sha256

    def has_delivery_work(self, plugin: PluginDraftState | None = None) -> bool:
        return not self.semantic_plan_file_tool.turn_cancelled and (
            self._host_has_net_changes()
            or self.has_pending_kb_reconcile()
            or (self.plugin_draft_state() if plugin is None else plugin)["has_changes"]
        )

    def has_net_changes(self) -> bool:
        state = self.osi_target_state
        if not state.artifact_snapshot_path:
            # A metric touch may request KB reconciliation without any file write.
            return False
        if state.artifact_deleted:
            return True
        path = Path(state.artifact_snapshot_path)
        try:
            content = path.read_bytes()
        except FileNotFoundError:
            return state.artifact_snapshot_existed
        return not state.artifact_snapshot_existed or content != state.artifact_snapshot_content

    @staticmethod
    def _metric_definitions(content: bytes) -> list[Any]:
        if not content:
            return []
        try:
            document = load_osi_yaml(content.decode("utf-8"))
        except (UnicodeDecodeError, yaml.YAMLError) as exc:
            raise RuntimeError(f"Cannot inspect semantic-model metrics for scope enforcement: {exc}") from exc
        models = [document] if isinstance(document, dict) and "datasets" in document else None
        if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], dict):
            return []
        return [(name, metric) for name, metric, _ in iter_metrics(document)]

    def _enforce_authoring_scope(self) -> None:
        """Reject and roll back metric mutations made during a datasets-only run."""
        if self.authoring_scope != "datasets":
            return
        state = self.osi_target_state
        if state.artifact_deleted:
            raise RuntimeError("Datasets-only semantic_modeling cannot delete a semantic model.")
        if not state.artifact_snapshot_path or state.artifact_snapshot_content is None:
            return
        target_path = state.artifact_snapshot_path
        try:
            current_content = Path(target_path).read_bytes()
        except OSError as exc:
            raise RuntimeError(f"Cannot inspect the selected semantic model for scope enforcement: {exc}") from exc
        if self._metric_definitions(
            self._scope_metric_baseline if self._scope_metric_baseline is not None else state.artifact_snapshot_content
        ) == self._metric_definitions(current_content):
            return
        rolled_back = bool(self.semantic_model_workspace and self.semantic_model_workspace.rollback_failed_authoring())
        rollback_suffix = " The semantic-model YAML was restored." if rolled_back else ""
        raise RuntimeError(
            "Datasets-only semantic_modeling cannot create, update, or delete metrics." + rollback_suffix
        )

    def _selected_osi_artifact(self) -> tuple[str, str, str]:
        state = self.osi_target_state
        if state.last_error_code:
            raise RuntimeError("The semantic-model target remains unresolved after a failed selection.")
        selected = state.selected
        if selected is None:
            raise RuntimeError(self._selection_guidance())

        semantic_model_file = str(selected.get("semantic_model_file") or "").strip()
        resolved = str(selected.get("absolute_path") or "").strip()
        model_name = str(selected.get("semantic_model_name") or "").strip()
        if not semantic_model_file or not resolved or not model_name:
            raise RuntimeError("The selected semantic-model target is incomplete.")
        if self.path_allowed is not None and not self.path_allowed(Path(resolved)):
            raise PermissionError("Semantic model is outside scoped_context.project_files")
        if state.planned is not None and not state.artifact_sha256 and not Path(resolved).is_file():
            raise RuntimeError("Write the planned semantic model before validating, verifying or querying it.")
        try:
            state.require_selected_revision(resolved)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc

        if not self.generation_tools:
            raise RuntimeError("Semantic-model generation tools are unavailable.")
        declared_names = self.generation_tools.extract_osi_model_names(resolved, load_engine=False)
        if declared_names != [model_name]:
            raise RuntimeError(
                f"The selected OSI artifact must declare exactly model {model_name!r}; "
                f"it declares {declared_names!r}. Restore the exact selected name in {semantic_model_file!r} "
                "before validating or querying it."
            )
        return semantic_model_file, resolved, model_name

    def _selected_deleted_osi_artifact(self) -> tuple[str, str, str]:
        state = self.osi_target_state
        selected = state.selected
        if (
            not state.artifact_deleted
            or not selected
            or not state.selected_path
            or not selected.get("semantic_model_file")
        ):
            raise RuntimeError("The deleted semantic-model target is incomplete.")
        target = Path(state.selected_path)
        if self.path_allowed is not None and not self.path_allowed(target):
            raise PermissionError("Semantic model is outside scoped_context.project_files")
        if target.is_symlink() or target.resolve() != target or target.exists():
            raise RuntimeError("The deleted semantic model was recreated concurrently.")
        return selected["semantic_model_file"], str(target), str(selected.get("semantic_model_name") or "").strip()

    def snapshot(self, semantic_model_file: str = "") -> dict[str, Any]:
        """Resolve an optional exact file and return its complete document for runtime logic."""
        if semantic_model_file:
            self.osi_target_tools.resolve_target(semantic_model_file)
        if self.osi_target_state.artifact_deleted:
            public_path, _, model_name = self._selected_deleted_osi_artifact()
            return {
                "semantic_model_file": public_path,
                "semantic_model_name": model_name,
                "artifact_sha256": "<deleted>",
                "document": None,
                "deleted": True,
                "business_validation": [],
                "changed": True,
            }
        public_path, resolved, model_name = self._selected_osi_artifact()
        if self.path_allowed is not None and not self.path_allowed(Path(resolved)):
            raise PermissionError("Semantic model is outside scoped_context.project_files")
        content = Path(resolved).read_bytes()
        return {
            "semantic_model_file": public_path,
            "semantic_model_name": model_name,
            "artifact_sha256": hashlib.sha256(content).hexdigest(),
            "document": load_osi_yaml(content),
            "business_validation": self.generation_evidence.business_verification_summary(resolved),
            "changed": self._target_was_mutated(),
        }

    def prepare_artifact(self) -> dict[str, Any]:
        """Apply host-owned identities before binding evidence to the final bytes."""
        with self._finalization_step("prepare"):
            self._enforce_authoring_scope()
            if self.osi_target_state.artifact_deleted:
                return self.snapshot()
            self.snapshot()
            _, resolved, _ = self._selected_osi_artifact()
            if self._reconciled_sha256:
                return self.snapshot()
            metric_uids = self.semantic_model_workspace.ensure_metric_uids(resolved)
            uid_sync_names = self.generation_tools.metric_names_needing_uid_sync(resolved, metric_uids)
            if uid_sync_names:
                self.osi_target_state.record_metric_touch(resolved, None, uid_sync_names)
            if self.authoring_scope == "datasets":
                self._scope_metric_baseline = Path(resolved).read_bytes()
            return self.snapshot()

    def validate_artifact(self) -> dict[str, Any]:
        """Validate the current artifact, preserving touched-metric compile requirements."""
        with self._finalization_step("revalidate"):
            self._enforce_authoring_scope()
            if self.osi_target_state.artifact_deleted:
                return self.snapshot()
            self.snapshot()
            _, resolved, model_name = self._selected_osi_artifact()
            metric_names = self.generation_tools.extract_osi_metric_names(resolved)
            present_metrics, _ = self.osi_target_state.partition_touched_metrics(metric_names)
            validation_scope = "all" if metric_names else "semantic_model"

            artifact_validated = self.generation_evidence.semantic_artifact_validation_passed(
                model_name,
                resolved,
                required_scope=validation_scope,
            )
            metrics_compiled = self.generation_evidence.compiled_validation_passed(resolved, present_metrics)
            if not artifact_validated or (present_metrics and not metrics_compiled):
                if not getattr(self, "semantic_tools", None):
                    raise RuntimeError(
                        "The selected semantic model needs validation, but validate_semantic is unavailable."
                    )
                validation_result = self.semantic_tools.validate_semantic(
                    scope=validation_scope,
                    semantic_model_name=model_name,
                )
                # SemanticTools already recorded the physical artifact. Never
                # resolve its project-relative public result against process CWD.
                if not self._tool_succeeded(validation_result):
                    raise RuntimeError(
                        f"validate_semantic failed before reconciling the semantic model: {self._tool_error(validation_result)}"
                    )
                if not self.generation_evidence.record_semantic_artifact_validation(
                    model_name,
                    resolved,
                    validation_scope=validation_scope,
                ):
                    raise RuntimeError("Cannot bind semantic validation evidence to the planned OSI artifact.")

            if self.osi_target_state.touched_metric_names and not self.generation_evidence.compiled_validation_passed(
                resolved,
                present_metrics,
            ):
                raise RuntimeError(
                    "validate_semantic did not produce current engine compile evidence for every present touched metric."
                )

            return self.snapshot()

    @contextmanager
    def _finalization_step(self, step: str) -> Iterator[None]:
        try:
            yield
        except Exception as exc:
            model_name = (self.osi_target_state.selected or {}).get("semantic_model_name")
            target = f"semantic model {model_name!r}" if model_name else "the semantic model"
            message = f"Could not {step} {target}."
            exc.execution_error_context = message
            logger.exception(message)
            raise

    def reconcile_artifact(self) -> dict[str, Any]:
        """Project a prepared, validated revision into the KB; retain its rollback checkpoint."""
        prepared = self.prepare_artifact()
        snapshot = self.validate_artifact()
        with self._finalization_step("sync the knowledge base for"):
            return self._reconcile_validated_artifact(prepared, snapshot)

    def _reconcile_validated_artifact(self, prepared: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]:
        if self.osi_target_state.artifact_deleted:
            from datus.agent.node.semantic_authoring import find_semantic_model_references
            from datus.storage.semantic_model.reconcile import prune_deleted_semantic_artifact
            from datus.tools.semantic_tools.dosi.engine import evict_shared_engine_handles

            _, resolved, name = self._selected_deleted_osi_artifact()
            target = Path(resolved)
            with (
                self.semantic_model_workspace.identity_mutation_lock(target),
                semantic_artifact_lock(target, load_before_lock=False),
            ):
                self._selected_deleted_osi_artifact()
                if prepared["artifact_sha256"] != "<deleted>" or snapshot["artifact_sha256"] != "<deleted>":
                    raise RuntimeError("The semantic model changed before knowledge-base reconciliation")
                check = find_semantic_model_references(self.agent_config, target, name, path_allowed=self.path_allowed)
                if check.blocked:
                    raise RuntimeError("Ontology or mapping references cannot be ruled out before finalizing deletion.")
                self.kb_sync_attempted = True
                prune_deleted_semantic_artifact(self.agent_config, self.agent_config.current_datasource, resolved)
                self._reconciled_sha256 = "<deleted>"
                evict_shared_engine_handles(target)
                self._invalidate_catalog()
                self.generation_evidence.mark_kb_sync()
                return self.snapshot()
        _, resolved, _ = self._selected_osi_artifact()
        revision = snapshot["artifact_sha256"]
        with semantic_artifact_lock(Path(resolved), load_before_lock=False):
            if prepared["artifact_sha256"] != revision or self.snapshot()["artifact_sha256"] != revision:
                raise RuntimeError("The semantic model changed before knowledge-base reconciliation")
            metric_names = self.generation_tools.extract_osi_metric_names(resolved)
            present_metrics, _ = self.osi_target_state.partition_touched_metrics(metric_names)
            self.kb_sync_attempted = True
            sync_result = self.generation_tools.sync_osi_to_db(
                resolved,
                include_semantic_objects=True,
                include_metrics=bool(self.osi_target_state.touched_metric_names),
                metric_names_to_sync=set(present_metrics),
                compiled_metric_catalog=self.generation_evidence.compiled_metric_catalog(present_metrics),
            )
            if not sync_result.get("success"):
                raise RuntimeError(
                    f"OSI semantic model KB reconcile failed: {sync_result.get('error', 'unknown error')}"
                )

            self.generation_evidence.mark_kb_sync()
            self._reconciled_sha256 = revision
            return self.snapshot()

    def complete(self) -> dict[str, Any]:
        """Release rollback state only after the exact current revision reached the KB."""
        with self._finalization_step("complete finalization for"):
            snapshot = self.snapshot()
            if not self._reconciled_sha256 or snapshot["artifact_sha256"] != self._reconciled_sha256:
                raise RuntimeError("The current semantic-model revision has not been reconciled to the KB.")
            self.osi_target_state.clear_artifact_snapshot()
            return snapshot

    def finalize(self) -> str:
        self.reconcile_artifact()
        return self.complete()["semantic_model_file"]
