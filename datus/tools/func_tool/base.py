# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

# -*- coding: utf-8 -*-
import asyncio
import inspect
import json
import secrets
from typing import Any, Callable, Dict, Iterable, List, Optional, TypeVar

import json_repair
from agents import FunctionTool, function_tool
from agents.function_schema import function_schema
from pydantic import BaseModel, Field, ValidationError, model_serializer

from datus.tools.registry.contracts import definition_from_callable, registered_function_tool
from datus.utils.loggings import get_logger

logger = get_logger(__name__)
DATA_TOOL_TIMEOUT_SECONDS = 300.0


class _DuplicateJSONKeyError(ValueError):
    pass


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJSONKeyError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_tool_json(value: str) -> Any:
    """Decode JSON tool input without silently replacing duplicate object keys."""
    return json.loads(value, object_pairs_hook=_unique_json_object)


def normalize_null(value):
    """Convert string 'null', 'None', empty, or whitespace-only values to None for LLM compatibility.

    LLMs sometimes output the string 'null' / 'None' / '' instead of JSON null.
    This function normalizes such values to Python None.
    """
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in ("null", "none", ""):
        return None
    return value


def normalize_tool_args(arguments: dict, params_schema: dict) -> dict:
    """Decode stringified arrays/booleans only for unambiguous declared types.

    Leave strings, open objects, ambiguous unions and nested values untouched.
    Normalization does not replace the tool's strict argument validation.
    """
    normalized = dict(arguments)
    for name, schema in params_schema.get("properties", {}).items():
        value = arguments.get(name)
        if not isinstance(value, str):
            continue
        variants = schema.get("anyOf", [schema])
        types = [variant.get("type") for variant in variants]
        if any(not isinstance(kind, str) for kind in types):
            continue
        kinds = set(types) - {"null"}
        if kinds == {"boolean"} and value.casefold() in {"true", "false"}:
            normalized[name] = value.casefold() == "true"
        elif kinds == {"array"}:
            try:
                decoded = load_tool_json(value)
            except _DuplicateJSONKeyError:
                raise
            except (ValueError, RecursionError):
                continue
            if isinstance(decoded, list):
                normalized[name] = decoded
    return normalized


def parse_tool_args(
    args_str: Any,
    *,
    tool_name: str = "unknown",
    tool_call_id: Optional[str] = None,
    params_schema: Optional[dict] = None,
) -> tuple[dict, str, Optional[str]]:
    """Parse tool arguments, repairing malformed JSON objects when possible.

    Returns ``(arguments, canonical_json, error)``. ``canonical_json`` is always
    a valid JSON object so it can safely replace the raw tool-call arguments
    before the Agents SDK replays or persists the call. A repaired call returns
    an error so the model retries with valid arguments instead of executing
    parameters that permission hooks did not inspect. Duplicate keys are rejected
    without choosing a value; their replay arguments are replaced with ``{}``.
    """
    if not args_str:
        return {}, "{}", None

    original_error: Optional[Exception] = None

    if isinstance(args_str, str):
        stripped = args_str.strip()
        if not stripped:
            return {}, "{}", None
        try:
            parsed = load_tool_json(stripped)
        except _DuplicateJSONKeyError as exc:
            return (
                {},
                "{}",
                f"{exc} in arguments for tool '{tool_name}'. "
                "The tool was not executed. Retry with one complete JSON object using unique keys.",
            )
        except json.JSONDecodeError as exc:
            original_error = exc
            parsed = None
            # Function-tool arguments must be a JSON object. Limiting repair to
            # object-shaped input avoids turning arbitrary text into an empty
            # object and treating it as a successful repair.
            if stripped.startswith("{"):
                try:
                    parsed = json_repair.loads(stripped)
                except Exception:  # noqa: BLE001 - json-repair is best effort
                    parsed = None
                if isinstance(parsed, dict):
                    canonical_json = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
                    logger.warning(
                        "Repaired malformed JSON arguments for tool '%s': %s",
                        tool_name,
                        exc,
                        tool_call_id=tool_call_id,
                        json_error_position=exc.pos,
                        json_input_length=len(stripped),
                        json_error_at_end=exc.pos == len(stripped),
                    )
                    error = (
                        f"Malformed JSON arguments for tool '{tool_name}' were repaired for replay. "
                        "The tool was not executed. Retry the tool with one complete JSON object."
                    )
                    return parsed, canonical_json, error
    else:
        try:
            parsed = dict(args_str)
        except (TypeError, ValueError) as exc:
            original_error = exc
            parsed = None

    if not isinstance(parsed, dict):
        if original_error is None:
            original_error = TypeError(f"expected a JSON object, got {type(parsed).__name__}")
        args_len = len(args_str) if isinstance(args_str, str) else 0
        truncated_hint = ""
        if isinstance(args_str, str):
            stripped = args_str.rstrip()
            if stripped and not stripped.endswith("}"):
                truncated_hint = " Output appears truncated — likely hit model max_output_tokens limit."
        error = (
            f"Invalid JSON arguments for tool '{tool_name}' ({original_error}). "
            f"Args length: {args_len} chars.{truncated_hint}"
        )
        return {}, "{}", error

    canonical_json = (
        args_str if isinstance(args_str, str) else json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
    )
    if params_schema is not None:
        try:
            normalized = normalize_tool_args(parsed, params_schema)
        except _DuplicateJSONKeyError as exc:
            return (
                {},
                "{}",
                f"{exc} in arguments for tool '{tool_name}'. "
                "The tool was not executed. Retry with one complete JSON object using unique keys.",
            )
        if normalized != parsed:
            parsed = normalized
            canonical_json = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
    return parsed, canonical_json, None


def write_back_tool_args(tool_ctx: Any, canonical_json: str) -> None:
    """Update the current SDK tool call so replay and session persistence use valid JSON."""
    if tool_ctx is None:
        return

    tool_ctx.tool_arguments = canonical_json
    tool_call = getattr(tool_ctx, "tool_call", None)
    if tool_call is None:
        return
    if isinstance(tool_call, dict):
        tool_call["arguments"] = canonical_json
    else:
        tool_call.arguments = canonical_json


class FuncToolResult(BaseModel):
    success: int = Field(
        default=1, description="Whether the execution is successful or not, 1 is success, 0 is failure", init=True
    )
    error: Optional[str] = Field(
        default=None, description="Error message: field is not empty when success=0", init=True
    )
    result: Optional[Any] = Field(default=None, description="Result of the execution", init=True)
    execution_context: Optional[Dict[str, str]] = Field(
        default=None, description="Effective non-secret database coordinates"
    )

    @model_serializer(mode="wrap")
    def _serialize_context(self, handler):
        result = handler(self)
        if self.execution_context is None:
            result.pop("execution_context", None)
        return result


class QueryToolResult(FuncToolResult):
    """A successful data query. The ID travels with the original tool output, including across forks."""

    query_id: str = Field(default_factory=lambda: "q_" + secrets.token_hex(6))
    row_count: int | None = None
    metric_definitions: dict[str, dict[str, Any]] = Field(default_factory=dict)


class FuncToolListResult(BaseModel):
    """Canonical envelope for list-shaped FuncTool results.

    Put ``FuncToolListResult(...).model_dump()`` inside ``FuncToolResult.result``
    whenever a tool method conceptually returns "a list of records" (BI
    ``list_dashboards``, scheduler ``list_scheduler_jobs``, semantic
    ``list_metrics``, ...). Separating row data (``items``) from pagination
    signals (``total`` / ``has_more``) and tool-specific metadata (``extra``)
    lets CLI / LLM / agent consumers share one shape instead of each inventing
    their own heuristic.

    Field rules:
      * ``items`` is the single source of truth for row data. Always
        ``List[Dict]``; empty is ``[]``, never ``None``. Never carries an
        alternative encoding (CSV blob, scalars).
      * ``total`` is the upstream full count when known. ``None`` means the
        source doesn't expose a total — consumers should fall back to
        ``has_more`` or ``len(items) < limit`` for pagination decisions.
        Do not set ``total = len(items)`` as a placeholder; it makes
        consumers wrongly conclude there is no next page.
      * ``has_more`` is the explicit "another page exists" hint. ``None``
        when the source gives no signal.
      * ``extra`` holds tool-specific side-channel data — most commonly
        ``{"next_offset": <int>}`` so the LLM can copy the value instead
        of computing the next offset itself. Never holds an alternative
        encoding of ``items``; never holds error state (that belongs in
        ``FuncToolResult.error``).
    """

    items: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="The rows. Always a list of dicts; never None; empty is [].",
    )
    total: Optional[int] = Field(
        default=None,
        description=(
            "Upstream full row count. May exceed len(items) when paginated. "
            "None when the source doesn't expose a total."
        ),
    )
    has_more: Optional[bool] = Field(
        default=None,
        description="Explicit 'next page exists' hint. None when unknown.",
    )
    extra: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Tool-specific side channel. Typically contains 'next_offset' "
            "when has_more is True. Consumers ignore unknown keys."
        ),
    )


_ToolMethod = TypeVar("_ToolMethod", bound=Callable)


def tool_schema(*, strict_mode: bool) -> Callable[[_ToolMethod], _ToolMethod]:
    """Declare schema policy on a callable without wrapping or registering it.

    ``trans_to_function_tool`` reads this declaration for every registration path,
    including methods selected by name and methods listed by ``available_tools``.
    """

    def declare(method: _ToolMethod) -> _ToolMethod:
        method.__datus_tool_strict_mode__ = strict_mode
        return method

    return declare


def trans_to_function_tool(
    bound_method: Callable,
    *,
    strict_mode: Optional[bool] = None,
    excluded_params: Optional[Iterable[str]] = None,
    argument_example: Optional[dict[str, Any]] = None,
) -> FunctionTool:
    """
    Transfer a bound method to a function tool.
    This method is to solve the problem that '@function_tool' can only be applied to static methods

    Args:
        bound_method: The instance method to wrap.
        strict_mode: Override the method's ``@tool_schema`` declaration. When omitted,
            use the declaration, defaulting to True for undeclared methods. Strict mode
            rejects free-form ``Dict[str, Any]`` parameters. Declare ``strict_mode=False``
            on methods that accept binding names validated by the tool itself.
        excluded_params: Optional parameter names to remove from the exposed JSON schema.
            Use this for dialect-specific parameters that the current tool instance does not support.
        argument_example: Optional example shown in the tool description and JSON parsing errors.
    """
    definition = definition_from_callable(bound_method)
    if strict_mode is None:
        strict_mode = getattr(bound_method, "__datus_tool_strict_mode__", True)
    tool_template = function_tool(bound_method, strict_mode=strict_mode)
    argument_schema = function_schema(bound_method, strict_json_schema=False)
    excluded_param_set = set(excluded_params or [])
    description = tool_template.description
    example_hint = ""
    if argument_example is not None:
        example_json = json.dumps(argument_example, ensure_ascii=False, separators=(",", ":"))
        example_hint = f"Example arguments (use values for the current task):\n{example_json}"
        description = f"{description}\n\nSend one JSON object with each key exactly once.\n{example_hint}"

    corrected_schema = json.loads(json.dumps(tool_template.params_json_schema))
    params_to_remove = {"self", *excluded_param_set}
    for param_name in params_to_remove:
        if param_name in corrected_schema.get("properties", {}):
            del corrected_schema["properties"][param_name]
        if param_name in corrected_schema.get("required", []):
            corrected_schema["required"].remove(param_name)

    # The invoker MUST be an 'async' function.
    # We define a closure to correctly capture the 'bound_method' for each iteration.
    def create_async_invoker(method_to_call: Callable) -> Callable:
        async def final_invoker(tool_ctx, args_str) -> Any:
            """
            This is an async wrapper for tool methods.
            The agent framework will 'await' this coroutine.
            """
            args_dict, canonical_json, error = parse_tool_args(
                args_str,
                tool_name=method_to_call.__name__,
                tool_call_id=getattr(tool_ctx, "tool_call_id", None),
                params_schema=corrected_schema,
            )
            write_back_tool_args(tool_ctx, canonical_json)
            if error:
                if example_hint:
                    error = f"{error}\n{example_hint}"
                return {"success": 0, "error": error, "result": None}

            # Call sync or async bound methods transparently
            if inspect.ismethod(method_to_call):
                tool = method_to_call.__self__
                if hasattr(tool, "set_tool_context"):
                    tool.set_tool_context(tool_ctx)

            # Reject unknown arguments: silently dropping a filter can change
            # the meaning of a successful query.
            sig = inspect.signature(method_to_call)
            valid_params = set(sig.parameters.keys()) - {"self"} - excluded_param_set
            has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            excluded_in_args = set(args_dict.keys()) & excluded_param_set
            if excluded_in_args:
                params = ", ".join(sorted(excluded_in_args))
                return {
                    "success": 0,
                    "error": f"Unsupported parameters for this tool: {params}",
                    "result": None,
                }
            if not has_var_keyword:
                extra_params = set(args_dict.keys()) - valid_params
                if extra_params:
                    return {
                        "success": 0,
                        "error": f"Unknown parameter(s) for '{method_to_call.__name__}': "
                        + ", ".join(sorted(extra_params))
                        + ". The tool was not executed; use the declared parameter names.",
                        "result": None,
                    }

            # Reject missing required parameters symmetrically with the extra/
            # excluded-parameter handling above. Without this, an LLM tool call
            # that omits a required argument (e.g. ``edit_file`` without
            # ``path``) reaches ``method_to_call(**args_dict)`` and raises a raw
            # ``TypeError`` at bind time. That exception is uncaught here and
            # aborts the whole agent interaction/batch, silently dropping work.
            # Returning a recoverable error lets the model retry in-turn, the
            # same as it does for malformed JSON or unsupported parameters.
            missing_required = {
                name
                for name, param in sig.parameters.items()
                if name != "self"
                and name not in excluded_param_set
                and param.default is inspect.Parameter.empty
                and param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
                and name not in args_dict
            }
            if missing_required:
                params = ", ".join(sorted(missing_required))
                return {
                    "success": 0,
                    "error": f"Missing required parameter(s) for '{method_to_call.__name__}': {params}",
                    "result": None,
                }

            try:
                # Reuse the SDK's model, including nested Pydantic types and
                # explicitly open dictionaries. JSON validation permits declared
                # JSON representations (e.g. dates) without coercing wrong types.
                validated = argument_schema.params_pydantic_model.model_validate_json(
                    json.dumps(args_dict), strict=True
                )
            except ValidationError as exc:
                errors = [
                    {"parameter": ".".join(map(str, e["loc"])), "message": e["msg"], "type": e["type"]}
                    for e in exc.errors(include_input=False, include_url=False)
                ]
                detail = "; ".join(f"{e['parameter']}: {e['message']}" for e in errors[:5])
                return {
                    "success": 0,
                    "error": f"Invalid arguments for '{method_to_call.__name__}': {detail}. The tool was not executed.",
                    "result": {"argument_errors": errors},
                }
            default_page_size = getattr(method_to_call, "__datus_default_page_size__", None)
            if default_page_size is not None and getattr(validated, "page_size", None) is None:
                validated.page_size = default_page_size
            positional, kwargs = argument_schema.to_call_args(validated)
            kwargs = {k: v for k, v in kwargs.items() if k not in excluded_param_set}
            if inspect.iscoroutinefunction(method_to_call):
                result = await method_to_call(*positional, **kwargs)
            else:
                # Database-scoped work uses owned daemon workers so native I/O
                # cannot hold the interpreter's default-executor exit join.
                # Other sync tools retain to_thread. Both preserve contextvars.
                if getattr(method_to_call, "__datus_database_operation__", False):
                    from datus.tools.db_tools.async_workers import run_database_operation

                    result = await run_database_operation(method_to_call, *positional, **kwargs)
                else:
                    result = await asyncio.to_thread(method_to_call, *positional, **kwargs)
            if isinstance(result, FuncToolResult):
                result = result.model_dump(mode="json")
            from datus.utils.bounded_tool_output import DATA_TOOLS, bound_data_tool_result

            if method_to_call.__name__ in DATA_TOOLS:
                result = bound_data_tool_result(result)
            return result

        return final_invoker

    async_invoker = create_async_invoker(bound_method)
    from datus.utils.bounded_tool_output import DATA_TOOLS, bound_data_tool_result

    if bound_method.__name__ in DATA_TOOLS:
        result_invoker = async_invoker

        async def bounded_result_invoker(context, arguments):
            # Include argument-validation returns and unexpected exceptions,
            # which never reach the successful-execution result boundary above.
            try:
                result = await result_invoker(context, arguments)
            except Exception as exc:
                result = {"success": 0, "error": str(exc), "result": None}
            return bound_data_tool_result(result)

        async_invoker = bounded_result_invoker

    if bound_method.__name__ == "export_query":
        import threading

        from datus.tools.db_tools.query_spool import ACTIVE_BULK_CANCEL, ACTIVE_EXPORT_SQL_APPROVAL, data_tool_slot

        raw_invoker = async_invoker
        pending = set()

        def completed(task):
            pending.discard(task)
            if not task.cancelled():
                task.exception()

        async def bounded_invoker(context, arguments):
            cancelled = threading.Event()
            token = ACTIVE_BULK_CANCEL.set(cancelled)
            approval = getattr(context, "_datus_export_sql_approval", None)
            approval_token = ACTIVE_EXPORT_SQL_APPROVAL.set(approval if isinstance(approval, tuple) else None)
            started = False

            async def run_in_slot():
                nonlocal started
                async with data_tool_slot():
                    started = True
                    return await raw_invoker(context, arguments)

            task = asyncio.create_task(run_in_slot())
            pending.add(task)
            task.add_done_callback(completed)
            try:
                async with asyncio.timeout(DATA_TOOL_TIMEOUT_SECONDS):
                    # Keep the slot until the actual worker exits. Cancelling
                    # to_thread only stops waiting; releasing here would let
                    # repeated timeouts accumulate blocked worker threads.
                    return bound_data_tool_result(await asyncio.shield(task))
            except TimeoutError:
                cancelled.set()
                if context is not None:
                    context._datus_tool_status = "timeout"
                return {
                    "success": 0,
                    "error": (
                        "Operation timed out. Database execution may still be running; reconcile before retrying."
                        if started
                        else "Timed out waiting for a bulk operation slot; the operation was not executed."
                    ),
                    "result": {
                        "complete": False,
                        "write_outcome": "unknown" if started else "not_started",
                        "retryable": not started,
                    },
                }
            except Exception as exc:
                return bound_data_tool_result({"success": 0, "error": str(exc), "result": None})
            finally:
                cancelled.set()
                if not started:
                    task.cancel()
                ACTIVE_BULK_CANCEL.reset(token)
                ACTIVE_EXPORT_SQL_APPROVAL.reset(approval_token)

        async_invoker = bounded_invoker

    final_tool = registered_function_tool(
        definition=definition,
        name=tool_template.name,
        description=description,
        params_json_schema=corrected_schema,
        on_invoke_tool=async_invoker,  # <--- Assign the async function
        strict_json_schema=strict_mode,
    )
    return final_tool
