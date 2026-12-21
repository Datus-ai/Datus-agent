"""In-process capture of nightly trace references and agent tool trajectories.

Each pytest attempt binds one mutable :class:`AttemptCapture` to a context
variable before the test starts. Child asyncio tasks and ``to_thread`` workers
inherit that context, so trace references and tool events produced there are
attributed to the attempt that owns them instead of being lost when the test
reads its own context afterwards. Closing an attempt makes it ignore writes
from tasks that outlive the test.

Raw SQL, arguments and error text are compared and classified in memory only.
Snapshots written to disk contain an explicit whitelist: step numbers, tool
names, statuses, fixed error categories and ordinal input/target references.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
import tempfile
import warnings
from collections.abc import Callable
from contextlib import aclosing
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from ci.nightly_process_judge import INLINE_READ, SCHEMA_VERSION, SQL_TOOLS, evaluate_attempt

MAX_STEPS = 500
MAX_TRACE_REFERENCES = 64
MAX_CHECKPOINTS = 32
_IGNORED_ACTION_TYPES = frozenset({"tool_preview", "interrupted", "subagent_complete"})

_ATTEMPT: ContextVar[AttemptCapture | None] = ContextVar("datus_nightly_attempt", default=None)
_NODE_RUN: ContextVar[int | None] = ContextVar("datus_nightly_node_run", default=None)

# Transient failures are checked first so "timeout while parsing" stays exempt.
_ERROR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (category, re.compile(pattern, re.IGNORECASE))
    for category, pattern in (
        ("rate_limit", r"rate.?limit|too many requests|\b429\b|quota exceeded"),
        ("timeout", r"timed? ?out|timeout|deadline exceeded"),
        (
            "connection",
            r"connection (refused|reset|closed|aborted|error)|could not connect|network (is )?unreachable"
            r"|broken pipe|temporarily unavailable|server closed the connection",
        ),
        (
            "policy_denied",
            r"permission denied|access denied|not authori[sz]ed|policy (denied|blocked|violation)"
            r"|blocked by .{0,40}policy|only read.?only|\bis read.?only\b",
        ),
        ("ambiguous_column", r"ambiguous"),
        (
            "column_not_found",
            r"no such column|unknown column|column .{0,120}(does not exist|not found|cannot be resolved)"
            r"|referenced column .{0,120}not found|invalid identifier|unrecognized name",
        ),
        (
            "table_not_found",
            r"no such table|unknown table|(table|relation|view) .{0,120}(does not exist|not found|doesn't exist)"
            r"|catalog error: table",
        ),
        (
            "function_not_found",
            r"no such function|unknown function|function .{0,120}(does not exist|not found)"
            r"|no function matches|undefined function",
        ),
        (
            "type_mismatch",
            r"type mismatch|cannot be cast|conversion error|invalid input syntax for type|operator does not exist"
            r"|could not convert",
        ),
        ("syntax_error", r"syntax error|parser error|parse error|mismatched input|incomplete input"),
    )
)
_READ_PREFIX = re.compile(r"^\s*\(*\s*(select|with|show|describe|desc|explain|pragma|values)\b", re.IGNORECASE)
# ``into`` covers SELECT ... INTO new_table; a PRAGMA assignment changes settings.
_WRITE_KEYWORD = re.compile(
    r"\b(insert|update|delete|merge|create|drop|alter|truncate|replace|grant|revoke|copy|attach|detach|vacuum|into)\b",
    re.IGNORECASE,
)
# Only introspection PRAGMAs are reads. Any other PRAGMA, and any assignment
# (``= value`` or ``(value)`` on a setting), may change state.
_PRAGMA = re.compile(r"^\s*pragma\s+(?:\w+\.)?(\w+)\s*(\(|=)?", re.IGNORECASE)
_READ_ONLY_PRAGMAS = frozenset(
    {
        "collation_list",
        "database_list",
        "foreign_key_list",
        "function_list",
        "index_info",
        "index_list",
        "index_xinfo",
        "module_list",
        "pragma_list",
        "table_info",
        "table_list",
        "table_xinfo",
    }
)


def classify_error(text: str) -> str:
    """Map free-form error text to a fixed category."""

    for category, pattern in _ERROR_PATTERNS:
        if pattern.search(text):
            return category
    return "unclassified"


_DOLLAR_QUOTE = re.compile(r"\$(?:[^\W\d]\w*)?\$")


def normalize_sql(sql: str) -> str:
    """Conservatively normalize SQL: collapse whitespace outside literals and drop trailing semicolons.

    Comments are copied verbatim and never open quote state. A ``--`` line
    comment keeps its terminating newline, so text after it is never folded
    into the comment.
    """

    output: list[str] = []
    quote: str | None = None
    comment: str | None = None  # "line" or "block"
    pending_space = False
    text = sql.strip()
    index = 0
    while index < len(text):
        char = text[index]
        pair = text[index : index + 2]
        if quote:
            output.append(char)
            if char == quote:
                quote = None
        elif comment == "line":
            output.append(char)
            if char == "\n":
                comment = None
                pending_space = False
        elif comment == "block":
            if pair == "*/":
                output.append(pair)
                comment = None
                index += 2
                continue
            output.append(char)
        elif char.isspace():
            pending_space = True
        else:
            if pending_space and output and output[-1] != "\n":
                output.append(" ")
            pending_space = False
            if pair in {"--", "/*"}:
                output.append(pair)
                comment = "line" if pair == "--" else "block"
                index += 2
                continue
            if char == "$" and (delimiter := _DOLLAR_QUOTE.match(text, index)):
                # Dollar-quoted bodies can contain quotes, comments and other tags.
                end = text.find(delimiter.group(), delimiter.end())
                if end < 0:
                    return sql
                end += len(delimiter.group())
                output.append(text[index:end])
                index = end
                continue
            output.append(char)
            if char in {"'", '"', "`"}:
                quote = char
        index += 1
    return "".join(output).rstrip("; ")


def sql_scope(sql: Any) -> str:
    """Classify a SQL tool argument as inline read, inline write, file reference or missing."""

    if not isinstance(sql, str) or not sql.strip():
        return "missing"
    text = sql.strip()
    if text.lower().endswith(".sql") and not any(char.isspace() for char in text):
        return "file_ref"
    body = _strip_comments(text).rstrip("; ")
    unquoted = _strip_literals(body)
    if ";" in body or not _READ_PREFIX.match(body) or _WRITE_KEYWORD.search(unquoted) or _writes_pragma(unquoted):
        return "inline_write"
    return INLINE_READ


def _writes_pragma(sql: str) -> bool:
    if not re.match(r"^\s*pragma\b", sql, re.IGNORECASE):
        return False
    match = _PRAGMA.match(sql)
    return match is None or match.group(1).lower() not in _READ_ONLY_PRAGMAS or match.group(2) == "="


def tool_result_ids(value: Any, depth: int = 0) -> set[str]:
    """Find tool call IDs whose results appear in a model request payload."""

    if depth > 5:
        return set()
    found: set[str] = set()
    if isinstance(value, dict):
        kind = value.get("type")
        if kind == "function_call_output" and isinstance(value.get("call_id"), str):
            found.add(value["call_id"])
        if kind == "tool_result" and isinstance(value.get("tool_use_id"), str):
            found.add(value["tool_use_id"])
        if value.get("role") == "tool" and isinstance(value.get("tool_call_id"), str):
            found.add(value["tool_call_id"])
        for key in ("input", "messages", "content"):
            if isinstance(value.get(key), (list, tuple)):
                found |= tool_result_ids(value[key], depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            if hasattr(item, "model_dump") and not isinstance(item, dict):
                try:
                    item = item.model_dump()
                except Exception:  # noqa: BLE001 - observation must not break the model call.
                    continue
            found |= tool_result_ids(item, depth + 1)
    return found


def error_text(output: Any) -> str:
    """Extract error text from a tool completion payload (kept in memory only)."""

    raw = output.get("raw_output", output) if isinstance(output, dict) else output
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return raw
    if isinstance(raw, dict):
        for key in ("error", "error_message", "message", "result"):
            if raw.get(key):
                return str(raw[key])
    return str(raw or "")


def current_attempt() -> AttemptCapture | None:
    attempt = _ATTEMPT.get()
    return attempt if attempt is not None and not attempt.closed else None


class AttemptCapture:
    """Mutable per-attempt container shared with child tasks through a context variable."""

    def __init__(
        self,
        key: dict[str, Any],
        *,
        process_enabled: bool = False,
        output_dir: Path | None = None,
        max_checkpoints: int = MAX_CHECKPOINTS,
        max_steps: int = MAX_STEPS,
    ) -> None:
        self.key = dict(key)
        self.process_enabled = process_enabled
        self.output_dir = output_dir
        self.max_checkpoints = max_checkpoints
        self.max_steps = max_steps
        self.closed = False
        self.status = "running"
        self.outcome: str | None = None
        self.duration_seconds: float | None = None
        self.trace_references: list[dict[str, str]] = []
        self.model_call_count = 0
        self.node_runs: list[dict[str, Any]] = []
        self.steps: list[dict[str, Any]] = []
        self.truncated = False
        self.checkpoints = 0
        self.trace_expected = False
        # In-memory only. Never serialized.
        self._step_by_call: dict[str, dict[str, Any]] = {}
        self._call_by_step: dict[int, str] = {}
        self._batch_by_call: dict[str, str] = {}
        self._batch_numbers: dict[str, int] = {}
        self._model_calls: dict[str, dict[str, Any]] = {}
        self._inputs: dict[str, int] = {}
        self._targets: dict[tuple[str, str], int] = {}

    # Context binding -------------------------------------------------------

    def bind(self) -> Any:
        return _ATTEMPT.set(self)

    @staticmethod
    def unbind(token: Any) -> None:
        _reset(_ATTEMPT, token)

    # Trace references ------------------------------------------------------

    def add_trace_reference(self, metadata: dict[str, str]) -> None:
        if self.closed or not metadata.get("trace_id"):
            return
        if metadata not in self.trace_references and len(self.trace_references) < MAX_TRACE_REFERENCES:
            self.trace_references.append(dict(metadata))

    def unique_trace_references(self) -> list[dict[str, str]]:
        """One reference per valid trace ID, keeping the first one seen."""

        unique: dict[str, dict[str, str]] = {}
        for reference in self.trace_references:
            unique.setdefault(reference["trace_id"], reference)
        return list(unique.values())

    # Model calls -----------------------------------------------------------

    def on_model_call(self, model_call_id: str, fed_call_ids: set[str]) -> None:
        if self.closed:
            return
        self.model_call_count += 1
        if not self.process_enabled:
            return
        number = self._batch_numbers.setdefault(model_call_id, len(self._batch_numbers) + 1)
        record = self._model_calls.setdefault(model_call_id, {"batch": number, "run": _NODE_RUN.get(), "fed": set()})
        record["fed"] |= fed_call_ids

    def on_model_request(self, model_call_id: str, fed_call_ids: set[str]) -> None:
        if self.closed or not self.process_enabled or model_call_id not in self._model_calls:
            return
        self._model_calls[model_call_id]["fed"] |= fed_call_ids

    def on_model_tool_calls(self, model_call_id: str, call_ids: list[str]) -> None:
        if self.closed or not self.process_enabled:
            return
        for call_id in call_ids:
            self._batch_by_call.setdefault(call_id, model_call_id)

    # Node runs and tool events ---------------------------------------------

    def start_node_run(self, node_name: str) -> int:
        number = len(self.node_runs) + 1
        self.node_runs.append({"run": number, "node": node_name, "status": "running"})
        self.checkpoint()
        return number

    def finish_node_run(self, number: int, status: str) -> None:
        if self.closed:
            return
        self.node_runs[number - 1]["status"] = status
        self.checkpoint()

    def record_action(self, action: Any) -> None:
        if self.closed or not self.process_enabled:
            return
        role = getattr(action, "role", None)
        role = getattr(role, "value", role)
        action_type = getattr(action, "action_type", "")
        if role != "tool" or action_type in _IGNORED_ACTION_TYPES:
            return
        action_id = str(getattr(action, "action_id", "") or "")
        status = getattr(action, "status", None)
        status = str(getattr(status, "value", status) or "")
        if action_id.startswith("complete_"):
            self._record_end(action_id.removeprefix("complete_"), action, action_type, status)
        elif status == "processing":
            self._record_start(action_id, action, action_type)
        else:
            # A completion without a separate start (e.g. synthesized results).
            step = self._record_start(action_id, action, action_type)
            if step is not None:
                self._finish_step(step, action, status)

    def _record_start(self, call_id: str, action: Any, action_type: str) -> dict[str, Any] | None:
        if call_id in self._step_by_call:
            return None
        step = self._new_step(action_type, "start_only")
        if step is None:
            return None
        self._step_by_call[call_id] = step
        self._call_by_step[step["step"]] = call_id
        if action_type in SQL_TOOLS:
            self._describe_sql(step, _arguments(getattr(action, "input", None)))
        return step

    def _record_end(self, call_id: str, action: Any, action_type: str, status: str) -> None:
        step = self._step_by_call.get(call_id)
        if step is None:
            step = self._new_step(action_type if action_type != "tool_result" else "unknown", "end_only")
            if step is None:
                return
            self._step_by_call[call_id] = step
            self._call_by_step[step["step"]] = call_id
            if action_type in SQL_TOOLS:
                self._describe_sql(step, _arguments(getattr(action, "input", None)))
        elif step["pairing"] != "start_only":
            return
        else:
            step["pairing"] = "paired"
        self._finish_step(step, action, status)

    def _finish_step(self, step: dict[str, Any], action: Any, status: str) -> None:
        step["status"] = status if status in {"success", "failed"} else "unknown"
        if step["status"] == "failed":
            step["error_category"] = classify_error(error_text(getattr(action, "output", None)))
            self.checkpoint()

    def _new_step(self, tool: str, pairing: str) -> dict[str, Any] | None:
        if len(self.steps) >= self.max_steps:
            self.truncated = True
            return None
        step = {
            "step": len(self.steps) + 1,
            "run": _NODE_RUN.get(),
            "tool": str(tool or "unknown"),
            "status": "processing",
            "pairing": pairing,
            "sql_scope": None,
            "input": None,
            "target": None,
            "error_category": None,
        }
        self.steps.append(step)
        return step

    def _describe_sql(self, step: dict[str, Any], arguments: dict[str, Any]) -> None:
        sql = arguments.get("sql")
        scope = sql_scope(sql)
        step["sql_scope"] = scope
        target = (str(arguments.get("datasource") or ""), str(arguments.get("database") or ""))
        step["target"] = self._targets.setdefault(target, len(self._targets) + 1)
        if scope == INLINE_READ:
            step["input"] = self._inputs.setdefault(normalize_sql(sql), len(self._inputs) + 1)

    # Snapshots ---------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """Return the whitelisted attempt record plus the judge's verdict."""

        call_steps = {call_id: step["step"] for call_id, step in self._step_by_call.items()}
        steps = []
        for step in self.steps:
            copied = dict(step)
            model_call = self._batch_by_call.get(self._call_by_step.get(step["step"], ""))
            copied["batch"] = self._batch_numbers.get(model_call) if model_call else None
            steps.append(copied)
        model_calls = [
            {
                "batch": record["batch"],
                "run": record["run"],
                "fed_steps": sorted(call_steps[call_id] for call_id in record["fed"] if call_id in call_steps),
            }
            for record in sorted(self._model_calls.values(), key=lambda item: item["batch"])
        ]
        applicable = bool(self.node_runs)
        record = {
            "schema_version": SCHEMA_VERSION,
            **self.key,
            "status": self.status,
            "outcome": self.outcome,
            "duration_seconds": self.duration_seconds,
            "applicable": applicable,
            "not_applicable_reason": None if applicable else "no_agentic_node_run",
            "node_runs": [dict(run) for run in self.node_runs],
            "model_calls": model_calls,
            "model_call_count": self.model_call_count,
            "steps": steps,
            "truncated": self.truncated,
            "checkpoints": self.checkpoints,
            "trace": self.trace_status(),
        }
        record["evaluation"] = evaluate_attempt(record)
        return record

    def trace_status(self) -> dict[str, Any]:
        references = self.unique_trace_references()
        return {
            "applicable": self.trace_applicable(),
            "reference_captured": bool(references),
            "trace_ids": [reference["trace_id"] for reference in references],
        }

    def trace_applicable(self) -> bool:
        """A trace is expected only when the suite expects one and the attempt reached a model."""

        return self.trace_expected and self.model_call_count > 0

    def path(self) -> Path | None:
        if self.output_dir is None:
            return None
        digest = hashlib.sha256(json.dumps(self.key, sort_keys=True).encode("utf-8")).hexdigest()[:24]
        return self.output_dir / f"{digest}.json"

    def checkpoint(self, *, force: bool = False) -> None:
        if not self.process_enabled or self.output_dir is None:
            return
        if not force and self.checkpoints >= self.max_checkpoints:
            return
        self.checkpoints += 1
        snapshot = observe(self.snapshot)
        if snapshot is not None:
            write_json_atomic(self.path(), snapshot)

    def close(self, *, outcome: str | None, duration_seconds: float | None) -> None:
        if self.closed:
            return
        self.outcome = outcome
        self.duration_seconds = duration_seconds
        self.status = "finalized"
        try:
            self.checkpoint(force=True)
        finally:
            # Even when the final write fails, later writes must be ignored.
            self.closed = True


def write_json_atomic(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=path.stem, suffix=".tmp", delete=False
        ) as output:
            temporary = Path(output.name)
            output.write(data)
        temporary.replace(path)
    except (OSError, TypeError, ValueError) as exc:
        warnings.warn(f"Failed to write nightly process evidence: {exc}", RuntimeWarning, stacklevel=2)


def _arguments(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    arguments = value.get("arguments", value)
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (TypeError, ValueError):
            return {}
    return arguments if isinstance(arguments, dict) else {}


def _strip_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", " ", sql).strip()


def _strip_literals(sql: str) -> str:
    return re.sub(r"'(?:[^']|'')*'|\"[^\"]*\"|`[^`]*`", "''", sql)


# Runtime patches -------------------------------------------------------------


def observe(action: Callable[[], Any]) -> Any:
    """Run observation code; any failure is reported once and never reaches the caller."""

    try:
        return action()
    except Exception as exc:  # noqa: BLE001 - diagnostics must never change test or product behavior.
        kind = type(exc).__name__
        if kind not in _REPORTED_FAILURES:
            _REPORTED_FAILURES.add(kind)
            try:
                warnings.warn(f"Nightly process capture failed and was skipped: {exc!r}", RuntimeWarning, stacklevel=2)
            except Exception:  # noqa: BLE001 - "-W error" must not turn the report into a failure.
                pass
        return None


_REPORTED_FAILURES: set[str] = set()


def _reset(variable: ContextVar[Any], token: Any) -> None:
    try:
        variable.reset(token)
    except (ValueError, RuntimeError):
        # ValueError: finalized in another context. RuntimeError: the token was
        # already used. Either way, clear instead of failing the caller.
        variable.set(None)


def _tool_call_ids(items: Any) -> list[str]:
    call_ids = []
    for item in items if isinstance(items, (list, tuple)) else ():
        if hasattr(item, "model_dump") and not isinstance(item, dict):
            item = item.model_dump()
        if isinstance(item, dict) and item.get("type") in {"function_call", "tool_use"}:
            call_id = item.get("call_id") or item.get("id")
            if isinstance(call_id, str):
                call_ids.append(call_id)
    return call_ids


def install() -> Callable[[], None]:
    """Patch observation points once per pytest process; return an undo callable.

    Every wrapper calls the original first-class behavior unchanged and runs its
    observation through :func:`observe`, so capture errors never reach the node
    stream, the model call or pytest.
    """

    from datus.agent.node.agentic_node import AgenticNode
    from datus.models.observed_model import _ObservedModel
    from datus.observability.manager import ObservabilityManager
    from datus.observability.model_call import ModelCall

    originals: list[tuple[Any, str, Any]] = []

    def patch(owner: Any, name: str, replacement: Any) -> None:
        originals.append((owner, name, owner.__dict__[name]))
        setattr(owner, name, replacement)

    def process_attempt() -> AttemptCapture | None:
        attempt = current_attempt()
        return attempt if attempt is not None and attempt.process_enabled else None

    original_reference = ObservabilityManager._trace_reference_from_span

    @functools.wraps(original_reference)
    def trace_reference(manager, *args, **kwargs):
        ref = original_reference(manager, *args, **kwargs)

        def record() -> None:
            attempt = current_attempt()
            if ref is not None and attempt is not None:
                attempt.add_trace_reference(ref.to_metadata())

        observe(record)
        return ref

    original_enter = ModelCall.__enter__

    @functools.wraps(original_enter)
    def enter(call):
        result = original_enter(call)

        def record() -> None:
            attempt = current_attempt()
            if attempt is not None:
                attempt.on_model_call(call.model_call_id, set(getattr(call, "_datus_process_fed", ()) or ()))

        observe(record)
        return result

    original_request = ModelCall.request

    @functools.wraps(original_request)
    def request(call, params, *args, **kwargs):
        result = original_request(call, params, *args, **kwargs)

        def record() -> None:
            attempt = process_attempt()
            if attempt is not None and hasattr(params, "get"):
                fed = tool_result_ids({key: params.get(key) for key in ("messages", "input")})
                attempt.on_model_request(call.model_call_id, fed)

        observe(record)
        return result

    original_tool_calls = ModelCall.record_tool_calls

    @functools.wraps(original_tool_calls)
    def record_tool_calls(call, items, *args, **kwargs):
        result = original_tool_calls(call, items, *args, **kwargs)

        def record() -> None:
            attempt = process_attempt()
            if attempt is not None:
                attempt.on_model_tool_calls(call.model_call_id, _tool_call_ids(items))

        observe(record)
        return result

    original_new_call = _ObservedModel._new_call

    @functools.wraps(original_new_call)
    def new_call(model):
        call = original_new_call(model)

        def record() -> None:
            fed = vars(model).pop("_datus_process_fed", None)
            if fed:
                call._datus_process_fed = fed

        observe(record)
        return call

    def stash_input(model, args: tuple, kwargs: dict) -> None:
        # The SDK passes (system_instructions, input, ...); _new_call runs before
        # the first await, so the stashed value cannot leak to another request.
        def record() -> None:
            if process_attempt() is not None:
                payload = kwargs.get("input", args[1] if len(args) > 1 else None)
                vars(model)["_datus_process_fed"] = tool_result_ids(payload if isinstance(payload, list) else [])

        observe(record)

    original_get_response = _ObservedModel.get_response

    @functools.wraps(original_get_response)
    async def get_response(model, *args, **kwargs):
        stash_input(model, args, kwargs)
        return await original_get_response(model, *args, **kwargs)

    original_stream_response = _ObservedModel.stream_response

    @functools.wraps(original_stream_response)
    async def stream_response(model, *args, **kwargs):
        stash_input(model, args, kwargs)
        async with aclosing(original_stream_response(model, *args, **kwargs)) as stream:
            async for event in stream:
                yield event

    original_stream = AgenticNode.execute_stream

    @functools.wraps(original_stream)
    async def execute_stream(node, *args, **kwargs):
        attempt = process_attempt()
        number = observe(lambda: attempt.start_node_run(_node_name(node))) if attempt is not None else None
        token = _NODE_RUN.set(number) if number is not None else None
        status = "error"
        try:
            # aclosing awaits the node's own cleanup when the consumer closes early.
            async with aclosing(original_stream(node, *args, **kwargs)) as stream:
                async for action in stream:
                    if number is not None:
                        observe(functools.partial(attempt.record_action, action))
                    yield action
            status = "success" if getattr(getattr(node, "result", None), "success", False) else "failed"
        finally:
            if number is not None:
                observe(lambda: attempt.finish_node_run(number, status))
                _reset(_NODE_RUN, token)

    patch(ObservabilityManager, "_trace_reference_from_span", trace_reference)
    patch(ModelCall, "__enter__", enter)
    patch(ModelCall, "request", request)
    patch(ModelCall, "record_tool_calls", record_tool_calls)
    patch(_ObservedModel, "_new_call", new_call)
    patch(_ObservedModel, "get_response", get_response)
    patch(_ObservedModel, "stream_response", stream_response)
    patch(AgenticNode, "execute_stream", execute_stream)

    def uninstall() -> None:
        for owner, name, original in reversed(originals):
            setattr(owner, name, original)

    return uninstall


def _node_name(node: Any) -> str:
    try:
        return str(node.get_node_name())
    except Exception:  # noqa: BLE001 - observation must not change node behavior.
        return type(node).__name__
