# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Shared helpers for the visual-artifact subagents (report + dashboard)
and the matching artifact tool implementations.

Both ``GenVisualReportAgenticNode`` / ``GenVisualDashboardAgenticNode``
*and* the underlying ``ReportArtifactTools`` / ``DashboardArtifactTools``
need a tiny shared toolbox:

* ``utc_now_iso()`` — ISO-8601 UTC timestamp at second precision used
  for ``executed_at`` / ``saved_at`` / ``created_at`` fields.
* ``extract_artifact_result_field`` / ``extract_artifact_result_list`` —
  walk a recorded :class:`ActionHistory.output` envelope to pull out
  fields like ``app_jsx_path`` or ``render_files``.

The earlier ``rpt_<slug>_<yymmdd>_<rand>`` allocator and the matching
``detect_referenced_artifact_ids`` inline-scan helper are gone: the LLM
now picks a bare ``slug`` directly (the system prompt forces a ``glob``
of the kind root for uniqueness), so there's nothing to allocate and
nothing to inline-detect.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, List, Optional

from agents import FunctionTool
from pydantic import BaseModel

from datus.schemas.action_history import ActionHistory
from datus.schemas.analysis_artifacts import QueryBrief, SubjectRefs
from datus.schemas.artifact_manifest import ArtifactManifest
from datus.storage.semantic_model.artifact_file import path_mutation_lock, windows_file_lock
from datus.tools.func_tool.base import trans_to_function_tool
from datus.utils.exceptions import DatusException
from datus.utils.loggings import get_logger

logger = get_logger(__name__)


# Append-time noise filter for ``intent.md``. We only block patterns
# that are mechanically obvious and have ZERO chance of being real user
# intent: renderer / compiler error reports forwarded into the prompt
# loop. These are structural — pure pattern matching catches them
# precisely with no risk of dropping real intent.
_INTENT_NOISE_PATTERNS = (
    re.compile(r"^\s*Error:\s", re.IGNORECASE),
    re.compile(r"\bTraceback\b", re.IGNORECASE),
    re.compile(r"\bReferenceError\b"),
    re.compile(r"\bSyntaxError\b"),
    re.compile(r"\bTypeError\b"),
    # JS-style stack frame: ``    at functionName (file:line)``.
    re.compile(r"^\s*at [A-Za-z_$][\w$.]*\s*\(.*\)", re.MULTILINE),
)


def _is_meaningful_intent(message: str) -> bool:
    """Decide whether a prompt should be recorded in ``analysis/intent.md``.

    Returns ``False`` for empty / whitespace-only prompts and renderer
    error reports (mechanically obvious noise); ``True`` for everything
    else. Semantic "placeholder vs real intent" judgment runs later, in
    the finalize-stage LLM call.
    """
    text = (message or "").strip()
    if not text:
        return False
    for pattern in _INTENT_NOISE_PATTERNS:
        if pattern.search(text):
            return False
    return True


def raw_sql_save_tool(method: Callable, *, require_fallback_reason: bool) -> FunctionTool:
    """Expose the raw SQL save contract for the tools mounted in this run."""
    # uses and sample_params accept keys that are validated at execution time.
    tool = trans_to_function_tool(method, strict_mode=False)
    if require_fallback_reason:
        schema = tool.params_json_schema
        schema["required"].append("fallback_reason")
        reason = schema["properties"]["fallback_reason"]
        reason.pop("default", None)
        reason["minLength"] = 1
    return tool


def utc_now_iso() -> str:
    """ISO-8601 UTC timestamp at second precision (``YYYY-MM-DDTHH:MM:SSZ``).

    Used for ``executed_at`` (report queries) and ``saved_at`` (dashboard
    template metadata) and ``created_at`` (artifact manifest).
    """
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def extract_artifact_result_field(action: ActionHistory, field: str) -> Optional[str]:
    """Pull a string-valued field out of a recorded artifact tool call.

    Tool outputs land in :pyattr:`ActionHistory.output` under a few
    possible shapes depending on which dispatcher recorded them — see
    the agent framework's tool harness and the mock-LLM test harness.
    ``FuncToolResult`` is always serialized as
    ``{success, error, result}``, so we recursively scan for that
    envelope. JSON-string payloads (some dispatchers store tool output
    as a serialized string) are parsed on the fly. Empty strings are
    treated as "not found" so callers don't have to disambiguate.
    """
    output = action.output
    if not isinstance(output, dict):
        return None

    def _scan(obj: Any) -> Optional[str]:
        if isinstance(obj, dict):
            if field in obj and isinstance(obj[field], str):
                return obj[field]
            for key in ("result", "raw_output", "output", "data"):
                if key in obj:
                    found = _scan(obj[key])
                    if found:
                        return found
            for value in obj.values():
                found = _scan(value)
                if found:
                    return found
        elif isinstance(obj, str):
            try:
                parsed = json.loads(obj)
            except (TypeError, json.JSONDecodeError):
                return None
            return _scan(parsed)
        return None

    return _scan(output)


# --------------------------------------------------------------------------- #
# Analysis-artifact filesystem helpers                                        #
# --------------------------------------------------------------------------- #
#
# These wrap the three filesystem mutations the report / dashboard artifact
# tools both need to perform once we landed the analysis/ directory:
#
#   * ``append_intent_section`` — append-only writes to ``intent.md``,
#     filtered through ``_is_meaningful_intent`` so renderer error reports
#     and "continue" placeholders never reach the file.
#   * ``touch_manifest_after_save`` — bump ``manifest.updated_at`` after a
#     query write; finalize owns the derived query-index fields.
#   * ``write_query_brief`` — write ``queries/<name>.brief.json``.
#
# The helpers report validation and I/O errors to their callers. A visual turn
# retries a pending intent append before it can report success.


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomic file write — same implementation duplicated in the report /
    dashboard tool modules. Exposed here so the analysis helpers below can
    use it without forcing a cross-import."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def is_intent_file(path: Path) -> bool:
    return path.name.casefold() == "intent.md" and path.parent.name.casefold() == "analysis"


@contextmanager
def artifact_write_lock(path: Path):
    """Serialize writes to an artifact file or query bundle across workers."""
    if os.name != "posix":
        with path_mutation_lock(path):
            if os.name == "nt" and is_intent_file(path):
                with windows_file_lock(path.with_name(".intent.md.lock")):
                    yield
            else:
                yield
        return
    import fcntl

    # Lock the directory because published files are replaced by atomic writes.
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


@contextmanager
def staged_query_files(queries_dir: Path, name: str, *, remove_suffixes: tuple[str, ...]):
    """Publish a validated query bundle, restoring the previous files if a replacement fails."""
    queries_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=queries_dir))
    keep_backups = False
    try:
        yield staging
        staged = list(staging.iterdir())
        obsolete = [queries_dir / f"{name}{suffix}" for suffix in remove_suffixes]
        backup = staging / "backup"
        backup.mkdir()
        with artifact_write_lock(queries_dir / name):
            changed = []
            try:
                for src in staged:
                    dst = queries_dir / src.name
                    saved = backup / dst.name if dst.exists() else None
                    if saved is not None:
                        os.link(dst, saved)
                    os.replace(src, dst)
                    changed.append((dst, saved))
                for dst in obsolete:
                    if dst.exists():
                        saved = backup / dst.name
                        dst.rename(saved)
                        changed.append((dst, saved))
            except OSError as publish_error:
                keep_backups = True
                restore_errors = []
                for dst, saved in reversed(changed):
                    try:
                        if saved is not None:
                            os.replace(saved, dst)
                        else:
                            dst.unlink(missing_ok=True)
                    except OSError as exc:
                        restore_errors.append(f"{dst.name}: {exc}")
                if restore_errors:
                    raise OSError(
                        f"Query publication failed ({publish_error}); rollback incomplete "
                        f"({', '.join(restore_errors)}). Recovery files retained at {staging}"
                    ) from publish_error
                keep_backups = False
                raise
    finally:
        if not keep_backups:
            shutil.rmtree(staging)


def append_intent_section(
    analysis_dir: Path,
    *,
    user_message: str,
    mode: str,
    timestamp: str,
    deduplicate: bool = False,
) -> Optional[str]:
    """Append a timestamped fenced-code-block section to ``analysis/intent.md``.

    The file is the raw record of every user prompt that drove a
    creation or successful edit of this artifact — see
    ``docs/analysis_artifacts.md`` §3.3. Always append; never rewrite.

    Each section is rendered as a fenced code block (not a blockquote)
    so the prompt is preserved verbatim: any markdown the user typed
    (``> ``, ``#``, ``*``, links) stays as plain text instead of being
    re-rendered, multi-line prompts don't need per-line prefixes, and
    program-side extraction is just "everything between the fences".
    The fence length adapts to the user content (see
    :func:`_pick_code_fence`) so a prompt that itself contains
    ```` ``` ```` is wrapped in a longer fence without truncation.

    Returns an error string on failure (so the caller can include it in
    the FuncToolResult), ``None`` on success.

    Mechanically obvious noise is dropped at append time
    (:func:`_is_meaningful_intent` — renderer / compiler error reports
    forwarded into the loop). Semantic "placeholder vs real intent"
    curation runs later, in the finalize-stage LLM call, which has
    the multi-prompt context needed to tell short directives like
    ``聚焦风控`` apart from operational nudges like ``继续吧`` /
    ``下一步``. The follow-up consultant only reads the
    post-finalize intent.md, so any append-time pass-through that the
    finalize curator later drops is invisible to it.
    """
    if not _is_meaningful_intent(user_message):
        if user_message and user_message.strip():
            logger.debug(
                "Skipping non-intent prompt for %s/intent.md: %r",
                analysis_dir,
                user_message.strip()[:80],
            )
        return None
    try:
        analysis_dir.mkdir(parents=True, exist_ok=True)
        path = analysis_dir / "intent.md"
        # One blank line as a separator between sections — keeps the file
        # readable in any markdown renderer and easy to diff in git.
        # Match the universal newline decoding used to read existing sections.
        user_message = user_message.replace("\r\n", "\n").replace("\r", "\n")
        section = _format_intent_section(user_message=user_message, mode=mode, timestamp=timestamp)
        with artifact_write_lock(path):
            existing = path.read_text(encoding="utf-8") if path.is_file() else ""
            if deduplicate and any(
                match["timestamp"] == timestamp and match["message"] == user_message.strip()
                for match in _INTENT_SECTION.finditer(existing)
            ):
                return None
            if existing and not existing.endswith("\n"):
                existing += "\n"
            new_text = existing + ("\n" if existing else "") + section
            _atomic_write_text(path, new_text)
        return None
    except Exception as exc:
        # Honour the "best-effort: never raise" contract documented above.
        # Broad catch covers OSError plus UnicodeDecodeError from a corrupt
        # existing intent.md and any other surprise the formatter raises.
        logger.warning("Failed to append to %s: %s", analysis_dir / "intent.md", exc)
        return f"Failed to append intent section: {exc}"


def _pick_code_fence(text: str) -> str:
    """Choose a backtick fence long enough to wrap ``text`` losslessly.

    CommonMark closes a fenced code block on the first line that begins
    with a backtick run of equal-or-greater length. To round-trip user
    content verbatim, pick a fence longer than the longest backtick run
    inside the content. Minimum length is 3 (the standard fence).
    """
    longest = 0
    current = 0
    for ch in text:
        if ch == "`":
            current += 1
            if current > longest:
                longest = current
        else:
            current = 0
    return "`" * max(3, longest + 1)


# Match complete sections so a quoted heading inside a multi-line prompt is not a turn.
_INTENT_SECTION = re.compile(
    r"^### \[(?P<timestamp>[^\]\n]+)\] mode: [^\n]+\n(?P<fence>`{3,})\n(?P<message>.*?)\n(?P=fence)$",
    re.MULTILINE | re.DOTALL,
)


def _format_intent_section(*, user_message: str, mode: str, timestamp: str) -> str:
    """Format a single ``### [timestamp] mode: ...`` block with the user
    message wrapped in a fenced code block. Leading / trailing whitespace
    on the message is trimmed, but internal newlines are preserved so
    multi-paragraph prompts stay readable. The fence length adapts to
    the content so a prompt containing ```` ``` ```` is still wrapped
    losslessly (see :func:`_pick_code_fence`)."""
    body = user_message.strip()
    fence = _pick_code_fence(body)
    return f"### [{timestamp}] mode: {mode}\n{fence}\n{body}\n{fence}\n"


def touch_manifest_after_save(manifest_path: Path, *, timestamp: str) -> Optional[str]:
    """Refresh recency after saving a query; finalize derives query-index fields.

    Datasources remain on each query's own metadata until finalize rebuilds the
    manifest. A manifest write failure is a warning because the query is already
    persisted. Returns an error string on failure, or None on success.
    """
    try:
        if not manifest_path.is_file():
            return f"manifest missing at {manifest_path.name} — cannot update timestamp"
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return f"manifest is corrupt: {exc}"
        try:
            manifest = ArtifactManifest.model_validate(raw)
        except Exception as exc:
            return f"manifest schema validation failed: {exc}"
        manifest.updated_at = timestamp
        _atomic_write_text(manifest_path, json.dumps(manifest.model_dump(), ensure_ascii=False, indent=2) + "\n")
        return None
    except Exception as exc:
        logger.warning("Failed to update %s: %s", manifest_path, exc)
        return f"Failed to update manifest: {exc}"


def write_query_brief(
    queries_dir: Path,
    *,
    name: str,
    hypothesis: str,
    uses: SubjectRefs,
    caveats: str,
    source_selection: Optional[dict] = None,
) -> Optional[str]:
    """Write the per-query brief sidecar ``queries/<name>.brief.json``.

    Sibling to ``<name>.sql`` (report) / ``<name>.sql.j2`` (dashboard).
    Write-once-overwrite — rerunning a same-named query replaces this
    file along with the SQL / data files.

    Returns an error string on failure, ``None`` on success.
    """
    try:
        brief = QueryBrief(
            name=name,
            hypothesis=hypothesis,
            uses=uses,
            caveats=caveats,
            source_selection=source_selection,
        )
    except Exception as exc:
        return f"query brief schema validation failed: {exc}"
    try:
        path = queries_dir / f"{name}.brief.json"
        _atomic_write_text(
            path,
            json.dumps(brief.model_dump(exclude_none=True), ensure_ascii=False, indent=2) + "\n",
        )
        return None
    except Exception as exc:
        # Honour the "best-effort: never raise" contract documented above.
        logger.warning("Failed to write %s: %s", queries_dir / f"{name}.brief.json", exc)
        return f"Failed to write query brief: {exc}"


def with_metric_paths(metrics: Any, semantic_tools: Any, datasource: str = "") -> Any:
    """Complete the metrics an agent named with the path the subject library has for each.

    A path the agent gave only tells several metrics of one name apart. An entry that names
    no metric is left as it is, for the schema to refuse.
    """
    if semantic_tools is None or not isinstance(metrics, list):
        return metrics
    completed = []
    for metric in metrics:
        entry = metric.model_dump(exclude_none=True) if isinstance(metric, BaseModel) else metric
        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
            given = entry.get("path")
            try:
                path = semantic_tools.metric_subject_path(entry["name"], given, datasource)
            except DatusException as exc:
                raise ValueError(exc.detail) from exc
            if path:
                entry = {**entry, "path": path}
            elif not given:
                raise ValueError(f"the subject library has no metric {entry['name']!r} for this data source")
        completed.append(entry)
    return completed


def coerce_uses_arg(uses: Any, semantic_tools: Any = None, datasource: str = "") -> SubjectRefs:
    """Normalize an LLM-supplied ``uses`` argument into a :class:`SubjectRefs`.

    The tool framework deserializes function args from the LLM as plain
    JSON-compatible Python, so ``uses`` arrives as either:

    * ``None`` — the LLM omitted the field. Returns an empty
      :class:`SubjectRefs`.
    * a :class:`SubjectRefs` instance — already validated upstream
      (mainly the unit-test path). Passed through unchanged.
    * a ``dict`` — the canonical wire shape. Validated against the
      pydantic model so any malformed entry (missing ``path`` /
      ``name``, wrong types, empty ``path``, unknown bucket key)
      raises ``ValueError`` immediately. Strict validation is the
      contract — LLMs that emit the legacy ``["metric:<id>"]`` string
      form fail loudly here instead of poisoning ``subject_refs.json``
      downstream.

    Anything else raises ``ValueError`` so ``save_query`` can surface
    a clear "uses argument invalid" error to the caller.
    """
    if uses is None:
        return SubjectRefs()
    if isinstance(uses, SubjectRefs):
        return uses
    if not isinstance(uses, dict):
        raise ValueError(f"uses must be a JSON object; got {type(uses).__name__}")
    if uses.get("metrics"):
        uses = {**uses, "metrics": with_metric_paths(uses["metrics"], semantic_tools, datasource)}
    try:
        return SubjectRefs.model_validate(uses)
    except Exception as exc:
        raise ValueError(f"uses schema validation failed: {exc}") from exc


def extract_artifact_result_list(action: ActionHistory, field: str) -> Optional[List[Any]]:
    """Pull a list-valued field out of a recorded artifact tool call.

    Same scanning rules as :func:`extract_artifact_result_field`. Unlike
    the string variant, an empty list IS treated as a hit — callers may
    legitimately observe a zero-row payload and we should not paper over
    that by continuing to scan siblings.
    """
    output = action.output
    if not isinstance(output, dict):
        return None

    def _scan(obj: Any) -> Optional[List[Any]]:
        if isinstance(obj, dict):
            if field in obj and isinstance(obj[field], list):
                return obj[field]
            for key in ("result", "raw_output", "output", "data"):
                if key in obj:
                    found = _scan(obj[key])
                    if found is not None:
                        return found
            for value in obj.values():
                found = _scan(value)
                if found is not None:
                    return found
        elif isinstance(obj, str):
            try:
                parsed = json.loads(obj)
            except (TypeError, json.JSONDecodeError):
                return None
            return _scan(parsed)
        return None

    return _scan(output)
