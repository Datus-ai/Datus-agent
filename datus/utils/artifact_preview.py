# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
"""Metadata-only online artifacts; full result files remain the persistence format."""

import hashlib
import json
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from datus.schemas.gen_visual_report_models import QueryResultFile
from datus.utils.loggings import get_logger

logger = get_logger(__name__)

_RESULT_PATH = re.compile(r"^queries/[a-z0-9_]{1,64}\.json$")


def is_query_result(path: str) -> bool:
    return bool(_RESULT_PATH.fullmatch(path))


def result_metadata(content: str) -> str:
    """Preserve provenance and column metadata without transferring result rows."""
    try:
        value = json.loads(content)
    except ValueError:
        value = {}
    if not isinstance(value, dict):
        value = {}
    if "rows" in value:
        value["result_revision"] = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return json.dumps(
        {key: item for key, item in value.items() if key != "rows"}, ensure_ascii=False, separators=(",", ":")
    )


@lru_cache(maxsize=128)
def _cached_metadata(path: str, size: int, mtime: int, ctime: int) -> str:
    # Old artifacts need no migration. Retain only metadata, never the large rows.
    return result_metadata(Path(path).read_bytes().decode("utf-8"))


def _fingerprint(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _metadata_path(path: Path) -> Path:
    return path.parent.parent / ".datus" / "preview" / path.name


def cache_result_metadata(path: Path, content: str) -> None:
    """Write a disposable summary after the authoritative result is committed."""
    cache_verified_result_metadata(path, result_metadata(content), hashlib.sha256(content.encode("utf-8")).hexdigest())


def cache_verified_result_metadata(path: Path, metadata: str, revision: str) -> None:
    """Publish the summary only if the committed file still matches its source bytes."""
    target = _metadata_path(path)
    temporary = None
    try:
        if not target.resolve().is_relative_to(path.parent.parent.resolve()):
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        fingerprint = _fingerprint(path)
        # A concurrent writer may already have replaced our result. Never attach
        # our metadata to somebody else's file identity.
        with path.open("rb") as stream:
            committed_revision = hashlib.file_digest(stream, "sha256").hexdigest()
        if committed_revision != revision or _fingerprint(path) != fingerprint:
            return
        payload = json.dumps({"fingerprint": fingerprint, "metadata": metadata})
        fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=".metadata-")
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            output.write(payload)
        os.replace(temporary, target)
    except (OSError, ValueError):
        # The cache is never a condition for saving or reading a valid artifact.
        logger.debug("Cannot cache query metadata for %s", path, exc_info=True)
    finally:
        try:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)
        except OSError:
            logger.debug("Cannot clean up query metadata for %s", path, exc_info=True)


def read_preview_file(path: Path, relative: str) -> str:
    if not is_query_result(relative):
        return path.read_bytes().decode("utf-8")
    cached = _metadata_path(path)
    try:
        if cached.resolve().is_relative_to(path.parent.parent.resolve()):
            payload = json.loads(cached.read_text(encoding="utf-8"))
            if payload.get("fingerprint") == _fingerprint(path) and isinstance(payload.get("metadata"), str):
                return payload["metadata"]
    except (OSError, ValueError, AttributeError):
        pass
    stat = path.stat()
    return _cached_metadata(str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def preview_files(files: dict[str, str]) -> dict[str, str]:
    return {path: result_metadata(content) if is_query_result(path) else content for path, content in files.items()}


def report_query_result(files: dict[str, str], query_slug: str) -> dict[str, Any]:
    """Resolve exactly one saved result, including metric queries without .sql."""
    if not re.fullmatch(r"[a-z0-9_]{1,64}", query_slug):
        raise ValueError("Invalid query slug")
    result = QueryResultFile.model_validate_json(files[f"queries/{query_slug}.json"]).model_dump(mode="json")
    sql = files.get(f"queries/{query_slug}.sql")
    if sql is None and (metric := files.get(f"queries/{query_slug}.metric.json")):
        try:
            metadata = json.loads(metric)
        except ValueError:
            metadata = None
        if isinstance(metadata, dict) and isinstance(metadata.get("generated_sql"), str):
            sql = metadata["generated_sql"]
    result["sql"] = sql or result.get("sql")
    return result
