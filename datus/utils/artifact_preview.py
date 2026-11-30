# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
"""Metadata-only online artifacts; full result files remain the persistence format."""

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from datus.schemas.gen_visual_report_models import QueryResultFile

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
    return result_metadata(Path(path).read_text(encoding="utf-8"))


def read_preview_file(path: Path, relative: str) -> str:
    if not is_query_result(relative):
        return path.read_text(encoding="utf-8")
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
        sql = json.loads(metric).get("generated_sql")
    result["sql"] = sql or result.get("sql")
    return result
