# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Line matching and result limits shared by disk and bundle searches."""

import re
from collections.abc import Iterable, Iterator

_DEFAULT_GREP_FILE_SIZE = 100 * 1024 * 1024
_MAX_GREP_MATCHES = 100
_MAX_GREP_LINE_CHARS = 1000
_MAX_SKIPPED_LARGE_FILES = 20


def _grep_lines(chunks: Iterable[str]) -> Iterator[str]:
    """Split lazily on LF or CRLF, retaining the final empty line as str.split("\n") does."""
    parts = []
    for chunk in chunks:
        start = 0
        while (end := chunk.find("\n", start)) != -1:
            part = chunk[start:end]
            if parts:
                parts.append(part)
                part = "".join(parts)
                parts.clear()
            yield part.removesuffix("\r")
            start = end + 1
        if start < len(chunk):
            parts.append(chunk[start:])
    yield "".join(parts)


def _grep_excerpt(line: str, match: re.Match[str]) -> str:
    if len(line) <= _MAX_GREP_LINE_CHARS:
        return line.rstrip()
    # Reserve space for both markers, then reclaim it at either edge.
    width = _MAX_GREP_LINE_CHARS - 6
    start = (match.start() + match.end() - width) // 2
    if start <= 0:
        return line[: width + 3] + "..."
    if start + width >= len(line):
        return "..." + line[-(width + 3) :].rstrip()
    return "..." + line[start : start + width] + "..."


def _grep_matches(chunks: Iterable[str], pattern: re.Pattern[str], path: str, budget: int) -> list[dict]:
    """Keep matches local until the whole file succeeds or the budget is exhausted."""
    found = []
    for number, line in enumerate(_grep_lines(chunks), 1):
        if match := pattern.search(line):
            found.append({"file": path, "line": number, "content": _grep_excerpt(line, match)})
            if len(found) >= budget:
                break
    return found


def _grep_size_error(path: str, limit: int) -> str:
    return f"File too large to grep: {path} (limit={limit} bytes). Use read_file with offset/limit for selected lines."


def _record_large_file(result: dict, path: str) -> None:
    result["skipped_large_files_count"] = result.get("skipped_large_files_count", 0) + 1
    samples = result.setdefault("skipped_large_files", [])
    if len(samples) < _MAX_SKIPPED_LARGE_FILES:
        samples.append(path)
