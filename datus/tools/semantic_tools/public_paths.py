# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Display semantic artifact paths without changing file identities or user documents."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


class SemanticPaths:
    def __init__(self, *roots: str | Path | None):
        self.roots = sorted(
            {Path(root).resolve() for root in roots if isinstance(root, (str, Path)) and root},
            key=lambda root: len(root.parts),
            reverse=True,
        )

    def public_path(self, path: str | Path) -> str:
        candidate = Path(path)
        for root in self.roots:
            if candidate.is_relative_to(root):
                return candidate.relative_to(root).as_posix()
        return str(path)

    def diagnostic(self, message: str) -> str:
        """Strip exact root components in diagnostics, before any message truncation."""
        for root in self.roots:
            prefix = str(root)
            if prefix in message:
                message = re.sub(
                    rf"(?<![\w./\\-]){re.escape(prefix)}(?:[/\\]|(?=$|[\s'\":,;)\]]))",
                    lambda match: "" if match.group().endswith(("/", "\\")) else ".",
                    message,
                )
        return message

    def diagnostics(self, data: dict[str, Any]) -> dict[str, Any]:
        """Project only Dosi diagnostic fields. SQL, retry arguments and result data stay intact."""
        result = dict(data)
        for key in ("message", "location", "hint", "error"):
            if isinstance(result.get(key), str):
                result[key] = self.diagnostic(result[key])
        if isinstance(result.get("model_path"), str):
            result["model_path"] = self.public_path(result["model_path"])
        if isinstance(result.get("model_errors"), dict):
            result["model_errors"] = {
                self.public_path(path): self.diagnostic(error) for path, error in result["model_errors"].items()
            }
        if isinstance(result.get("detail"), dict):
            result["detail"] = self.diagnostics(result["detail"])
        return result
