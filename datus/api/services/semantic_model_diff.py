"""Immutable, display-only semantic YAML snapshots for one complete chat turn."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from datus.api.services.action_sse_converter import _extract_function, _normalize_tool_result_payload
from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus
from datus.utils.loggings import get_logger

logger = get_logger(__name__)

_OSI_MUTATIONS = frozenset(
    {
        "upsert_osi_datasets",
        "delete_osi_datasets",
        "upsert_osi_metrics",
        "delete_osi_metrics",
        "delete_osi_semantic_model",
    }
)
_FILE_MUTATIONS = frozenset({"write_file", "edit_file", "delete_file"})


def _reported_model_paths(action: ActionHistory) -> list[object]:
    if action.role == ActionRole.ASSISTANT and action.action_type.endswith("_response"):
        # Configurable semantic authors can edit an isolated draft. The host's
        # final result names the semantic model that was saved to the project.
        source = action.input if isinstance(action.input, dict) else {}
        output = action.output if isinstance(action.output, dict) else {}
        recovery = output.get("recovery")
        files_retained = isinstance(recovery, dict) and recovery.get("files_retained") is True
        models = output.get("semantic_models")
        if (
            source.get("_node_class") in ("semantic_modeling", "configurable")
            and (action.status == ActionStatus.SUCCESS or files_retained)
            and isinstance(models, list)
        ):
            return models
        return []

    if action.role != ActionRole.TOOL or action.status != ActionStatus.SUCCESS:
        return []

    tool = action.action_type
    if tool in _FILE_MUTATIONS:
        _, arguments = _extract_function(action)
        return [arguments.get("path")]
    if tool in _OSI_MUTATIONS:
        payload = _normalize_tool_result_payload(output=action.output, status=action.status)
        result = payload["result"]
        if (
            payload["success"]
            and isinstance(result, dict)
            and any(result.get(key) for key in ("created", "updated", "deleted"))
        ):
            return [result.get("semantic_model_file")]
    return []


def semantic_model_paths(action: ActionHistory, project_root: Path) -> set[str]:
    """Return project-relative YAML paths reported by this turn's authoring actions."""
    model_dir = project_root / "subject" / "semantic_models"
    paths = set()
    for path in _reported_model_paths(action):
        if not isinstance(path, str):
            continue
        try:
            target = (project_root / Path(path.strip()).expanduser()).resolve()
        except (OSError, RuntimeError, ValueError):
            continue
        if target.suffix.lower() in {".yml", ".yaml"} and target.is_relative_to(model_dir):
            paths.add(target.relative_to(project_root).as_posix())
    return paths


@dataclass
class SemanticModelSnapshot:
    """Retain a turn's original UTF-8 YAML contents for comparison with its final files."""

    project_root: Path
    files: dict[str, str]

    @classmethod
    def capture(cls, project_root: str | Path) -> Optional["SemanticModelSnapshot"]:
        """Read YAML bytes rather than mtimes, including files not yet indexed in the KB."""
        try:
            project = Path(project_root).resolve()
            root = project / "subject" / "semantic_models"
            files = {}
            if root.is_symlink():
                return None
            if root.exists():
                for path in root.rglob("*"):
                    if path.suffix.lower() not in {".yml", ".yaml"} or not path.is_file():
                        continue
                    if path.is_symlink() or not path.resolve().is_relative_to(root):
                        continue
                    files[path.relative_to(project).as_posix()] = path.read_bytes().decode("utf-8")
            return cls(project_root=project, files=files)
        except (OSError, UnicodeError, ValueError):
            # A partial scan must never turn an unreadable file into a fake deletion.
            logger.warning("Cannot snapshot semantic model files for this chat turn", exc_info=True)
            return None

    def changes(self, paths: set[str] | None = None) -> list[dict[str, Any]]:
        """Return sorted final additions, modifications and deletions, omitting net-zero writes."""
        current = self.capture(self.project_root)
        if current is None:
            return []
        changes = []
        changed_paths = self.files.keys() | current.files.keys()
        for path in sorted(changed_paths if paths is None else changed_paths & paths):
            old = self.files.get(path)
            new = current.files.get(path)
            if old == new:
                continue
            changes.append(
                {
                    "filePath": path,
                    "changeType": "added" if old is None else "deleted" if new is None else "modified",
                    "oldText": old,
                    "newText": new,
                }
            )
        return changes
