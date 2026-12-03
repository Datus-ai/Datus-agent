"""Immutable, display-only semantic YAML snapshots for one complete chat turn."""

from dataclasses import dataclass
from os.path import normpath
from pathlib import Path
from typing import Any, Optional

from datus.api.services.action_sse_converter import _extract_function
from datus.api.services.turn_stats import resolve_subagent
from datus.configuration.agent_config import AgentConfig
from datus.schemas.action_history import SUBAGENT_COMPLETE_ACTION_TYPE, ActionHistory, ActionRole, ActionStatus
from datus.utils.loggings import get_logger

logger = get_logger(__name__)

SEMANTIC_MODELING_SUBAGENT = "semantic_modeling"
_SEMANTIC_MODEL_MUTATIONS = frozenset(
    {
        "upsert_osi_datasets",
        "delete_osi_datasets",
        "upsert_osi_metrics",
        "delete_osi_metrics",
        "publish_semantic_model",
        "publish_metrics",
    }
)
_FILE_MUTATIONS = frozenset({"write_file", "edit_file", "delete_file"})


def is_semantic_authoring_action(action: ActionHistory, agent_config: AgentConfig, project_root: Path) -> bool:
    """Recognize semantic authoring in the live action stream of just this turn."""
    if action.role == ActionRole.SYSTEM and action.action_type == SUBAGENT_COMPLETE_ACTION_TYPE:
        output = action.output if isinstance(action.output, dict) else {}
        name = output.get("subagent_type")
        return isinstance(name, str) and resolve_subagent(agent_config, name)[0] == SEMANTIC_MODELING_SUBAGENT

    if action.role != ActionRole.TOOL or action.status != ActionStatus.SUCCESS:
        return False

    tool = action.action_type
    if tool in _SEMANTIC_MODEL_MUTATIONS:
        return True
    if tool not in _FILE_MUTATIONS:
        return False

    _, arguments = _extract_function(action)
    path = arguments.get("path")
    if not isinstance(path, str):
        return False
    target = Path(normpath(project_root / path))
    return target.suffix.lower() in {".yml", ".yaml"} and target.is_relative_to(
        project_root / "subject" / "semantic_models"
    )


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

    def changes(self) -> list[dict[str, Any]]:
        """Return sorted final additions, modifications and deletions, omitting net-zero writes."""
        current = self.capture(self.project_root)
        if current is None:
            return []
        changes = []
        for path in sorted(self.files.keys() | current.files.keys()):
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
