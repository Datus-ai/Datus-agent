# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Filesystem-backed OSI semantic-model planning and metric target binding."""

from __future__ import annotations

import hashlib
import stat
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from threading import RLock
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional

import yaml

from datus.configuration.agent_config import AgentConfig
from datus.tools.func_tool.base import FuncToolResult
from datus.tools.registry.contracts import tool_contract
from datus.utils.ossie_format import LEGACY_VERSION, upgrade_document

if TYPE_CHECKING:
    from datus.tools.func_tool.generation_evidence import GenerationEvidence


def _normalize_metric_name(value: Any) -> str:
    return str(value or "").strip().lower()


@dataclass
class OsiSemanticModelTargetState:
    """Request-local exact target shared by OSI tools."""

    selected: Optional[Dict[str, Any]] = None
    mode: str = ""
    artifact_sha256: str = ""
    touched_metric_names: List[str] = field(default_factory=list)
    touched_dataset_names: List[str] = field(default_factory=list)
    planned_dataset_names: List[str] = field(default_factory=list)
    target_mutated: bool = False
    last_error_code: str = ""
    artifact_snapshot_path: str = ""
    artifact_snapshot_content: Optional[bytes] = None
    artifact_snapshot_existed: bool = False
    artifact_snapshot_mode: Optional[int] = None
    artifact_deleted: bool = False
    restored_from_checkpoint: bool = False

    def is_resumed_creation(self, path: Path, model_name: str) -> bool:
        """A repeated create name can update only the exact restored new-file draft."""
        return (
            self.restored_from_checkpoint
            and not self.artifact_snapshot_existed
            and self.artifact_snapshot_path == self.selected_path == str(path)
            and self.planned is not None
            and self.planned["semantic_model_name"] == model_name
        )

    def require_editable(self) -> None:
        if self.artifact_deleted:
            raise ValueError("The semantic model was deleted. Start a new turn before authoring another change.")

    def clear_target(self) -> None:
        self.selected = None
        self.mode = ""
        self.artifact_sha256 = ""
        self.target_mutated = False
        self.artifact_deleted = False

    def reset(self) -> None:
        self.clear_target()
        self.restored_from_checkpoint = False
        self.touched_metric_names = []
        self.touched_dataset_names = []
        self.planned_dataset_names = []
        self.last_error_code = ""
        self.clear_artifact_snapshot()

    def _matches_selected_target(self, candidate: Dict[str, Any]) -> bool:
        if self.selected is None:
            return False
        return (
            str(candidate.get("absolute_path") or "") == str(self.selected.get("absolute_path") or "")
            and str(candidate.get("semantic_model_name") or "") == str(self.selected.get("semantic_model_name") or "")
            and str(candidate.get("artifact_sha256") or "") == self.artifact_sha256
        )

    def select(self, candidate: Dict[str, Any], *, mode: str) -> None:
        self.require_editable()
        if (
            self.target_mutated or self.touched_metric_names or self.touched_dataset_names or self.planned_dataset_names
        ) and not self._matches_selected_target(candidate):
            raise ValueError("The OSI target cannot change after authoring started.")
        self.selected = dict(candidate)
        self.mode = mode
        self.artifact_sha256 = str(candidate.get("artifact_sha256") or "")
        self.last_error_code = ""

    @property
    def bound(self) -> Optional[Dict[str, Any]]:
        return self.selected if self.mode == "bound" else None

    @property
    def planned(self) -> Optional[Dict[str, Any]]:
        return self.selected if self.mode == "planned" else None

    @property
    def selected_path(self) -> Optional[str]:
        if self.selected is None:
            return None
        path = str(self.selected.get("absolute_path") or "").strip()
        return path or None

    def require_bound_path(self, path: str | Path) -> Dict[str, Any]:
        bound = self.bound
        if bound is None:
            raise ValueError("An existing OSI semantic model is required for metric authoring.")
        requested = Path(path).expanduser().resolve(strict=False)
        selected = Path(str(bound["absolute_path"])).expanduser().resolve(strict=False)
        if requested != selected:
            raise ValueError(f"Metric authoring is bound to {bound['semantic_model_file']}; refusing target {path!s}.")
        return bound

    def require_selected_path(self, path: str | Path) -> Dict[str, Any]:
        """Require the exact target selected once for this authoring run."""
        self.require_editable()
        selected = self.selected
        if selected is None:
            raise ValueError("Select an OSI semantic-model target before authoring semantic objects.")
        requested = Path(path).expanduser().resolve(strict=False)
        expected = Path(str(selected["absolute_path"])).expanduser().resolve(strict=False)
        if requested != expected:
            raise ValueError(
                f"Semantic authoring is limited to {selected['semantic_model_file']}; refusing target {path!s}."
            )
        return selected

    def require_planned_path(self, path: str | Path) -> Dict[str, Any]:
        self.require_editable()
        planned = self.planned
        if planned is None:
            raise ValueError("Plan the OSI semantic-model target before writing or editing semantic YAML.")
        requested = Path(path).expanduser().resolve(strict=False)
        selected = Path(str(planned["absolute_path"])).expanduser().resolve(strict=False)
        if requested != selected:
            raise ValueError(
                f"Semantic-model authoring is planned for {planned['semantic_model_file']}; refusing target {path!s}."
            )
        if self.artifact_sha256:
            try:
                current_sha256 = hashlib.sha256(requested.read_bytes()).hexdigest()
            except OSError as exc:
                raise ValueError(f"Cannot read the planned OSI semantic model: {exc}") from exc
            if current_sha256 != self.artifact_sha256:
                raise ValueError(
                    "The planned OSI semantic model changed after planning. "
                    "Start a fresh turn and select the target again."
                )
        elif requested.exists():
            raise ValueError(
                "The planned OSI semantic-model path was created after planning. "
                "Start a fresh turn and select the target again."
            )
        return planned

    def require_current_revision(self, path: str | Path) -> None:
        self.require_bound_path(path)
        self._require_revision(path)

    def require_selected_revision(self, path: str | Path) -> None:
        """Require the current bytes of the once-selected target."""
        self.require_selected_path(path)
        self._require_revision(path)

    def _require_revision(self, path: str | Path) -> None:
        self.require_editable()
        try:
            current = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError as exc:
            raise ValueError(f"Cannot read the selected OSI semantic model: {exc}") from exc
        if current != self.artifact_sha256:
            raise ValueError(
                "The selected OSI semantic model changed after selection. Start a fresh turn before writing."
            )

    def record_planned_write(self) -> None:
        planned = self.planned
        if planned is None:
            raise ValueError("Cannot record an OSI semantic-model write without a planned target.")
        path = Path(str(planned["absolute_path"]))
        self.artifact_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.target_mutated = True

    def record_selected_write(self) -> None:
        """Refresh the revision after a write to the once-selected target."""
        selected = self.selected
        if selected is None:
            raise ValueError("Cannot record an OSI semantic-model write without a selected target.")
        path = Path(str(selected["absolute_path"]))
        self.artifact_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.target_mutated = True

    def record_planned_dataset_touch(self, dataset_names: Iterable[str]) -> None:
        """Remember datasets changed during planned semantic-model authoring."""
        if self.planned is None:
            raise ValueError("Cannot record a changed dataset without a planned OSI target.")
        for name in dataset_names:
            normalized_name = str(name or "").strip().casefold()
            if normalized_name and not any(
                str(changed or "").strip().casefold() == normalized_name for changed in self.planned_dataset_names
            ):
                self.planned_dataset_names.append(str(name).strip())

    def record_metric_touch(self, path: str | Path, content: Optional[bytes], metric_names: List[str]) -> None:
        """Record metric reconciliation scope, optionally refreshing authored bytes."""
        self.require_selected_path(path)
        if content is None:
            self._require_revision(path)
        else:
            self.artifact_sha256 = hashlib.sha256(content).hexdigest()
        self._record_touched_metric_names(metric_names)

    def record_dataset_touch(self, path: str | Path, content: bytes, dataset_names: List[str]) -> None:
        """Record a narrow dataset change made against the selected target."""
        self.require_selected_path(path)
        self.artifact_sha256 = hashlib.sha256(content).hexdigest()
        self.target_mutated = True
        for name in dataset_names:
            normalized_name = str(name or "").strip().casefold()
            if normalized_name and not any(
                str(touched or "").strip().casefold() == normalized_name for touched in self.touched_dataset_names
            ):
                self.touched_dataset_names.append(str(name).strip())

    def partition_touched_metrics(self, current_metric_names: Iterable[str]) -> tuple[List[str], List[str]]:
        """Split touched names by presence in the final YAML, preserving canonical names."""
        current_names_by_key = {
            _normalize_metric_name(name): str(name).strip()
            for name in current_metric_names
            if _normalize_metric_name(name)
        }
        present: List[str] = []
        absent: List[str] = []
        for touched_name in self.touched_metric_names:
            current_name = current_names_by_key.get(_normalize_metric_name(touched_name))
            if current_name is None:
                absent.append(touched_name)
            else:
                present.append(current_name)
        return present, absent

    def _record_touched_metric_names(self, metric_names: List[str]) -> None:
        """Remember explicit upserts/deletes without encoding intermediate state."""
        for name in metric_names:
            normalized_name = _normalize_metric_name(name)
            if normalized_name and not any(
                _normalize_metric_name(touched) == normalized_name for touched in self.touched_metric_names
            ):
                self.touched_metric_names.append(str(name).strip())

    def record_selected_delete(self, path: str | Path) -> None:
        self.require_selected_path(path)
        self.artifact_sha256 = ""
        self.target_mutated = True
        self.artifact_deleted = True

    def record_artifact_snapshot(
        self, path: str | Path, content: bytes, *, existed: bool = True, mode: Optional[int] = None
    ) -> None:
        """Keep the artifact revision from before this request's first mutation."""
        if self.artifact_snapshot_path:
            return
        self.require_selected_path(path)
        if existed and mode is None and Path(path).is_file():
            mode = stat.S_IMODE(Path(path).stat().st_mode)
        self.artifact_snapshot_mode = mode
        self.artifact_snapshot_path = str(Path(path).expanduser().resolve(strict=False))
        self.artifact_snapshot_content = bytes(content)
        self.artifact_snapshot_existed = bool(existed)

    def clear_artifact_snapshot(self) -> None:
        self.artifact_snapshot_path = ""
        self.artifact_snapshot_content = None
        self.artifact_snapshot_existed = False
        self.artifact_snapshot_mode = None

    def record_artifact_rollback(self, content: Optional[bytes]) -> None:
        """Reset request-local mutation state after restoring the original artifact."""
        self.artifact_deleted = False
        self.artifact_sha256 = hashlib.sha256(content).hexdigest() if content is not None else ""
        self.touched_metric_names = []
        self.touched_dataset_names = []
        self.planned_dataset_names = []
        self.target_mutated = False
        self.clear_artifact_snapshot()


class OsiSemanticModelTargetTools:
    """Expose one planner for model authoring and list/bind for metric authoring."""

    permission_category = "semantic_tools"

    def __init__(
        self,
        agent_config: AgentConfig,
        *,
        target_state: Optional[OsiSemanticModelTargetState] = None,
        generation_evidence: Optional["GenerationEvidence"] = None,
        path_allowed: Callable[[Path], bool] | None = None,
    ):
        self.agent_config = agent_config
        self.path_allowed = path_allowed
        self.integrity_config = agent_config
        self.target_state = target_state or OsiSemanticModelTargetState()
        self.selection_lock = RLock()
        self.generation_evidence = generation_evidence
        self._inventory_cache: Optional[Dict[str, Any]] = None
        self._inventory_revision = ""

    def available_tools(self):
        """Return the complete target-tool surface for permission registration."""
        from datus.tools.func_tool import trans_to_function_tool

        return [
            trans_to_function_tool(self.plan_osi_semantic_model_target),
            trans_to_function_tool(self.list_existing_osi_semantic_models),
            trans_to_function_tool(self.bind_osi_semantic_model_target),
        ]

    def _plan_failure(self, error: str, result: Optional[Dict[str, Any]] = None) -> FuncToolResult:
        if not self.target_state.target_mutated:
            self.target_state.reset()
        else:
            self.target_state.last_error_code = "semantic_model_target_invalid"
        return FuncToolResult(success=0, error=error, result=result)

    def _model_dir(self) -> Path:
        from datus.agent.node.semantic_authoring import osi_semantic_model_directory

        model_dir = osi_semantic_model_directory(self.agent_config)
        if model_dir is None:
            raise ValueError("The active datasource semantic-model directory is unavailable.")
        return model_dir.expanduser().resolve(strict=False)

    def canonical_path(self, semantic_model_file: str) -> Path:
        selector = str(semantic_model_file or "").strip()
        if not selector:
            raise ValueError("semantic_model_file is required")

        datasource = str(getattr(self.agent_config, "current_datasource", "") or "default").strip() or "default"
        model_dir = self._model_dir()
        live_dir = self._live_model_dir()
        expanded = Path(selector).expanduser()
        if expanded.is_absolute():
            candidate = expanded
        else:
            parts = PurePosixPath(selector.replace("\\", "/")).parts
            if parts[:2] == ("subject", "semantic_models"):
                if len(parts) < 4 or parts[2] != datasource:
                    raise ValueError(f"semantic_model_file must belong to active datasource {datasource!r}.")
                parts = parts[3:]
            candidate = live_dir.joinpath(*parts)

        canonical = candidate.resolve(strict=False)
        if canonical.is_relative_to(live_dir):
            canonical = (model_dir / canonical.relative_to(live_dir)).resolve()
        try:
            relative = canonical.relative_to(model_dir)
            canonical.relative_to(Path(self.agent_config.project_root).resolve())
        except ValueError as exc:
            raise ValueError(f"semantic_model_file must resolve inside the active datasource {datasource!r}.") from exc
        if self.path_allowed is not None and not self.path_allowed(canonical):
            raise ValueError("Semantic model is outside scoped_context.project_files")
        if "metrics" in relative.parts or canonical.suffix.lower() not in {".yml", ".yaml"}:
            raise ValueError("semantic_model_file must be a .yml or .yaml file")
        return canonical

    def _live_model_dir(self) -> Path:
        from datus.agent.node.semantic_authoring import osi_semantic_model_directory

        directory = osi_semantic_model_directory(self.integrity_config)
        return directory.resolve() if directory is not None else self._model_dir()

    @staticmethod
    def _read_model_identity(content: bytes) -> tuple[str, str]:
        from datus.tools.semantic_tools.dosi.engine import document_kind

        try:
            document = yaml.safe_load(content)
        except (UnicodeError, yaml.YAMLError):
            return "", "other"
        if isinstance(document, dict) and document.get("version") == LEGACY_VERSION:
            try:
                upgrade_document(document)
            except ValueError:
                # A broken model can still have a readable identity.
                pass
        return str(document.get("name") or "") if isinstance(document, dict) else "", document_kind(document)

    def resolve_target(
        self,
        semantic_model_file: str = "",
        *,
        model_name: str = "",
        creating: bool = False,
        allow_new: bool = False,
    ) -> Path:
        """Pin the exact authorized artifact and its raw revision without loading Dosi."""
        from datus.agent.node.semantic_authoring import inline_mapping_models, require_unique_model_target

        semantic_model_file = semantic_model_file.strip()
        with self.selection_lock:
            state = self.target_state
            state.require_editable()
            if semantic_model_file:
                project_root = Path(self.agent_config.project_root)
                selector = Path(semantic_model_file).expanduser()
                if (project_root / selector).resolve().is_relative_to(project_root / "subject/ontology"):
                    mappings = self._requested_inline_mapping(semantic_model_file)
                    if mappings:
                        raise ValueError(self._inline_mapping_message(mappings))
                target = self.canonical_path(semantic_model_file)
            elif state.selected_path:
                target = self.canonical_path(state.selected_path)
            elif model_name:
                directory = self._model_dir()
                matches = {
                    path.resolve()
                    for path in directory.rglob("*")
                    if path.suffix.lower() in {".yml", ".yaml"}
                    and path.resolve().is_relative_to(directory)
                    and "metrics" not in path.relative_to(directory).parts
                    and (self.path_allowed is None or self.path_allowed(path.resolve()))
                    and path.is_file()
                    and self._read_model_identity(path.read_bytes()) == (model_name, "model")
                }
                if len(matches) > 1:
                    raise ValueError(f"Model name {model_name!r} matches multiple files; supply semantic_model_file.")
                target = self.canonical_path(str(next(iter(matches))) if matches else f"{model_name}.yml")
            else:
                raise ValueError("No semantic model is selected. Supply the exact semantic model file.")

            if state.selected is not None:
                state.require_selected_path(target)
            live_dir = self._live_model_dir()
            live_target = live_dir / target.relative_to(self._model_dir())
            exists = target.exists()
            if creating and (exists or live_target.exists()):
                raise ValueError(f"Cannot create semantic model: target already exists: {semantic_model_file}")
            if not exists:
                if state.artifact_sha256 or not (creating or allow_new):
                    raise ValueError(f"OSI semantic model file not found: {semantic_model_file or target.name}")
                if live_target.exists():
                    raise ValueError("The semantic-model target already exists in the live project.")
                if not model_name:
                    raise ValueError("Provide a semantic-model name for the new file.")
                if inline_mapping_models(self.integrity_config):
                    raise ValueError("An inline model already exists in an Ossie mapping; cannot create a flat model.")
                require_unique_model_target(self.integrity_config, live_target, model_name)
                name, revision = model_name, ""
            else:
                if not target.is_file():
                    raise ValueError("The OSI semantic-model target must be a file.")
                if state.selected is not None:
                    state.require_selected_revision(target)
                    name = state.selected["semantic_model_name"]
                    revision = state.artifact_sha256
                else:
                    content = target.read_bytes()
                    name, kind = self._read_model_identity(content)
                    if kind in {"mapping", "ontology"}:
                        raise ValueError("The target must be a flat OSI semantic model file.")
                    revision = hashlib.sha256(content).hexdigest()
            if model_name and model_name != name:
                raise ValueError(f"The semantic model file must declare {model_name!r}; found {name!r}.")
            if state.selected is not None:
                if name != state.selected["semantic_model_name"]:
                    raise ValueError("The new model name must match the current plan.")
                return target

            state.select(
                {
                    "absolute_path": str(target),
                    "semantic_model_file": target.relative_to(
                        Path(self.agent_config.project_root).resolve()
                    ).as_posix(),
                    "semantic_model_name": name,
                    "artifact_sha256": revision,
                    "exists": exists,
                },
                mode="bound" if exists else "planned",
            )
            if self.generation_evidence is not None:
                self.generation_evidence.invalidate_artifact_evidence()
            self.invalidate_inventory()
            return target

    def invalidate_inventory(self) -> None:
        """Drop the request-local inventory snapshot."""
        self._inventory_cache = None
        self._inventory_revision = ""

    @staticmethod
    def _public_candidate(candidate: Dict[str, Any]) -> Dict[str, Any]:
        return {
            key: candidate[key]
            for key in (
                "semantic_model_name",
                "semantic_model_file",
                "description",
                "datasets",
                "table_references",
                "relationships",
                "metrics",
                "repair_required",
            )
            if candidate.get(key)
        }

    @staticmethod
    def _public_mapping(mapping: Dict[str, Any]) -> Dict[str, Any]:
        return {key: mapping[key] for key in ("semantic_model_name", "mapping_file") if mapping.get(key)}

    def _inline_mapping_message(self, mappings: List[Dict[str, Any]]) -> str:
        from datus.agent.node.semantic_authoring import inline_mapping_message

        datasource = str(getattr(self.agent_config, "current_datasource", "") or "default").strip() or "default"
        return inline_mapping_message(datasource, mappings)

    def _requested_inline_mapping(self, semantic_model_file: str) -> List[Dict[str, Any]]:
        """Find an authorized inline mapping by its project or absolute path."""
        from datus.agent.node.semantic_authoring import inline_mapping_models

        selector = str(semantic_model_file or "").strip().replace("\\", "/")
        if not selector:
            return []
        absolute = Path(selector).expanduser().resolve(strict=False) if Path(selector).is_absolute() else None
        return [
            mapping
            for mapping in inline_mapping_models(self.agent_config, path_allowed=self.path_allowed)
            if selector == mapping["mapping_file"]
            or (absolute is not None and absolute == Path(mapping["absolute_path"]).resolve(strict=False))
        ]

    @staticmethod
    def _public_issue(issue: Dict[str, Any]) -> Dict[str, Any]:
        return {
            key: issue[key]
            for key in (
                "code",
                "semantic_model_name",
                "semantic_model_file",
                "model_index",
                "dataset_name",
                "error",
            )
            if issue.get(key) is not None
        }

    def _inventory(self) -> Dict[str, Any]:
        from datus.agent.node.semantic_authoring import inspect_osi_semantic_model_inventory

        if self._inventory_revision != self.target_state.artifact_sha256:
            self.invalidate_inventory()
        if self._inventory_cache is None:
            self._inventory_cache = inspect_osi_semantic_model_inventory(
                self.agent_config, **({"path_allowed": self.path_allowed} if self.path_allowed is not None else {})
            )
            self._inventory_revision = self.target_state.artifact_sha256
        return self._inventory_cache

    def _require_inventory_revision(self, candidate: Dict[str, Any]) -> None:
        """Ensure a cached candidate still refers to the same file bytes."""
        expected = str(candidate.get("artifact_sha256") or "")
        path = Path(str(candidate.get("absolute_path") or ""))
        try:
            current = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            self.invalidate_inventory()
            raise ValueError(f"The selected OSI semantic model is no longer readable: {exc}") from exc
        if not expected or current != expected:
            self.invalidate_inventory()
            raise ValueError(
                "The OSI semantic-model inventory changed after inspection. "
                "Retry selection against the current inventory."
            )

    def _check_scoped_target_integrity(self, target: Path, model_name: str, *, creating: bool = False) -> None:
        if self.path_allowed is None:
            return
        from datus.agent.node.semantic_authoring import osi_semantic_model_directory, require_unique_model_target

        directory = osi_semantic_model_directory(self.integrity_config)
        if directory is not None:
            selected = directory.resolve() / target.relative_to(self._model_dir())
            require_unique_model_target(self.integrity_config, selected, model_name, creating=creating)

    @tool_contract(access="restricted", direct_call=True)
    def plan_osi_semantic_model_target(
        self,
        semantic_model_name: str = "",
        business_domain: str = "",
        fact_tables: Optional[List[str]] = None,
        dimension_tables: Optional[List[str]] = None,
    ) -> FuncToolResult:
        """Plan the stable name and file used by semantic_modeling."""
        if self.target_state.artifact_deleted:
            return FuncToolResult(success=0, error="Start a new turn to plan after deletion.")
        if not self.target_state.target_mutated:
            self.target_state.reset()
        try:
            from datus.agent.node.semantic_authoring import plan_osi_semantic_model_target

            target = plan_osi_semantic_model_target(
                self.agent_config,
                semantic_model_name=semantic_model_name,
                business_domain=business_domain,
                fact_tables=fact_tables,
                dimension_tables=dimension_tables,
                inventory=self._inventory(),
            )
            if target.get("ambiguous"):
                return self._plan_failure(
                    target.get("reason") or "The OSI semantic-model target is ambiguous.",
                    target,
                )

            canonical = self.canonical_path(str(target["semantic_model_file"]))
            self._check_scoped_target_integrity(
                canonical, str(target["semantic_model_name"]), creating=not target.get("exists")
            )
            selected = {
                **target,
                "absolute_path": str(canonical),
            }
            selected.setdefault("artifact_sha256", "")
            if target.get("exists"):
                self._require_inventory_revision(selected)
                target_path = Path(str(target.get("absolute_path") or "")).resolve(strict=False)
                if (
                    target_path != canonical
                    or not target.get("artifact_sha256")
                    or not target.get("semantic_model_name")
                ):
                    return self._plan_failure(
                        "The planned existing OSI target is not uniquely present in the live YAML inventory.",
                        {"code": "semantic_model_target_invalid"},
                    )
            if self.generation_evidence is not None:
                self.generation_evidence.invalidate_artifact_evidence()
            self.target_state.select(selected, mode="planned")
            result = self._public_candidate(selected) | {"exists": bool(target.get("exists"))}
            if selected.get("authoring_outline"):
                result["authoring_outline"] = selected["authoring_outline"]
            self.invalidate_inventory()
            return FuncToolResult(result=result)
        except Exception as exc:
            return self._plan_failure(f"Failed to plan OSI semantic-model target: {exc}")

    @tool_contract(access="read", direct_call=True)
    def list_existing_osi_semantic_models(self) -> FuncToolResult:
        """List existing OSI semantic models and discovery diagnostics in the active datasource and file scope."""
        try:
            if self.path_allowed is not None:
                # Scoped readers can outlive a turn or file grant.
                self.invalidate_inventory()
            inventory = self._inventory()
            models = inventory["models"]
            repairable_models = inventory["recoverable_models"]
            issues = inventory["issues"]
            discovery_warnings = inventory["discovery_warnings"]
            inline_mappings = inventory.get("inline_mapping_models") or []
            if models and issues:
                status, code = "partial", None
            elif models:
                status, code = "found", None
            elif repairable_models:
                status, code = "repairable", None
            elif issues:
                status, code = "invalid", "semantic_model_target_invalid"
            elif inline_mappings:
                status, code = "inline_in_mapping", "semantic_model_inline_in_mapping"
            else:
                status, code = "missing", "semantic_model_required"
            bound = None if self.target_state.artifact_deleted else self.target_state.bound
            if bound is not None and self.path_allowed is not None:
                if not any(
                    model["semantic_model_file"] == bound["semantic_model_file"]
                    and model["absolute_path"] == bound["absolute_path"]
                    for model in (*models, *repairable_models)
                ):
                    bound = None
            result = {
                "status": status,
                "code": code,
                "count": len(models),
                "files_scanned": inventory["files_scanned"],
                "semantic_models": [self._public_candidate(model) for model in models],
                "repairable_semantic_models": [self._public_candidate(model) for model in repairable_models],
                "issues": [self._public_issue(issue) for issue in issues],
                "discovery_warnings": [self._public_issue(warning) for warning in discovery_warnings],
                "bound_target": self._public_candidate(bound) if bound is not None else None,
            }
            if inline_mappings:
                result["inline_mapping_models"] = [self._public_mapping(mapping) for mapping in inline_mappings]
                result["guidance"] = self._inline_mapping_message(inline_mappings)
            return FuncToolResult(result=result)
        except Exception as exc:
            return FuncToolResult(success=0, error=f"Failed to list OSI semantic models: {exc}")

    def _bind_failure(self, code: str, error: str, **result: Any) -> FuncToolResult:
        if not self.target_state.artifact_deleted and not self.target_state.touched_metric_names:
            self.target_state.clear_target()
        self.target_state.last_error_code = code
        return FuncToolResult(success=0, error=error, result={"code": code, **result})

    @tool_contract(access="write", direct_call=False)
    def bind_osi_semantic_model_target(
        self,
        semantic_model_file: str = "",
        semantic_model_name: str = "",
    ) -> FuncToolResult:
        """Validate and bind one exact existing semantic model selected by the LLM."""
        if self.target_state.artifact_deleted:
            return FuncToolResult(success=0, error="Start a new turn to bind after deletion.")
        try:
            if not str(semantic_model_file or "").strip() and not str(semantic_model_name or "").strip():
                return self._bind_failure(
                    "semantic_model_selection_required",
                    "Provide semantic_model_file or semantic_model_name from the live inventory.",
                )

            requested_mappings = self._requested_inline_mapping(semantic_model_file)
            if requested_mappings:
                return self._bind_failure(
                    "semantic_model_inline_in_mapping",
                    self._inline_mapping_message(requested_mappings),
                    inline_mapping_models=[self._public_mapping(mapping) for mapping in requested_mappings],
                )

            requested_path: Optional[Path] = None
            if semantic_model_file:
                try:
                    requested_path = self.canonical_path(semantic_model_file)
                except ValueError as exc:
                    return self._bind_failure("semantic_model_target_invalid", str(exc))

            inventory = self._inventory()
            matches = list(inventory["models"])
            if requested_path is not None:
                matches = [
                    model for model in matches if Path(model["absolute_path"]).resolve(strict=False) == requested_path
                ]
                path_issues = [
                    issue
                    for issue in inventory["issues"]
                    if Path(issue["absolute_path"]).resolve(strict=False) == requested_path
                ]
                if path_issues:
                    return self._bind_failure(
                        "semantic_model_target_invalid",
                        "The requested YAML file is not safe for metric authoring.",
                        issues=[self._public_issue(issue) for issue in path_issues],
                    )
            if semantic_model_name:
                requested_name = str(semantic_model_name).strip()
                matches = [model for model in matches if model["semantic_model_name"] == requested_name]

            if not matches:
                if requested_path is not None:
                    return self._bind_failure(
                        "semantic_model_target_invalid",
                        "The requested OSI semantic-model file is not present in the live YAML inventory.",
                    )
                inline_mappings = inventory.get("inline_mapping_models") or []
                if not inventory["models"] and not inventory["issues"] and inline_mappings:
                    return self._bind_failure(
                        "semantic_model_inline_in_mapping",
                        self._inline_mapping_message(inline_mappings),
                        inline_mapping_models=[self._public_mapping(mapping) for mapping in inline_mappings],
                    )
                if not inventory["models"] and not inventory["issues"]:
                    return self._bind_failure(
                        "semantic_model_required",
                        "No OSI semantic model exists for the active datasource.",
                    )
                return self._bind_failure(
                    "semantic_model_target_invalid",
                    "The requested OSI semantic model is not present in the live YAML inventory.",
                )
            if len(matches) != 1:
                return self._bind_failure(
                    "semantic_model_selection_required",
                    "The selector matches multiple OSI semantic models; provide both exact file and model name.",
                    candidates=[self._public_candidate(model) for model in matches],
                )

            selected = matches[0]
            self._check_scoped_target_integrity(Path(selected["absolute_path"]), selected["semantic_model_name"])
            self._require_inventory_revision(selected)
            if self.generation_evidence is not None:
                self.generation_evidence.invalidate_artifact_evidence()
            self.target_state.select(selected, mode="bound")
            result = {
                "status": "bound",
                **self._public_candidate(selected),
                "authoring_outline": selected.get("authoring_outline") or {},
            }
            self.invalidate_inventory()
            return FuncToolResult(result=result)
        except ValueError as exc:
            return self._bind_failure("semantic_model_target_invalid", str(exc))
        except Exception as exc:
            return self._bind_failure(
                "semantic_model_target_invalid",
                f"Failed to bind OSI semantic-model target: {exc}",
            )
