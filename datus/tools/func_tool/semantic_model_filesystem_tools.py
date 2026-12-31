# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
"""Restricted file operations for OSI semantic-model authoring."""

from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import yaml
from agents import Tool

from datus.storage.semantic_model.artifact_file import atomic_write_text, semantic_artifact_lock
from datus.tools.func_tool.base import FuncToolResult, trans_to_function_tool
from datus.tools.func_tool.filesystem_tools import FilesystemFuncTool
from datus.tools.func_tool.fs_path_policy import PathZone, ResolvedPath, classify_path
from datus.tools.func_tool.generation_evidence import GenerationEvidence
from datus.tools.func_tool.osi_target_tools import OsiSemanticModelTargetState
from datus.tools.func_tool.semantic_model_workspace import SemanticModelWorkspace
from datus.tools.func_tool.semantic_plan_file_tools import SemanticPlanFileTools
from datus.tools.registry.contracts import tool_contract
from datus.tools.semantic_tools.dosi.model import validate_declarations
from datus.tools.semantic_tools.metric_identity import metric_definitions, prepare_metric_uids
from datus.utils.memory_loader import apply_single_replacement
from datus.utils.ossie_format import LEGACY_VERSION, load_osi_yaml, upgrade_document


class SemanticModelFilesystemTools(FilesystemFuncTool):
    """Reuse generic file access while validating and tracking raw model edits."""

    def __init__(
        self,
        *args,
        osi_target_state: Optional[OsiSemanticModelTargetState] = None,
        generation_evidence: Optional[GenerationEvidence] = None,
        plan_files: Optional[SemanticPlanFileTools] = None,
        **kwargs,
    ) -> None:
        """Create shared semantic state using the existing generic access policy."""
        super().__init__(*args, **kwargs)
        self._plan_files = plan_files
        self.workspace = SemanticModelWorkspace(
            resolve_path=self._classify_policy,
            reject_external_path=self._strict_reject,
            strict=self.strict,
            mutation_guard=self._mutation_guard_error,
            notify_mutation=self._notify_mutation,
            set_tool_context=self.set_tool_context,
            target_state=osi_target_state,
            generation_evidence=generation_evidence,
        )

    def _classify(self, path: str) -> ResolvedPath:
        resolved = self._classify_policy(path)
        # Authoring sessions pin the raw revision before any YAML migration.
        if (
            self.workspace.resolve_target is not None
            or self.workspace.target_state is not None
            or resolved.zone != PathZone.INTERNAL
        ):
            return resolved
        return super()._classify(path)

    def _classify_policy(self, path: str) -> ResolvedPath:
        """Resolve an authoring path without loading or migrating its model."""
        writer = self._plan_files
        if writer is not None:
            project_path = writer.project_root / Path(path.strip()).expanduser()
            plans = writer.project_root / ".datus/semantic-model-plans"
            if project_path.is_relative_to(plans):
                zone = PathZone.WHITELIST if writer.allows_chat_plan_read(project_path) else PathZone.HIDDEN
                return ResolvedPath(path, project_path, zone, path, read_only=True)

        resolved = self.classify_path_policy(path)
        if resolved.zone == PathZone.SESSION_TMP:
            # Model editors and their sidecar locks require a managed model path.
            # Only generic file tools can safely mutate scratch via directory fds.
            return replace(resolved, read_only=True)
        if (
            writer is not None
            and writer.project_root != self._root_resolved
            and resolved.resolved.is_relative_to(writer.project_root / ".datus")
        ):
            # A workspace override or an alias must not expose hidden project files.
            project_policy = classify_path(
                str(resolved.resolved),
                root_path=writer.project_root,
                datus_home=self._datus_home,
                session_data_dir=self._session_data_dir,
            )
            if project_policy.zone == PathZone.HIDDEN:
                return replace(resolved, zone=PathZone.HIDDEN)
        return resolved

    def _walk_files(self, seed: ResolvedPath, include_pattern: str = "") -> Iterator[Path]:
        writer = self._plan_files
        for path in super()._walk_files(seed, include_pattern):
            if writer is not None and path.is_relative_to(writer.project_root / ".datus"):
                if self._classify(str(path)).zone == PathZone.HIDDEN:
                    continue
            yield path

    def available_tools(self) -> list[Tool]:
        """Expose read/search and validated text edits, with no raw write/delete."""
        return [
            trans_to_function_tool(self.read_file),
            trans_to_function_tool(self.read_image),
            trans_to_function_tool(self.edit_file),
            trans_to_function_tool(self.glob),
            trans_to_function_tool(self.grep),
        ]

    @tool_contract(access="write", direct_call=False)
    def edit_file(self, path: str, old_string: str, new_string: str) -> FuncToolResult:  # type: ignore[override]
        """Apply one exact text replacement on an existing model after whole-model validation.

        Prefer dataset/metric upserts for those objects; use this for relationships or metadata.
        Standalone edits may upgrade a legacy model during loading.
        Authoring sessions upgrade a legacy model when the validated edit is saved.
        On validation failure, written=False means the requested replacement was not applied.

        Args:
            path: Exact project path of the semantic-model YAML file.
            old_string: Exact, nonempty text that occurs once in the current file.
            new_string: Replacement text for that occurrence.
        """
        if not old_string:
            return FuncToolResult(success=0, error="old_string must not be empty")

        resolved = self.workspace.resolve_path(path)
        policy_error = self.workspace.reject_write_policy(resolved)
        if policy_error is not None:
            return policy_error
        target_path = resolved.resolved
        target_state = self.workspace.target_state

        with (
            self.workspace.identity_mutation_lock(target_path) as directory,
            semantic_artifact_lock(
                target_path, load_before_lock=target_state is None and self.workspace.resolve_target is None
            ),
        ):
            guard_error = self.workspace.check_write_target(target_path)
            if guard_error is not None:
                return guard_error
            if not target_path.exists():
                return FuncToolResult(success=0, error=f"File not found: {resolved.display}")
            if not target_path.is_file():
                return FuncToolResult(success=0, error=f"Path is not a file: {resolved.display}")
            try:
                original_content = target_path.read_bytes()
                # Match read_file's newline handling while preserving the raw rollback snapshot.
                content = original_content.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
                new_content, error = apply_single_replacement(content, old_string, new_string)
                if error is not None:
                    return FuncToolResult(success=0, error=error)
                document = load_osi_yaml(new_content)
            except UnicodeDecodeError:
                return FuncToolResult(success=0, error=f"Cannot edit binary file: {resolved.display}")
            except (OSError, yaml.YAMLError) as exc:
                return FuncToolResult(success=0, error=f"Cannot edit OSI semantic model {resolved.display}: {exc}")

            try:
                original_document = load_osi_yaml(content)
            except yaml.YAMLError:
                original_document = None
            if isinstance(original_document, dict) and original_document.get("version") == LEGACY_VERSION:
                with suppress(ValueError):
                    upgrade_document(original_document)

            if not isinstance(document, dict):
                return FuncToolResult(success=0, error="OSI semantic model root must be a YAML object")
            try:
                upgraded = upgrade_document(document)
            except ValueError as exc:
                return FuncToolResult(success=0, error=f"Invalid OSI semantic model: {exc}")

            selected = target_state.selected if target_state is not None else None
            if selected and selected["semantic_model_name"] and document.get("name") != selected["semantic_model_name"]:
                return FuncToolResult(
                    success=0,
                    error=(
                        f"The selected semantic model name must remain {selected['semantic_model_name']!r}; "
                        f"the edit would declare {document.get('name')!r}. "
                        "Keep the original model name and edit descriptive metadata instead."
                    ),
                    result={"written": False, "semantic_model_file": resolved.display},
                )
            try:
                validate_declarations(document, original_document)
                identities_changed = prepare_metric_uids(document, original_document or {})
            except ValueError as exc:
                return FuncToolResult(success=0, error=f"Invalid OSI metric identity: {exc}")
            # Validate the edit before any reserialization can hide duplicate keys.
            validation_error = self.workspace.validate_document(new_content)
            if not validation_error and (upgraded or identities_changed):
                new_content = yaml.safe_dump(document, allow_unicode=True, sort_keys=False)
                validation_error = self.workspace.validate_document(new_content)
            if not validation_error:
                validation_error = self.workspace.validate_identities(directory, target_path, document)
            if validation_error:
                return FuncToolResult(
                    success=0,
                    error=f"Invalid OSI semantic model edit: {validation_error}\nThe requested edit was not applied.",
                    result={"written": False, "semantic_model_file": resolved.display},
                )
            try:
                if target_state is not None:
                    target_state.record_artifact_snapshot(target_path, original_content)
                atomic_write_text(target_path, new_content)
            except OSError as exc:
                return FuncToolResult(success=0, error=f"Cannot update {resolved.display}: {exc}")
            if selected is not None and not selected["semantic_model_name"]:
                selected["semantic_model_name"] = document["name"]
            self.workspace.notify_mutation(target_path)
            if self.workspace.target_state is not None:
                before_metrics = metric_definitions(original_document)
                after_metrics = metric_definitions(document)
                changed_metrics = [
                    key
                    for key in sorted(before_metrics.keys() | after_metrics.keys())
                    if before_metrics.get(key) != after_metrics.get(key)
                ]
                if changed_metrics:
                    self.workspace.target_state.record_metric_touch(
                        target_path, new_content.encode("utf-8"), changed_metrics
                    )
            if self.workspace.target_state is not None and self.workspace.target_state.planned is not None:
                before = self._dataset_definitions(original_document)
                after = self._dataset_definitions(document)
                changed = [
                    (after.get(key) or before[key])[0]
                    for key in before.keys() | after.keys()
                    if before.get(key) != after.get(key)
                ]
                if changed:
                    self.workspace.target_state.record_planned_dataset_touch(changed)
        return FuncToolResult(result=f"File edited successfully: {resolved.display}")

    @staticmethod
    def _dataset_definitions(document: Any) -> Dict[str, tuple[str, Dict[str, Any]]]:
        """Index dataset definitions for planned edit change tracking."""
        models = [document] if isinstance(document, dict) and "datasets" in document else None
        if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], dict):
            return {}
        return {
            str(dataset.get("name") or "").strip().casefold(): (str(dataset.get("name") or "").strip(), dataset)
            for dataset in models[0].get("datasets") or []
            if isinstance(dataset, dict) and str(dataset.get("name") or "").strip()
        }
