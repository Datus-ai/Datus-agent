# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
"""Object-level semantic editing through a shared authoring workspace."""

import copy
import re
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal

import yaml
from pydantic import ConfigDict
from typing_extensions import NotRequired, Required, TypedDict

from datus.storage.metric.store import normalize_metric_name
from datus.storage.semantic_model.artifact_file import atomic_write_text, semantic_artifact_lock
from datus.tools.func_tool.base import FuncToolResult, load_tool_json, tool_schema, trans_to_function_tool
from datus.tools.func_tool.fs_path_policy import PathZone
from datus.tools.registry.contracts import tool_contract
from datus.tools.semantic_tools.dosi.authoring import (
    materialize_derived_metric_expressions,
    validate_derived_metric_dialects,
)
from datus.tools.semantic_tools.dosi.model import (
    datus_payload,
    iter_metrics,
    load_document_source,
    validate_declarations,
)
from datus.tools.semantic_tools.exceptions import SemanticCoreException
from datus.tools.semantic_tools.metric_identity import (
    ensure_metric_uid,
    validate_metric_uids,
)
from datus.utils.ossie_format import (
    CURRENT_VERSION,
    EXTENSIONS,
    load_osi_yaml,
    upgrade_dataset,
    upgrade_document,
    upgrade_extensions,
)

if TYPE_CHECKING:
    from datus.tools.func_tool.semantic_model_workspace import SemanticModelWorkspace


class OsiDialectExpressionInput(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid")

    dialect: str
    expression: str


class OsiExpressionInput(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid")

    # Ossie SQL, the same on every warehouse: what a new expression is written in.
    sql: NotRequired[str]
    # A construct of one warehouse Ossie SQL cannot write, keyed by its dialect.
    nonportable_dialects: NotRequired[list[OsiDialectExpressionInput]]
    # The 0.2 name of the same list, kept by an expression that already has it.
    dialects: NotRequired[list[OsiDialectExpressionInput]]


class OsiDimensionInput(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid")

    is_time: NotRequired[bool | None]


class OsiExtensionInput(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid")

    vendor_name: str
    data: dict[str, Any]


class _OsiNamedInput(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid")

    name: Required[str]
    description: NotRequired[str | None]
    ai_context: NotRequired[str | dict[str, Any] | None]
    nonportable_extensions: NotRequired[list[OsiExtensionInput]]


class OsiFieldMetadata(TypedDict, total=False):
    __pydantic_config__ = ConfigDict(extra="forbid")

    default_aggregation: Literal[
        "sum", "avg", "min", "max", "count", "count_distinct", "median", "stddev", "variance", "none"
    ]
    default_time_granularity: Literal["day", "week", "month", "quarter", "year", "auto"]
    hidden: bool
    group_labels: list[str]


class OsiMetricMetadata(TypedDict, total=False):
    __pydantic_config__ = ConfigDict(extra="forbid")

    desired_direction: Literal["higher_is_better", "lower_is_better", "neutral"]
    hidden: bool
    group_labels: list[str]


class OsiFieldInput(_OsiNamedInput):
    display_name: NotRequired[str]
    extended_metadata: NotRequired[OsiFieldMetadata]
    expression: Required[OsiExpressionInput]
    dimension: NotRequired[OsiDimensionInput | None]
    datatype: NotRequired[str | None]
    label: NotRequired[str | None]


class OsiDatasetInput(_OsiNamedInput):
    source: Required[str]
    fields: NotRequired[list[OsiFieldInput]]
    primary_key: NotRequired[list[str]]
    unique_keys: NotRequired[list[list[str]]]
    metrics: NotRequired[list[dict[str, Any]]]


class OsiMetricInput(_OsiNamedInput):
    display_name: NotRequired[str]
    extended_metadata: NotRequired[OsiMetricMetadata]
    expression: NotRequired[OsiExpressionInput | None]
    datatype: NotRequired[str | None]


class SemanticModelEditingTools:
    """Mutate datasets and metrics on the authoring node's selected OSI model."""

    permission_category = "semantic_tools"

    def __init__(self, workspace: "SemanticModelWorkspace"):
        """Share path policy, target revisions and mutation tracking with raw file edits."""
        self.workspace = workspace

    def set_tool_context(self, context: Any) -> None:
        """Bind execution context shared with the file operations in this request."""
        self.workspace.set_tool_context(context)

    @classmethod
    def all_tools_name(cls) -> List[str]:
        """Return the object mutations supplied by this provider."""
        return [
            method.__name__
            for method in (
                cls.upsert_osi_datasets,
                cls.delete_osi_datasets,
                cls.upsert_osi_metrics,
                cls.delete_osi_metrics,
                cls.delete_osi_semantic_model,
            )
        ]

    def available_tools(self):
        """Convert only semantic object mutations, without exposing file operations."""
        return [trans_to_function_tool(getattr(self, name)) for name in self.all_tools_name()]

    @tool_contract(access="write", direct_call=False)
    def delete_osi_semantic_model(self, path: str) -> FuncToolResult:
        """Delete one existing flat OSI model YAML in the active datasource.

        Inline models in mappings cannot be deleted. References or an incomplete ontology/mapping
        inventory block deletion. On success, call submit_semantic_delivery without validate_semantic.

        Args:
            path: Exact project-relative or absolute model YAML path.
        """
        workspace = self.workspace
        state = workspace.target_state
        if (
            state is None
            or not workspace.delete_precondition
            or not workspace.delete_admission
            or not workspace.notify_deletion
        ):
            return FuncToolResult(success=0, error="Whole-model deletion requires full built-in semantic_modeling.")
        try:
            workspace.delete_precondition()
            resolved = workspace.resolve_path(path)
            if error := workspace.reject_write_policy(resolved, select_target=False):
                return error
            if resolved.zone != PathZone.INTERNAL:
                raise ValueError("Only internal project models can be deleted.")
            target = resolved.resolved
            if workspace.path_allowed is not None and not workspace.path_allowed(target):
                raise ValueError("Semantic model is outside scoped_context.project_files")
            raw = workspace.resolve_path(".").resolved / Path(path.strip()).expanduser()
            if raw.is_symlink() or target.is_symlink() or not target.is_file():
                raise ValueError("Deletion requires a regular, non-symlink model file.")
            root = Path(workspace.agent_config.project_root).resolve()
            if target.is_relative_to(root / "subject/ontology") and target.suffix.lower() in {".yml", ".yaml", ".json"}:
                doc, _ = load_document_source(target)
                if self._is_inline_model(doc):
                    return self._inline_delete_error()
            datasource = workspace.agent_config.current_datasource
            if not datasource or Path(datasource).name != datasource or datasource == "..":
                raise ValueError("A valid active datasource is required.")
            directory = root / "subject/semantic_models" / datasource
            if (
                not target.is_relative_to(directory)
                or "metrics" in target.relative_to(directory).parts
                or target.suffix.lower() not in {".yml", ".yaml"}
            ):
                raise ValueError("Deletion requires a YAML model in the active datasource directory.")
            if state.selected:
                state.require_selected_revision(target)
            with workspace.delete_admission(), workspace.identity_mutation_lock(target):
                return self._delete_model(target, resolved.display)
        except (OSError, ValueError, TypeError, RuntimeError, yaml.YAMLError) as exc:
            return FuncToolResult(success=0, error=str(exc))

    @staticmethod
    def _is_inline_model(doc: dict) -> bool:
        ref = doc.get("semantic_model_ref")
        return isinstance(ref, dict) and isinstance(ref.get("document"), dict)

    @staticmethod
    def _inline_delete_error() -> FuncToolResult:
        return FuncToolResult(
            success=0,
            error="Cannot delete a semantic model inline in an Ossie mapping.",
            result={"code": "semantic_model_inline_in_mapping", "deleted": False},
        )

    def _delete_model(self, target: Path, display: str) -> FuncToolResult:
        from datus.agent.node.semantic_authoring import find_semantic_model_references

        workspace = self.workspace
        state = workspace.target_state
        if target.is_symlink() or target.resolve() != target or not target.is_file():
            raise ValueError("The model changed before deletion.")
        inspected = target.read_bytes()
        try:
            doc = load_osi_yaml(inspected)
        except (UnicodeError, yaml.YAMLError):
            doc = None
        doc = doc if isinstance(doc, dict) else {}
        if "semantic_model" in doc:
            try:
                upgrade_document(doc)
            except ValueError:
                # A malformed legacy wrapper can still identify the model being deleted.
                pass
        if self._is_inline_model(doc):
            return self._inline_delete_error()
        if doc.keys() & {"semantic_model_ref", "ontology_ref", "concept_mappings", "ontology"}:
            raise ValueError("Cannot delete an ontology or mapping as a semantic model.")
        name = doc.get("name")
        if not name and isinstance(doc.get("semantic_model"), dict):
            name = doc["semantic_model"].get("name")
        name = name.strip() if isinstance(name, str) else ""
        declared = [full_name for full_name, _, _ in iter_metrics(doc)]
        check = find_semantic_model_references(
            workspace.agent_config, target, name, path_allowed=workspace.path_allowed
        )
        if check.blocked:
            reasons = ["Cannot delete the model."]
            if check.referencing_documents:
                reasons.append(f"Referenced by {', '.join(check.referencing_documents)}.")
            if check.unreadable_documents:
                reasons.append(
                    f"Unreadable or invalid ontology/mapping documents include {', '.join(check.unreadable_documents)}."
                )
            if check.out_of_scope:
                reasons.append("Ontology inventory includes documents outside the allowed scope.")
            return FuncToolResult(
                success=0,
                error=" ".join(reasons),
                result={
                    "code": "semantic_model_referenced_by_ontology",
                    "deleted": False,
                    "semantic_model_file": display,
                    "referencing_documents": check.referencing_documents,
                    "unreadable_documents": check.unreadable_documents,
                },
            )
        if target.is_symlink() or target.resolve() != target:
            raise ValueError("The model path changed during deletion.")
        with semantic_artifact_lock(target, load_before_lock=False):
            workspace.delete_precondition()
            if (
                target.is_symlink()
                or target.resolve() != target
                or not target.is_file()
                or target.read_bytes() != inspected
            ):
                raise ValueError("The model changed during deletion. Start a fresh turn.")
            if error := workspace.check_write_target(target):
                return error
            state.record_artifact_snapshot(target, inspected, mode=stat.S_IMODE(target.stat().st_mode))
            if name and not state.selected.get("semantic_model_name"):
                # Finalization rechecks references using the selected identity after unlink.
                state.selected["semantic_model_name"] = name
            workspace.delete_precondition()
            target.unlink()
            workspace.notify_deletion(target)
        return FuncToolResult(
            result={
                "message": "Deleted the semantic model. Submit the delivery to finalize.",
                "semantic_model_file": display,
                "semantic_model_name": name,
                "deleted": True,
                "deleted_metrics": declared,
            }
        )

    @tool_schema(strict_mode=False)
    @tool_contract(access="write", direct_call=False)
    def upsert_osi_datasets(
        self, path: str, datasets_json: list[OsiDatasetInput], create_model_name: str = ""
    ) -> FuncToolResult:
        """Create or update datasets in the specified OSI semantic-model file.

        Pass datasets_json as a non-empty array of complete OSI dataset objects,
        with all fields to retain. By default,
        ``source`` is a qualified physical table or view; this does not require
        a primary or unique key. Follow the authoring skill's source-selection
        rules for a specific native capability gap or an explicit user request
        for a query-backed source. Such datasets provide a complete SELECT in
        ``source``; the DATUS query-source extension is added automatically.
        Supply create_model_name to initialize a new file with the first batch.
        An exact unwritten target already reserved by a plan can use its planned name.
        Existing datasets are replaced by ``name`` and new datasets are appended.
        Relationships, metrics, and model metadata are preserved.

        Args:
            path: Exact project path of the OSI semantic-model YAML file.
            datasets_json: Non-empty array of complete OSI dataset objects.
            create_model_name: Exact name for a new model. May be repeated when resuming its interrupted creation.
        """
        resolved = self.workspace.resolve_path(path)
        target_path = resolved.resolved
        create_name = create_model_name.strip()
        state = self.workspace.target_state
        if (
            not create_name
            and state is not None
            and state.planned is not None
            and not state.artifact_sha256
            and state.selected_path == str(target_path)
        ):
            create_name = state.planned["semantic_model_name"]
        policy_error = self.workspace.reject_write_policy(resolved, create_name)
        if policy_error is not None:
            return policy_error

        try:
            incoming_datasets = (
                load_tool_json(datasets_json) if isinstance(datasets_json, str) else copy.deepcopy(datasets_json)
            )
        except (TypeError, ValueError) as exc:
            return FuncToolResult(success=0, error=f"datasets_json is not a valid JSON-encoded array string: {exc}")
        if not isinstance(incoming_datasets, list) or not incoming_datasets:
            return FuncToolResult(success=0, error="datasets_json must be a non-empty JSON array")

        incoming_by_name: Dict[str, Dict[str, Any]] = {}
        for index, dataset in enumerate(incoming_datasets):
            if not isinstance(dataset, dict):
                return FuncToolResult(success=0, error=f"datasets_json[{index}] must be a JSON object")
            dataset = dict(dataset)
            try:
                upgrade_dataset(dataset)
            except ValueError as exc:
                return FuncToolResult(success=0, error=str(exc))
            source = str(dataset.get("source") or "").lstrip().lower()
            if re.match(r"^(?:select|with)\s", source):
                dataset[EXTENSIONS] = self.workspace.query_source_extensions(dataset.get(EXTENSIONS))
            name = str(dataset.get("name") or "").strip()
            if not name:
                return FuncToolResult(success=0, error=f"datasets_json[{index}].name is required")
            if name in incoming_by_name:
                return FuncToolResult(success=0, error=f"datasets_json contains duplicate dataset name: {name}")
            incoming_by_name[name] = dataset

        with (
            self.workspace.identity_mutation_lock(target_path) as directory,
            semantic_artifact_lock(target_path, load_before_lock=False),
        ):
            guard_error = self.workspace.check_write_target(target_path, create_name)
            if guard_error is not None:
                return guard_error
            creating = not target_path.exists()
            original_content = b""
            if creating:
                if not create_name:
                    return FuncToolResult(
                        success=0,
                        error=f"OSI semantic model file not found: {resolved.display}. "
                        "Supply create_model_name to initialize a new file.",
                    )
                document = {
                    "version": CURRENT_VERSION,
                    "name": create_name,
                    "datasets": [],
                    "relationships": [],
                    "metrics": [],
                }
            else:
                if create_name and not (state is not None and state.is_resumed_creation(target_path, create_name)):
                    return FuncToolResult(success=0, error=f"Target already exists: {resolved.display}")
                if not target_path.is_file():
                    return FuncToolResult(
                        success=0,
                        error=f"OSI semantic model path is not a file: {resolved.display}",
                    )
                try:
                    original_content = target_path.read_bytes()
                    document = load_osi_yaml(original_content.decode("utf-8"))
                except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
                    return FuncToolResult(success=0, error=f"Cannot load OSI semantic model {resolved.display}: {exc}")

            try:
                upgrade_document(document)
            except ValueError as exc:
                return FuncToolResult(success=0, error=str(exc))
            if not isinstance(document, dict):
                return FuncToolResult(success=0, error="OSI semantic model root must be a YAML object")
            models = [document] if "datasets" in document else None
            if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], dict):
                return FuncToolResult(success=0, error="OSI document must contain one root model with datasets")

            model = models[0]
            existing_datasets = model["datasets"] if "datasets" in model else []
            if not isinstance(existing_datasets, list) or any(
                not isinstance(dataset, dict) for dataset in existing_datasets
            ):
                return FuncToolResult(success=0, error="datasets must be a list of dataset objects")

            previous = copy.deepcopy(model)
            dataset_indexes = {
                str(dataset.get("name") or "").strip(): index
                for index, dataset in enumerate(existing_datasets)
                if str(dataset.get("name") or "").strip()
            }
            created: List[str] = []
            updated: List[str] = []
            unchanged: List[str] = []
            for name, dataset in incoming_by_name.items():
                prior_metrics = (
                    existing_datasets[dataset_indexes[name]].get("metrics", []) if name in dataset_indexes else []
                )
                if dataset.get("metrics", prior_metrics) != prior_metrics:
                    return FuncToolResult(
                        success=0, error="Use upsert_osi_metrics with dataset to change dataset metrics."
                    )
                if name in dataset_indexes:
                    index = dataset_indexes[name]
                    # Dataset-scoped metrics are opaque to the dataset authoring tool.
                    if "metrics" in existing_datasets[index]:
                        dataset["metrics"] = existing_datasets[index]["metrics"]
                    else:
                        dataset.pop("metrics", None)
                    if existing_datasets[index] == dataset:
                        unchanged.append(name)
                    else:
                        existing_datasets[index] = dataset
                        updated.append(name)
                else:
                    dataset_indexes[name] = len(existing_datasets)
                    existing_datasets.append(dataset)
                    created.append(name)

            try:
                validate_declarations(model, previous)
                validate_metric_uids(model)
            except ValueError as exc:
                return FuncToolResult(success=0, error=str(exc))
            if created or updated:
                model["datasets"] = existing_datasets
                validation_error = self.workspace.validate_document(document)
                if not validation_error and creating:
                    validation_error = self.workspace.validate_identities(directory, target_path, document)
                if validation_error:
                    return FuncToolResult(
                        success=0,
                        error=f"Invalid OSI dataset update: {validation_error}\nNo datasets were written.",
                        result={"written": False, "semantic_model_file": resolved.display},
                    )
                serialized = yaml.safe_dump(document, allow_unicode=True, sort_keys=False)
                try:
                    if self.workspace.target_state is not None:
                        self.workspace.target_state.record_artifact_snapshot(
                            target_path,
                            original_content,
                            existed=not creating,
                        )
                    atomic_write_text(target_path, serialized)
                except OSError as exc:
                    return FuncToolResult(success=0, error=f"Cannot update {resolved.display}: {exc}")
                self.workspace.notify_mutation(target_path)
                serialized_content = serialized.encode("utf-8")
            else:
                serialized_content = original_content
            if self.workspace.target_state is not None and self.workspace.target_state.bound is not None:
                self.workspace.target_state.record_dataset_touch(
                    target_path,
                    serialized_content,
                    list(incoming_by_name),
                )
            elif self.workspace.target_state is not None and self.workspace.target_state.planned is not None:
                self.workspace.target_state.record_planned_dataset_touch([*created, *updated])

        return FuncToolResult(
            result={
                "message": f"Upserted {len(incoming_by_name)} OSI dataset(s)",
                "semantic_model_file": resolved.display,
                "created": created,
                "updated": updated,
                "unchanged": unchanged,
            }
        )

    @tool_contract(access="write", direct_call=False)
    def delete_osi_datasets(self, path: str, dataset_names: List[str]) -> FuncToolResult:
        """Delete explicitly named datasets from the specified OSI semantic model.

        Only ``datasets`` is changed. Relationships, metrics,
        and model metadata are preserved. Resolve live references first: the
        complete candidate must validate before deletion is written. Missing
        names are successful no-ops, allowing retries to republish the final
        YAML and clean stale Knowledge Base rows.

        Args:
            path: Exact project path of the OSI semantic-model YAML file.
            dataset_names: Dataset business names to remove.
        """
        resolved = self.workspace.resolve_path(path)
        policy_error = self.workspace.reject_write_policy(resolved)
        if policy_error is not None:
            return policy_error
        target_path = resolved.resolved

        if not isinstance(dataset_names, list):
            return FuncToolResult(success=0, error="dataset_names must be a JSON array of dataset names")
        requested: List[str] = []
        requested_keys: set[str] = set()
        for value in dataset_names:
            name = str(value or "").strip()
            key = name.casefold()
            if name and key not in requested_keys:
                requested.append(name)
                requested_keys.add(key)
        if not requested:
            return FuncToolResult(success=0, error="dataset_names must contain at least one non-empty name")

        with semantic_artifact_lock(target_path, load_before_lock=False):
            guard_error = self.workspace.check_write_target(target_path)
            if guard_error is not None:
                return guard_error
            if not target_path.exists() or not target_path.is_file():
                return FuncToolResult(
                    success=0,
                    error=f"OSI semantic model file not found: {resolved.display}",
                    result={"code": "semantic_model_required", "semantic_model_file": resolved.display},
                )
            try:
                original_content = target_path.read_bytes()
                document = load_osi_yaml(original_content.decode("utf-8"))
            except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
                return FuncToolResult(success=0, error=f"Cannot load OSI semantic model {resolved.display}: {exc}")

            try:
                upgrade_document(document)
            except ValueError as exc:
                return FuncToolResult(success=0, error=str(exc))
            if not isinstance(document, dict):
                return FuncToolResult(success=0, error="OSI semantic model root must be a YAML object")
            models = [document] if "datasets" in document else None
            if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], dict):
                return FuncToolResult(success=0, error="OSI document must contain one root model with datasets")

            model = models[0]
            existing_datasets = model["datasets"] if "datasets" in model else []
            if not isinstance(existing_datasets, list) or any(
                not isinstance(dataset, dict) for dataset in existing_datasets
            ):
                return FuncToolResult(success=0, error="datasets must be a list of dataset objects")

            deleted = [
                str(dataset.get("name") or "").strip()
                for dataset in existing_datasets
                if str(dataset.get("name") or "").strip().casefold() in requested_keys
            ]
            deleted_keys = {name.casefold() for name in deleted}
            remaining_datasets = [
                dataset
                for dataset in existing_datasets
                if str(dataset.get("name") or "").strip().casefold() not in requested_keys
            ]
            already_absent = [name for name in requested if name.casefold() not in deleted_keys]

            removed_metrics = [
                name
                for name, _, _ in iter_metrics(
                    {"datasets": [d for d in existing_datasets if d not in remaining_datasets]}
                )
            ]
            if deleted:
                model["datasets"] = remaining_datasets
                validation_error = self.workspace.validate_document(document)
                if validation_error:
                    return FuncToolResult(
                        success=0,
                        error=f"Invalid OSI dataset deletion: {validation_error}\nNo datasets were deleted.",
                        result={"written": False, "semantic_model_file": resolved.display},
                    )
                serialized = yaml.safe_dump(document, allow_unicode=True, sort_keys=False)
                try:
                    if self.workspace.target_state is not None:
                        self.workspace.target_state.record_artifact_snapshot(target_path, original_content)
                    atomic_write_text(target_path, serialized)
                except OSError as exc:
                    return FuncToolResult(success=0, error=f"Cannot update {resolved.display}: {exc}")
                serialized_content = serialized.encode("utf-8")
            else:
                serialized_content = original_content

            # A byte-preserving retry must still invalidate publication
            # evidence so stale semantic rows can be reconciled from the YAML.
            self.workspace.notify_mutation(target_path)
            if self.workspace.target_state is not None and self.workspace.target_state.bound is not None:
                self.workspace.target_state.record_dataset_touch(target_path, serialized_content, requested)
            if removed_metrics and self.workspace.target_state is not None:
                self.workspace.target_state.record_metric_touch(target_path, serialized_content, removed_metrics)

        return FuncToolResult(
            result={
                "message": f"Processed deletion of {len(requested)} OSI dataset(s)",
                "semantic_model_file": resolved.display,
                "requested": requested,
                "deleted": deleted,
                "already_absent": already_absent,
                "remaining": [
                    str(dataset.get("name") or "").strip()
                    for dataset in remaining_datasets
                    if str(dataset.get("name") or "").strip()
                ],
            }
        )

    @tool_schema(strict_mode=False)
    @tool_contract(access="write", direct_call=False)
    def upsert_osi_metrics(self, path: str, metrics_json: list[OsiMetricInput], dataset: str = "") -> FuncToolResult:
        """Create or update metrics in an existing OSI semantic-model file.

        Pass metrics_json as a non-empty array of complete OSI metric objects,
        with all fields to retain. Existing metrics are
        replaced by ``name`` and new metrics are appended. Identical metrics
        leave the file bytes unchanged but still enter this request's exact
        publish scope. The tool only owns the ``metrics`` collection, so
        datasets, fields, relationships, and model metadata remain unchanged.
        Metric UIDs are assigned by the host and preserved on updates.
        Omit ``expression`` (or pass null) to generate it for a flattenable
        ``filter`` or ``compose`` derive. Base metrics, windows, and derives
        that depend on window or LOD semantics need explicit SQL. An explicit
        expression must match the derive. Include dependencies first or in
        the same batch. When an upstream edit makes a downstream expression
        stale, include that metric in the batch and omit its expression if
        it can be materialized. A rejected batch writes none of its members.
        The result lists generated names in ``materialized_metrics``.

        Args:
            path: Existing OSI semantic-model YAML file under the project workspace.
            metrics_json: Non-empty array of complete OSI metric objects with short names.
            dataset: Existing dataset for local metrics with explicit expressions. Omit for model metrics.
        """
        dataset = dataset.strip()
        resolved = self.workspace.resolve_path(path)
        policy_error = self.workspace.reject_write_policy(resolved)
        if policy_error is not None:
            return policy_error

        try:
            incoming_metrics = (
                load_tool_json(metrics_json) if isinstance(metrics_json, str) else copy.deepcopy(metrics_json)
            )
        except (TypeError, ValueError) as exc:
            return FuncToolResult(success=0, error=f"metrics_json is not a valid JSON-encoded array string: {exc}")
        if not isinstance(incoming_metrics, list) or not incoming_metrics:
            return FuncToolResult(success=0, error="metrics_json must be a non-empty JSON array")

        incoming_by_name: Dict[str, Dict[str, Any]] = {}
        for index, metric in enumerate(incoming_metrics):
            if not isinstance(metric, dict):
                return FuncToolResult(success=0, error=f"metrics_json[{index}] must be a JSON object")
            name = str(metric.get("name") or "").strip()
            if not name:
                return FuncToolResult(success=0, error=f"metrics_json[{index}].name is required")
            if "." in name:
                return FuncToolResult(
                    success=0, error="Pass a short metric name without dots and supply dataset separately."
                )
            if name in incoming_by_name:
                return FuncToolResult(success=0, error=f"metrics_json contains duplicate metric name: {name}")
            try:
                upgrade_extensions(metric)
            except ValueError as exc:
                return FuncToolResult(success=0, error=str(exc))
            incoming_by_name[name] = metric

        target_path = resolved.resolved
        if self.workspace.target_state is None:
            return FuncToolResult(
                success=0,
                error="An authoring session is required to upsert OSI metrics.",
                result={"code": "semantic_model_required"},
            )
        # Native file loading can migrate the bound bytes before the revision
        # guard. Validate this transaction's candidate in memory instead.
        with (
            self.workspace.identity_mutation_lock(target_path) as directory,
            semantic_artifact_lock(target_path, load_before_lock=False),
        ):
            if self.workspace.target_state is not None:
                if error := self.workspace.check_write_target(target_path):
                    return error
                try:
                    self.workspace.require_metric_revision(target_path)
                except ValueError as exc:
                    return FuncToolResult(
                        success=0,
                        error=str(exc),
                        result={"code": "semantic_model_target_invalid"},
                    )
            if not target_path.exists() or not target_path.is_file():
                return FuncToolResult(
                    success=0,
                    error=(
                        "The selected semantic model needs datasets before metrics can be authored. "
                        "Add or repair the datasets with upsert_osi_datasets before authoring metrics."
                    ),
                    result={"code": "semantic_model_required", "semantic_model_file": resolved.display},
                )

            try:
                original_content = target_path.read_bytes()
                document = load_osi_yaml(original_content.decode("utf-8"))
            except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
                return FuncToolResult(success=0, error=f"Cannot load OSI semantic model {resolved.display}: {exc}")

            try:
                upgrade_document(document)
            except ValueError as exc:
                return FuncToolResult(success=0, error=str(exc))
            if not isinstance(document, dict):
                return FuncToolResult(success=0, error="OSI semantic model root must be a YAML object")
            models = [document] if "datasets" in document else None
            if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], dict):
                return FuncToolResult(success=0, error="OSI document must contain one root model with datasets")

            model = models[0]
            previous_model = copy.deepcopy(model)
            owner = model
            if dataset:
                datasets = model.get("datasets")
                if not isinstance(datasets, list):
                    return FuncToolResult(success=0, error="datasets must be a list of dataset objects")
                matches = [d for d in datasets if isinstance(d, dict) and d.get("name") == dataset]
                if len(matches) != 1:
                    return FuncToolResult(success=0, error=f"Expected exactly one existing dataset named {dataset!r}.")
                owner = matches[0]
            existing_metrics = owner.get("metrics", [])
            if not isinstance(existing_metrics, list) or any(
                not isinstance(metric, dict) for metric in existing_metrics
            ):
                return FuncToolResult(success=0, error="metrics must be a list of metric objects")

            metric_indexes: Dict[str, int] = {}
            for index, metric in enumerate(existing_metrics):
                name = str(metric.get("name") or "").strip()
                if name:
                    metric_indexes[name] = index

            candidate_metrics = existing_metrics.copy()
            materialized_metrics: list[str] = []
            try:
                for name, metric in incoming_by_name.items():
                    index = metric_indexes.get(name)
                    previous = existing_metrics[index] if index is not None else {}
                    ensure_metric_uid(metric, previous)
                    if metric.get("expression") is None and "derive" in datus_payload(metric):
                        metric.pop("expression", None)
                        materialized_metrics.append(name)
                    if index is None:
                        candidate_metrics.append(metric)
                    else:
                        candidate_metrics[index] = metric
                owner["metrics"] = candidate_metrics
                validate_declarations(model, previous_model)
                validate_metric_uids(model)
            except ValueError as exc:
                return FuncToolResult(success=0, error=f"Invalid OSI metric identity: {exc}")

            if materialized_metrics:
                try:
                    expressions = materialize_derived_metric_expressions(document, materialized_metrics)
                except (SemanticCoreException, yaml.YAMLError, ValueError) as exc:
                    return FuncToolResult(
                        success=0,
                        error=f"Invalid OSI metric update: {exc}\nNo metrics were written.",
                        result={"written": False, "semantic_model_file": resolved.display},
                    )
                for name in materialized_metrics:
                    incoming_by_name[name]["expression"] = expressions[name]

            created: List[str] = []
            updated: List[str] = []
            unchanged: List[str] = []
            for name, metric in incoming_by_name.items():
                index = metric_indexes.get(name)
                if dataset:
                    name = f"{dataset}.{name}"
                if index is None:
                    created.append(name)
                elif existing_metrics[index] == metric:
                    unchanged.append(name)
                else:
                    updated.append(name)

            if created or updated:
                validation_error = self.workspace.validate_document(document)
                if not validation_error:
                    validation_error = validate_derived_metric_dialects(document)
                if not validation_error:
                    validation_error = self.workspace.validate_identities(directory, target_path, document)
                if validation_error:
                    return FuncToolResult(
                        success=0,
                        error=(
                            f"Invalid OSI metric update: {validation_error}\n"
                            "No metrics were written. Repair the batch before referencing new members."
                        ),
                        result={"written": False, "semantic_model_file": resolved.display},
                    )

                serialized = yaml.safe_dump(document, allow_unicode=True, sort_keys=False)
                try:
                    if self.workspace.target_state is not None:
                        self.workspace.target_state.record_artifact_snapshot(target_path, original_content)
                    atomic_write_text(target_path, serialized)
                except OSError as exc:
                    return FuncToolResult(success=0, error=f"Cannot update {resolved.display}: {exc}")
                self.workspace.notify_mutation(target_path)
                serialized_content = serialized.encode("utf-8")
            else:
                serialized_content = original_content
            if self.workspace.target_state is not None:
                self.workspace.target_state.record_metric_touch(
                    target_path,
                    serialized_content,
                    [f"{dataset}.{name}" if dataset else name for name in incoming_by_name],
                )

        return FuncToolResult(
            result={
                "message": f"Upserted {len(incoming_by_name)} OSI metric(s)",
                "semantic_model_file": resolved.display,
                "created": created,
                "updated": updated,
                "unchanged": unchanged,
                "materialized_metrics": materialized_metrics,
            }
        )

    @tool_contract(access="write", direct_call=False)
    def delete_osi_metrics(self, path: str, metric_names: List[str]) -> FuncToolResult:
        """Delete named metrics from the specified OSI semantic-model file.

        Missing names are treated as already absent so interrupted or repeated
        cleanup can still be published to the Knowledge Base. This tool does
        not cascade to other metrics. Resolve live references first; the complete
        candidate must validate before deletion is written.

        Args:
            path: Existing OSI semantic-model YAML file under the project workspace.
            metric_names: Full names to remove, including the dataset prefix for local metrics.
        """
        resolved = self.workspace.resolve_path(path)
        policy_error = self.workspace.reject_write_policy(resolved)
        if policy_error is not None:
            return policy_error

        if not isinstance(metric_names, list):
            return FuncToolResult(success=0, error="metric_names must be a non-empty list of metric names")
        requested: List[str] = []
        requested_keys: set[str] = set()
        for value in metric_names:
            name = str(value or "").strip()
            normalized_name = normalize_metric_name(name)
            if normalized_name and normalized_name not in requested_keys:
                requested.append(name)
                requested_keys.add(normalized_name)
        if not requested:
            return FuncToolResult(success=0, error="metric_names must contain at least one non-empty metric name")

        target_path = resolved.resolved
        if self.workspace.target_state is None:
            return FuncToolResult(
                success=0,
                error="An authoring session is required to delete OSI metrics.",
                result={"code": "semantic_model_required"},
            )

        with semantic_artifact_lock(target_path, load_before_lock=False):
            if error := self.workspace.check_write_target(target_path):
                return error
            try:
                self.workspace.require_metric_revision(target_path)
            except ValueError as exc:
                return FuncToolResult(
                    success=0,
                    error=str(exc),
                    result={"code": "semantic_model_target_invalid"},
                )
            if not target_path.exists() or not target_path.is_file():
                return FuncToolResult(
                    success=0,
                    error=(
                        "The selected semantic model must exist before metrics can be deleted. "
                        "Supply the exact path of an existing model."
                    ),
                    result={"code": "semantic_model_required", "semantic_model_file": resolved.display},
                )

            try:
                original_content = target_path.read_bytes()
                document = load_osi_yaml(original_content.decode("utf-8"))
            except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
                return FuncToolResult(success=0, error=f"Cannot load OSI semantic model {resolved.display}: {exc}")

            try:
                upgrade_document(document)
            except ValueError as exc:
                return FuncToolResult(success=0, error=str(exc))
            if not isinstance(document, dict):
                return FuncToolResult(success=0, error="OSI semantic model root must be a YAML object")
            models = [document] if "datasets" in document else None
            if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], dict):
                return FuncToolResult(success=0, error="OSI document must contain one root model with datasets")

            model = models[0]
            requested_set = {normalize_metric_name(name) for name in requested}
            deleted = []
            for name, metric, owner in list(iter_metrics(model)):
                if normalize_metric_name(name) in requested_set:
                    owner.remove(metric)
                    deleted.append(name)
            deleted_names = {normalize_metric_name(name): name for name in deleted}
            already_absent = [name for name in requested if normalize_metric_name(name) not in deleted_names]
            if deleted:
                validation_error = self.workspace.validate_document(document)
                if validation_error:
                    return FuncToolResult(
                        success=0,
                        error=f"Invalid OSI metric deletion: {validation_error}\nNo metrics were deleted.",
                        result={"written": False, "semantic_model_file": resolved.display},
                    )
                serialized = yaml.safe_dump(document, allow_unicode=True, sort_keys=False)
                try:
                    self.workspace.target_state.record_artifact_snapshot(target_path, original_content)
                    atomic_write_text(target_path, serialized)
                except OSError as exc:
                    return FuncToolResult(success=0, error=f"Cannot update {resolved.display}: {exc}")
                serialized_content = serialized.encode("utf-8")
            else:
                serialized_content = original_content

            # Even a byte-preserving retry invalidates old publication evidence:
            # the requested names may still exist as stale rows in the KB.
            self.workspace.notify_mutation(target_path)
            touched = [deleted_names.get(normalize_metric_name(name), name) for name in requested]
            self.workspace.target_state.record_metric_touch(target_path, serialized_content, touched)

        return FuncToolResult(
            result={
                "message": f"Processed deletion of {len(requested)} OSI metric(s)",
                "semantic_model_file": resolved.display,
                "requested": requested,
                "deleted": deleted,
                "already_absent": already_absent,
                "remaining": [name for name, _, _ in iter_metrics(model)],
            }
        )
