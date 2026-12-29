# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Bring the Knowledge Base and subject tree back in line with semantic YAML.

The YAML under ``subject/semantic_models/<datasource>/`` is the source of truth;
metric and semantic-dataset rows, and the subject directories metrics hang
from, are projections of it. Anything that changes files outside the
validating save path — an IDE delete or rename, an agent's file tools, a shell
command — leaves those projections stale. ``reconcile_semantic_artifacts`` is
the one repair entry for all of them:

* every file named in ``paths`` (or found under a named directory) is
  re-projected through ``sync_osi_to_db``;
* rows whose ``yaml_path`` no longer exists are dropped, whichever level was
  deleted — a model file, a datasource directory, ``semantic_models`` or
  ``subject`` itself;
* subject directories emptied by either step are removed, walking up until an
  ancestor still holds something. Directories that were already empty are
  left alone: an empty directory created in the Explorer is real structure.
"""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from time import sleep
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Set

from datus.utils.loggings import get_logger

if TYPE_CHECKING:
    from datus.configuration.agent_config import AgentConfig

logger = get_logger(__name__)


@dataclass
class SemanticReconcileResult:
    synced_files: List[str] = field(default_factory=list)
    pruned_files: List[str] = field(default_factory=list)
    removed_subject_paths: List[List[str]] = field(default_factory=list)
    failures: Dict[str, str] = field(default_factory=dict)


def _file_signature(path: Path) -> tuple[int, ...] | None:
    # Reads can advance atime. Only compare identity and write metadata.
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def is_transient_storage_error(error: Exception) -> bool:
    """Retry connection loss, timeouts, serialization conflicts and deadlocks."""
    seen = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for cause in (current, getattr(current, "orig", None)):
            code = str(getattr(cause, "sqlstate", None) or getattr(cause, "pgcode", None) or "")
            if (
                isinstance(cause, (TimeoutError, ConnectionError))
                or code.startswith("08")
                or code in {"40001", "40P01"}
            ):
                return True
        current = current.__cause__
    return False


class _DatasourceStores:
    """The unscoped stores one datasource's projections live in.

    Unscoped on purpose: a row whose file is gone is garbage for every
    sub-agent, and a directory is only empty when no one's entries remain.
    """

    def __init__(self, agent_config: "AgentConfig", datasource_id: str):
        from datus.storage.metric.store import MetricRAG
        from datus.storage.reference_sql.store import ReferenceSqlRAG
        from datus.storage.registry import get_subject_tree_store
        from datus.storage.semantic_dataset.store import SemanticDatasetRAG

        self.agent_config = agent_config
        self.metric_rag = MetricRAG(agent_config, datasource_id=datasource_id)
        self.dataset_rag = SemanticDatasetRAG(agent_config, datasource_id=datasource_id)
        self.reference_sql_rag = ReferenceSqlRAG(agent_config, datasource_id=datasource_id)
        self.tree = get_subject_tree_store(project=agent_config.project_name, datasource_id=datasource_id)

    def metric_node_ids(self, yaml_path: str) -> Set[int]:
        from datus.storage.subject_tree.store import SUBJECT_ID_COLUMN_NAME

        return {
            row[SUBJECT_ID_COLUMN_NAME]
            for row in self.metric_rag.list_artifact_rows(yaml_path)
            if row.get(SUBJECT_ID_COLUMN_NAME) is not None
        }

    def prune_missing(
        self, keep: Set[str], under: Path, failures: Optional[Dict[str, str]] = None
    ) -> tuple[List[str], Set[int]]:
        """Drop rows of artifacts no longer on disk; return them and the nodes they left.

        Only rows whose ``yaml_path`` lies under ``under`` are candidates. A row
        recorded under another root (a relocated mount, a relative legacy path)
        would otherwise read as deleted and take the whole project with it.
        """
        root = under.expanduser().resolve(strict=False)
        pruned: Set[str] = set()
        node_ids: Set[int] = set()
        for rag in (self.dataset_rag, self.metric_rag):
            for yaml_path in rag.list_artifact_paths():
                normalized = Path(_normalized(yaml_path))
                if not Path(yaml_path).is_absolute() or not _is_relative_to(normalized, root):
                    continue
                if str(normalized) in keep or Path(yaml_path).exists():
                    continue
                try:
                    if rag is self.metric_rag:
                        node_ids |= self.metric_node_ids(yaml_path)
                    rag.delete_artifact_rows(yaml_path)
                except Exception as exc:  # noqa: BLE001 - one artifact must not block the rest
                    logger.exception(f"Failed to prune rows for deleted semantic model '{yaml_path}'")
                    if failures is not None:
                        failures[yaml_path] = str(exc)
                    continue
                pruned.add(yaml_path)
        return sorted(pruned), node_ids

    def projection_matches(self, yaml_path: str) -> bool:
        """Check metric names, declared metadata and dataset presence before recording a baseline.

        Cheap enough to run on every file of a first reconcile; catches metrics
        added or removed behind the save path, not an expression edited in place.
        """
        declared = _declared_objects(yaml_path)
        if declared is None:
            return True  # Unreadable: a sync would only fail the same way.
        metrics, declares_datasets = declared
        projected = set()
        for row in self.metric_rag.list_artifact_rows(yaml_path):
            name = str(row.get("name") or "").strip()
            if not name:
                continue
            if name not in metrics:
                return False
            hidden, expected_context_json = metrics[name]
            if bool(row.get("is_hidden")) != hidden:
                return False
            if str(row.get("ai_context_json") or "") != expected_context_json:
                return False
            projected.add(name)
        if projected != metrics.keys():
            return False
        return not declares_datasets or bool(self.dataset_rag.list_artifact_rows(yaml_path))

    def remove_emptied_nodes(self, node_ids: Iterable[int]) -> List[List[str]]:
        removed: List[List[str]] = []
        for node_id in node_ids:
            current: Optional[int] = node_id
            while current is not None:
                node = self.tree.get_node(current)
                if not node or not self._is_empty(current):
                    break
                path = self.tree.get_full_path(current)
                parent_id = node.get("parent_id")
                self.tree.delete_node(current, cascade=False)
                removed.append(path)
                current = parent_id
        return removed

    def _is_empty(self, node_id: int) -> bool:
        if self.tree.get_children(node_id):
            return False
        # Node ids are per datasource, so the entry lookups must be too.
        metrics = self.metric_rag.storage.list_entries(
            node_id, limit=1, extra_conditions=self.metric_rag._sub_agent_conditions()
        )
        if metrics:
            return False
        return not self.reference_sql_rag.reference_sql_storage.list_entries(
            node_id, limit=1, extra_conditions=self.reference_sql_rag._sub_agent_conditions()
        )


def prune_deleted_semantic_artifact(agent_config: "AgentConfig", datasource: str, yaml_path: str) -> None:
    """Remove exactly one missing model's projections, compensating before subject cleanup."""
    from datus.storage.semantic_model.subject_cleanup import finish_cleanup, remember_cleanup
    from datus.storage.semantic_model.sync_state import (
        forget_digests,
        load_compile_failures,
        state_key,
        update_compile_failures,
    )
    from datus.storage.subject_tree.store import SUBJECT_ID_COLUMN_NAME

    root = Path(agent_config.project_root).resolve() / "subject/semantic_models" / datasource
    target = Path(yaml_path)
    normalized = _normalized(yaml_path)
    if (
        not datasource
        or Path(datasource).name != datasource
        or datasource == ".."
        or not target.is_absolute()
        or not Path(normalized).is_relative_to(root)
        or target.suffix.lower() not in {".yaml", ".yml"}
        or target.is_symlink()
        or target.exists()
    ):
        raise ValueError("Expected an absent absolute model YAML path in the requested datasource.")
    config = _config_for(agent_config, datasource)
    stores = _DatasourceStores(config, datasource)

    def snapshots(rag) -> dict[str, list[dict]]:
        return {
            stored: rag.list_artifact_rows(stored)
            for stored in rag.list_artifact_paths()
            if Path(stored).is_absolute() and _normalized(stored) == normalized
        }

    datasets = snapshots(stores.dataset_rag)
    metrics = snapshots(stores.metric_rag)

    def populate_subject_paths(rows: list[dict]) -> set[int]:
        nodes = {row[SUBJECT_ID_COLUMN_NAME] for row in rows if row.get(SUBJECT_ID_COLUMN_NAME) is not None}
        paths = stores.tree.get_full_paths(nodes)
        for row in rows:
            path = paths.get(row.get(SUBJECT_ID_COLUMN_NAME))
            if (
                not isinstance(path, list)
                or not path
                or not all(isinstance(part, str) and part.strip() for part in path)
            ):
                raise RuntimeError("Cannot restore metric without a complete subject_path.")
            row["subject_path"] = path
        return nodes

    old_nodes = populate_subject_paths([row for rows in metrics.values() for row in rows])
    matched = [yaml_path, *datasets, *metrics]
    forget_digests(config, datasource, matched)
    cleanup_nodes = remember_cleanup(config, datasource, yaml_path, old_nodes)
    projections = (("dataset", stores.dataset_rag, datasets), ("metric", stores.metric_rag, metrics))
    try:
        for _, rag, snapshot in projections:
            for stored in snapshot:
                rag.delete_artifact_rows(stored)
    except Exception as error:
        failures = []
        for kind, rag, snapshot in projections:
            for stored, rows in snapshot.items():
                try:
                    rag.restore_artifact_rows(stored, copy.deepcopy(rows))
                except Exception as exc:
                    failures.append(f"{kind} restore failed: {exc}")

        # Embedding stores can swallow individual upsert errors. Check both stores independently.
        def identities(rows: list[dict]) -> Counter:
            return Counter(
                (row.get("id"), row.get("name"), row.get("semantic_model_name"), tuple(row.get("subject_path") or ()))
                for row in rows
            )

        for kind, rag, snapshot in projections:
            for stored, expected in snapshot.items():
                try:
                    actual = rag.list_artifact_rows(stored)
                    if kind == "metric":
                        populate_subject_paths(actual)
                    if identities(actual) != identities(expected):
                        failures.append(f"{kind} identities or subject paths differ after restore")
                except Exception as exc:
                    failures.append(f"{kind} verification failed: {exc}")
        if failures:
            raise RuntimeError(
                f"KB deletion failed ({error}). Incomplete restoration: " + "; ".join(failures)
            ) from error
        raise

    # Row deletion is committed. Cleanup is retryable and must not cause a YAML-only rollback.
    try:
        finish_cleanup(config, datasource, yaml_path, cleanup_nodes)
    except Exception:
        logger.warning("Subject cleanup remains pending for %s", yaml_path, exc_info=True)
    try:
        previous = load_compile_failures(config, datasource)
        keys = {state_key(path) for path in matched}
        update_compile_failures(config, datasource, previous, {k: v for k, v in previous.items() if k not in keys})
    except Exception:
        logger.warning("Could not clear compile failures for %s", yaml_path, exc_info=True)


def reconcile_semantic_artifacts(
    agent_config: "AgentConfig",
    paths: Iterable[str] = (),
) -> SemanticReconcileResult:
    """Re-project changed semantic YAML and drop what deleted files projected.

    Args:
        agent_config: The project's config; each datasource is reconciled on a
            copy switched to it, so the shared config is never mutated.
        paths: Project-relative or absolute paths that were created, modified
            or renamed to. Deleted paths need not be listed — anything whose
            file is gone is pruned regardless. Paths outside
            ``subject/semantic_models`` are ignored unless they contain it.
    """
    from datus.agent.node.semantic_authoring import osi_semantic_models_root

    result = SemanticReconcileResult()
    root = osi_semantic_models_root(agent_config)
    datasources = list(getattr(getattr(agent_config, "services", None), "datasources", {}) or {})
    if root is None or not datasources:
        return result
    root = root.expanduser().resolve(strict=False)

    files_by_datasource = _files_to_sync(agent_config, root, paths, datasources, result)
    for datasource in datasources:
        try:
            _reconcile_datasource(
                _config_for(agent_config, datasource),
                datasource,
                root,
                files_by_datasource.get(datasource, []),
                result,
            )
        except Exception as exc:  # noqa: BLE001 - one datasource must not block the rest
            logger.exception(f"Failed to reconcile semantic artifacts for datasource '{datasource}'")
            result.failures[datasource] = str(exc)
    return result


def _reconcile_datasource(
    agent_config: "AgentConfig",
    datasource: str,
    root: Path,
    explicit: List[Path],
    result: SemanticReconcileResult,
) -> None:
    import dosi_engine

    from datus.storage.semantic_model.artifact_file import semantic_artifact_lock
    from datus.storage.semantic_model.semantic_model_init import reject_non_dosi_semantic_yaml, semantic_yaml_files
    from datus.storage.semantic_model.sync_state import (
        file_digest,
        forget_digests,
        load_compile_failures,
        load_digests,
        record_digests,
        state_key,
        update_compile_failures,
    )
    from datus.tools.func_tool.generation_tools import GenerationTools
    from datus.tools.semantic_tools.dosi.files import file_engine
    from datus.tools.semantic_tools.exceptions import SemanticCoreException

    stores = _DatasourceStores(agent_config, datasource)
    on_disk = [path.resolve(strict=False) for path in semantic_yaml_files(root / datasource)]
    # A failed compile must not create a writer lock on every watcher event.
    # Named requests retry immediately. Never mark failed bytes as projected.
    previous = load_compile_failures(agent_config, datasource)
    failures: dict[str, dict[str, str]] = {}
    digests = load_digests(agent_config, datasource)
    changed: list[Path] = []
    for path in on_disk:
        key = state_key(path)
        cached = previous.get(key)
        digest = file_digest(path) if cached else None
        if (
            digest
            and path not in explicit
            and cached
            and cached.get("digest") == digest
            and cached.get("engine") == dosi_engine.__version__
            and "error" in cached
        ):
            failures[key] = cached
            continue
        try:
            before = _file_signature(path)
            file_engine(path, agent_config)
            # Native loading may have migrated the file. Compare the resulting bytes.
            if digests is not None:
                needs_sync = digests.get(key) != file_digest(path)
            else:
                needs_sync = not stores.projection_matches(key)
            if needs_sync:
                changed.append(path)
        except OSError as exc:
            result.failures[key] = str(exc)
        except SemanticCoreException as exc:
            cause = exc.__cause__
            digest = file_digest(path)
            if (
                isinstance(cause, dosi_engine.ModelError)
                and cause.code not in {"io", "internal"}
                and digest
                and before is not None
                and _file_signature(path) == before
            ):
                failures[key] = {"digest": digest, "engine": dosi_engine.__version__, "error": str(cause)[:2048]}
            else:
                result.failures[key] = str(exc)
    update_compile_failures(agent_config, datasource, previous, failures)
    result.failures.update({key: item["error"] for key, item in failures.items()})
    touched_nodes: Set[int] = set()
    failed = set(result.failures)
    tools: Optional[GenerationTools] = None
    for path in sorted(set(explicit) | set(changed)):
        yaml_path = str(path)
        if yaml_path in failed:
            continue
        rejection = reject_non_dosi_semantic_yaml(yaml_path, agent_config)
        if rejection:
            result.failures[yaml_path] = rejection
            failed.add(yaml_path)
            continue
        # Every open browser reconciles on the same fs:changed; holding the
        # file's lock and re-checking its digest folds them into one sync.
        for delay in (0, 0.25, 1.0):
            if delay:
                sleep(delay)
            with semantic_artifact_lock(path):
                latest = load_digests(agent_config, datasource)
                if latest is not None and latest.get(state_key(path)) == file_digest(path):
                    sync = None
                    break
                try:
                    touched_nodes |= stores.metric_node_ids(yaml_path)
                    tools = tools or GenerationTools(agent_config=agent_config)
                    sync = tools.sync_osi_to_db(yaml_path, include_semantic_objects=True, include_metrics=True)
                except Exception as exc:
                    logger.exception(f"Failed to sync semantic YAML file '{yaml_path}'")
                    sync = {"success": False, "error": str(exc), "retryable": is_transient_storage_error(exc)}
            if not sync.get("retryable"):
                break
        if sync is None:
            continue
        if sync.get("success"):
            result.synced_files.append(yaml_path)
        else:
            result.failures[yaml_path] = str(sync.get("error") or "Unknown error")
            failed.add(yaml_path)

    if digests is None:
        # Re-projecting every file of every project at once on upgrade is what
        # the baseline avoids; the mismatching ones were synced above.
        baseline = {str(path): file_digest(path) for path in on_disk if str(path) not in failed}
        record_digests(agent_config, datasource, {path: digest for path, digest in baseline.items() if digest})

    pruned, pruned_nodes = stores.prune_missing(keep=set(), under=root, failures=result.failures)
    result.pruned_files.extend(pruned)
    touched_nodes |= pruned_nodes
    present = {state_key(path) for path in on_disk}
    forget_digests(
        agent_config,
        datasource,
        [path for path in (digests or {}) if path not in present] + pruned,
    )
    result.removed_subject_paths.extend(stores.remove_emptied_nodes(touched_nodes))


def _files_to_sync(
    agent_config: "AgentConfig",
    root: Path,
    paths: Iterable[str],
    datasources: List[str],
    result: SemanticReconcileResult,
) -> Dict[str, List[Path]]:
    from datus.storage.semantic_model.semantic_model_init import semantic_yaml_files

    project_root = Path(str(agent_config.project_root)).expanduser().resolve(strict=False)
    found: Dict[str, Set[Path]] = {}
    for raw in paths:
        target = Path(str(raw)).expanduser()
        target = (target if target.is_absolute() else project_root / target).resolve(strict=False)
        if not target.exists():
            continue
        if _is_relative_to(root, target):
            # An ancestor of the root (``subject`` renamed into place, say).
            scopes = [root / datasource for datasource in datasources]
        elif _is_relative_to(target, root) and target != root:
            scopes = [target]
        else:
            continue
        for scope in scopes:
            if not scope.exists():
                continue
            datasource = scope.relative_to(root).parts[0]
            if datasource not in datasources:
                result.failures[str(scope)] = f"{datasource!r} is not a datasource of this project"
                continue
            for file in semantic_yaml_files(scope):
                # A file directly under the root belongs to no datasource.
                if len(file.relative_to(root).parts) > 1:
                    found.setdefault(datasource, set()).add(file.resolve(strict=False))
    return {datasource: sorted(files) for datasource, files in found.items()}


def _declared_objects(yaml_path: str) -> Optional[tuple[Dict[str, tuple[bool, str]], bool]]:
    """Return (hidden, expected_context_json) by metric name and dataset presence, or None if unreadable."""
    import yaml

    from datus.tools.func_tool.generation_tools import GenerationTools

    try:
        from datus.tools.semantic_tools.dosi.files import file_engine

        file_engine(yaml_path, allow_invalid=True)
        doc = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    models = [doc] if isinstance(doc, dict) and "datasets" in doc else None
    if not isinstance(models, list):
        return None
    metrics = {}
    datasets = False
    for model in models:
        if not isinstance(model, dict):
            continue
        datasets = datasets or bool(model.get("datasets"))
        for metric in model.get("metrics") or []:
            if isinstance(metric, dict) and str(metric.get("name") or "").strip():
                hidden = (metric.get("extended_metadata") or {}).get("hidden") is True
                expected_context_json = GenerationTools._json_dumps(metric.get("ai_context"))
                metrics[str(metric["name"]).strip()] = (hidden, expected_context_json)
    return metrics, datasets


def _config_for(agent_config: "AgentConfig", datasource: str) -> "AgentConfig":
    if getattr(agent_config, "current_datasource", "") == datasource:
        return agent_config
    clone = copy.copy(agent_config)
    clone.current_datasource = datasource
    return clone


def _normalized(path: str) -> str:
    return str(Path(path).resolve(strict=False))


def _is_relative_to(path: Path, other: Path) -> bool:
    try:
        path.relative_to(other)
    except ValueError:
        return False
    return True
