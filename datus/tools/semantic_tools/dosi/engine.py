# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Engine binding lifecycle: lazy import, in-memory connections, file reload."""

from __future__ import annotations

import copy
import fnmatch
import glob
import hashlib
import inspect
import json
import os
import re
import threading
import warnings
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional

import yaml

from datus.tools.db_impersonation import (
    check_impersonation_dialect,
    current_db_impersonation,
    impersonation_refusal,
    resolve_datasource_impersonation,
)
from datus.tools.semantic_tools.dosi.config import DosiConfig
from datus.tools.semantic_tools.dosi.dialects import normalize_dialect
from datus.tools.semantic_tools.dosi.model import (
    document_model_names,
    legacy_window_error,
    legacy_window_findings,
    load_document,
    load_document_source,
)
from datus.tools.semantic_tools.exceptions import NoSemanticModelFilesError, SemanticCoreException
from datus.utils.loggings import get_logger
from datus.utils.ossie_format import LEGACY_VERSION

logger = get_logger(__name__)

_INSTALL_HINT = "dosi-engine is missing; reinstall datus-agent from its lockfile"


# Per-metric fragments, not whole models. Datus excludes this directory from
# both of its own model walks.
_METRIC_FRAGMENT_DIR = "metrics"

_MODEL_SUFFIXES = ("*.yaml", "*.yml", "*.json")
PathAllowed = Callable[[Path], bool]
CatalogSignature = tuple[tuple[str, int, int, int, int, int], ...]


def _authorized_paths(paths: list[str], path_allowed: PathAllowed | None) -> list[str]:
    if path_allowed is None:
        return paths
    return [path for path in paths if path_allowed(Path(path).resolve())]


def _normalize_sqlite_source(source: str) -> str:
    """Resolve Datus SQLite URI spellings to the underlying file."""
    text = str(source).strip()
    if text.lower().startswith("sqlite:"):
        text = text[len("sqlite:") :]
        while text.startswith("//"):
            text = text[1:]
    return os.path.abspath(os.path.expanduser(text))


def _sqlite_source_mtime(sqlite_path: str) -> float:
    """Include SQLite WAL and SHM writes when checking connection freshness."""
    newest = os.path.getmtime(sqlite_path)
    for suffix in ("-wal", "-shm"):
        sidecar = sqlite_path + suffix
        if os.path.exists(sidecar):
            newest = max(newest, os.path.getmtime(sidecar))
    return newest


def resolve_model_files(config: DosiConfig) -> list[str]:
    """Resolve every model file available to a Dosi runtime configuration.

    ``semantic_model_path`` remains an explicit single-file pin. Directory
    configurations return every OSI model beneath the directory, in
    deterministic order, so the runtime can build a datasource-wide metric
    catalog over one native engine per file.

    The walk is recursive because Datus discovers authored models that way:
    both its authoring inventory and its YAML-to-knowledge-base sync use
    ``rglob``. Matching only the top level would leave a model that Datus
    accepts and indexes invisible to every query.

    ``metrics`` is skipped for the same reason those two skip it: it holds
    per-metric fragments rather than whole models, and loading a fragment as a
    document fails.
    """
    if config.semantic_model_path:
        return [config.semantic_model_path]
    models_dir = config.semantic_models_path
    if models_dir:
        candidates = sorted(
            path
            for ext in _MODEL_SUFFIXES
            for path in glob.glob(os.path.join(models_dir, "**", ext), recursive=True)
            if _METRIC_FRAGMENT_DIR not in os.path.relpath(path, models_dir).split(os.sep)
        )
        if candidates:
            return candidates
        raise NoSemanticModelFilesError(f"no OSI model file (*.yaml/*.yml/*.json) in {models_dir!r}")
    raise SemanticCoreException(
        "Dosi requires semantic_model_path (an OSI model file) or semantic_models_path (a directory containing one)"
    )


def has_model_files(config: DosiConfig, *, path_allowed: PathAllowed | None = None) -> bool:
    """Whether the configuration resolves to at least one plain OSI model file.

    False for a datasource without model files of its own: its only models
    are the ones Ossie mapping documents carry inline, so it must load the
    ontology directory, or it has no model at all.
    """
    try:
        return bool(_authorized_paths(resolve_model_files(config), path_allowed))
    except SemanticCoreException:
        return False


def resolve_model_file(config: DosiConfig) -> str:
    """The OSI model file to load: explicit semantic_model_path, else the sole
    model file in semantic_models_path (the Datus directory convention).

    Raises SemanticCoreException when nothing resolves, or when a directory
    holds several models (the engine loads exactly one).
    """
    candidates = resolve_model_files(config)
    if len(candidates) == 1:
        return candidates[0]
    models_dir = config.semantic_models_path
    if models_dir:
        raise SemanticCoreException(
            f"{len(candidates)} model files in {models_dir!r}; set semantic_model_path to select one"
        )
    raise AssertionError("multiple models cannot resolve from semantic_model_path")


def resolve_ontology_files(config: DosiConfig) -> list[str]:
    """Every file directly in ``config.ontology_dir``, in a stable order.

    The directory is project-wide (``subject/ontology/``) and flat: one
    ontology may span several datasources, so it is not grouped by one. A
    missing directory means there is no ontology, which is not an error here:
    only the ontology-aware agent turns that into one.
    """
    ontology_dir = config.ontology_dir
    if not ontology_dir or not os.path.isdir(ontology_dir):
        return []
    return sorted(
        path for ext in _MODEL_SUFFIXES for path in glob.glob(os.path.join(ontology_dir, ext)) if os.path.isfile(path)
    )


def _load_quietly(path: str) -> Optional[dict[str, Any]]:
    """A YAML/JSON document as a mapping, or None when it is not one."""
    try:
        document = load_document(path)
    except (OSError, TypeError, ValueError, yaml.YAMLError):
        return None
    return document


def document_kind(document: Optional[dict[str, Any]]) -> str:
    """``mapping``, ``ontology``, ``model`` or ``other``, by structure.

    The same rule the engine applies (apache/ossie#458): a mapping has all of
    ``concept_mappings``, ``ontology_ref`` and ``semantic_model_ref``; an
    ontology has an ``ontology:`` list; a model is flat (``name`` +
    ``datasets`` at the root). Never the file name.
    """
    if not isinstance(document, dict):
        return "other"
    if all(key in document for key in ("concept_mappings", "ontology_ref", "semantic_model_ref")):
        return "mapping"
    if isinstance(document.get("ontology"), list):
        return "ontology"
    if "name" in document and "datasets" in document:
        return "model"
    return "other"


def _ref(document: dict[str, Any], key: str) -> dict[str, Any]:
    ref = document.get(key)
    return ref if isinstance(ref, dict) else {}


@dataclass(frozen=True)
class OntologyBinding:
    """How one engine loads its ontology: through one Ossie mapping document.

    ``model_file`` is None when the mapping carries its semantic model inline,
    so the mapping alone is the engine's input. ``ontology_path`` is set only
    when the mapping names its ontology without ``iri`` or ``document``, and
    the planner found it by name. ``references`` are the local files the
    mapping reaches by relative ``iri``; the engine reads them itself, so they
    belong to its inputs.
    """

    model_file: Optional[str]
    ontology_path: Optional[str] = None
    mapping_path: Optional[str] = None
    references: tuple[str, ...] = ()


def _local_iri(base_file: str, ref: dict[str, Any]) -> Optional[str]:
    """The file a relative ``iri`` names, resolved against ``base_file``'s directory.

    An absolute path is not one: the binding would then depend on where the
    project lives, not on where the mapping sits beside the models.
    """
    iri = ref.get("iri")
    if not isinstance(iri, str) or not iri or "://" in iri or os.path.isabs(iri):
        return None
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(base_file)), iri))


def _is_within(path: str, directory: str) -> bool:
    directory = os.path.normpath(os.path.abspath(directory))
    try:
        return os.path.commonpath([path, directory]) == directory
    except ValueError:  # different drives on Windows
        return False


def _misdirected(target: str, models_dir: Optional[str]) -> bool:
    """Whether a model ``iri`` this datasource does not load points where no datasource would bind it.

    Datasources are the existing directories beside ``models_dir``. A target in
    another one is that datasource's to bind, and a file of ``models_dir`` this
    runtime leaves out (a pinned model's sibling) is skipped; a missing file of
    this datasource, or a target in no existing datasource's directory (a
    misspelled one included), is reported.
    """
    if not models_dir:
        return False
    models_dir = os.path.normpath(os.path.abspath(models_dir))
    if _is_within(target, models_dir):
        return not os.path.isfile(target)
    root = os.path.dirname(models_dir)
    if target == root or not _is_within(target, root):
        return True
    return not os.path.isdir(os.path.join(root, os.path.relpath(target, root).split(os.sep)[0]))


def plan_ontologies(
    model_files: list[str],
    ontology_files: list[str],
    models_dir: Optional[str] = None,
    *,
    path_allowed: PathAllowed | None = None,
) -> tuple[dict[str, OntologyBinding], list[str]]:
    """Bind this datasource's model files, and every self-contained mapping, to their ontologies.

    ``ontology_files`` is the project-wide ontology directory: ontologies and
    the mapping documents (apache/ossie#458) that tie each one to semantic
    models, possibly of several datasources. Returns ``(engine key ->
    binding, unpaired files)``. The key is the model file, or the mapping file
    for a mapping whose model is inline.

    - A mapping reaches its model by a relative ``semantic_model_ref.iri``.
      It belongs to this datasource when that file is one of
      ``model_files``; a target in another datasource's directory is that
      datasource's, and is skipped. A missing file under ``models_dir``, a
      target outside every datasource's directory, or a mapping without a
      local ``iri``, is reported.
    - A mapping carrying its model inline (``semantic_model_ref.document``)
      belongs to no datasource in particular: it is an engine of its own on
      whichever datasource loads the directory.
    - Its ontology is resolved by the engine (inline or ``iri``), else here
      by name among the ontology documents.
    - Anything ambiguous (two mappings onto one model, an ontology name
      nothing carries) is reported rather than guessed, and so is any file
      that is neither a mapping nor an ontology some mapping uses. File names
      never matter.
    """
    documents = {path: _load_quietly(path) for path in ontology_files}
    kinds = {path: document_kind(doc) for path, doc in documents.items()}
    ontologies_by_name: dict[str, list[str]] = {}
    for path, kind in kinds.items():
        if kind == "ontology":
            ontologies_by_name.setdefault(str(documents[path].get("name") or ""), []).append(path)
    models = {os.path.normpath(os.path.abspath(model)): model for model in model_files}

    bindings: dict[str, OntologyBinding] = {}
    unpaired: list[str] = []
    consumed: set[str] = set()
    claims: dict[str, list[str]] = {}
    for path in sorted(p for p, k in kinds.items() if k == "mapping"):
        document = documents[path]
        ontology_ref = _ref(document, "ontology_ref")
        model_ref = _ref(document, "semantic_model_ref")
        references = tuple(ref for ref in (_local_iri(path, ontology_ref), _local_iri(path, model_ref)) if ref)
        if path_allowed is not None and any(
            "iri" in ref and (local is None or not path_allowed(Path(local).resolve()))
            for ref in (ontology_ref, model_ref)
            for local in (_local_iri(path, ref),)
        ):
            continue
        # The engine follows the iri itself; the file it lands on is this
        # mapping's, not a stray one to report. Mappings of other datasources
        # consume their ontology too.
        consumed.update(references)
        ontology_path = None
        if "document" not in ontology_ref and "iri" not in ontology_ref:
            named = ontologies_by_name.get(str(ontology_ref.get("name") or ""), [])
            if len(named) == 1:
                ontology_path = named[0]
                consumed.add(os.path.normpath(os.path.abspath(ontology_path)))
        if "document" in model_ref:
            model_file = None
        else:
            target = _local_iri(path, model_ref)
            if target is None:
                unpaired.append(path)
                continue
            model_file = models.get(target)
            if model_file is None:
                if _misdirected(target, models_dir):
                    unpaired.append(path)
                continue
        if "document" not in ontology_ref and "iri" not in ontology_ref and ontology_path is None:
            unpaired.append(path)
            continue
        key = model_file or path
        claims.setdefault(key, []).append(path)
        bindings[key] = OntologyBinding(
            model_file=model_file, ontology_path=ontology_path, mapping_path=path, references=references
        )
    for key, mappings in claims.items():
        if len(mappings) > 1:
            # One engine loads one mapping document; never pick one silently.
            del bindings[key]
            unpaired.extend(mappings)

    unpaired.extend(
        p for p, k in kinds.items() if k != "mapping" and os.path.normpath(os.path.abspath(p)) not in consumed
    )
    return bindings, sorted(unpaired)


def _scan_model_candidates(directory: str, *, recursive: bool = False) -> list[str]:
    """Enumerate literal paths and surface filesystem errors that glob suppresses."""

    def on_error(error: OSError) -> None:
        if not (isinstance(error, FileNotFoundError) and error.filename == directory):
            raise error

    candidates = []
    for root, subdirs, files in os.walk(directory, onerror=on_error, followlinks=recursive):
        visible_files = [name for name in files if not name.startswith(".")]
        for pattern in _MODEL_SUFFIXES:
            candidates.extend(os.path.join(root, name) for name in fnmatch.filter(visible_files, pattern))
        if not recursive:
            break
        subdirs[:] = [name for name in subdirs if not name.startswith(".") and name != _METRIC_FRAGMENT_DIR]
    return candidates


def confirm_no_model_files(
    models_dir: Optional[str], ontology_dir: str, *, path_allowed: PathAllowed | None = None
) -> bool:
    """Allow metric listing to report an empty catalog after a discovery miss."""
    from datus.storage.semantic_model.artifact_file import semantic_bundle_read_lock

    if not models_dir:
        return False
    try:
        with semantic_bundle_read_lock(models_dir, ontology_dir):
            if _authorized_paths(_scan_model_candidates(models_dir, recursive=True), path_allowed):
                return False
            ontology_files = _authorized_paths(_scan_model_candidates(ontology_dir), path_allowed)
            if any(not os.path.isfile(path) for path in ontology_files):
                return False
            bindings, unpaired = plan_ontologies([], ontology_files, models_dir, path_allowed=path_allowed)
            return not bindings and not unpaired
    except OSError:
        return False


def datasource_has_ontology(models_dir: str, ontology_dir: str, *, path_allowed: PathAllowed | None = None) -> bool:
    """Check for a visible mapping to a datasource or inline model without compiling it."""
    from datus.storage.semantic_model.artifact_file import semantic_bundle_read_lock

    with semantic_bundle_read_lock(models_dir, ontology_dir):
        config = DosiConfig(semantic_models_path=models_dir, ontology_dir=ontology_dir)
        ontology_files = _authorized_paths(resolve_ontology_files(config), path_allowed)
        if not ontology_files:
            return False
        try:
            model_files = _authorized_paths(resolve_model_files(config), path_allowed)
        except NoSemanticModelFilesError:
            model_files = []
        bindings, _ = plan_ontologies(model_files, ontology_files, models_dir, path_allowed=path_allowed)
        return bool(bindings)


def binding_supports_ontology(binding: Any = None) -> bool:
    """Whether the installed binding answers ontology questions natively.

    Loading an ontology predates this; ``describe`` and ``paths`` on the
    engine are what the ontology agent needs, and arrive together.
    """
    try:
        engine_cls = getattr(binding or load_binding(), "Engine", None)
    except SemanticCoreException:
        return False
    return callable(getattr(engine_cls, "describe", None)) and callable(getattr(engine_cls, "paths", None))


def binding_supports_mapping_documents(binding: Any = None) -> bool:
    """Whether the installed binding loads Ossie mapping documents
    (apache/ossie#458): its ``Engine`` takes ``mapping_path``."""
    try:
        engine_cls = getattr(binding or load_binding(), "Engine", None)
    except SemanticCoreException:
        return False
    signature = getattr(engine_cls, "__text_signature__", None) or ""
    return "mapping_path" in signature


def load_binding() -> Any:
    """Import the mandatory dosi-engine binding with a repair hint."""
    try:
        import dosi_engine
    except ImportError as exc:  # pragma: no cover - exercised via fake absence
        raise SemanticCoreException(_INSTALL_HINT) from exc
    return dosi_engine


def datus_extension_version() -> str:
    """Return the DATUS extension version implemented by the active engine."""
    binding = load_binding()
    capabilities = getattr(binding, "DATUS_EXT", None)
    version = capabilities.get("version") if isinstance(capabilities, dict) else None
    if version is None or not str(version).strip():
        raise SemanticCoreException(
            "the installed dosi-engine does not expose DATUS_EXT.version; "
            "install a current dosi-engine build before authoring versioned "
            "DATUS extensions"
        )
    return str(version).strip()


def datus_authoring_contract() -> dict[str, Any]:
    """Return a defensive copy of the active engine's authoring contract."""

    contract = getattr(load_binding(), "DATUS_AUTHORING_CONTRACT", None)
    if not isinstance(contract, dict):
        raise SemanticCoreException(
            "the installed dosi-engine does not expose DATUS_AUTHORING_CONTRACT; install a current dosi-engine build"
        )

    contract_version = str(contract.get("extension_version") or "").strip()
    engine_version = datus_extension_version()
    if contract_version != engine_version:
        raise SemanticCoreException(
            "the installed dosi-engine exposes inconsistent DATUS authoring "
            f"metadata: contract version {contract_version!r}, engine version "
            f"{engine_version!r}"
        )
    contract_osi_version = str(contract.get("osi_spec_version") or "").strip()
    engine_osi_version = str(getattr(load_binding(), "SPEC_VERSION", "") or "").strip()
    if contract_osi_version != engine_osi_version:
        raise SemanticCoreException(
            "the installed dosi-engine exposes inconsistent OSI authoring "
            f"metadata: contract version {contract_osi_version!r}, engine version "
            f"{engine_osi_version!r}"
        )
    return copy.deepcopy(contract)


def datus_authoring_contract_digest() -> str:
    """Return the stable digest for the active engine's authoring contract."""

    digest = str(getattr(load_binding(), "DATUS_AUTHORING_CONTRACT_DIGEST", "") or "").strip()
    if not re.fullmatch(r"sha256:[0-9a-fA-F]{64}", digest):
        raise SemanticCoreException(
            "the installed dosi-engine does not expose a valid "
            "DATUS_AUTHORING_CONTRACT_DIGEST; install a current dosi-engine build"
        )
    return digest


def resolve_dosi_impersonation(config: DosiConfig):
    """Use the configured datasource, even when the engine profile has an alias."""
    return resolve_datasource_impersonation(
        config.db_config, config.datasource or config.connection or "", current_db_impersonation()
    )


def call_dosi(method, *args, identity, **kwargs):
    """Check the binding before calling any identity-sensitive native method."""
    if identity is not None:
        from inspect import signature

        try:
            supports_impersonation = "impersonation" in signature(method).parameters
        except (TypeError, ValueError):
            supports_impersonation = False
        if not supports_impersonation:
            raise impersonation_refusal("the installed Dosi runtime lacks impersonation support")
        kwargs["impersonation"] = {"mode": identity.mode, "target": identity.target}
    return method(*args, **kwargs)


class _ImpersonationEngine:
    """Enforce the request identity on native calls made through an engine handle."""

    _QUERY_METHODS = frozenset(
        {
            "compile",
            "compile_ossie",
            "compile_select",
            "execute",
            "execute_ossie",
            "select",
            "detail",
            "attribute",
            "attribute_metrics",
            "attribute_dimensions",
            "attribution",
            "decide",
            "check_decisions",
        }
    )

    def __init__(self, engine: Any, config: DosiConfig):
        self._engine = engine
        self._config = config

    def __getattr__(self, name: str) -> Any:
        method = getattr(self._engine, name)
        if name not in self._QUERY_METHODS:
            return method

        @wraps(method)
        def query(*args, **kwargs):
            identity = resolve_dosi_impersonation(self._config)
            if identity is None:
                raise impersonation_refusal("the current request has no authorized identity")
            return call_dosi(method, *args, identity=identity, **kwargs)

        return query


def all_metrics(engine: Any) -> list[dict[str, Any]]:
    """Internal routing and projection need even non-discoverable metrics."""
    try:
        return engine.metrics(include_hidden=True)
    except TypeError:
        # Only legacy signatures may fall back. An internal failure must
        # never publish a visible-only catalog for the whole revision.
        signature = inspect.signature(engine.metrics)
        try:
            signature.bind(include_hidden=True)
        except TypeError:
            return engine.metrics()
        raise


@dataclass(frozen=True)
class MetricInfo:
    datasets: tuple[str, ...]
    window: bool
    dependencies: tuple[str, ...]


@dataclass(frozen=True)
class MetricCatalog:
    model_names: tuple[str, ...]
    model_identity: tuple[str, str]
    ontology_signature: tuple[int, ...] | None
    metrics: Mapping[str, MetricInfo]


class _EngineRevision:
    """Pin model names and lazy routing metadata to the exact native engine."""

    def __init__(
        self,
        engine: Any,
        document: dict[str, Any],
        model_identity: tuple[str, str],
        ontology_signature: tuple[int, ...] | None,
    ):
        self.engine = engine
        self.model_names = tuple(document_model_names(document))
        self.model_identity = model_identity
        self.ontology_signature = ontology_signature
        self._catalog: MetricCatalog | None = None
        self._lock = threading.Lock()

    def catalog(self) -> MetricCatalog:
        # A failed read can be retried. Never cache policies, query results or
        # the request-specific impersonation wrapper on a shared handle.
        with self._lock:
            if self._catalog is None:
                index = {}
                for row in all_metrics(self.engine):
                    name = str(row.get("name") or "").strip()
                    if name:
                        dependencies = [row["derive_base"]] if row.get("derive_base") else []
                        dependencies.extend(member["metric"] for member in row.get("derive_members") or [])
                        index[name] = MetricInfo(
                            tuple(row.get("datasets") or ()), bool(row.get("window_family")), tuple(dependencies)
                        )
                self._catalog = MetricCatalog(
                    self.model_names, self.model_identity, self.ontology_signature, MappingProxyType(index)
                )
            return self._catalog


class EngineHandle:
    """One engine per model file, rebuilt when its file inputs change.

    Every access re-stats ``semantic_model_path`` (one os.stat, negligible
    next to the call it guards) so edits to the OSI YAML are picked up
    without restarting the process. A SQLite datasource adds the source file
    to the same signature: a schema change there must reopen the native
    storage connection (or rebuild the companion for an older engine).
    """

    def __init__(self, config: DosiConfig):
        self._config = config
        self._lock = threading.Lock()
        self._revision: _EngineRevision | None = None
        self._model_signature: Optional[tuple] = None
        self._load_error: Optional[SemanticCoreException] = None

    def _sqlite_source(self) -> Optional[str]:
        """The SQLite file backing this handle's db_config, if any."""
        db_config = self._config.db_config or {}
        if str(db_config.get("type") or "").strip().lower() != "sqlite":
            return None
        source = db_config.get("uri") or db_config.get("path")
        if not source:
            return None
        return _normalize_sqlite_source(str(source))

    def _ontology_signature(self) -> Optional[tuple[int, ...]]:
        """An edited ontology, mapping or file it references rebuilds the engine, like an edited model."""
        signature: list[int] = []
        for path in (self._config.ontology_path, self._config.mapping_path):
            if not path:
                continue
            try:
                stat = os.stat(path)
            except OSError as exc:
                raise SemanticCoreException(f"cannot read ontology {path!r}: {exc}") from exc
            signature += [stat.st_mtime_ns, stat.st_size, stat.st_dev, stat.st_ino, stat.st_ctime_ns]
        for path in self._config.mapping_references:
            # A referenced file may be missing (deleted, or not written yet);
            # the engine then fails to load, and its appearing rebuilds it.
            try:
                stat = os.stat(path)
            except OSError:
                signature += [-1, -1, -1, -1, -1]
            else:
                signature += [stat.st_mtime_ns, stat.st_size, stat.st_dev, stat.st_ino, stat.st_ctime_ns]
        return tuple(signature) or None

    @property
    def ontology_path(self) -> Optional[str]:
        """The ontology file a mapping names without iri, if any; the engine loads it beside the mapping."""
        return self._config.ontology_path

    @property
    def mapping_path(self) -> Optional[str]:
        """The Ossie mapping document this engine loads, if any."""
        return self._config.mapping_path

    @property
    def inputs(self) -> tuple[Optional[str], Optional[str], list[str]]:
        """The ontology-side files this engine was planned with; a change re-creates the handle."""
        return self._config.ontology_path, self._config.mapping_path, self._config.mapping_references

    @property
    def has_ontology(self) -> bool:
        """Whether this engine loads an ontology through a mapping document."""
        return bool(self._config.ontology_path or self._config.mapping_path)

    @property
    def ontology_source(self) -> Optional[str]:
        """The file an ontology error should name: the mapping, else the ontology."""
        return self._config.mapping_path or self._config.ontology_path

    def _sqlite_signature(self) -> Optional[float]:
        source = self._sqlite_source()
        if source is None:
            return None
        try:
            return _sqlite_source_mtime(source)
        except OSError:
            # Let _runtime_connections raise the actionable error.
            return None

    @property
    def profile_name(self) -> Optional[str]:
        """The connection profile to execute on, when one is configured.

        ``connection`` is an explicit profile selection. Otherwise the inline
        datasource name is used, falling back to ``default``.
        """
        config = self._config
        if config.connection:
            return config.connection
        if config.db_config:
            return config.datasource or "default"
        return None

    def model_file(self) -> str:
        """The resolved OSI model file path (raises if unresolvable)."""
        return resolve_model_file(self._config)

    def get(self) -> Any:
        return self._current()[0]

    def get_with_catalog(self) -> tuple[Any, MetricCatalog]:
        engine, revision = self._current()
        return engine, revision.catalog()

    def _current(self) -> tuple[Any, _EngineRevision]:
        from datus.storage.semantic_model.artifact_file import semantic_bundle_read_lock, semantic_model_load_lock

        config = self._config
        required = check_impersonation_dialect(
            config.db_config, config.datasource or config.connection or "", current_db_impersonation()
        )
        source = config.semantic_model_path or config.semantic_models_path
        directory = config.ontology_dir
        if not directory and config.mapping_path:
            directory = str(Path(config.mapping_path).parent)
        with semantic_bundle_read_lock(source, directory):
            model_file = resolve_model_file(config)
            with semantic_model_load_lock(model_file):
                revision = self._get_locked(model_file)
        engine = _ImpersonationEngine(revision.engine, config) if required else revision.engine
        return engine, revision

    def _get_locked(self, model_file: str) -> _EngineRevision:
        config = self._config

        def signature():
            try:
                stat = os.stat(model_file)
            except OSError as exc:
                raise SemanticCoreException(f"cannot read semantic model {model_file!r}: {exc}") from exc
            return (
                stat.st_mtime_ns,
                stat.st_size,
                stat.st_dev,
                stat.st_ino,
                stat.st_ctime_ns,
                self._sqlite_signature(),
                self._ontology_signature(),
            )

        with self._lock:
            for _ in range(3):
                before = signature()
                if before == self._model_signature:
                    if self._load_error is not None:
                        raise self._load_error
                    if self._revision is not None:
                        return self._revision
                revision, error = None, None
                try:
                    # Pin the same dependency stats that guard this engine build.
                    revision = self._build(config, model_file, ontology_signature=before[-1])
                except SemanticCoreException as exc:
                    error = exc
                if before != signature():
                    continue
                if error is not None:
                    # An I/O or internal failure can clear without a change to the inputs.
                    cause = error.__cause__
                    if isinstance(cause, OSError) or getattr(cause, "code", None) in {"io", "internal"}:
                        raise error
                self._revision, self._load_error, self._model_signature = revision, error, before
                if error is not None:
                    raise error
                return revision
            self._revision = None
            self._model_signature = None
            raise SemanticCoreException(f"model inputs changed repeatedly while loading {model_file!r}; retry")

    def _build(
        self, config: DosiConfig, model_file: str, *, ontology_signature: tuple[int, ...] | None
    ) -> _EngineRevision:
        binding = load_binding()
        try:
            ontology_kwargs: dict[str, Any] = {}
            if config.ontology_path:
                ontology_kwargs["ontology_path"] = config.ontology_path
            if config.mapping_path:
                ontology_kwargs["mapping_path"] = config.mapping_path
            # A mapping that carries its model inline is the engine's only
            # input; naming it as the model too would give the model twice.
            model_kwargs = {} if model_file == config.mapping_path else {"model_path": model_file}
            # Dosi now rewrites even flat 0.3 files with dialect entries when
            # opened by path. A read must not invalidate a pinned revision or
            # rollback snapshot. Keep path-based migration for historical
            # models and path resolution for ontology bundles.
            parse_error = None
            try:
                document, text = load_document_source(model_file)
                model_identity = (str(Path(model_file).resolve()), hashlib.sha256(text.encode("utf-8")).hexdigest())
            except OSError as exc:
                raise SemanticCoreException(f"cannot read semantic model {model_file!r}: {exc}") from exc
            except (TypeError, ValueError, yaml.YAMLError) as exc:
                # Let Dosi report malformed inputs as native ModelErrors so
                # reconciliation can remember the failed revision.
                parse_error = exc
            else:
                if document_kind(document) == "model" and document.get("version") != LEGACY_VERSION:
                    model_kwargs = {"model_text": text}
            # Ontology lowering reports constructs it keeps as text (``note:``)
            # as RuntimeWarnings, which reach a CLI user's terminal on every
            # load. The same notes are on ``Engine.warnings``; log them instead.
            with warnings.catch_warnings(record=True) as lowering_notes:
                warnings.simplefilter("always", RuntimeWarning)
                engine = binding.Engine(
                    connections=self._runtime_connections(config),
                    pool_size=config.pool_size,
                    **model_kwargs,
                    **ontology_kwargs,
                )
            for note in lowering_notes:
                logger.debug("Ontology %s: %s", self.ontology_source, note.message)
            if parse_error is not None:
                raise SemanticCoreException(
                    f"cannot read semantic model {model_file!r}: {parse_error}"
                ) from parse_error
            findings = legacy_window_findings(document)
            if findings:
                raise SemanticCoreException(legacy_window_error(findings))
            return _EngineRevision(engine, document, model_identity, ontology_signature)
        except TypeError as exc:
            if config.mapping_path and "mapping_path" in str(exc):
                raise SemanticCoreException(
                    f"{config.mapping_path!r} is an Ossie mapping document, and the installed "
                    "dosi-engine cannot load one; upgrade dosi-engine"
                ) from exc
            raise
        except binding.OsiError as exc:
            if self.has_ontology:
                raise SemanticCoreException(
                    f"Dosi failed to load model {model_file!r} with ontology {self.ontology_source!r}: "
                    f"[{getattr(exc, 'code', '')}] {exc}"
                ) from exc
            raise SemanticCoreException(f"Dosi failed to load model {model_file!r}: {exc}") from exc

    def _runtime_connections(self, config: DosiConfig) -> Optional[dict[str, dict[str, Any]]]:
        """Normalize ``db_config`` into the engine's in-memory mapping.

        The engine's connections vocabulary IS the agent.yml datasource
        vocabulary, so fields pass through verbatim. Datasource aliases
        are normalized where the native executor uses a narrower vocabulary;
        the `type` alias is normalized (the engine derives the dialect from it)
        and the entry is marked default so connection-less execution lands on
        it.
        """
        if not config.db_config:
            return None
        entry = dict(config.db_config or {})
        entry.pop("datasource_id", None)
        if not entry.get("impersonation_required"):
            entry.pop("impersonation_required", None)
        db_type = str(entry.get("type") or "").strip().lower()
        if db_type == "oracle":
            # datus-oracle calls the PDB/service target `service_name` and
            # accepts `database` as a compatibility alias. The native Dosi
            # executor uses the shared Connection.database field exclusively,
            # so preserve the Datus spelling and materialize its native alias.
            # Match datus-oracle precedence when both aliases are present:
            # the recommended service_name wins over database.
            service_name = entry.get("service_name")
            if service_name:
                entry["database"] = service_name
        if db_type == "sqlite":
            source = entry.get("uri") or entry.get("path")
            if not source:
                raise SemanticCoreException(
                    "SQLite datasource config has no `uri`/`path`; cannot "
                    "configure the engine's SQLite storage connector"
                )
            # `path` is a Datus compatibility alias; the native connections
            # vocabulary uses `uri`. URI spelling itself passes through so the
            # engine owns the file-path contract.
            entry["uri"] = source
            entry.pop("path", None)
        if db_type == "spark" and getattr(load_binding(), "POLICY_EXECUTION_HOST_VERSION", 0) >= 1:
            entry["server_type"] = "spark"
        dialect = normalize_dialect(entry.get("type"))
        if dialect:
            entry["type"] = dialect
        entry.setdefault("default", True)
        return {self.profile_name or "default": entry}


class EngineRegistry:
    """Directory-aware lifecycle for one native Dosi engine per model file."""

    def __init__(self, config: DosiConfig, *, path_allowed: PathAllowed | None = None):
        self._config = config
        self._path_allowed = path_allowed
        self._lock = threading.Lock()
        self._signature: CatalogSignature = ()
        self._handles: dict[str, EngineHandle] = {}
        self._keys: list[str] = []
        self._unpaired_ontologies: list[str] = []

    @staticmethod
    def _file_signature(path: str) -> Optional[tuple[str, int, int, int, int, int]]:
        try:
            stat = Path(path).stat()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise SemanticCoreException(f"cannot read semantic model {path!r}: {exc}") from exc
        return path, stat.st_mtime_ns, stat.st_size, stat.st_dev, stat.st_ino, stat.st_ctime_ns

    def _visible_inputs(
        self,
    ) -> tuple[list[str], list[str], CatalogSignature, tuple[dict[str, OntologyBinding], list[str]] | None]:
        config = self._config
        ontology_files = _authorized_paths(resolve_ontology_files(config), self._path_allowed)
        try:
            model_paths = _authorized_paths(resolve_model_files(config), self._path_allowed)
        except NoSemanticModelFilesError:
            model_paths = []
        entries = [(path, self._file_signature(path)) for path in model_paths]
        files = [path for path, entry in entries if entry is not None]
        plan = None
        signature_inputs = ontology_files
        if self._path_allowed is not None:
            plan = plan_ontologies(files, ontology_files, config.semantic_models_path, path_allowed=self._path_allowed)
            bindings, unpaired = plan
            signature_inputs = sorted(
                set(unpaired).union(
                    path
                    for binding in bindings.values()
                    for path in (binding.ontology_path, binding.mapping_path, *binding.references)
                    if path is not None
                )
            )
        signature = tuple(entry for _, entry in entries if entry is not None) + tuple(
            entry for path in signature_inputs if (entry := self._file_signature(path)) is not None
        )
        return files, ontology_files, signature, plan

    def catalog_signature(self) -> CatalogSignature:
        """Fingerprint the visible input files without opening native engines."""
        from datus.storage.semantic_model.artifact_file import semantic_bundle_read_lock

        source = self._config.semantic_model_path or self._config.semantic_models_path
        with semantic_bundle_read_lock(source, self._config.ontology_dir):
            return self._visible_inputs()[2]

    def snapshot(self) -> tuple[CatalogSignature, tuple[tuple[str, EngineHandle], ...]]:
        """Return a stable file signature and matching engine handles."""
        from datus.storage.semantic_model.artifact_file import semantic_bundle_read_lock

        source = self._config.semantic_model_path or self._config.semantic_models_path
        with semantic_bundle_read_lock(source, self._config.ontology_dir), self._lock:
            files, ontology_files, signature, plan = self._visible_inputs()
            if signature != self._signature:
                for path in files:
                    handle = shared_engine_handle(
                        self._config.model_copy(
                            update={
                                "semantic_model_path": path,
                                "ontology_path": None,
                                "mapping_path": None,
                                "mapping_references": [],
                            }
                        )
                    )
                    try:
                        handle.get()
                    except SemanticCoreException as exc:
                        logger.warning("Model %s requires repair: %s", path, exc)
                bindings, unpaired = (
                    plan
                    if plan is not None
                    else plan_ontologies(files, ontology_files, self._config.semantic_models_path)
                )
                self._unpaired_ontologies = unpaired
                # Model files first, in catalog order; then the engines whose
                # only input is a mapping document.
                keys = files + sorted(key for key, b in bindings.items() if b.model_file is None)
                previous = self._handles
                handles: dict[str, EngineHandle] = {}
                for key in keys:
                    bound = bindings.get(key)
                    update = {
                        "semantic_model_path": key,
                        "ontology_path": bound.ontology_path if bound else None,
                        "mapping_path": bound.mapping_path if bound else None,
                        "mapping_references": list(bound.references) if bound else [],
                    }
                    kept = previous.get(key)
                    if kept is not None and kept.inputs == (
                        update["ontology_path"],
                        update["mapping_path"],
                        update["mapping_references"],
                    ):
                        handles[key] = kept
                    else:
                        handles[key] = shared_engine_handle(self._config.model_copy(update=update))
                self._handles = handles
                self._keys = keys
                self._signature = signature
            if not self._keys:
                if self._config.semantic_model_path is None:
                    if self._path_allowed is not None or not has_model_files(self._config):
                        raise NoSemanticModelFilesError(
                            f"no OSI model file (*.yaml/*.yml/*.json) in {self._config.semantic_models_path!r}"
                        )
                raise SemanticCoreException("no readable OSI model file resolved for this datasource")
            return self._signature, tuple((key, self._handles[key]) for key in self._keys)

    def unpaired_ontologies(self) -> list[str]:
        """Ontology-directory files the last snapshot could not bind (see plan_ontologies)."""
        with self._lock:
            return list(self._unpaired_ontologies)


_SHARED_HANDLES: dict[str, EngineHandle] = {}
_SHARED_HANDLES_LOCK = threading.Lock()


def evict_shared_engine_handles(model_path: str | Path) -> int:
    """Drop every configuration of a model, releasing native objects outside the lock."""
    target = str(Path(model_path).resolve())
    with _SHARED_HANDLES_LOCK:
        keys = [key for key in _SHARED_HANDLES if json.loads(key).get("semantic_model_path") == target]
        removed = [_SHARED_HANDLES.pop(key) for key in keys]
    return len(removed)


def shared_engine_handle(config: DosiConfig) -> EngineHandle:
    """Reuse native engines across tools, discovery and standalone API requests."""
    # A shared handle can outlive its caller's working directory. Pin relative
    # paths without dereferencing symlinks used for model replacement.
    paths = {
        key: str(Path(path).absolute())
        for key in ("semantic_model_path", "ontology_dir", "ontology_path", "mapping_path")
        if (path := getattr(config, key)) and not Path(path).is_absolute()
    }
    if paths:
        config = config.model_copy(update=paths)
    values = config.model_dump(mode="json")
    if values.get("semantic_model_path"):
        values["semantic_model_path"] = str(Path(values["semantic_model_path"]).resolve())
        values["semantic_models_path"] = None
    key = json.dumps(values, sort_keys=True, default=str)
    with _SHARED_HANDLES_LOCK:
        handle = _SHARED_HANDLES.get(key)
        if handle is None:
            handle = EngineHandle(config)
            if len(_SHARED_HANDLES) >= 128:
                _SHARED_HANDLES.pop(next(iter(_SHARED_HANDLES)))
            _SHARED_HANDLES[key] = handle
        return handle
