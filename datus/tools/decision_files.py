# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Project decision files, shared between authoring tools and IDE previews."""

import hashlib
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TYPE_CHECKING, Any

import dosi_engine
from dosi_engine.errors import OsiError
from filelock import FileLock

from datus.schemas.artifact_manifest import ARTIFACT_SLUG_RE
from datus.schemas.decision import DecisionManifest, DecisionModel, Evaluation, Preview
from datus.schemas.decision import model_path as validate_model_path
from datus.storage.semantic_model.artifact_file import atomic_write_bytes
from datus.tools.func_tool._visual_artifact_helpers import utc_now_iso
from datus.tools.func_tool.semantic_tools import SemanticTools
from datus.tools.policy_runtime import PolicyRuntime
from datus.tools.semantic_tools.dosi.dialects import normalize_dialect
from datus.tools.semantic_tools.dosi.engine import EngineHandle
from datus.tools.semantic_tools.exceptions import SemanticCoreException
from datus.utils.artifact_datasource import artifact_identity

if TYPE_CHECKING:
    from datus.agent.node.configurable_scope import ConfigurableScope
    from datus.configuration.agent_config import AgentConfig

SLUG = ARTIFACT_SLUG_RE
FILES = ("manifest.json", "definition.decision", "labels.json")


# Keep only successful, unscoped IDE plans. Never retain model files, connections or sample data.
_preview_plans = {}
_plan_lock = Lock()
_MAX_PLANS = 32
_MAX_SAFE_INTEGER = 2**53 - 1
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LOCALE_TAG = re.compile(r"[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*")
_TABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*){0,3}")
_LOGICAL_KEY_TYPES = {
    "String": "string",
    "Integer": "integer",
    "Decimal": "number",
    "Float": "number",
    "Boolean": "boolean",
}
_COLUMN_KEY_TYPES = {
    **dict.fromkeys(
        ("char", "character", "character varying", "varchar", "nchar", "nvarchar", "text", "string"), "string"
    ),
    **dict.fromkeys(("smallint", "integer", "bigint", "tinyint", "int", "int2", "int4", "int8"), "integer"),
    **dict.fromkeys(
        ("decimal", "numeric", "float", "double", "double precision", "real", "float4", "float8"), "number"
    ),
    "bool": "boolean",
    "boolean": "boolean",
}


class DecisionConflict(ValueError):
    pass


class EngineUnavailable(ValueError):
    pass


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n"


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def safe_path(root: Path, relative: str | Path) -> Path:
    path = root / relative
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError("Invalid project file path.")
    return path


def _text(value: str, limit: int) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"Expected text between 1 and {limit} characters.")
    return value.strip()


def _validate_labels(default_locale: str, labels_by_locale: dict[str, dict[str, str]]) -> None:
    if (
        not isinstance(default_locale, str)
        or not isinstance(labels_by_locale, dict)
        or default_locale not in labels_by_locale
        or not all(
            isinstance(locale, str)
            and len(locale) <= 40
            and _LOCALE_TAG.fullmatch(locale)
            and isinstance(labels, dict)
            and all(isinstance(key, str) and isinstance(value, str) and value.strip() for key, value in labels.items())
            for locale, labels in labels_by_locale.items()
        )
    ):
        raise ValueError("Invalid decision labels. Expected a label map for each locale, including the default.")


@contextmanager
def _engine_files(code: str, model: bytes) -> Iterator[tuple[Path, Path]]:
    lines = re.sub(r"#[^\n]*", "", code)
    if not re.match(r"\s*(?:ontology\s+[A-Za-z_]\w*\s+)?decision\b", lines) or re.search(r"(?m)^\s*use\b", lines):
        raise ValueError("Provide one self-contained static decision.")
    if not all(hasattr(dosi_engine.Engine, name) for name in ("decisions", "describe_decision", "decide")):
        raise EngineUnavailable("The installed Dosi engine does not support project decisions.")
    with TemporaryDirectory() as temp:
        source, snapshot = Path(temp) / FILES[1], Path(temp) / "model.yml"
        source.write_text(code, encoding="utf-8")
        snapshot.write_bytes(model)
        try:
            yield source, snapshot
        except (OsiError, SemanticCoreException) as exc:
            raise ValueError(str(exc).replace(str(source.parent) + "/", "")) from exc


def _describe_subject_keys(
    engine: Any, dataset: dict[str, Any], keys: list[str], dialect: str
) -> tuple[dict[str, str], tuple[str, dict[str, str]] | None]:
    """Prefer the semantic expression's result type over its underlying column."""
    subject = dataset["name"]
    fields = [f"{subject}.{key}" for key in keys]
    types = dict.fromkeys(keys, "unknown")
    try:
        projection = engine.compile_select({"from": subject, "fields": fields, "limit": 0}, dialect=dialect)
    except (OsiError, ValueError):
        # Some valid decisions have keys that cannot be compiled as a detail query.
        projection = {}

    columns = {
        column["name"]: column.get("logical_type") for column in projection.get("output_schema", {}).get("columns", [])
    }
    aliases = {column["requested"]: column["column"] for column in projection.get("requested_columns", [])}
    for key, field in zip(keys, fields, strict=True):
        types[key] = _LOGICAL_KEY_TYPES.get(columns.get(aliases.get(field)), "unknown")

    # Only plain columns on a named table can fall back to catalog metadata.
    # Looking at expression lineage could mistake CAST(id AS TEXT) for an integer.
    table = dataset.get("source")
    direct = {}
    if isinstance(table, str) and _TABLE_NAME.fullmatch(table):
        for field in dataset.get("fields", []):
            name = field["name"]
            expr = field.get("expr") or name
            if name in types and types[name] == "unknown" and _IDENTIFIER.fullmatch(expr):
                direct[name] = expr
    return types, (table, direct) if direct else None


class DecisionFiles:
    def __init__(self, config: "AgentConfig", scope: "ConfigurableScope | None" = None) -> None:
        self.config = config
        self.root = Path(config.project_root).resolve()
        self.scope = scope

    @classmethod
    def for_local(cls, scope: "ConfigurableScope") -> "DecisionFiles":
        return cls(scope.config, scope)

    def _require_author_context(self) -> None:
        """Hosts can recheck the active session on every operation."""

    def _datasource_id(self, source: str) -> str:
        return artifact_identity(self.config, source)["datasource_id"]

    def _state_root(self) -> Path:
        # Local projects can share one global configuration home.
        return self.root

    @contextmanager
    def _locked(self, slug: str) -> Iterator[tuple[Path, Path]]:
        self._require_author_context()
        if not SLUG.fullmatch(slug):
            raise ValueError("Invalid decision slug.")
        directory = safe_path(self.root, f"decisions/{slug}")
        for name in FILES:
            path = safe_path(self.root, directory / name)
            if self.scope and not self.scope.allows_file(path):
                raise ValueError("Decision is outside the current file scope.")
        state = safe_path(self._state_root(), ".datus")
        state.mkdir(exist_ok=True)
        journal = safe_path(state, f"decision-{slug}.txn")
        with FileLock(str(safe_path(state, f"decision-{slug}.lock"))):
            if journal.exists():
                self._commit(directory, journal)
            yield directory, journal

    @staticmethod
    def _commit(directory: Path, journal: Path) -> None:
        pending = json.loads(journal.read_bytes())
        for name in FILES:
            if name in pending:
                atomic_write_bytes(safe_path(directory, name), pending[name].encode())
        journal.unlink()

    @staticmethod
    def read_directory(directory: Path) -> dict[str, Any]:
        raw = {name: (directory / name).read_text(encoding="utf-8") for name in FILES if (directory / name).is_file()}
        if FILES[0] not in raw:
            raise FileNotFoundError("Decision not found.")
        manifest = DecisionManifest.model_validate_json(raw[FILES[0]])
        if manifest.slug != directory.name or bool(manifest.models) != (FILES[1] in raw):
            raise ValueError("Invalid decision manifest.")
        default_locale, labels_by_locale = None, {}
        if FILES[2] in raw:
            display = json.loads(raw[FILES[2]])
            if not isinstance(display, dict):
                raise ValueError("Invalid decision labels.")
            default_locale, labels_by_locale = display.get("defaultLocale"), display.get("labelsByLocale")
            _validate_labels(default_locale, labels_by_locale)
        return {
            **manifest.model_dump(),
            "defaultLocale": default_locale,
            "labelsByLocale": labels_by_locale,
            "code": raw.get(FILES[1], ""),
            "fileDigest": _digest(raw),
            "path": f"decisions/{directory.name}/definition.decision",
        }

    def create(self, *, slug: str, name: str, description: str) -> dict[str, Any]:
        manifest = DecisionManifest(
            kind="decision",
            slug=slug,
            name=_text(name, 200),
            description=_text(description, 1000),
            created_at=utc_now_iso(),
            datasource_ids=[],
            models=[],
        )
        with self._locked(slug) as (directory, journal):
            if directory.exists():
                raise DecisionConflict("Decision already exists. Read it before editing or choose a new slug.")
            directory.parent.mkdir(exist_ok=True)
            # The IDE hides .lock entries and reconciles moves from them into view.
            with TemporaryDirectory(dir=directory.parent, prefix=".decision-", suffix=".lock") as tmp:
                staged = Path(tmp) / slug
                staged.mkdir()
                (staged / FILES[0]).write_text(_json(manifest.model_dump()), encoding="utf-8")
                staged.rename(directory)
            return self.read_directory(directory)

    def read_files(self, slug: str) -> dict[str, Any]:
        with self._locked(slug) as (directory, _):
            return self.read_directory(directory)

    def snapshot_files(self, slug: str) -> dict[str, bytes]:
        """Read the entire file set under the same lock used for edits."""
        with self._locked(slug) as (directory, _):
            return {name: (directory / name).read_bytes() for name in FILES if (directory / name).is_file()}

    def evaluate(self, slug: str, body: Evaluation, policy: Any) -> dict[str, Any]:
        view, source, model = self._snapshot(slug, body.as_of.isoformat())
        return self._evaluate(view, source, model, body, policy)

    def _model_datasource(self, path: Path) -> str:
        return path.parts[2]

    def _model(self, relative: str) -> tuple[str, bytes]:
        self._require_author_context()
        path = validate_model_path(relative)
        source = self._model_datasource(path)
        target = safe_path(self.root, path)
        if source not in self.config.services.datasources or (self.scope and not self.scope.allows_file(target)):
            raise ValueError("The decision model or datasource is outside the current project scope.")
        return source, target.read_bytes()

    def _describe(self, code: str, model: bytes, as_of: str, *, source_name: str) -> dict[str, Any]:
        with _engine_files(code, model) as (source, snapshot):
            engine = dosi_engine.Engine(model_path=str(snapshot))
            decisions = engine.decisions(str(source))
            if len(decisions) != 1:
                raise ValueError("Each file must define exactly one decision.")
            view = engine.describe_decision(str(source), decisions[0]["name"], as_of=as_of)
            binding = self.config.services.datasources[source_name]
            # Dosi attaches SQLite databases through its DuckDB storage connector.
            dialect = normalize_dialect(binding.type)
            if dialect == "sqlite":
                dialect = "duckdb"
            for read in view["reads"]["metrics"]:
                if not read.get("query"):
                    raise ValueError(f"Could not plan metric {read['metric']}.")
                engine.compile(read["query"], dialect=dialect)
            if self.scope and self.scope.effective.metrics:
                semantic = SemanticTools(
                    self.config,
                    sub_agent_name=self.scope.name,
                    initialize_runtime=False,
                    enforce_metric_scope=True,
                    runtime_db_context_provider=lambda: {"datasource": source_name},
                )
                with self.scope.activate():
                    denied = semantic._check_metric_scope([read["metric"] for read in view["reads"]["metrics"]])
                if denied:
                    raise ValueError(denied.error)
            dataset = engine.dataset(view["subject"])
            keys = dataset.get("primary_key") or []
            if not keys:
                raise ValueError("The decision subject needs a project dataset with a primary key.")
            key_types, catalog = _describe_subject_keys(engine, dataset, keys, dialect)
            return {
                "decisionName": view["name"],
                "subjectKeyTypes": key_types,
                "_subjectKeyCatalog": catalog,
                "subjectKeys": keys,
                "tree": view["tree"],
                "paramSchema": view["inputs"]["params"],
            }

    def save(
        self,
        *,
        slug: str,
        code: str,
        model_path: str,
        default_locale: str,
        labels_by_locale: dict[str, dict[str, str]],
        base_digest: str,
        name: str | None = None,
        description: str | None = None,
    ) -> dict[str, Any]:
        _validate_labels(default_locale, labels_by_locale)
        source, model = self._model(model_path)
        datasource_id = self._datasource_id(source)
        view = self._describe(code, model, date.today().isoformat(), source_name=source)
        view.pop("_subjectKeyCatalog")
        with self._locked(slug) as (directory, journal):
            current = self.read_directory(directory)
            if current["fileDigest"] != base_digest:
                raise DecisionConflict("The decision files changed. Read the current definition before saving.")
            if current["models"]:
                previous = current["models"][0]
                if Path(previous["path"]).parts[2] == source and previous["datasource_id"] != datasource_id:
                    raise ValueError("The decision datasource binding changed.")
            display = {
                "defaultLocale": default_locale,
                "labelsByLocale": {**current["labelsByLocale"], **labels_by_locale},
            }
            manifest = DecisionManifest(
                kind="decision",
                slug=slug,
                created_at=current["created_at"],
                updated_at=utc_now_iso(),
                datasource_ids=[datasource_id],
                models=[DecisionModel(datasource_id=datasource_id, path=model_path)],
                name=_text(current["name"] if name is None else name, 200),
                description=_text(current["description"] if description is None else description, 1000),
            )
            pending = dict(zip(FILES, (_json(manifest.model_dump()), code, _json(display)), strict=True))
            atomic_write_bytes(journal, _json(pending).encode())
            self._commit(directory, journal)
            # Provide a directly renderable card as well as the full locale map for chat history.
            return {**self.read_directory(directory), **view, "labels": labels_by_locale[default_locale]}

    def _snapshot(self, slug: str, as_of: str) -> tuple[dict[str, Any], str, bytes]:
        files = self.read_files(slug)
        if not files["code"] or not files["models"]:
            raise ValueError("Save a complete decision before previewing it.")
        reference = files["models"][0]
        source, model = self._model(reference["path"])
        binding = self.config.services.datasources[source]
        if reference["datasource_id"] != self._datasource_id(source):
            raise ValueError("The decision datasource binding changed.")
        digest = _digest([files["fileDigest"], hashlib.sha256(model).hexdigest(), source, reference["datasource_id"]])
        # Re-read the binding and files on every request. Scope and policy checks
        # must never be served from a cache, even for identical file contents.
        key = (self.root, digest, binding.type, as_of)
        with _plan_lock:
            plan = _preview_plans.get(key) if self.scope is None else None
        if plan is None:
            plan = self._describe(files["code"], model, as_of, source_name=source)
            if self.scope is None and len(files["code"]) <= 128 * 1024:
                with _plan_lock:
                    if len(_preview_plans) >= _MAX_PLANS and key not in _preview_plans:
                        _preview_plans.pop(next(iter(_preview_plans)))
                    _preview_plans[key] = plan
        return {**files, **plan, "previewDigest": digest}, source, model

    def detail(self, slug: str, *, resolve_catalog_types: bool = False, locale: str | None = None) -> dict[str, Any]:
        view, source, _ = self._snapshot(slug, date.today().isoformat())
        catalog = view.pop("_subjectKeyCatalog")
        default_locale = view.pop("defaultLocale")
        labels_by_locale = view.pop("labelsByLocale")
        requested = next(
            (labels for tag, labels in labels_by_locale.items() if locale and tag.lower() == locale.lower()), {}
        )
        view["labels"] = {**labels_by_locale.get(default_locale, {}), **requested}
        if resolve_catalog_types and catalog:
            table, fields = catalog
            # Read metadata only for the resolved datasource, outside the plan cache.
            from datus.api.services.database_service import DatasourceService

            service = DatasourceService(self.config)
            try:
                detail = service.get_table_schema(table, datasource=source)
            finally:
                service.close()
            if detail.success and detail.data:
                physical = {column.name: column.type for column in detail.data.table.columns}
                types = dict(view["subjectKeyTypes"])
                for key, column in fields.items():
                    kind = re.sub(r"\([^)]*\)", "", physical.get(column, "").lower()).strip()
                    types[key] = _COLUMN_KEY_TYPES.get(kind.removesuffix(" unsigned"), "unknown")
                view["subjectKeyTypes"] = types
        return view

    def preview_saved(
        self, *, slug: str, file_digest: str, as_of: str, keys: dict[str, Any], params: dict[str, Any]
    ) -> dict[str, Any]:
        """Evaluate a saved file in the active editor's scoped Chat turn."""
        if self.scope is None:
            raise ValueError("Decision tools require a scoped editor session.")
        self._require_author_context()
        body = Evaluation(as_of=date.fromisoformat(as_of), keys=keys, params=params)
        view, source, model = self._snapshot(slug, body.as_of.isoformat())
        if view["fileDigest"] != file_digest:
            raise DecisionConflict("The decision changed. Read the current definition before previewing it.")
        # Dosi may read subject fields and joins beyond the declared metrics.
        # Project file access alone cannot authorize these warehouse reads.
        scope = self.scope.effective
        if (
            source != scope.datasource
            or (scope.tables_by_datasource or {}).get(source) != "*"
            or scope.metrics
            or scope.subjects_by_datasource is not None
        ):
            raise ValueError("Decision preview requires full table and metric access to the selected datasource.")
        # The caller supplies the active read policy through the scoped configuration.
        return self._evaluate(view, source, model, body, self.config.policy_context)

    def preview(self, slug: str, body: Preview, policy_context: Any) -> dict[str, Any]:
        view, source, model = self._snapshot(slug, body.as_of.isoformat())
        if view["previewDigest"] != body.digest:
            raise DecisionConflict("The decision or its model changed. Refresh the file and try again.")
        return self._evaluate(view, source, model, body, policy_context)

    def _evaluate(
        self, view: dict[str, Any], source: str, model: bytes, body: Evaluation, policy_context: Any
    ) -> dict[str, Any]:
        if set(body.keys) != set(view["subjectKeys"]):
            raise ValueError("Provide all and only the subject's primary key fields.")
        if any(isinstance(v, list) and (not 1 <= len(v) <= 100 or len(body.keys) != 1) for v in body.keys.values()):
            raise ValueError("Provide up to 100 sample keys or one complete composite key.")
        policy_required = PolicyRuntime(self.config).protects_raw_reads(policy_context, datasource=source)
        schema = view["paramSchema"]
        types = {"number": (float, int), "string": (str,), "bool": (bool,), "any": (float, int, str, bool, type(None))}
        for key, value in body.params.items():
            spec = schema.get(key)
            if not spec or type(value) not in types.get(spec["type"], ()):
                raise ValueError(f"Invalid parameter: {key}")
            if (bounds := spec.get("range")) and not bounds[0] <= value <= bounds[1]:
                raise ValueError(f"Parameter {key} is outside its range.")
        context = self.config.runtime_db_context()
        if context.get("datasource") != source:
            context = {"datasource": source}
        semantic = SemanticTools(
            self.config,
            initialize_runtime=False,
            runtime_db_context_provider=lambda: context,
            policy_context_provider=lambda: policy_context,
        )
        profile = semantic.runtime_connection_config()
        if not profile.db_config:
            raise ValueError("Decision datasource unavailable.")
        with _engine_files(view["code"], model) as (definition, snapshot):
            handle = EngineHandle(profile.model_copy(update={"semantic_model_path": str(snapshot)}))
            decide = handle.get().decide
            policy_kwargs = {}
            if policy_required:
                if "policy_required" not in signature(decide).parameters:
                    raise EngineUnavailable(
                        "The installed Dosi engine cannot apply the required read policy to decisions."
                    )
                policy = semantic._bind_dosi_read()
                if policy is None:
                    raise ValueError("Decision preview cannot apply the required read policy.")
                policy_kwargs = {"policy": policy, "policy_required": True}
            result = decide(
                {
                    "decisions": str(definition),
                    "name": view["decisionName"],
                    "params": body.params,
                    "keys": body.keys,
                    "as_of": body.as_of.isoformat(),
                    "max_subjects": 100,
                    "production": False,
                },
                connection=handle.profile_name,
                timeout_secs=profile.timeout_seconds,
                **policy_kwargs,
            )
        # A numeric database key may be wider than a browser's exact integer range.
        for row in result["subjects"]:
            for field, value in row["key"].items():
                if isinstance(value, int) and abs(value) > _MAX_SAFE_INTEGER:
                    row["key"][field] = str(value)
        return {
            "total": result["total"],
            "counts": result["counts"],
            "subjects": result["subjects"],
        }
