# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Read and atomically persist project decision files and their model bindings."""

import hashlib
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from filelock import FileLock

from datus.schemas.artifact_manifest import ARTIFACT_SLUG_RE
from datus.schemas.decision import DecisionLabels, DecisionManifest, DecisionModel
from datus.schemas.decision import model_path as validate_model_path
from datus.storage.semantic_model.artifact_file import atomic_write_bytes
from datus.tools.func_tool._visual_artifact_helpers import utc_now_iso
from datus.utils.artifact_datasource import artifact_identity

if TYPE_CHECKING:
    from datus.agent.node.configurable_scope import ConfigurableScope
    from datus.configuration.agent_config import AgentConfig

SLUG = ARTIFACT_SLUG_RE
FILES = ("manifest.json", "definition.decision", "labels.json")


_LOCALE_TAG = re.compile(r"[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*")


class DecisionConflict(ValueError):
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


def _validated_labels(default_locale: str, labels_by_locale: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if (
        not isinstance(default_locale, str)
        or not isinstance(labels_by_locale, dict)
        or default_locale not in labels_by_locale
        or not all(
            isinstance(locale, str) and len(locale) <= 40 and _LOCALE_TAG.fullmatch(locale)
            for locale in labels_by_locale
        )
    ):
        raise ValueError("Invalid decision labels. Expected a label map for each locale, including the default.")

    try:
        return {
            locale: DecisionLabels.model_validate(labels).model_dump(exclude_unset=True)
            for locale, labels in labels_by_locale.items()
        }
    except ValueError as exc:
        raise ValueError(f"Invalid decision labels: {exc}") from exc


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
            labels_by_locale = _validated_labels(default_locale, labels_by_locale)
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

    def read_by_name(self, name: str) -> dict[str, Any]:
        """Resolve an exact project display name without guessing a slug or reading unrelated definitions."""
        self._require_author_context()
        target = _text(name, 200).casefold()
        matches: list[DecisionManifest] = []
        for entry in safe_path(self.root, "decisions").glob("*/manifest.json"):
            slug = entry.parent.name
            try:
                # Replay pending renames before deciding whether this title is unique.
                with self._locked(slug) as (directory, _):
                    manifest = DecisionManifest.model_validate_json((directory / FILES[0]).read_bytes())
            except (FileNotFoundError, ValueError):
                # Out-of-scope or invalid entries are not candidates.
                continue
            if manifest.slug == slug and manifest.name.casefold() == target:
                matches.append(manifest)
        if not matches:
            raise ValueError("No accessible decision has that exact name. Ask which existing decision to edit.")
        if len(matches) > 1:
            choices = [{"slug": m.slug, "description": m.description} for m in matches]
            raise ValueError(f"Multiple decisions have that name. Ask which to use before editing: {_json(choices)}")
        # Re-read the complete file set under lock, including any interrupted save.
        current = self.read_files(matches[0].slug)
        if current["name"].casefold() != target:
            raise DecisionConflict("Decision name changed. Resolve the requested name again.")
        return current

    def read_files(self, slug: str) -> dict[str, Any]:
        with self._locked(slug) as (directory, _):
            return self.read_directory(directory)

    def snapshot_files(self, slug: str) -> dict[str, bytes]:
        """Read the entire file set under the same lock used for edits."""
        with self._locked(slug) as (directory, _):
            return {name: (directory / name).read_bytes() for name in FILES if (directory / name).is_file()}

    def _model_datasource(self, path: Path) -> str:
        return path.parts[2]

    def read_model(self, relative: str) -> tuple[str, DecisionModel, bytes]:
        self._require_author_context()
        path = validate_model_path(relative)
        source = self._model_datasource(path)
        target = safe_path(self.root, path)
        if source not in self.config.services.datasources or (self.scope and not self.scope.allows_file(target)):
            raise ValueError("The decision model or datasource is outside the current project scope.")
        binding = DecisionModel(datasource_id=self._datasource_id(source), path=relative)
        return source, binding, target.read_bytes()

    def write(
        self,
        *,
        slug: str,
        code: str,
        binding: DecisionModel,
        default_locale: str,
        labels_by_locale: dict[str, dict[str, Any]],
        base_digest: str,
        name: str | None = None,
        description: str | None = None,
    ) -> dict[str, Any]:
        """Commit a checked definition and its exact model binding together."""
        labels_by_locale = _validated_labels(default_locale, labels_by_locale)
        source = self._model_datasource(Path(binding.path))
        with self._locked(slug) as (directory, journal):
            current = self.read_directory(directory)
            if current["fileDigest"] != base_digest:
                raise DecisionConflict("The decision files changed. Read the current definition before saving.")
            if self._datasource_id(source) != binding.datasource_id:
                raise ValueError("The decision datasource binding changed.")
            if current["models"]:
                previous = current["models"][0]
                if Path(previous["path"]).parts[2] == source and previous["datasource_id"] != binding.datasource_id:
                    raise ValueError("The decision datasource binding changed.")
            # A new branch can make a list of outcomes in the old summary misleading.
            # Require the author to review it, but allow an explicitly retained generic description.
            original = current["labelsByLocale"].get(current["defaultLocale"])
            if original and current["code"] != code and description is None:
                before = original["rules"].keys() - {"else"}
                after = labels_by_locale[default_locale]["rules"].keys() - {"else"}
                if before != after:
                    raise ValueError(
                        "Decision branches changed. Retry save_decision with a description reflecting the new rules. "
                        "Pass the previous description explicitly only if it still applies."
                    )
            # Branch paths and parameter units belong to one definition.
            previous_labels = current["labelsByLocale"] if current["code"] == code else {}
            display = {
                "defaultLocale": default_locale,
                "labelsByLocale": {**previous_labels, **labels_by_locale},
            }
            manifest = DecisionManifest(
                kind="decision",
                slug=slug,
                created_at=current["created_at"],
                updated_at=utc_now_iso(),
                datasource_ids=[binding.datasource_id],
                models=[binding],
                name=_text(current["name"] if name is None else name, 200),
                description=_text(current["description"] if description is None else description, 1000),
            )
            pending = dict(zip(FILES, (_json(manifest.model_dump()), code, _json(display)), strict=True))
            atomic_write_bytes(journal, _json(pending).encode())
            self._commit(directory, journal)
            return self.read_directory(directory)

    def snapshot(self, slug: str) -> tuple[dict[str, Any], str, bytes]:
        files = self.read_files(slug)
        if not files["code"] or not files["models"]:
            raise ValueError("Save a complete decision before previewing it.")
        reference = files["models"][0]
        source, binding, model = self.read_model(reference["path"])
        if reference["datasource_id"] != binding.datasource_id:
            raise ValueError("The decision datasource binding changed.")
        digest = _digest([files["fileDigest"], hashlib.sha256(model).hexdigest(), source, reference["datasource_id"]])
        return {**files, "previewDigest": digest}, source, model
