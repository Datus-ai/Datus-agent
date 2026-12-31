# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Bind the existing ScopedContext to an isolated configurable-agent execution."""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from fnmatch import fnmatchcase
from pathlib import Path
from stat import S_ISREG
from typing import Any, Callable, Iterator

from pydantic import Field
from wcmatch import glob

from datus.agent.semantic_authoring_session import AUTHORING_MUTATION_TOOL_IDS
from datus.configuration.scoped_context_overrides import effective_subagent
from datus.schemas.agent_models import ScopedContext, SubAgentConfig
from datus.schemas.agent_spec import AgentSpec
from datus.tools.func_tool._grep import _MAX_GREP_MATCHES, _MAX_SKIPPED_LARGE_FILES
from datus.tools.func_tool.base import FuncToolResult
from datus.tools.func_tool.filesystem_tools import FilesystemFuncTool, _file_access
from datus.tools.func_tool.fs_path_policy import PathAllowlist, PathZone, ResolvedPath, classify_path
from datus.tools.func_tool.semantic_model_filesystem_tools import SemanticModelFilesystemTools
from datus.tools.func_tool.semantic_plan_file_tools import SemanticPlanFileTools, standalone_plan_model
from datus.tools.registry.contracts import tool_contract
from datus.utils.exceptions import DatusException, ErrorCode, InvalidToolArgument, ToolScopeDenied
from datus.utils.reference_paths import EXACT_SCOPE_PREFIX, split_reference_path, split_scope_reference
from datus.utils.sql_utils import parse_table_name_parts


def legacy_scope_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Project common lists into the configuration consumed by existing scoped tools."""
    result = dict(raw)
    for key in ("tools", "skills"):
        if isinstance(result.get(key), list):
            result[key] = ",".join(result[key])
    if isinstance(result.get("mcp"), list):
        # MCP instances are assembled by the common node, not legacy tool factories.
        result["mcp"] = ""
    return result


class DelegatedDecisionConfig(SubAgentConfig):
    """Keep the child declaration separate from the caller bound during node construction."""

    declaration: ScopedContext = Field(exclude=True)
    target_datasource: str | None = Field(default=None, exclude=True)


class ConfigurableScope:
    """Use explicit data/file declarations while retaining existing fine-grained filters."""

    def __init__(self, spec: AgentSpec, caller_config: Any):
        self.name = spec.name
        self.host_read_roots: tuple[Path, ...] = ()
        self.session_data_dir_provider: Callable[[], str | None] | None = None
        self.declared = (spec.scoped_context or ScopedContext()).model_copy(deep=True)
        self.root = Path(caller_config.project_root).resolve()
        self.config = copy(caller_config)
        self.config.services = copy(caller_config.services)
        self._available = caller_config.services.datasources
        self._validate_table_selections(self.declared)
        requested = self._sources(self.declared)
        unknown = set(requested) - set(self._available)
        if unknown:
            self._invalid(f"Datasources are unavailable in this project: {sorted(unknown)}")
        raw = caller_config.sub_agent_config(spec.name) or {}
        raw = legacy_scope_config(raw)
        inherited = ScopedContext.model_validate(raw.get("scoped_context") or {})
        self._validate_table_selections(inherited)
        if inherited.tables_by_datasource is not None or inherited.datasource:
            requested = [name for name in requested if name in self._sources(inherited)]
        self._base_sources = tuple(requested)
        self._base = inherited.model_copy(deep=True)
        self._apply_grouped_subjects(self._base, self.declared, requested)
        for field in ("tables", "metrics", "sqls"):
            selected = getattr(self.declared, field)
            if selected is not None:
                setattr(self._base, field, self._intersect_filter(getattr(inherited, field), selected, field))
        if self.declared.tables_by_datasource is not None or inherited.tables_by_datasource is not None:
            self._base.tables_by_datasource = {
                name: self._intersect_tables(inherited, self.declared, name) for name in requested
            }
        self._base.datasource = self.declared.datasource or caller_config.current_datasource if requested else ""
        if requested and self._base.datasource not in requested:
            self._invalid("Declare scoped_context.datasource within the allowed datasource set.")
        self._base.project_files = self.declared.project_files
        self._file_filters = [self.declared.project_files or []]
        if inherited.project_files is not None:
            self._file_filters.append(inherited.project_files)
        self._caller_datasource = caller_config.current_datasource
        self._caller_runtime_context = getattr(caller_config, "_runtime_db_context", None)
        raw.update(tools=",".join(spec.tools), skills=",".join(spec.skills), mcp="")
        self.config.agentic_nodes = dict(caller_config.agentic_nodes)
        self.config.agentic_nodes[spec.name] = raw
        # New agents always retain the caller profile, including unattended runs.
        self.config.workflow_permission_profile = (
            getattr(caller_config, "workflow_permission_profile", None)
            or getattr(caller_config, "active_profile_name", None)
            or "normal"
        )
        self.config.restrict_tool_visibility = True
        self._validate_patterns(self.declared.project_files or [])
        self.prepare(None)

    @staticmethod
    def _invalid(message: str) -> None:
        raise DatusException(ErrorCode.COMMON_CONFIG_ERROR, message=message)

    @property
    def declared_datasources(self) -> tuple[str, ...]:
        return self._base_sources

    @staticmethod
    def _sources(scope: ScopedContext) -> list[str]:
        if scope.tables_by_datasource is not None:
            return list(scope.tables_by_datasource)
        return [scope.datasource] if scope.datasource else []

    def _validate_table_selections(self, scope: ScopedContext) -> None:
        subjects = scope.subjects_by_datasource or {}
        for name, tables in (scope.tables_by_datasource or {}).items():
            if not self._tokens(tables) and name not in subjects:
                self._invalid("Each scoped_context.tables_by_datasource entry requires a table selection.")

    def _table_scope(self, scope: ScopedContext, source: str) -> str | None:
        """Return an empty string for denied tables and None for an unspecified filter."""
        grouped = scope.tables_by_datasource or {}
        if source in grouped:
            return grouped[source] if self._tokens(grouped[source]) else ""
        return scope.tables if self._tokens(scope.tables) else None

    def _intersect_tables(self, inherited: ScopedContext, declared: ScopedContext, source: str) -> str:
        parent, selected = self._table_scope(inherited, source), self._table_scope(declared, source)
        if parent == "" or selected == "":
            return ""
        return self._intersect_filter(parent, selected, "tables", source) or "*"

    @staticmethod
    def _tokens(value: str | None) -> list[str]:
        return [token.strip() for token in (value or "").replace("\n", ",").split(",") if token.strip()]

    def _apply_grouped_subjects(self, base: ScopedContext, override: ScopedContext, sources: list[str]) -> None:
        previous = base.subjects_by_datasource
        requested = override.subjects_by_datasource
        if previous is None and requested is None:
            if override.legacy_subjects_by_datasource is not None:
                self._invalid("Legacy grouped subjects require scoped_context.subjects_by_datasource.")
            return
        if (
            override.metrics is not None
            or override.sqls is not None
            or (previous is None and (base.metrics or base.sqls))
        ):
            self._invalid("Use grouped subject selections to narrow a grouped metric or SQL scope.")
        if requested is not None and not set(requested).issubset(sources):
            self._invalid("Grouped subject selections exceed the declared datasource set.")
        if requested is not None and previous is not None:
            for source, selections in requested.items():
                if source not in previous or not all(
                    any(
                        parent.kind == child.kind
                        and (
                            (
                                parent.include_descendants
                                and child.path[: len(parent.path)] == parent.path
                                and (child.include_descendants or len(child.path) > len(parent.path))
                            )
                            or (
                                not parent.include_descendants
                                and parent.path == child.path
                                and not child.include_descendants
                            )
                        )
                        for parent in previous[source]
                    )
                    for child in selections
                ):
                    self._invalid("Grouped subject selections must narrow the existing scope.")
        selected = requested if requested is not None else previous
        base.subjects_by_datasource = {source: items for source, items in selected.items() if source in sources}
        legacy = override.legacy_subjects_by_datasource
        if legacy is None:
            legacy = (base.legacy_subjects_by_datasource or {}) if requested is None else {}
        elif previous is not None and any(
            (base.legacy_subjects_by_datasource or {}).get(source) != value for source, value in legacy.items()
        ):
            self._invalid("Changing grouped legacy subject patterns is not supported.")
        base.legacy_subjects_by_datasource = {
            source: value for source, value in legacy.items() if source in base.subjects_by_datasource
        }

    def _narrow_filter(self, parent: str | None, selected: str | None, field: str, source: str = "") -> str | None:
        if selected is None:
            return parent
        allowed, requested = self._tokens(parent), self._tokens(selected)
        if not allowed:
            return selected
        if not requested:
            self._invalid(f"Runtime scoped_context.{field} cannot clear a declared filter.")
        for token in requested:
            if not any(self._filter_within(pattern, token, field, source) for pattern in allowed):
                self._invalid(f"Runtime scoped_context.{field} must narrow the declared patterns.")
        return selected

    def _filter_within(self, parent: str, child: str, field: str, source: str = "") -> bool:
        if child == parent or parent == "*":
            return True
        if field == "tables":
            dialect = getattr(self._available.get(source or self.declared.datasource), "type", "")
            parts = parse_table_name_parts(child, dialect)
            return all(
                not bound
                or bound in {"*", "%"}
                or bound == parts.get(key)
                or (
                    parts.get(key)
                    and not any(c in parts[key] for c in "*%?[")
                    and fnmatchcase(parts[key], bound.replace("%", "*"))
                )
                for key, bound in parse_table_name_parts(parent, dialect).items()
            )
        if parent.startswith(EXACT_SCOPE_PREFIX[field]):
            # An exact item has no children. Equality was handled above.
            return False
        bounds = split_reference_path(parent.replace("/", "."))
        if child.startswith(EXACT_SCOPE_PREFIX[field]):
            parts = split_scope_reference(child, field=field)
            # A legacy bound can denote a directory with the same spelling as the item.
            # Only a containing subject is known to include the exact item in every tree.
            return 0 < len(bounds) < len(parts) and all(
                fnmatchcase(value, bound) for value, bound in zip(parts, bounds)
            )
        parts = split_reference_path(child.replace("/", "."))
        return (
            not any(any(c in part for c in "*%?[") for part in parts)
            and len(parts) >= len(bounds)
            and all(fnmatchcase(value, pattern) for value, pattern in zip(parts, bounds))
        )

    def _intersect_filter(self, parent: str | None, selected: str | None, field: str, source: str = "") -> str | None:
        """Retain only representable patterns allowed by both caller and declaration."""
        allowed, requested = self._tokens(parent), self._tokens(selected)
        if not allowed:
            return selected
        if not requested:
            return parent
        common = []
        for bound in allowed:
            for token in requested:
                if self._filter_within(bound, token, field, source):
                    common.append(token)
                elif self._filter_within(token, bound, field, source):
                    common.append(bound)
        if not common:
            self._invalid(f"Declared and caller scoped_context.{field} do not overlap.")
        return ",".join(dict.fromkeys(common))

    def _validate_patterns(self, patterns: list[str]) -> None:
        for pattern in patterns:
            path = Path(pattern)
            if path.is_absolute() or ".." in path.parts or "\\" in pattern:
                self._invalid("Project file selections must be relative paths or globs within the project.")

    def prepare(self, scope: ScopedContext | None, user_input: Any = None) -> None:
        """Apply partial per-turn narrowing; omitted fields keep the static bounds."""
        self.effective = self._base.model_copy(deep=True)
        if scope is not None:
            for field in ("tables", "metrics", "sqls"):
                if field in scope.model_fields_set:
                    setattr(
                        self.effective,
                        field,
                        self._narrow_filter(getattr(self._base, field), getattr(scope, field), field),
                    )
            if "tables" in scope.model_fields_set and self.effective.tables_by_datasource is not None:
                self.effective.tables_by_datasource = {
                    name: "" if not pattern else self._narrow_filter(pattern, scope.tables, "tables", name)
                    for name, pattern in self.effective.tables_by_datasource.items()
                    if scope.tables_by_datasource is None or name in scope.tables_by_datasource
                }
            if scope.tables_by_datasource is not None:
                if not set(scope.tables_by_datasource).issubset(self._base_sources):
                    self._invalid("Runtime scoped_context exceeds the declared datasource set.")
                tables_by_datasource = {}
                for name, pattern in scope.tables_by_datasource.items():
                    parent = self._table_scope(self.effective, name)
                    tables_by_datasource[name] = (
                        ""
                        if parent == "" or not self._tokens(pattern)
                        else self._narrow_filter(parent, pattern, "tables", name)
                    )
                self.effective.tables_by_datasource = tables_by_datasource
            if scope.datasource:
                if scope.datasource not in self._base_sources:
                    self._invalid("Runtime scoped_context.datasource exceeds the declared datasource set.")
                self.effective.datasource = scope.datasource
            if scope.project_files is not None:
                self._validate_patterns(scope.project_files)
                self.effective.project_files = scope.project_files
        selected = self._sources(self.effective)
        if not selected:
            self.effective.datasource = ""
        elif self.effective.datasource not in selected:
            self._invalid("The default datasource must be included in scoped_context.tables_by_datasource.")
        self.datasources = tuple(name for name in selected if name in self._base_sources)
        if scope is not None:
            if self._base.subjects_by_datasource is None and scope.subjects_by_datasource is not None:
                self._invalid("Runtime grouped subjects require a declared grouped subject scope.")
            self._apply_grouped_subjects(self.effective, scope, list(self.datasources))
        self._validate_table_selections(self.effective)
        self.config.services.datasources = {name: self._available[name] for name in self.datasources}
        self.config._current_datasource = self.effective.datasource or ""
        self.config.db_type = getattr(self._available.get(self.config.current_datasource), "type", "")
        self.config._runtime_db_context = (
            self._caller_runtime_context if self.config.current_datasource == self._caller_datasource else None
        )
        if self.config.current_datasource and self.config.current_datasource == self._caller_datasource and user_input:
            database = getattr(user_input, "database", None)
            coordinates = {
                "catalog": getattr(user_input, "catalog", None),
                "database": database
                if database != self._caller_datasource
                or getattr(user_input, "database_is_physical", False)
                or database in self.config.list_databases(self._caller_datasource)
                else None,
                "schema": getattr(user_input, "db_schema", None),
            }
            if any(coordinates.values()):
                self.config.set_runtime_db_context(
                    self.config.runtime_db_context(),
                    datasource=self.config.current_datasource,
                    **{key: value for key, value in coordinates.items() if value},
                )
        self.config.agentic_nodes[self.name]["scoped_context"] = self.effective.model_dump(exclude_none=True)

    @contextmanager
    def activate(self) -> Iterator[None]:
        """Reuse the existing ContextVar scope mechanism for actual tool/RAG calls."""
        config = SubAgentConfig.model_validate(self.config.agentic_nodes[self.name])
        with effective_subagent(self.name, config):
            yield

    def restrict_files(self, patterns: list[str]) -> None:
        """Apply an additional, independent file bound across all turns."""
        self._validate_patterns(patterns)
        self._file_filters.append(patterns)

    def allows_file(self, path: Path) -> bool:
        resolved = path.resolve()
        if not resolved.is_relative_to(self.root):
            return False
        relative = resolved.relative_to(self.root).as_posix()
        filters = [*self._file_filters, self.effective.project_files or []]
        return all(
            any(glob.globmatch(relative, pattern, flags=glob.GLOBSTAR | glob.DOTGLOB) for pattern in patterns)
            for patterns in filters
        )

    def allows_host_read(self, path: Path) -> bool:
        """Read-only host-authored specifications, separate from business resources."""
        resolved = path.resolve()
        # An alias into a skill inherits its read-only policy. An alias inside
        # a skill must stay within that same bundle.
        for root in self.host_read_roots:
            if path.is_relative_to(root):
                return resolved.is_relative_to(root)
        return any(resolved.is_relative_to(root) for root in self.host_read_roots)

    def _archive_grants(self, scope: ScopedContext) -> dict[str, Any]:
        """Ignore selection order while preserving datasource boundaries and subject path order."""
        grants = scope.model_dump()
        grants.pop("datasource", None)
        grants["datasources"] = set(self._sources(scope))
        for field in ("tables", "metrics", "sqls"):
            grants[field] = set(self._tokens(grants[field]))
        for field in ("tables_by_datasource", "legacy_subjects_by_datasource"):
            if grants[field] is not None:
                grants[field] = {source: set(self._tokens(value)) for source, value in grants[field].items()}
        if scope.subjects_by_datasource is not None:
            grants["subjects_by_datasource"] = {
                source: {(item.kind, tuple(item.path), item.include_descendants) for item in items}
                for source, items in scope.subjects_by_datasource.items()
            }
        grants["project_files"] = set(scope.project_files or [])
        return grants

    def allows_read_reference(self, path: Path) -> bool:
        """Allow host references and the current node's own archive at its original scope."""
        if self.allows_host_read(path):
            return True
        if self.session_data_dir_provider is None:
            return False
        # Older entries have no per-file scope metadata. A narrower turn must
        # not recover results produced under the original resource grants.
        if self._archive_grants(self.effective) != self._archive_grants(self._base):
            return False
        directory = self.session_data_dir_provider()
        if not directory:
            return False
        archive = Path(directory)
        if archive.is_symlink() or archive.parent.is_symlink():
            return False
        return path.resolve().is_relative_to(archive.resolve())

    def allows_search_seed(self, path: Path) -> bool:
        return self.allows_read_reference(path) or (
            bool(self.effective.project_files) and path.resolve().is_relative_to(self.root)
        )

    def _argument_path(self, name: str, value: Any, *, expand: bool = False) -> Path:
        if not isinstance(value, str) or "\x00" in value:
            raise InvalidToolArgument(name, "a path string without null bytes")
        return self.root / (Path(value.strip()).expanduser() if expand else value)

    def require_tool_scope(self, tool_id: str, arguments: dict[str, Any]) -> None:
        """Check per-turn restrictions before existing tool-level table/policy checks."""
        category, method = tool_id.split(".", 1)
        selector = arguments.get("semantic_model_file")
        if category == "semantic_tools" and isinstance(selector, str) and selector.strip():
            target = Path(selector.strip()).expanduser()
            if target.is_absolute() and not self.allows_file(target):
                raise ToolScopeDenied("Semantic model is outside scoped_context.project_files.")
        if arguments and tool_id in AUTHORING_MUTATION_TOOL_IDS:
            value = arguments.get("path")
            if not isinstance(value, str) or not value.strip():
                raise InvalidToolArgument("path", "an explicit file path")
            path = self._argument_path("path", value, expand=True)
            if not self.allows_file(path) or self.allows_read_reference(path):
                raise ToolScopeDenied("File operation is outside scoped_context.project_files.")
        elif arguments and category == "filesystem_tools":
            path = self._argument_path("path", arguments.get("path", "."), expand=True)
            if method in {"glob", "grep"}:
                if not self.allows_search_seed(path):
                    raise ToolScopeDenied("File search is outside scoped_context.project_files.")
            elif self.allows_read_reference(path):
                if method not in {"read_file", "read_image"}:
                    raise ToolScopeDenied("Read-only references cannot be modified.")
            elif not self.allows_file(path):
                raise ToolScopeDenied("File operation is outside scoped_context.project_files.")
        if category in {"db_tools", "context_search_tools", "semantic_tools", "reference_template_tools"}:
            allowed = set(self.datasources)
            datasource = arguments.get("datasource") or self.config.current_datasource
            targets = []
            for name, value in arguments.items():
                if name.endswith("datasource") and value:
                    if not isinstance(value, str):
                        raise InvalidToolArgument(name, "a datasource name string")
                    targets.append(value)
            if not allowed or datasource not in allowed or any(target not in allowed for target in targets):
                raise ToolScopeDenied(
                    "This tool call requires a permitted scoped_context.datasource or tables_by_datasource."
                )
        if arguments and category == "db_tools" and method in {"load_file_as_table", "import_database_file"}:
            path_arg = "file_path" if arguments.get("file_path") else "path"
            path = arguments.get(path_arg, "")
            if not path or not self.allows_file(self._argument_path(path_arg, path)):
                raise ToolScopeDenied("File import is outside scoped_context.project_files.")
        if category in {"db_tools", "reference_template_tools"}:
            from datus.utils.sql_utils import looks_like_sql_file_ref

            sql = arguments.get("sql", "")
            if (
                isinstance(sql, str)
                and looks_like_sql_file_ref(sql.lower() if method == "export_query" else sql)
                and (not self.allows_file(self._argument_path("sql", sql.strip())))
            ):
                raise ToolScopeDenied("SQL file is outside scoped_context.project_files.")
        if arguments and category == "db_tools" and method == "export_query":
            output = arguments.get("output_file")
            target = self._argument_path("output_file", output) if output else None
            if not target or not self.allows_file(target) or self.allows_read_reference(target):
                raise ToolScopeDenied("Exports require an explicit output_file within scoped_context.project_files.")
            metadata = self.root / f"{output}.meta.json"
            if not self.allows_file(metadata) or self.allows_read_reference(metadata):
                raise ToolScopeDenied("The export metadata file is outside scoped_context.project_files.")


class ScopedAgentFilesystem(FilesystemFuncTool):
    """Keep existing path policy and additionally restrict reads, writes and searches."""

    def __init__(self, *, execution_scope: ConfigurableScope, **kwargs: Any):
        self.execution_scope = execution_scope
        super().__init__(**kwargs)

    def _classify(self, path: str) -> ResolvedPath:
        resolved = self.classify_path_policy(path)
        candidate = self._root_resolved / Path(path.strip()).expanduser()
        if self.execution_scope.allows_read_reference(candidate):
            return replace(resolved, zone=PathZone.WHITELIST, read_only=True)
        if resolved.zone == PathZone.HIDDEN:
            return resolved
        if self._session_data_dir and resolved.resolved.is_relative_to(self._session_data_dir):
            return replace(resolved, zone=PathZone.HIDDEN)
        if resolved.resolved.is_dir() and self.execution_scope.allows_search_seed(candidate):
            return resolved
        if not self.execution_scope.allows_file(resolved.resolved):
            return replace(resolved, zone=PathZone.HIDDEN)
        return resolved

    def _rescope_path_pattern_glob(self, pattern: str, path: str) -> tuple[str, str]:
        # A reference-relative pattern must not fall back to a project directory.
        if self.execution_scope.allows_read_reference(self._root_resolved / Path(path.strip()).expanduser()):
            return pattern, path
        return super()._rescope_path_pattern_glob(pattern, path)

    def _walk_item_zone(self, seed: ResolvedPath, item: Path) -> PathZone:
        zone = super()._walk_item_zone(seed, item)
        if self._session_data_dir and item.is_relative_to(self._session_data_dir) and not seed.read_only:
            return PathZone.EXTERNAL
        if seed.read_only and self.execution_scope.allows_read_reference(seed.resolved):
            if not item.is_relative_to(seed.resolved):
                return PathZone.EXTERNAL
            if zone in {PathZone.EXTERNAL, PathZone.HIDDEN} and self.execution_scope.allows_read_reference(item):
                return PathZone.WHITELIST
        return zone

    def _walk_files(self, seed: ResolvedPath, include_pattern: str = "") -> Iterator[Path]:
        scope = self.execution_scope
        allowed = scope.allows_read_reference if scope.allows_read_reference(seed.resolved) else scope.allows_file
        for path in super()._walk_files(seed, include_pattern):
            if allowed(path):
                yield path


def _is_draft_artifact(path: Path, root: Path) -> bool:
    if not path.is_relative_to(root) or path.suffix.lower() not in {".yaml", ".yml", ".json"}:
        return False
    relative = path.relative_to(root)
    return relative.parent == Path("subject/ontology") or (
        relative.is_relative_to("subject/semantic_models") and "metrics" not in relative.parts[3:-1]
    )


def _classify_plan_reference(
    path: str, resolved: ResolvedPath, scope: ConfigurableScope, plan_files: SemanticPlanFileTools | None = None
) -> ResolvedPath:
    plans = scope.root / ".datus/semantic-model-plans"
    candidate = scope.root / path
    if not (candidate.is_relative_to(plans) or resolved.resolved.is_relative_to(plans)):
        return resolved
    if candidate == resolved.resolved and scope.allows_file(candidate):
        if candidate.is_dir() or (
            candidate.parent.parent == plans
            and candidate.name == "semantic-model-plan.json"
            and candidate.is_file()
            and (
                (plan_files is not None and plan_files.allows_chat_plan_read(candidate))
                or standalone_plan_model(candidate) is not None
            )
        ):
            return replace(resolved, zone=PathZone.WHITELIST, read_only=True)
    return replace(resolved, zone=PathZone.HIDDEN)


def _walk_plan_references(
    seed: ResolvedPath, include_pattern: str, scope: ConfigurableScope, allowed: Callable[[Path], bool]
) -> Iterator[Path]:
    plans = scope.root / ".datus/semantic-model-plans"
    if plans.is_relative_to(seed.resolved):
        target = plans
    elif seed.resolved.is_relative_to(plans):
        target = seed.resolved
    else:
        return
    # The ordinary project walker hides .datus internals.
    tool = ScopedAgentFilesystem(execution_scope=scope, root_path=str(plans), strict=True)
    for path in tool._walk_files(tool._classify(str(target)), include_pattern):
        if path.is_relative_to(plans) and allowed(path):
            yield path


class _SemanticReferenceFilesystem(ScopedAgentFilesystem):
    """Read authorized live references without exposing stale business models."""

    def __init__(self, *, plan_files: SemanticPlanFileTools | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._plan_files = plan_files

    def _classify(self, path: str):
        resolved = classify_path(path, root_path=self._root_resolved)
        if _is_draft_artifact(resolved.resolved, self._root_resolved):
            return replace(resolved, zone=PathZone.HIDDEN)
        resolved = super()._classify(path)
        resolved = _classify_plan_reference(path, resolved, self.execution_scope, self._plan_files)
        return replace(resolved, read_only=True)

    def _walk_files(self, seed, include_pattern: str = ""):
        plans = self._root_resolved / ".datus/semantic-model-plans"
        for path in super()._walk_files(seed, include_pattern):
            if not path.is_relative_to(plans) and not _is_draft_artifact(path, self._root_resolved):
                yield path
        yield from _walk_plan_references(
            seed,
            include_pattern,
            self.execution_scope,
            lambda path: self._classify(str(path)).zone == PathZone.WHITELIST,
        )


class ScopedSemanticFilesystem(ScopedAgentFilesystem, SemanticModelFilesystemTools):
    """Edit the isolated model while reading authorized live project references."""

    def __init__(
        self,
        *,
        reference_scope: ConfigurableScope | None = None,
        plan_files: SemanticPlanFileTools | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._scoped_plan_files = plan_files
        self._references = None
        if reference_scope is not None:

            def reference_allowlist():
                allowlist = self.path_allowlist or PathAllowlist()
                return allowlist.model_copy(
                    update={"read": (*allowlist.read, reference_scope.root / ".datus/semantic-model-plans")}
                )

            self._references = _SemanticReferenceFilesystem(
                execution_scope=reference_scope,
                plan_files=plan_files,
                root_path=str(reference_scope.root),
                current_node=self._current_node,
                datus_home=str(self._datus_home) if self._datus_home is not None else None,
                session_data_dir=self._session_data_dir,
                strict=True,
                path_allowlist_provider=reference_allowlist,
                report_search_paths=self.report_search_paths,
            )

    def _classify(self, path: str) -> ResolvedPath:
        return self._classify_policy(path)

    def _classify_policy(self, path: str) -> ResolvedPath:
        resolved = super()._classify(path)
        if self._references is not None or resolved.resolved.is_dir():
            return resolved
        return _classify_plan_reference(path, resolved, self.execution_scope, self._scoped_plan_files)

    def _walk_files(self, seed: ResolvedPath, include_pattern: str = "") -> Iterator[Path]:
        plans = self.execution_scope.root / ".datus/semantic-model-plans"
        seen_plans: set[Path] = set()
        for path in super()._walk_files(seed, include_pattern):
            if path.is_relative_to(plans):
                if self._classify(str(path)).zone != PathZone.WHITELIST:
                    continue
                seen_plans.add(path)
            yield path
        writer = self._scoped_plan_files
        if self._references is None and writer is not None:
            yield from _walk_plan_references(
                seed,
                include_pattern,
                self.execution_scope,
                lambda path: path not in seen_plans and writer.allows_chat_plan_read(path),
            )

    def _reference_path(self, path: str) -> str:
        resolved = Path(path)
        if resolved.is_absolute() and resolved.is_relative_to(self._root_resolved):
            return str(resolved.relative_to(self._root_resolved))
        return path

    @tool_contract(access="read", direct_call=True)
    def read_file(self, path: str, offset: int = 0, limit: int = 0) -> FuncToolResult:
        """Read draft models or authorized project references, including reviewed plans."""
        if self._references is not None and not _is_draft_artifact(
            (self._root_resolved / path).resolve(), self._root_resolved
        ):
            return self._references.read_file(self._reference_path(path), offset, limit)
        return super().read_file(path, offset, limit)

    @tool_contract(access="read", direct_call=True)
    def read_image(self, path: str) -> list[Any] | FuncToolResult:
        """Read an authorized reference image using the existing image size limits."""
        if self._references is not None:
            return self._references.read_image(self._reference_path(path))
        return super().read_image(path)

    def _search_path_error(self, message: str, seed: ResolvedPath) -> FuncToolResult:
        if self._references is not None:
            return FuncToolResult(success=0, error=f"{message}: {seed.display}")
        return super()._search_path_error(message, seed)

    def _is_reference_seed(self, path: str) -> bool:
        if self._references is None:
            return False
        scope = self._references.execution_scope
        return scope.allows_read_reference(scope.root / Path(self._reference_path(path).strip()).expanduser())

    def _merge_search(self, draft: FuncToolResult, reference: FuncToolResult, key: str, limit: int) -> FuncToolResult:
        workspace = self.execution_scope.draft
        if not draft.success and not reference.success:
            return FuncToolResult(success=0, error=workspace.paths.diagnostic(draft.error or reference.error or ""))
        values = []
        truncated = False
        skipped_count = 0
        skipped_files = []
        for result in (draft, reference):
            if result.success:
                values.extend(result.result[key])
                truncated |= result.result.get("truncated", False)
                if key == "matches":
                    skipped_count += result.result.get("skipped_large_files_count", 0)
                    skipped_files.extend(result.result.get("skipped_large_files", []))
        merged = {key: values[:limit], "truncated": truncated or len(values) > limit}
        if skipped_count:
            merged["skipped_large_files_count"] = skipped_count
            merged["skipped_large_files"] = [workspace.public_path(p) for p in skipped_files[:_MAX_SKIPPED_LARGE_FILES]]
        if not values:
            for result in (draft, reference):
                if result.success and (searched := result.result.get("searched_path")):
                    merged["searched_path"] = workspace.public_path(searched)
                    break
        return FuncToolResult(result=merged)

    @tool_contract(access="read", direct_call=True)
    def glob(self, pattern: str, path: str = ".") -> FuncToolResult:
        """Search draft models and authorized references with the existing result limit."""
        if self._is_reference_seed(path):
            return self._references.glob(pattern, self._reference_path(path))
        result = super().glob(pattern, path)
        if self._references is None:
            return result
        reference = self._references.glob(pattern, self._reference_path(path))
        return self._merge_search(result, reference, "files", 200)

    @tool_contract(access="read", direct_call=True)
    def grep(self, pattern: str, path: str = ".", include: str = "", case_sensitive: bool = True) -> FuncToolResult:
        """Search a draft or authorized reference file or directory by regex. Files over 100 MiB
        fail when targeted directly and are counted with sample paths when skipped in directories.
        """
        if self._references is None:
            return super().grep(pattern, path, include, case_sensitive)

        def is_file(tool: FilesystemFuncTool, target: str) -> bool:
            seed = tool._classify(target)
            if seed.zone == PathZone.HIDDEN or (tool.strict and seed.zone == PathZone.EXTERNAL):
                return False
            try:
                return S_ISREG(_file_access(seed).stat().st_mode)
            except OSError:
                return False

        ref_path = self._reference_path(path)
        reference_only = self._is_reference_seed(path)
        if not reference_only and is_file(self, path):
            result = super().grep(pattern, path, include, case_sensitive)
        elif reference_only or is_file(self._references, ref_path):
            result = self._references.grep(pattern, ref_path, include, case_sensitive)
        else:
            draft = super().grep(pattern, path, include, case_sensitive)
            reference = self._references.grep(pattern, ref_path, include, case_sensitive)
            return self._merge_search(draft, reference, "matches", _MAX_GREP_MATCHES)

        workspace = self.execution_scope.draft
        if result.error:
            result.error = workspace.paths.diagnostic(result.error)
        if result.success:
            if searched := result.result.get("searched_path"):
                result.result["searched_path"] = workspace.public_path(searched)
            if skipped := result.result.get("skipped_large_files"):
                result.result["skipped_large_files"] = [workspace.public_path(p) for p in skipped]
        return result
