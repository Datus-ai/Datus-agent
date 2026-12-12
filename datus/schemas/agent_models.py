# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, StrictStr, ValidationInfo, field_validator

from datus.configuration.legacy_tool_names import expand_replaced_tools


class ScopedContextLists(BaseModel):
    tables: List[str] = Field(default_factory=list, description="Normalized table identifiers")
    metrics: List[str] = Field(default_factory=list, description="Normalized metric identifiers")
    sqls: List[str] = Field(default_factory=list, description="Normalized sql identifiers")

    def any(self) -> bool:
        return bool(self.tables or self.metrics or self.sqls)


class SubjectSelection(BaseModel):
    kind: Literal["metric", "reference_sql"]
    path: List[StrictStr] = Field(min_length=1)
    include_descendants: bool = False

    @field_validator("path")
    @classmethod
    def nonempty_parts(cls, path: List[str]) -> List[str]:
        if any(not part.strip() for part in path):
            raise ValueError("Subject path parts must not be empty")
        return path


class ScopedContext(BaseModel):
    datasource: Optional[str] = Field(default_factory=str, description="The datasource identifier")
    tables: Optional[str] = Field(default=None, init=True, description="Tables to be used by sub-agents")
    tables_by_datasource: Optional[Dict[str, str]] = Field(
        default=None,
        description="Per-datasource table scopes; when set, unlisted datasources are inaccessible",
    )
    subjects_by_datasource: Optional[Dict[str, List[SubjectSelection]]] = None
    # Migrated subject patterns retain their original matcher inside one datasource.
    legacy_subjects_by_datasource: Optional[Dict[str, str]] = None
    metrics: Optional[str] = Field(default=None, init=True, description="Metrics to be used by sub-agents")
    sqls: Optional[str] = Field(default=None, init=True, description="Reference SQL to be used by sub-agents")
    project_files: Optional[List[StrictStr]] = Field(default=None, description="Project-relative file paths or globs")

    @field_validator("project_files")
    @classmethod
    def validate_project_files(cls, value: Optional[List[str]]) -> Optional[List[str]]:
        """Normalize explicit file selections without changing legacy KB-scope semantics."""
        if value is None:
            return None
        result = []
        for item in value:
            item = item.strip()
            if not item:
                raise ValueError("Project file selections must not be empty")
            if item not in result:
                result.append(item)
        return result

    @property
    def is_empty(self) -> bool:
        """Whether no table, grouped datasource, metric, or SQL scope is configured."""
        return (
            self.tables_by_datasource is None
            and self.subjects_by_datasource is None
            and not self.tables
            and not self.metrics
            and not self.sqls
        )

    def as_lists(self) -> ScopedContextLists:
        def _split(value: Optional[str]) -> List[str]:
            if not value:
                return []
            tokens = [token.strip() for token in str(value).replace("\n", ",").split(",")]
            seen = set()
            normalized: List[str] = []
            for token in tokens:
                if token and token not in seen:
                    normalized.append(token)
                    seen.add(token)
            return normalized

        return ScopedContextLists(
            tables=_split(self.tables),
            metrics=_split(self.metrics),
            sqls=_split(self.sqls),
        )

    def merge_with(self, child: Optional["ScopedContext"]) -> "ScopedContext":
        return merge_scoped_contexts(self, child)


def merge_scoped_contexts(parent: Optional[ScopedContext], child: Optional[ScopedContext]) -> ScopedContext:
    """Whole-segment override: child wins iff it declares any KB field; otherwise inherit parent."""
    if child is not None and not child.is_empty:
        return child.model_copy()
    if parent is not None:
        return parent.model_copy()
    return ScopedContext()


class SubAgentConfig(BaseModel):
    db_read_only: Optional[bool] = None
    workspace_root: Optional[str] = None
    system_prompt: str = Field("", init=True, description="Name of sub agent")
    agent_description: Optional[str] = Field(default=None, init=True, description="Description of sub agent")
    node_class: Optional[str] = Field(
        default=None,
        init=True,
        description="Node class type for custom subagents: 'gen_sql' (default) or 'gen_visual_report'",
    )
    tools: str = Field(default="", init=True, description="Native tools to be used by sub-agents")

    @field_validator("tools", mode="before")
    @classmethod
    def normalize_tools(cls, value, info: ValidationInfo):
        # A replaced tool name (sub-agents built by the API, the editor or a
        # parent agent) becomes its successors here, as agent.yml's do on load.
        value = expand_replaced_tools(str(info.data.get("system_prompt") or ""), value)
        if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
            return ",".join(item.strip() for item in value if item.strip())
        return value

    mcp: str = Field(default="", init=True, description="MCP tools to be used by sub-agents")
    scoped_context: Optional[ScopedContext] = Field(
        default=None, init=True, description="Scoped context for sub-agents"
    )
    rules: List[str] = Field(default_factory=list, init=True, description="Rules to be used by sub-agents")
    prompt_version: Optional[str] = Field(default="1.0", init=True, description="System Prompt version")
    prompt_language: str = Field(default="en", init=True, description="System Prompt language")
    scoped_kb_path: Optional[str] = Field(default=None, init=True, description="Path to scoped KB storage")
    subagents: Optional[str] = Field(
        default=None, description="Comma-separated subagent types, or '*' for all (excluding self)"
    )

    class Config:
        populate_by_name = True

    @field_validator("subagents", mode="before")
    @classmethod
    def _normalize_subagents(cls, value: Any) -> Optional[str]:
        """Normalize the subagents field.

        - ``None`` / empty / blank strings collapse to ``None``.
        - Leading/trailing whitespace and duplicate entries are stripped.
        - If ``*`` appears anywhere, it is collapsed to the single canonical
          wildcard ``"*"`` (``*, foo`` -> ``"*"``).
        """
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError("subagents must be a string")
        stripped = value.strip()
        if not stripped:
            return None
        tokens: List[str] = []
        seen: set = set()
        for raw in stripped.split(","):
            tok = raw.strip()
            if not tok or tok in seen:
                continue
            seen.add(tok)
            tokens.append(tok)
        if not tokens:
            return None
        if "*" in tokens:
            return "*"
        return ",".join(tokens)

    def has_scoped_context(self) -> bool:
        return self.scoped_context and not self.scoped_context.is_empty

    def has_scoped_context_by(self, attr_name: str) -> bool:
        if self.scoped_context and hasattr(self.scoped_context, attr_name):
            return True
        return False

    def is_in_datasource(self, datasource: str) -> bool:
        """Check membership in grouped sources, or the legacy single datasource."""
        if not self.has_scoped_context():
            return False
        if self.scoped_context.tables_by_datasource is not None:
            return datasource in self.scoped_context.tables_by_datasource
        return datasource == self.scoped_context.datasource

    def with_effective_scoped_context(self, parent_sc: Optional[ScopedContext]) -> "SubAgentConfig":
        merged = merge_scoped_contexts(parent_sc, self.scoped_context)
        return self.model_copy(update={"scoped_context": merged})

    def as_payload(self, datasource: Optional[str] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "system_prompt": self.system_prompt,
            "prompt_version": self.prompt_version,
            "prompt_language": self.prompt_language,
            "agent_description": self.agent_description,
            "tools": self.tools,
            "mcp": self.mcp,
            "rules": list(self.rules or []),
        }

        if self.node_class:
            payload["node_class"] = self.node_class

        if self.subagents is not None:
            payload["subagents"] = self.subagents

        # scoped_kb_path is deprecated: sub-agents now use the shared global
        # storage with WHERE filters, so we no longer persist this field.

        if self.has_scoped_context():
            ctx = self.scoped_context.model_copy(update={"datasource": datasource})
            payload["scoped_context"] = ctx.model_dump(exclude_none=True)

        return payload

    @property
    def tool_list(self) -> List[str]:
        if not self.tools or not self.tools.strip():
            return []
        return [tool.strip() for tool in self.tools.split(",") if tool.strip()]

    @property
    def subagent_list(self) -> List[str]:
        """Parse subagents field into a list. Returns empty list for None/empty, ['*'] for '*'."""
        if not self.subagents or not self.subagents.strip():
            return []
        return [s.strip() for s in self.subagents.split(",") if s.strip()]
