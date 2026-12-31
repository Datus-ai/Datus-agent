# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""OntologyAnalystAgenticNode: metric and record questions over an Apache Ossie ontology."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode
from datus.schemas.ontology_analyst_agentic_node_models import OntologyAnalystNodeResult
from datus.tools.func_tool.filesystem_tools import SkillFilesystemFuncTool
from datus.tools.func_tool.fs_path_policy import PathAllowlist
from datus.tools.registry.dosi_catalog import DOSI_ONTOLOGY_GROUPS, dosi_tool_ids
from datus.tools.semantic_tools.dosi.engine import binding_supports_ontology
from datus.utils.loggings import get_logger

logger = get_logger(__name__)


class OntologyAnalystAgenticNode(AskMetricsAgenticNode):
    """AskMetrics plus the datasource's ontology: concepts, roles, value domains and record queries.

    Ontologies live in ``subject/ontology/`` beside the mapping documents that
    bind them to semantic models; each mapping reaches its model under
    ``subject/semantic_models/<datasource>/`` by ``semantic_model_ref.iri``.
    Without a mapping onto this datasource the node refuses to run and points
    to ``ask_metrics``; it never degrades silently.
    """

    NODE_NAME = "ontology_analyst"
    REQUIRED_SKILLS = "dosi-query, dosi-ontology"
    result_class = OntologyAnalystNodeResult
    SEMANTIC_TOOL_GROUPS = DOSI_ONTOLOGY_GROUPS
    METRICS_ONLY = False
    FALLBACK_PROMPT_TEMPLATE = "ontology_analyst_system"
    CONCEPT_CATALOG_PROMPT_LIMIT = 60
    DEFAULT_TOOLS = (
        *dosi_tool_ids(DOSI_ONTOLOGY_GROUPS),
        "context_search_tools.search_metrics",
        "filesystem_tools.read_file",
    )

    def _setup_readers(self) -> None:
        """Set up what AskMetrics reads with, ontologies enabled, then load the concept catalog.

        A missing or unloadable ontology is recorded as ``startup_error`` rather than raised.
        """
        self.concept_catalog: Dict[str, Any] = {}
        self.concept_catalog_mode: str = "none"
        self.concept_catalog_count: int = 0
        self.concept_catalog_prompt: str = ""
        super()._setup_readers()
        if not self.agent_config or self.startup_error or not self.semantic_tools:
            return
        self._ontology_version = self.semantic_tools.visible_catalog_version(None)
        self.startup_error = self._prepare_ontology()
        if self.startup_error:
            logger.warning("OntologyAnalyst unavailable: %s", self.startup_error)

    def _readers_changed(self, context: tuple[str, list[str], dict | None]) -> bool:
        return super()._readers_changed(context) or (
            self.semantic_tools is not None
            and self.semantic_tools.visible_catalog_version(None) != self._ontology_version
        )

    def _make_filesystem_tool(self, **kwargs):
        """``read_file`` on its own is there for the reference files of skills. A
        configuration that grants more of the file tools grants the project's files."""
        granted = {pattern for pattern in self._configured_tool_patterns() if pattern.startswith("filesystem_tools")}
        if granted == {"filesystem_tools.read_file"}:
            # No root of the host's: the skills loaded so far are added to this list at each call.
            kwargs.update(tool_cls=SkillFilesystemFuncTool, path_allowlist=PathAllowlist())
        return super()._make_filesystem_tool(**kwargs)

    def _prepare_ontology(self) -> Optional[str]:
        """Load the ontology catalog; return why the node cannot run, or None."""
        if not binding_supports_ontology():
            return (
                "the installed dosi-engine binding cannot describe ontologies; "
                "upgrade dosi-engine to a build whose Engine has describe() and paths()"
            )
        runtime = self.semantic_tools.runtime
        if runtime is None:
            return self.semantic_tools._runtime_unavailable_message()

        datasource = getattr(runtime, "datasource", None) or ""
        ontology_dir = self._ontology_dir()
        try:
            has_ontology = runtime.has_ontology()
        except Exception as exc:  # noqa: BLE001 - reported as the startup error
            return f"failed to load the ontology for datasource {datasource!r}: {exc}"
        if not has_ontology:
            missing = (
                f"no ontology for datasource {datasource!r}: no mapping document under {ontology_dir} names a model "
                f"under subject/semantic_models/{datasource}/ by semantic_model_ref.iri"
            )
            # The directory is project-wide: these files may belong to any
            # datasource, so they are listed as unbound, not as this one's.
            unpaired = runtime.unpaired_ontologies()
            if unpaired:
                names = ", ".join(Path(path).name for path in unpaired)
                return (
                    f"{missing}. File(s) {names} under {ontology_dir} could not be bound to a semantic model; "
                    "give each mapping document a semantic_model_ref.iri naming its model file by relative path "
                    "(../semantic_models/<datasource>/<model>.yaml), reference every ontology from a mapping, "
                    "and keep only ontology and mapping documents in this directory. "
                    "Or use ask_metrics for metric questions."
                )
            return f"{missing}. Add an ontology and a mapping document onto one of its models, or use ask_metrics."

        from datus.utils.async_utils import run_async

        try:
            catalog = run_async(runtime.describe())
        except Exception as exc:  # noqa: BLE001 - reported as the startup error
            return f"failed to describe the ontology for datasource {datasource!r}: {exc}"
        self._set_concept_catalog(catalog if isinstance(catalog, dict) else {})
        return None

    def _ontology_dir(self) -> str:
        path_manager = getattr(self.agent_config, "path_manager", None)
        if path_manager is None:
            return "subject/ontology"
        return str(path_manager.ontology_dir)

    @staticmethod
    def _catalog_concepts(catalog: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Concept rows of one catalog, or of every catalog in a multi-ontology payload."""
        if isinstance(catalog.get("ontologies"), list):
            rows: List[Dict[str, Any]] = []
            for entry in catalog["ontologies"]:
                if isinstance(entry, dict):
                    rows.extend(OntologyAnalystAgenticNode._catalog_concepts(entry))
            return rows
        concepts = catalog.get("concepts")
        if isinstance(concepts, list):
            return [row for row in concepts if isinstance(row, dict)]
        for value in catalog.values():
            if isinstance(value, list) and value and all(isinstance(row, dict) and "name" in row for row in value):
                return list(value)
        return []

    def _set_concept_catalog(self, catalog: Dict[str, Any]) -> None:
        concepts = self._catalog_concepts(catalog)
        self.concept_catalog = catalog
        self.concept_catalog_count = len(concepts)
        limit = self._resolve_positive_int("concept_catalog_prompt_limit", self.CONCEPT_CATALOG_PROMPT_LIMIT)
        if not catalog:
            self.concept_catalog_mode = "none"
            self.concept_catalog_prompt = ""
        elif len(concepts) <= limit:
            self.concept_catalog_mode = "full"
            self.concept_catalog_prompt = json.dumps(catalog, ensure_ascii=False, indent=2, default=str)
        else:
            self.concept_catalog_mode = "partial"
            excerpt = {
                "concept_names": [str(row.get("name")) for row in concepts],
                "total_concepts": len(concepts),
            }
            self.concept_catalog_prompt = json.dumps(excerpt, ensure_ascii=False, indent=2, default=str)

    def _resolve_positive_int(self, key: str, default: int) -> int:
        raw = self.node_config.get(key, default)
        if isinstance(raw, bool):
            return default
        try:
            value = int(raw)
        except (TypeError, ValueError):
            logger.warning("Invalid ontology_analyst %s=%r; using default %s", key, raw, default)
            return default
        return value if value > 0 else default

    def _system_prompt_snapshot_meta(self, prompt_version: Optional[str]) -> Dict[str, str]:
        meta = super()._system_prompt_snapshot_meta(prompt_version)
        meta["concept_catalog_sha256"] = hashlib.sha256(self.concept_catalog_prompt.encode("utf-8")).hexdigest()
        return meta

    def _extra_prompt_context(self) -> Dict[str, Any]:
        return {
            "concept_catalog_mode": self.concept_catalog_mode,
            "concept_catalog_count": self.concept_catalog_count,
            "concept_catalog_prompt": self.concept_catalog_prompt,
        }
