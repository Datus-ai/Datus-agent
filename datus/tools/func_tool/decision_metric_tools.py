# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Resolve metric exploration against the models frozen when a decision task was created."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from datus.storage.metric.store import normalize_metric_name
from datus.tools.func_tool.base import FuncToolResult, tool_schema
from datus.tools.func_tool.semantic_tools import SemanticTools
from datus.tools.registry.contracts import tool_contract

if TYPE_CHECKING:
    from datus.agent.node.configurable_scope import ConfigurableScope


class _SnapshotSemanticTools(SemanticTools):
    """One query uses one frozen model, without a project KB or a persistent results cache."""

    def __init__(self, *args: Any, subject_paths: dict[str, list[str]], **kwargs: Any):
        self.subject_paths = subject_paths
        super().__init__(*args, **kwargs)

    def _metric_subject_paths(self, path: list[str] | None) -> dict[str, list[str]]:
        return {name: parts for name, parts in self.subject_paths.items() if not path or parts[: len(path)] == path}

    def _cache_query_metrics_result(self, *args: Any, **kwargs: Any) -> None:
        # Results are returned directly. No result ID can outlive this request.
        return None


class DecisionMetricTools:
    permission_category = "semantic_tools"

    def __init__(self, scope: ConfigurableScope):
        self.scope = scope
        asset = scope.config.sub_agent_config(scope.name)["decision_context"]["semantic_asset"]
        self.models = {model["uid"]: model for model in asset["models"]}
        self.metrics = {metric["uid"]: metric for metric in asset["metrics"]}

    @tool_contract(access="read", direct_call=True)
    def list_metrics(self, offset: int = 0, limit: int = 100) -> FuncToolResult:
        """List selected metric UIDs, names, Hub paths, owning model UIDs and bound datasource IDs."""
        rows = [
            {**metric, "datasourceId": self.models[metric["nodeUid"]]["datasourceId"]}
            for metric in self.metrics.values()
            if self.models[metric["nodeUid"]]["datasourceId"] in self.scope.datasources
        ]
        start = max(0, offset)
        return FuncToolResult(result={"metrics": rows[start : start + max(1, limit)], "total": len(rows)})

    @contextmanager
    def _selected_model(self, uids: list[str]) -> Iterator[tuple[SemanticTools, list[str]]]:
        if not uids or any(uid not in self.metrics for uid in uids):
            raise ValueError("Choose metric UIDs from list_metrics.")
        selected = [self.metrics[uid] for uid in uids]
        model = self.models[selected[0]["nodeUid"]]
        if any(metric["nodeUid"] != model["uid"] for metric in selected):
            raise ValueError("Query each frozen model separately.")
        source = model["datasourceId"]
        path = (self.scope.root / model["path"]).resolve()
        if (
            source not in self.scope.datasources
            or not self.scope.allows_file(path)
            or not path.is_relative_to(self.scope.root / "subject/semantic_models")
        ):
            raise ValueError("The selected model is outside this task's scope.")
        content = path.read_bytes()
        if sha256(content).hexdigest() != model["contentHash"]:
            raise ValueError("The selected model no longer matches the frozen snapshot.")
        # The native engine can migrate an older document on open. Give it a
        # private working copy even for definition reads and compile-only calls.
        with TemporaryDirectory(prefix="datus-decision-model-") as directory:
            copy = Path(directory) / path.name
            copy.write_bytes(content)
            tools = _SnapshotSemanticTools(
                self.scope.config,
                runtime_db_context_provider=lambda: {"datasource": source},
                semantic_model_path_provider=lambda: str(copy),
                subject_paths={normalize_metric_name(m["name"]): m["path"].split("/")[:-1] for m in selected},
                initialize_runtime=False,
            )
            yield tools, [metric["name"] for metric in selected]

    @tool_contract(access="read", direct_call=True)
    def get_metric(self, metric_uid: str) -> FuncToolResult:
        """Describe a selected metric by UID, including its expression, dimensions and time grain."""
        with self._selected_model([metric_uid]) as (tools, names):
            return tools.get_metric(names[0])

    @tool_schema(strict_mode=False)
    @tool_contract(access="read", direct_call=True)
    def query_metrics(
        self,
        metric_uids: list[str],
        dimensions: list[str] | None = None,
        time_start: str | None = None,
        time_end: str | None = None,
        time_granularity: str | None = None,
        where: str | None = None,
        context_filter: str | None = None,
        order_by: list[str] | None = None,
        limit: int | None = None,
        params: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> FuncToolResult:
        """Query selected metric UIDs from one model on its bound datasource. The end date is exclusive.
        Use get_metric for dimension names, grain and parameter bindings. Set dry_run to return the compiled SQL.
        """
        with self._selected_model(metric_uids) as (tools, names):
            return tools.query_metrics(
                metrics=names,
                dimensions=dimensions,
                time_start=time_start,
                time_end=time_end,
                time_granularity=time_granularity,
                where=where,
                context_filter=context_filter,
                order_by=order_by,
                limit=limit,
                params=params,
                dry_run=dry_run,
            )
