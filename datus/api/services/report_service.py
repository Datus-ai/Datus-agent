"""Report artifact reader.

Walks ``reports/<slug>/`` produced by the ``gen_visual_report``
subagent and returns a flat ``files`` list plus the parsed
``manifest`` — the bundle the ``@datus/web-artifact-render`` viewer
consumes.

This service is the canonical implementation. An optional SaaS host
can layer publication-side enrichment on top and own publish, both of
which require a Postgres schema that has no agent-only counterpart.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path
from typing import List, Optional

from anyio import CapacityLimiter, to_thread
from anyio.lowlevel import RunVar

from datus.api.models.base_models import Result
from datus.api.models.report_models import ArtifactFile, ReportDetail
from datus.configuration.agent_config import AgentConfig
from datus.schemas.artifact_manifest import ArtifactManifest
from datus.utils.artifact_files import iter_artifact_files
from datus.utils.artifact_preview import read_preview_file, report_query_result
from datus.utils.loggings import get_logger

logger = get_logger(__name__)

# Same shape as the SaaS-side ``visual_reports.slug`` column constraint.
REPORT_SLUG_RE = re.compile(r"^[a-z0-9_]{1,80}$")


# Share each read budget across all report service instances on this event loop.
_report_slots = RunVar[CapacityLimiter]("report_bundle_slots")
_report_query_slots = RunVar[CapacityLimiter]("report_query_slots")


def _report_slots_for_loop() -> CapacityLimiter:
    slots = _report_slots.get(None)
    if slots is None:
        slots = CapacityLimiter(2)
        _report_slots.set(slots)
    return slots


def _report_query_slots_for_loop() -> CapacityLimiter:
    slots = _report_query_slots.get(None)
    if slots is None:
        slots = CapacityLimiter(4)
        _report_query_slots.set(slots)
    return slots


def _resolve_report_dir(project_files_root: Path, report_slug: str) -> Optional[Path]:
    """Resolve ``<project_files_root>/reports/<slug>`` safely.

    Returns ``None`` when the slug fails the regex or when the resolved
    path escapes ``reports/`` (defence-in-depth against symlinks pointing
    outside the workspace). Callers map ``None`` to the
    ``INVALID_REPORT_SLUG`` error code.
    """
    if not REPORT_SLUG_RE.fullmatch(report_slug or ""):
        return None
    report_dir = (project_files_root / "reports" / report_slug).resolve()
    reports_root = (project_files_root / "reports").resolve()
    # ``Path.is_relative_to`` is OS-agnostic — the previous
    # ``str(...).startswith(... + "/")`` form only worked on POSIX.
    if report_dir != reports_root and not report_dir.is_relative_to(reports_root):
        return None
    return report_dir


def _iter_artifact_files(artifact_dir: Path) -> List[Path]:
    return iter_artifact_files(artifact_dir, "report")


class ReportService:
    """Service for ``GET /api/v1/report/detail``.

    Constructed per-project (cached by ``DatusService``); safe to share
    across requests for the same project.
    """

    def __init__(self, agent_config: Optional[AgentConfig] = None):
        # ``agent_config`` is accepted for parity with the other agent
        # services (and so the same constructor signature works whether
        # the caller has the config or not). The current contract doesn't
        # need it for ``get_detail`` — bundle assembly is purely on-disk.
        self.agent_config = agent_config

    # -- detail --------------------------------------------------------------

    async def get_detail(
        self,
        *,
        project_files_root: Path,
        report_slug: str,
        include_query_results: bool = False,
    ) -> Result[ReportDetail]:
        """Load the on-disk artifact bundle for a report slug.

        Returns the slim agent-side :class:`ReportDetail`; a SaaS host
        that needs publication-side fields layers them on via its own
        subclass.
        """
        async with _report_slots_for_loop():
            return await self._read_detail(project_files_root, report_slug, include_query_results)

    @staticmethod
    async def _read_detail(
        project_files_root: Path, report_slug: str, include_query_results: bool
    ) -> Result[ReportDetail]:
        return await to_thread.run_sync(
            ReportService._read_detail_sync, project_files_root, report_slug, include_query_results
        )

    @staticmethod
    def _read_detail_sync(
        project_files_root: Path, report_slug: str, include_query_results: bool
    ) -> Result[ReportDetail]:
        report_dir = _resolve_report_dir(project_files_root, report_slug)
        if report_dir is None:
            return Result(
                success=False,
                errorCode="INVALID_REPORT_SLUG",
                errorMessage=(
                    f"report_slug must match {REPORT_SLUG_RE.pattern} and resolve under the project's reports/"
                ),
            )

        app_jsx_path = report_dir / "render" / "app.jsx"
        manifest_path = report_dir / "manifest.json"

        if not app_jsx_path.is_file():
            return Result(
                success=False,
                errorCode="REPORT_NOT_FOUND",
                errorMessage=f"report {report_slug!r} not found",
            )

        if not manifest_path.is_file():
            return Result(
                success=False,
                errorCode="REPORT_NOT_FOUND",
                errorMessage=f"reports/{report_slug}/manifest.json is missing",
            )

        try:
            manifest_text = manifest_path.read_text("utf-8")
            manifest = ArtifactManifest.model_validate(json.loads(manifest_text))
        except Exception as exc:
            logger.exception("Corrupt manifest.json for %s: %s", report_slug, exc)
            return Result(
                success=False,
                errorCode="REPORT_NOT_FOUND",
                errorMessage=f"reports/{report_slug}/manifest.json is corrupt: {exc}",
            )

        try:
            file_paths = _iter_artifact_files(report_dir)
        except OSError as exc:
            logger.exception("Failed walking reports/%s: %s", report_slug, exc)
            return Result(success=False, errorCode="REPORT_NOT_FOUND", errorMessage=str(exc))

        files: List[ArtifactFile] = []
        app_jsx_seen = False

        for path in file_paths:
            try:
                content = (
                    path.read_bytes().decode("utf-8")
                    if include_query_results
                    else read_preview_file(path, path.relative_to(report_dir).as_posix())
                )
            except (OSError, ValueError) as exc:
                logger.exception("Failed reading artifact file %s for %s: %s", path, report_slug, exc)
                return Result(success=False, errorCode="REPORT_NOT_FOUND", errorMessage=str(exc))
            rel = path.relative_to(report_dir).as_posix()
            files.append(ArtifactFile(path=rel, content=content))
            if rel == "render/app.jsx":
                app_jsx_seen = True

        if not app_jsx_seen:
            # The existence probe above passed but the file didn't make it
            # into the returned bundle — almost always means a tight byte
            # cap dropped it. Fail loudly: the renderer can't bootstrap
            # without it and a partial bundle is worse than an explicit
            # error.
            return Result(
                success=False,
                errorCode="REPORT_NOT_FOUND",
                errorMessage="render/app.jsx missing from bundle",
            )

        try:
            mtime = app_jsx_path.stat().st_mtime
            created_at: Optional[str] = _dt.datetime.fromtimestamp(mtime, tz=_dt.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
        except OSError:
            created_at = None

        return Result(
            success=True,
            data=ReportDetail(
                slug=report_slug,
                name=manifest.name,
                description=manifest.description,
                manifest=manifest,
                created_at=created_at,
                files=files,
            ),
        )

    async def run_query(self, *, project_files_root: Path, report_slug: str, query_slug: str) -> Result[dict]:
        """Read a saved report result; never execute SQL or accept a filesystem path."""
        report_dir = _resolve_report_dir(project_files_root, report_slug)
        if report_dir is None:
            return Result(success=False, errorCode="INVALID_REPORT_SLUG", errorMessage="Invalid report slug")
        if not re.fullmatch(r"[a-z0-9_]{1,64}", query_slug):
            return Result(success=False, errorCode="INVALID_QUERY_SLUG", errorMessage="Invalid query slug")

        def read_result():
            files = {}
            for suffix in (".json", ".sql", ".metric.json"):
                path = report_dir / "queries" / (query_slug + suffix)
                if not path.resolve().is_relative_to(report_dir) or not path.is_file():
                    continue
                files["queries/" + path.name] = path.read_text(encoding="utf-8")
            return report_query_result(files, query_slug)

        try:
            result = await to_thread.run_sync(read_result, limiter=_report_query_slots_for_loop())
            return Result(success=True, data=result)
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Cannot read report query %s/%s: %s", report_slug, query_slug, exc)
            return Result(
                success=False,
                errorCode="REPORT_QUERY_NOT_FOUND",
                errorMessage="Saved report query is missing or invalid",
            )
