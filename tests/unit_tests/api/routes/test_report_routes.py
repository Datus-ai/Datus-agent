# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
"""HTTP producer/consumer contract for lightweight report previews."""

import json
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from datus.api.deps import get_datus_service
from datus.api.routes.report_routes import router
from datus.api.services.report_service import ReportService


def test_report_detail_and_post_query_share_the_saved_artifact(tmp_path):
    report = tmp_path / "reports" / "sales"
    (report / "render").mkdir(parents=True)
    (report / "queries").mkdir()
    (report / "render" / "app.jsx").write_text("export default () => null")
    (report / "manifest.json").write_text(
        json.dumps(
            {
                "slug": "sales",
                "kind": "report",
                "name": "Sales",
                "description": "Saved sales",
                "created_at": "2026-11-30",
            }
        )
    )
    (report / "queries" / "total.json").write_text(
        json.dumps(
            {
                "executed_at": "2026-11-30",
                "datasource_id": "ds1",
                "row_count": 1,
                "columns": [{"name": "amount", "type": "number"}],
                "rows": [{"amount": 42}],
            }
        )
    )
    (report / "queries" / "total.sql").write_text("SELECT 42 AS amount")
    service = SimpleNamespace(agent_config=SimpleNamespace(project_root=str(tmp_path)), report=ReportService())
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_datus_service] = lambda: service
    with TestClient(app) as client:
        detail = client.get("/api/v1/report/detail", params={"slug": "sales"}).json()
        assert detail["success"] is True
        metadata = json.loads(
            next(file["content"] for file in detail["data"]["files"] if file["path"] == "queries/total.json")
        )
        assert metadata["row_count"] == 1
        assert "rows" not in metadata
        result = client.post("/api/v1/report/query", json={"report_slug": "sales", "query_slug": "total"}).json()
        assert result["success"] is True
        assert result["data"]["rows"] == [{"amount": 42}]
        assert result["data"]["sql"] == "SELECT 42 AS amount"
        invalid = client.post("/api/v1/report/query", json={"report_slug": "sales", "query_slug": "../secret"})
        assert invalid.status_code == 422
        missing = client.post("/api/v1/report/query", json={"report_slug": "sales", "query_slug": "missing"}).json()
        assert missing["success"] is False
        assert missing["errorCode"] == "REPORT_QUERY_NOT_FOUND"
