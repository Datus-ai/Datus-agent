"""HTTP coverage for data source selection on semantic context routes."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from datus.api.auth.context import AppContext
from datus.api.deps import get_datus_service
from datus.api.models.base_models import Result
from datus.api.routes.explorer_routes import router
from datus.api.services.explorer_service import ExplorerService

SUBJECT_PATH = ["Finance", "Revenue"]
PRIMARY = "IK_mysql"
SECONDARY = "renjie_SR"
SUB_AGENT = "analyst"
POLICY_CONTEXT = {"reader": "workspace-member"}


@pytest.fixture
def explorer_routes():
    primary = Mock(spec=ExplorerService)
    secondary = Mock(spec=ExplorerService)
    scoped = Mock(spec=ExplorerService)

    def explorer_for(sub_agent=None, *, datasource_id=None):
        if sub_agent == SUB_AGENT and datasource_id in (None, PRIMARY):
            return scoped
        return {None: primary, PRIMARY: primary, SECONDARY: secondary}[datasource_id]

    service = SimpleNamespace(
        explorer=primary,
        explorer_for=explorer_for,
        agent_config=SimpleNamespace(current_datasource=PRIMARY, datasource_configs={PRIMARY: {}, SECONDARY: {}}),
        has_sub_agent=lambda name: name == SUB_AGENT,
    )

    def authenticate(request: Request):
        request.state.app_context = AppContext(
            sub_agent_name=request.headers.get("x-test-subagent"),
            policy_context=POLICY_CONTEXT,
        )
        return service

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_datus_service] = authenticate
    with TestClient(app) as client:
        yield client, primary, secondary, scoped


@pytest.mark.parametrize(
    "route, operation, response_fields, field, value_template",
    [
        ("metric", "get_metric", {"name": "Revenue"}, "yaml", "description: {}"),
        ("metric/dimensions", "get_metric_dimensions", {}, "metric", "Revenue in {}"),
        (
            "reference_sql",
            "get_reference_sql",
            {"name": "Revenue", "sql": "SELECT 1", "summary": ""},
            "search_text",
            "{}",
        ),
    ],
    ids=["metric-detail", "metric-dimensions", "reference-sql-detail"],
)
def test_subject_read_uses_the_named_source(explorer_routes, route, operation, response_fields, field, value_template):
    client, primary, secondary, _ = explorer_routes
    for explorer, datasource in ((primary, PRIMARY), (secondary, SECONDARY)):
        getattr(explorer, operation).return_value = Result(
            success=True, data={**response_fields, field: value_template.format(datasource)}
        )

    response = client.post(f"/api/v1/subject/{route}", json={"subject_path": SUBJECT_PATH, "datasource_id": SECONDARY})

    assert response.status_code == 200
    assert response.json()["data"][field] == value_template.format(SECONDARY)
    getattr(primary, operation).assert_not_awaited()


def test_metric_preview_uses_the_named_source_under_the_request_policy(explorer_routes):
    client, primary, secondary, _ = explorer_routes
    primary.preview_metric.return_value = Result(success=True, data={"metric": "Revenue", "database": PRIMARY})
    secondary.preview_metric.return_value = Result(success=True, data={"metric": "Revenue", "database": SECONDARY})

    response = client.post(
        "/api/v1/subject/metric/preview", json={"subject_path": SUBJECT_PATH, "datasource_id": SECONDARY}
    )

    assert response.status_code == 200
    assert response.json()["data"]["database"] == SECONDARY
    assert secondary.preview_metric.await_args.kwargs["policy_context"] == POLICY_CONTEXT
    primary.preview_metric.assert_not_awaited()


@pytest.mark.parametrize(
    "route, operation, body",
    [
        ("create", "create_directory", {}),
        ("rename", "rename_subject", {"type": "metric", "new_subject_path": ["Finance", "Net Revenue"]}),
        ("metric/create", "create_metric", {"yaml": "name: Revenue"}),
        ("metric/edit", "edit_metric", {"yaml": "name: Revenue"}),
        (
            "reference_sql/create",
            "create_reference_sql",
            {"name": "Revenue", "sql": "SELECT 1", "summary": "", "search_text": ""},
        ),
        (
            "reference_sql/edit",
            "edit_reference_sql",
            {"name": "Revenue", "sql": "SELECT 1", "summary": "", "search_text": ""},
        ),
    ],
    ids=["create-directory", "rename-metric", "create-metric", "edit-metric", "create-sql", "edit-sql"],
)
def test_subject_write_uses_only_the_named_source(explorer_routes, route, operation, body):
    client, primary, secondary, _ = explorer_routes
    getattr(primary, operation).return_value = Result(success=True, data={"written_in": PRIMARY})
    write = getattr(secondary, operation)
    write.return_value = Result(success=True, data={"written_in": SECONDARY})

    response = client.post(
        f"/api/v1/subject/{route}", json={**body, "subject_path": SUBJECT_PATH, "datasource_id": SECONDARY}
    )

    assert response.status_code == 200
    assert response.json()["data"] == {"written_in": SECONDARY}
    assert write.await_args.args[0].subject_path == SUBJECT_PATH
    getattr(primary, operation).assert_not_awaited()


@pytest.mark.parametrize("sub_agent", [None, SUB_AGENT], ids=["project", "subagent"])
def test_subject_read_without_datasource_keeps_its_existing_scope(explorer_routes, sub_agent):
    client, primary, _, scoped = explorer_routes
    primary.get_metric.return_value = Result(success=True, data={"name": "Revenue", "yaml": "description: project"})
    scoped.get_metric.return_value = Result(success=True, data={"name": "Revenue", "yaml": "description: subagent"})
    headers = {"x-test-subagent": sub_agent} if sub_agent else {}

    response = client.post("/api/v1/subject/metric", json={"subject_path": SUBJECT_PATH}, headers=headers)

    assert response.status_code == 200
    assert response.json()["data"]["yaml"] == ("description: subagent" if sub_agent else "description: project")


@pytest.mark.parametrize(
    "datasource, sub_agent",
    [("cjld2cjxh0000qzrmn831i7rn", None), (SECONDARY, SUB_AGENT)],
    ids=["opaque-database-id", "other-source-for-scoped-reader"],
)
def test_subject_read_rejects_unavailable_source(explorer_routes, datasource, sub_agent):
    client, primary, secondary, scoped = explorer_routes
    for explorer in (primary, secondary, scoped):
        explorer.get_metric.return_value = Result(success=True, data={"name": "Revenue", "yaml": "name: Revenue"})
    headers = {"x-test-subagent": sub_agent} if sub_agent else {}

    response = client.post(
        "/api/v1/subject/metric", json={"subject_path": SUBJECT_PATH, "datasource_id": datasource}, headers=headers
    )

    assert response.status_code == 400
    for explorer in (primary, secondary, scoped):
        explorer.get_metric.assert_not_awaited()
