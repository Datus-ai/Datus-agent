"""The CLI's scalar scope editor preserves existing grouped declarations."""

from types import SimpleNamespace
from unittest.mock import Mock

from datus.cli.sub_agent_wizard import SubAgentWizard
from datus.schemas.agent_models import ScopedContext, SubAgentConfig


def test_cli_preserves_grouped_scope_and_rejects_scalar_edits():
    data = SubAgentConfig.model_validate(
        {
            "system_prompt": "analyst",
            "scoped_context": {
                "datasource": "warehouse",
                "tables": '"sales"."Quarterly Orders", sales.orders',
                "metrics": 'Finance."Revenue"',
                "sqls": 'Finance."Daily SQL"',
                "tables_by_datasource": {"warehouse": "sales.orders"},
                "subjects_by_datasource": {"warehouse": [{"kind": "metric", "path": ["Finance", "Revenue"]}]},
                "legacy_subjects_by_datasource": {"warehouse": "Finance.Other"},
            },
        }
    )
    previous_scope = data.scoped_context.model_copy(deep=True)
    wizard = SubAgentWizard.__new__(SubAgentWizard)
    wizard.data = data
    wizard.step = 2
    wizard.name_buffer = SimpleNamespace(text="analyst")
    wizard.description_area = SimpleNamespace(text="Changed description")
    wizard.node_class_radio = SimpleNamespace(current_value="ask_metrics")
    wizard.catalogs_area = SimpleNamespace(text=wizard._normalize_scoped_text(previous_scope.tables))
    wizard.metrics_area = SimpleNamespace(text=wizard._normalize_scoped_text(previous_scope.metrics))
    wizard.sqls_area = SimpleNamespace(text=wizard._normalize_scoped_text(previous_scope.sqls))
    wizard.selected_tables = wizard.selected_metrics = wizard.selected_sqls = []
    wizard._show_error_dialog = Mock()

    wizard._collect_data()
    assert wizard._validate_step()
    assert ScopedContext.model_validate(wizard._export_result()["scoped_context"]) == previous_scope

    wizard.step = 3
    wizard.catalogs_area.text = previous_scope.tables
    wizard._collect_data()
    assert wizard._validate_step()

    for area, value in (
        (wizard.catalogs_area, 'sales."Other Orders"'),
        (wizard.metrics_area, "Private.Cost"),
        (wizard.sqls_area, "Private.Report"),
    ):
        original = area.text
        area.text = value
        wizard._collect_data()
        assert not wizard._validate_step()
        assert ScopedContext.model_validate(wizard._export_result()["scoped_context"]) == previous_scope
        area.text = original
