# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Author one decision against a task's effective metric selection."""

from collections.abc import Callable
from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from datus.tools.func_tool.base import FuncToolResult, tool_schema
from datus.tools.registry.contracts import tool_contract

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _Fields(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DecisionBindings(_Fields):
    model_uid: Text
    metric_uids: list[Text] = Field(min_length=1, description="Metrics read by the rule in this frozen model.")


class DecisionAction(_Fields):
    action: Text = Field(description="Action or explicit no-follow-up outcome.")
    requires_action: bool = Field(description="False for outcomes that require no human follow-up.")
    handler: Text
    approval_required: bool


class ReviewMeasure(_Fields):
    metric_uid: Text
    direction: Literal["increase", "decrease", "stable"]


class DecisionContract(_Fields):
    subject: Text = Field(description="Exact subject identifier of the for clause")
    subject_key: Text
    outcomes: dict[Text, DecisionAction] = Field(min_length=1)
    expects: list[Text] = Field(min_length=1, description="Exact expect expressions, without the expect keyword")
    success_metrics: list[ReviewMeasure] = Field(min_length=1)
    guardrail_metrics: list[ReviewMeasure]
    baseline: Text
    comparison_group: Text
    observation_days: int = Field(gt=0)
    population: Text
    as_of: date
    thresholds: dict[Text, int | float | str | bool | None] = Field(
        description="Confirmed parameter names and defaults"
    )
    owner_source: Text


class DecisionAuthoringTools:
    permission_category = "decision_tools"

    def __init__(self, publish: Callable[..., dict], asset: dict):
        self.publish = publish
        self.metrics = {row["uid"]: row["nodeUid"] for row in asset["metrics"]}

    @tool_schema(strict_mode=False)
    @tool_contract(access="write", direct_call=False)
    def generate_decision(
        self,
        code: str,
        contract: DecisionContract,
        bindings: DecisionBindings,
        locale: Text,
        labels: dict[str, Text],
        base_version_id: str | None = None,
    ) -> FuncToolResult:
        """Validate and save one static Dosi decision. Supply the agreed contract and localized display names
        keyed by stable identifiers. Use the previous version ID when revising. Returns a version card or diagnostics.
        """
        review = [*contract.success_metrics, *contract.guardrail_metrics]
        if any(self.metrics.get(uid) != bindings.model_uid for uid in bindings.metric_uids) or any(
            m.metric_uid not in self.metrics for m in review
        ):
            response = {"diagnostics": [{"code": "metric_scope", "message": "Choose metrics from the task selection."}]}
        else:
            response = self.publish(
                code=code,
                contract=contract.model_dump(mode="json"),
                bindings=bindings.model_dump(),
                locale=locale,
                labels=labels,
                base_version_id=base_version_id,
            )
        if diagnostics := response.get("diagnostics"):
            return FuncToolResult(success=0, error=diagnostics[0]["message"], result=response)
        return FuncToolResult(result=response)
