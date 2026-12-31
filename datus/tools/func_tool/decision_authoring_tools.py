"""Project decision authoring tools for local and hosted projects."""

import re
from collections.abc import Callable
from datetime import date
from typing import Any

from datus.schemas.decision import DecisionLabels, Evaluation
from datus.tools.decision_files import DecisionFiles
from datus.tools.func_tool.base import FuncToolResult, tool_schema
from datus.tools.registry.contracts import tool_contract
from datus.tools.semantic_tools.dosi import decision


def _validate_presentation(labels: dict[str, Any], view: dict[str, Any]) -> None:
    display = DecisionLabels.model_validate(labels)
    conditions = set()
    outcomes = set()
    paths = set()

    def visit(tree):
        if "branches" in tree:
            for branch in [*tree["branches"], tree["else"]]:
                visit(branch)
            return
        paths.add(tree["id"])
        if tree.get("if"):
            conditions.add(tree["id"])
        if "then" in tree:
            visit(tree["then"])
        else:
            outcomes.add(tree["outcome"]["name"])

    visit(view["tree"])
    missing = outcomes - display.names.keys()
    if missing:
        raise ValueError(f"Provide plain-language outcome names in labels.names for {sorted(missing)}.")
    if not conditions <= display.rules.keys() <= paths:
        raise ValueError(f"Use the ordered condition IDs {sorted(conditions)} for labels.rules.")
    schema = view["paramSchema"]
    if display.parameters.keys() != schema.keys():
        raise ValueError(f"Provide labels.parameters for exactly {list(schema)}.")
    for key, param in display.parameters.items():
        if param.format == "percent" and schema[key]["type"] != "number":
            raise ValueError(f"Percent requires a numeric parameter: {key}")
        # A fallback can describe the inclusive complement of a strict condition.
        if param.comparison in {"gt", "lt"}:
            placeholder = re.escape("{" + key + "}")
            inclusive = (
                rf"(?:至少|至多|不少于|不超过|不低于|不高于|\bat (?:least|most))\s*{placeholder}"
                rf"|{placeholder}\s*(?:以上|以下|或更多|or more\b|or less\b)"
            )
            if any(re.search(inclusive, display.rules[branch], re.IGNORECASE) for branch in conditions):
                raise ValueError(
                    f"Use strict wording for {key} ({param.comparison}) in rules. Equality does not count."
                )
    for text in display.rules.values():
        remaining = re.sub(r"\{([a-zA-Z_]\w*)\}", lambda m: "" if m[1] in schema else m[0], text)
        if "{" in remaining or "}" in remaining:
            raise ValueError(f"Use only declared parameter placeholders like {{threshold}} in rules: {text}")


class DecisionAuthoringTools:
    permission_category = "artifact_tools"

    def __init__(self, files: DecisionFiles, language: str | None = None):
        self.files = files
        locale = (language or "").strip().replace("_", "-").lower()
        self.locale = "zh-CN" if locale in {"zh", "zh-cn"} else locale or "en"

    @staticmethod
    def _call(operation: Callable, **kwargs: Any) -> FuncToolResult:
        try:
            return FuncToolResult(result=operation(**kwargs))
        except (ValueError, OSError) as exc:
            return FuncToolResult(success=0, error=str(exc))

    @tool_contract(access="write", direct_call=False)
    def start_new_decision(self, slug: str, name: str, description: str) -> FuncToolResult:
        """Create a new decisions/<slug>/manifest.json. Use the returned slug and fileDigest when saving."""
        return self._call(self.files.create, slug=slug, name=name, description=description)

    @tool_schema(strict_mode=False)
    @tool_contract(access="read", direct_call=False)
    def read_decision(self, decision_slug: str | None = None, decision_name: str | None = None) -> FuncToolResult:
        """Read a saved decision, including code, labels, model path and fileDigest. Use before any edit.

        Provide exactly one: decision_name for the user's exact title, or decision_slug for a known directory.
        If the title is ambiguous, ask for clarification before using a slug.
        """
        if bool(decision_slug) == bool(decision_name):
            return FuncToolResult(success=0, error="Provide either decision_slug or decision_name.")
        if decision_name:
            return self._call(self.files.read_by_name, name=decision_name)
        return self._call(self.files.read_files, slug=decision_slug)

    @tool_schema(strict_mode=False)
    @tool_contract(access="write", direct_call=False)
    def save_decision(
        self,
        decision_slug: str,
        code: str,
        model_path: str,
        labels: dict[str, Any],
        base_digest: str,
        name: str | None = None,
        description: str | None = None,
    ) -> FuncToolResult:
        """Validate and save one static decision using the project's model path and current fileDigest.

        On revision reuse read_decision's slug, models[0].path and fileDigest as base_digest. Supply an updated
        description for branch changes (required) and whenever the prior summary is stale. Keep the name unless explicitly asked to rename.
        Supply labels as {names: {identifier: display name}, rules: {"1": condition description},
        parameters: {identifier: {label, comparison?, format?, unit?, advanced?}}}. Read the decision-authoring
        skill for comparison codes, percentage units, branch IDs and parameter placeholders.
        """

        def save():
            source, binding, model = self.files.read_model(model_path)
            view = decision.describe(self.files, code, model, date.today().isoformat(), source_name=source)
            view.pop("_subjectKeyCatalog")
            _validate_presentation(labels, view)
            saved = self.files.write(
                slug=decision_slug,
                code=code,
                binding=binding,
                base_digest=base_digest,
                default_locale=self.locale,
                labels_by_locale={self.locale: labels},
                name=name,
                description=description,
            )
            return {**saved, **view, "labels": saved["labelsByLocale"][self.locale]}

        return self._call(save)

    @tool_schema(strict_mode=False)
    @tool_contract(access="read", direct_call=False)
    def preview_decision(
        self,
        decision_slug: str,
        file_digest: str,
        as_of: str,
        keys: dict[str, Any],
        params: dict[str, Any] | None = None,
    ) -> FuncToolResult:
        """Run a saved decision on explicit sample keys without changing its defaults.

        Pass fileDigest from save_decision or read_decision, as_of as YYYY-MM-DD, and keys as
        {"id": [1, 2]} for up to 100 keys or {"store_id": 1, "sku": "A"} for one composite key.
        Optional params override declared defaults for this trial only.
        """

        def preview():
            if self.files.scope is None:
                raise ValueError("Decision tools require a scoped editor session.")
            body = Evaluation(as_of=date.fromisoformat(as_of), keys=keys, params=params or {})
            return decision.evaluate(
                self.files, decision_slug, body, self.files.config.policy_context, file_digest=file_digest
            )

        return self._call(preview)
