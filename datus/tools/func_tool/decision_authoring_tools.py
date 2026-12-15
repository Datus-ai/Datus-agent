"""Project decision authoring tools for local and hosted projects."""

from collections.abc import Callable
from datetime import date
from typing import Any

from datus.schemas.decision import Evaluation
from datus.tools.decision_files import DecisionFiles
from datus.tools.func_tool.base import FuncToolResult, tool_schema
from datus.tools.registry.contracts import tool_contract
from datus.tools.semantic_tools.dosi import decision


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

    @tool_contract(access="read", direct_call=False)
    def read_decision(self, decision_slug: str) -> FuncToolResult:
        """Read an existing decision's files and current fileDigest before revising it."""
        return self._call(self.files.read_files, slug=decision_slug)

    @tool_schema(strict_mode=False)
    @tool_contract(access="write", direct_call=False)
    def save_decision(
        self,
        decision_slug: str,
        code: str,
        model_path: str,
        labels: dict[str, str],
        base_digest: str,
        name: str | None = None,
        description: str | None = None,
    ) -> FuncToolResult:
        """Validate and save one static decision using the project's model path and current fileDigest.

        Supply the full label map in the current request language, keyed by stable decision identifiers.
        """

        def save():
            source, binding, model = self.files.read_model(model_path)
            view = decision.describe(self.files, code, model, date.today().isoformat(), source_name=source)
            view.pop("_subjectKeyCatalog")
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
            return {**saved, **view, "labels": labels}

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
