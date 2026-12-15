"""Project decision authoring tools backed by the Studio file host."""

from collections.abc import Callable
from typing import Any

from datus.tools.func_tool.base import FuncToolResult, tool_schema
from datus.tools.registry.contracts import tool_contract


class DecisionAuthoringTools:
    permission_category = "artifact_tools"

    def __init__(self, host: Any, language: str | None = None):
        self.host = host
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
        return self._call(self.host.create, slug=slug, name=name, description=description)

    @tool_contract(access="read", direct_call=False)
    def read_decision(self, decision_slug: str) -> FuncToolResult:
        """Read an existing decision's files and current fileDigest before revising it."""
        return self._call(self.host.read_files, slug=decision_slug)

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
        return self._call(
            self.host.save,
            slug=decision_slug,
            code=code,
            model_path=model_path,
            default_locale=self.locale,
            labels_by_locale={self.locale: labels},
            base_digest=base_digest,
            name=name,
            description=description,
        )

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
        return self._call(
            self.host.preview_saved,
            slug=decision_slug,
            file_digest=file_digest,
            as_of=as_of,
            keys=keys,
            params=params or {},
        )
