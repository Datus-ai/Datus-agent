# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Native-Dosi metric authoring over the shared OSI file editor."""

from __future__ import annotations

from typing import Any, Optional

import yaml

from datus.tools.semantic_tools.dosi.engine import load_binding
from datus.tools.semantic_tools.dosi.model import validation_messages
from datus.tools.semantic_tools.exceptions import SemanticCoreException
from datus.tools.semantic_tools.metric_author import MetricAuthor

#: A pattern no file matches: the engine passes over what begins with a dot.
_NO_MODELS = ".no-models/*.yml"


class DosiAuthoringError(SemanticCoreException):
    """A model mutation rejected by the native Dosi contract."""


def dosi_validation_text_payload(
    model_text: str,
    metric_names: Optional[list[str]] = None,
) -> dict[str, Any]:
    """The engine's findings on source text. A text it cannot parse is one of them."""
    if metric_names is None:
        return dict(load_binding().validate(model_text))
    return dict(load_binding().validate(model_text, metric_names=metric_names))


def _model_text(document: dict[str, Any] | str) -> str:
    """Source text verbatim, or the text of an already parsed document."""
    if isinstance(document, str):
        return document
    try:
        return yaml.safe_dump(document, sort_keys=False)
    except yaml.YAMLError as exc:
        raise DosiAuthoringError(f"cannot serialize OSI document: {exc}") from exc


def dosi_validation_payload(document: dict[str, Any]) -> dict[str, Any]:
    """Validate a parsed OSI document through every native-Dosi preflight."""
    return dosi_validation_text_payload(_model_text(document))


def validate_dosi_document(document: dict[str, Any] | str) -> None:
    """Raise for a document the engine does not accept."""
    payload = dosi_validation_text_payload(_model_text(document))
    if payload.get("valid"):
        return
    messages = validation_messages(payload)
    raise DosiAuthoringError("\n".join(messages) or "native Dosi validation failed")


def dosi_document_findings(document: dict[str, Any] | str) -> Optional[str]:
    """What the engine's ``validate`` tool tells an agent about a document it does not accept.

    ``None`` for a valid document. The text names what to repair in each finding.
    """
    model_text = _model_text(document)
    if dosi_validation_text_payload(model_text).get("valid"):
        return None
    binding = load_binding()
    # The tool reads the text it is given, so the workspace needs no model file.
    workspace = binding.Workspace(_NO_MODELS)
    result = workspace.call_tool(
        "validate",
        {"model_text": model_text},
        context=binding.ToolContext(policy_required=False),
    )
    return result.text


class DosiMetricAuthor(MetricAuthor):
    """Shared file mutations guarded by the native engine's model contract."""

    def __init__(self, semantic_models_path: str, *, load_model=None):
        binding = load_binding()
        super().__init__(
            semantic_models_path,
            validate_document=validate_dosi_document,
            schema_version=str(binding.SPEC_VERSION),
            error_cls=DosiAuthoringError,
            load_model=load_model,
        )
