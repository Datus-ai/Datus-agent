# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Request-local context budgets shared by all model transports."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import anthropic
import openai

from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.loggings import get_logger
from datus.utils.token_estimate import estimate_tokens

logger = get_logger(__name__)

_OMIT_TYPES = (openai.Omit, anthropic.Omit)
_NOT_GIVEN_TYPES = (openai.NotGiven, anthropic.NotGiven)

# Budget assumptions for models without published specifications, not detected
# server limits. Explicit deployment settings and known model specs take priority.
DEFAULT_CONTEXT_LENGTH = 1048576
DEFAULT_MAX_TOKENS = 384000


class ContextCapacityError(DatusException):
    """A terminal preparation error: retrying the same request cannot fix it."""

    def __init__(self, reason: str, detail: str, **budget: Any):
        self.reason = reason
        self.budget = budget
        super().__init__(ErrorCode.MODEL_REQUEST_FAILED, message_args={"error_detail": f"{reason}: {detail}"})


@dataclass(frozen=True)
class RequestCapacity:
    model: str
    context_length: int | None
    default_output: int | None
    supports_output_limit: bool = True
    output_ceiling: int | None = None
    context_source: str = "config"
    output_source: str = "config"
    enforce_catalog_limits: bool = True
    send_default_output: bool = True
    provider_output_limit: int | None = None

    def __post_init__(self) -> None:
        if self.context_length is None:
            object.__setattr__(self, "context_length", DEFAULT_CONTEXT_LENGTH)
            object.__setattr__(self, "context_source", "default")
        if self.default_output is None:
            usable = self.context_length - self.margin
            output = min(DEFAULT_MAX_TOKENS, max(1, usable // 2)) if self.supports_output_limit else DEFAULT_MAX_TOKENS
            object.__setattr__(self, "default_output", output)
            object.__setattr__(self, "output_source", "default")

    @property
    def margin(self) -> int:
        return self.margin_for(self.context_length)

    @staticmethod
    def margin_for(context_length: int | None) -> int:
        return max(2048, math.ceil((context_length or 0) * 0.05))

    def output_limit(self, explicit: Any = None) -> int:
        value = self.default_output if explicit is None else explicit
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ContextCapacityError("CONTEXT_SPEC_MISSING", f"Configure max_tokens for {self.model}.")
        if not self.supports_output_limit:
            # Subscription transports have no output-cap request field. A
            # requested smaller output cannot lower their service ceiling.
            return max(value, self.default_output or 0, self.output_ceiling or 0)
        # A named provider's own limit also applies behind a custom gateway,
        # where third-party records for the same model name are only estimates.
        ceiling = self.output_ceiling if self.enforce_catalog_limits else None
        if self.provider_output_limit is not None:
            ceiling = min(ceiling, self.provider_output_limit) if ceiling else self.provider_output_limit
        if ceiling is not None and value > ceiling:
            raise ContextCapacityError(
                "OUTPUT_LIMIT_EXCEEDED",
                f"Requested output {value} exceeds the known maximum {ceiling} for {self.model}.",
            )
        return value

    def request_output_limit(self, explicit: Any = None) -> int | None:
        """Keep an unknown output reservation local when the endpoint can choose its default."""
        value = self.output_limit(explicit)
        return value if explicit is not None or self.send_default_output else None

    def input_limit(self, output: int | None = None) -> int:
        if not isinstance(self.context_length, int) or self.context_length <= 0:
            raise ContextCapacityError("CONTEXT_SPEC_MISSING", f"Configure context_length for {self.model}.")
        return self.context_length - self.output_limit(output) - self.margin

    def require_input_room(self, output: int | None = None) -> int:
        """Return the input budget, refusing a setting whose output reservation leaves none.

        A window inferred for a custom endpoint is only a hint, so it never refuses.
        """
        available = self.input_limit(output)
        known = self.context_source == "config" or (self.enforce_catalog_limits and self.context_source == "catalog")
        if available <= 0 and known:
            reserved = self.output_limit(output)
            raise ContextCapacityError(
                "CONTEXT_LIMIT_EXCEEDED",
                f"Output {reserved} + margin {self.margin} leaves no room for input in "
                f"context_length {self.context_length} for {self.model}. Check model settings.",
                max_output_tokens=reserved,
                context_length=self.context_length,
                safety_margin=self.margin,
                input_limit=available,
            )
        return available

    def check(self, payload: Any, output: int | None = None) -> int:
        """Estimate and record the input. The estimate itself never refuses a request."""
        available = self.require_input_room(output)
        count = estimate_tokens(payload)
        budget = {
            "model": self.model,
            "input_tokens": count,
            "max_output_tokens": self.output_limit(output),
            "context_length": self.context_length,
            "safety_margin": self.margin,
            "input_limit": available,
            "context_source": self.context_source,
            "output_source": self.output_source,
            "send_default_output": self.send_default_output,
            "over_budget": count > available,
        }
        logger.debug("Context capacity check: %s", budget)
        from datus.observability.model_call import current_model_call

        if call := current_model_call():
            call.fields.update({f"capacity_{key}": value for key, value in budget.items()})
        return count


def effective_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Apply the same top-level extra-body overrides as the SDK transport."""
    result = {
        k: v
        for k, v in payload.items()
        if k not in {"extra_body", "extra_args"} and not isinstance(v, _OMIT_TYPES + _NOT_GIVEN_TYPES)
    }
    for key in ("extra_args", "extra_body"):
        if isinstance(payload.get(key), dict):
            for field, value in payload[key].items():
                if isinstance(value, _NOT_GIVEN_TYPES):
                    continue
                if isinstance(value, _OMIT_TYPES):
                    result.pop(field, None)
                else:
                    result[field] = value
    return result


def guard_request(capacity: RequestCapacity, payload: dict[str, Any]) -> int:
    request = effective_request(payload)
    aliases = ("max_completion_tokens", "max_output_tokens", "max_tokens")
    output = next((request[key] for key in aliases if request.get(key) is not None), None)
    output = capacity.output_limit(output)
    content = {
        k: request[k]
        for k in (
            "system",
            "instructions",
            "messages",
            "input",
            "tools",
            "response_format",
            "text",
            "prompt",
            "tool_choice",
        )
        if k in request
    }
    return capacity.check(content, output)
