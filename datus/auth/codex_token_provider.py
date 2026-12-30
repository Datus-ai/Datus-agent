# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Runtime Codex credentials supplied by the embedding application."""

from typing import TYPE_CHECKING, Any, Callable, Protocol

if TYPE_CHECKING:
    from datus.configuration.agent_config import ModelConfig


class CodexTokenProvider(Protocol):
    """Return current credentials, proactively refreshing them when needed.

    Providers may also implement aget_access_token and arefresh_access_token.
    The factory and provider must be safe to share across requests.
    """

    def get_access_token(self) -> str: ...

    def refresh_access_token(self, failed_token: str | None = None) -> str:
        """Refresh after a 401 or return a newer token if another request already did."""
        ...


CodexTokenProviderFactory = Callable[["ModelConfig", dict[str, Any]], CodexTokenProvider | None]
_factory: CodexTokenProviderFactory | None = None
_generation = 0


def register_codex_token_provider_factory(factory: CodexTokenProviderFactory | None) -> None:
    """Install a process-wide factory. Return None from it for unmanaged models."""
    global _factory, _generation
    _factory = factory
    _generation += 1


def clear_codex_token_provider_factory() -> None:
    register_codex_token_provider_factory(None)


def codex_token_provider_factory_generation() -> int:
    """Invalidate cached bindings on replacement, including after a clear."""
    return _generation


def resolve_codex_token_provider(model_config: "ModelConfig", model_extra: dict[str, Any]) -> CodexTokenProvider | None:
    factory = _factory
    return factory(model_config, model_extra) if factory is not None else None
