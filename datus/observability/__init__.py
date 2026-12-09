# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Datus observability integration layer."""

__all__ = [
    "configure_observability",
    "get_observability_manager",
    "get_trace_reference",
    "shutdown_observability",
]


def __getattr__(name: str):
    if name in __all__:
        from datus.observability import manager

        return getattr(manager, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
