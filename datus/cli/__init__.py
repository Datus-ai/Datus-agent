# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Datus-CLI package initialization.
"""

__all__ = ["DatusCLI", "SQLCompleter"]


def __getattr__(name: str):
    """Lazy import to avoid circular dependency with agent modules."""
    if name == "DatusCLI":
        from .repl import DatusCLI

        return DatusCLI
    if name == "SQLCompleter":
        from .autocomplete import SQLCompleter

        return SQLCompleter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), "SQLCompleter"})
