# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

from typing import Any, Dict, Optional

from datus_db_core import ConnectionConfig
from pydantic import ConfigDict, Field


class FileConnectionConfig(ConnectionConfig):
    """Configuration for file-based databases (SQLite, DuckDB)."""

    db_path: str = Field(..., description="Path to the database file")
    read_only: bool = Field(default=False, description="Whether to open database in read-only mode")
    model_config = ConfigDict(extra="forbid")


class SQLiteConfig(FileConnectionConfig):
    """SQLite-specific configuration."""

    check_same_thread: bool = Field(
        default=False, description="Check that connection is used in the same thread it was created"
    )
    database_name: Optional[str] = Field(default=None, description="Optional database name override")


class DuckDBConfig(FileConnectionConfig):
    """DuckDB-specific configuration."""

    close_after_use: bool = Field(default=False, description="Release the DuckDB file lock between operations")
    read_only_queries: bool = Field(
        default=False, description="Use shared read-only opens for file queries when close_after_use is enabled"
    )
    enable_external_access: bool = Field(default=False, description="Enable external file access")
    memory_limit: Optional[str] = Field(default=None, description="Memory limit (e.g., '2GB')")
    database_name: Optional[str] = Field(default=None, description="Optional database name override")
    schema_name: str = Field(default="", description="Initial native connection schema; empty selects main")
    initial_database: Optional[str] = Field(
        default=None, description="Validated native database target, not a display alias"
    )
    iceberg: Optional[Dict[str, Any]] = Field(default=None, description="DuckDB Iceberg REST catalog configuration")
