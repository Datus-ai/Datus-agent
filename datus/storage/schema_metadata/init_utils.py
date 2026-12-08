# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

from typing import Dict, Set

from datus.schemas.base import TABLE_TYPE
from datus.storage.kb_retrieval import MetadataFtsRAG
from datus.storage.schema_metadata.store import SchemaWithValueRAG
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.loggings import get_logger
from datus.utils.sql_utils import METADATA_TABLE_FIELDS, metadata_table_key

logger = get_logger(__name__)

MetadataCacheKey = str | tuple[str, ...]


def exists_table_value(
    storage: SchemaWithValueRAG | MetadataFtsRAG,
    database_name: str = "",
    catalog_name: str = "",
    schema_name: str = "",
    table_type: TABLE_TYPE = "table",
    build_mode: str = "overwrite",
    *,
    match_coordinates: bool = False,
) -> tuple[Dict[MetadataCacheKey, str], Set[MetadataCacheKey]]:
    """Load existing schema definitions and keys that have a sample."""
    all_schema_tables: Dict[MetadataCacheKey, str] = {}
    all_value_tables: Set[MetadataCacheKey] = set()
    if build_mode == "overwrite":
        return all_schema_tables, all_value_tables

    key_fields = list(METADATA_TABLE_FIELDS) if match_coordinates else ["identifier"]

    def key(row: dict) -> MetadataCacheKey:
        return metadata_table_key(row) if match_coordinates else row["identifier"]

    try:
        schemas = storage.search_all_schemas(
            catalog_name=catalog_name, database_name=database_name, schema_name=schema_name, table_type=table_type
        )
        if schemas.num_rows:
            for batch in schemas.select([*key_fields, "definition"]).to_batches(max_chunksize=500):
                all_schema_tables.update((key(row), row["definition"]) for row in batch.to_pylist())

        values = storage.search_all_value(
            catalog_name=catalog_name, database_name=database_name, schema_name=schema_name, table_type=table_type
        )
        if values.num_rows:
            for batch in values.select(key_fields).to_batches(max_chunksize=500):
                all_value_tables.update(key(row) for row in batch.to_pylist())

    except Exception as e:
        raise DatusException(
            ErrorCode.COMMON_UNKNOWN, message=f"Failed to load already existing metadata, reason: {str(e)}"
        ) from e

    return all_schema_tables, all_value_tables
