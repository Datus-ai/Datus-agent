# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Storage expressions for the normalized metric name and ID."""

from hashlib import sha256
from typing import TYPE_CHECKING, List, Optional, Set

from datus_storage_base.conditions import WhereExpr, compile_where_params
from datus_storage_base.vector.base import VectorTable

if TYPE_CHECKING:
    from datus_storage_postgresql.vector.backend import PgVectorTable

# Python str.strip() whitespace. After lowercasing, only ASCII letters and
# digits survive metric_lookup_key. İ and K are the two non-ASCII exceptions.
_STRIP_CHARS = "\t\n\v\f\r\x1c\x1d\x1e\x1f \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
_POSTGRES_IDENTIFIER_MAX_BYTES = 63


def postgres_vector_table(table: Optional[VectorTable]) -> Optional["PgVectorTable"]:
    if table is None or type(table).__module__ != "datus_storage_postgresql.vector.backend":
        return None
    from datus_storage_postgresql.vector.backend import PgVectorTable

    return table if isinstance(table, PgVectorTable) else None


def metric_lookup_expression(field: str, max_query_length: int, *, postgres: bool = False) -> str:
    trimmed = f"btrim(coalesce({field}, ''), '{_STRIP_CHARS}')"
    folded = f"replace(replace({trimmed}, 'İ', 'i̇'), 'K', 'k')"
    if postgres:
        folded += ' COLLATE "C"'
    lowered = f"lower({folded})"
    stripped = f"regexp_replace({lowered}, '^metric:', '')"
    key = f"btrim(regexp_replace({stripped}, '[^0-9a-z]+', '_', 'g'), '_')"
    # An overlong key cannot match an eligible query. Keep one extra character
    # to avoid collisions and stay within the B-tree key size limit.
    return f"left({key}, {max_query_length + 1})"


def create_postgres_metric_indexes(table: "PgVectorTable", max_query_length: int) -> None:
    # Use the vector handle's pool and qualified table name so the DDL targets
    # the same physical table that the adapter searches, including any prefix.
    table_name = table.table_name
    table_token = table_name.rsplit(".", 1)[-1]
    with table._pool.connection() as connection:
        for field in ("name", "id"):
            index = f"idx_{table_token}_{field}_lookup_key_btree"
            if len(index.encode()) > _POSTGRES_IDENTIFIER_MAX_BYTES:
                digest = sha256(table_token.encode()).hexdigest()[:16]
                index = f"idx_{digest}_{field}_lookup_key_btree"
            index = index.replace('"', '""')
            expression = metric_lookup_expression(field, max_query_length, postgres=True)
            connection.execute(f'CREATE INDEX IF NOT EXISTS "{index}" ON {table_name} (({expression}))')
        connection.commit()


def postgres_metric_lookup_ids(
    table: "PgVectorTable", where: WhereExpr, keys: Set[str], max_query_length: int
) -> List[str]:
    """Find scoped candidates using the same expressions as the PostgreSQL indexes."""
    from psycopg import sql

    if hasattr(table, "_compiled_where"):
        scope, params = table._compiled_where(where)
    else:
        # Older supported adapters compile the namespace separately.
        fragment, values = compile_where_params(where)
        scope, namespace = table._namespace_where_fragment(fragment)
        params = [*namespace, *values]

    predicates = [
        sql.SQL("{} = ANY(%s)").format(sql.SQL(metric_lookup_expression(field, max_query_length, postgres=True)))
        for field in ("name", "id")
    ]
    # Three matches already guarantee a tie. The caller uses the original scan
    # order for ties, so bound IDs never grow with the size of the catalog.
    query = sql.SQL("SELECT id FROM {} WHERE ({}) AND ({}) LIMIT 3").format(
        sql.Identifier(*table.table_name.split(".")), sql.SQL(scope), sql.SQL(" OR ").join(predicates)
    )
    key_values = sorted(keys)
    with table._pool.connection() as connection:
        return [row["id"] for row in connection.execute(query, [*params, key_values, key_values]).fetchall()]
