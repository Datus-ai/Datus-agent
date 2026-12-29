# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Default LanceDB implementation of the vector backend abstraction."""

import errno
import os
import re
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
from urllib.parse import unquote, urlparse

import lancedb
import pandas as pd
import pyarrow as pa
from datus_storage_base.conditions import WhereExpr, build_where
from datus_storage_base.vector.base import BaseVectorBackend, EmbeddingFunction, VectorDatabase, VectorTable
from lancedb.db import DBConnection
from lancedb.embeddings import EmbeddingFunctionConfig
from lancedb.embeddings.base import EmbeddingFunction as LanceDBEmbeddingFunction
from lancedb.embeddings.base import TextEmbeddingFunction
from lancedb.embeddings.registry import register
from lancedb.index import FTS
from lancedb.query import LanceQueryBuilder, MatchQuery, MultiMatchQuery
from lancedb.rerankers import LinearCombinationReranker
from lancedb.table import Table as LanceTable

from datus.storage.fts import FtsIndexStatus, FtsSpec, FtsSpecInput, normalize_fts_spec
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.loggings import get_logger

logger = get_logger(__name__)

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows locks a file instead of the directory
    fcntl = None


# ---------------------------------------------------------------------------
# Cross-process write serialization
# ---------------------------------------------------------------------------

_HELD_WRITE_LOCKS = threading.local()


def _local_path(uri: Any) -> Optional[Path]:
    """Filesystem path behind a LanceDB uri, or ``None`` for remote/unknown stores."""
    if not isinstance(uri, str) or not uri:
        return None
    # ``urlparse("C:\\data")`` reads the drive letter as a URI scheme, which
    # would silently disable locking for every Windows database.
    if len(uri) >= 2 and uri[0].isalpha() and uri[1] == ":":
        return Path(uri)
    parsed = urlparse(uri)
    if parsed.scheme not in {"", "file"}:
        return None
    return Path(unquote(parsed.path if parsed.scheme else uri))


@contextmanager
def lance_write_lock(directory: Optional[Path]) -> Iterator[None]:
    """Hold the database directory's advisory lock around one LanceDB mutation.

    Several Datus processes (``datus web``, ``datus-mcp``, the CLI) routinely
    open the same ``datus_db``; LanceDB only coordinates their commits
    optimistically. The lock is taken on the directory itself, which exists
    for as long as the database does, so no lock file can be unlinked and
    recreated under a second holder. Re-entrant per thread; a ``None``
    directory (remote or mocked store) is a no-op.
    """
    if directory is None:
        yield
        return
    key = str(directory)
    held = getattr(_HELD_WRITE_LOCKS, "keys", None)
    if held is None:
        held = _HELD_WRITE_LOCKS.keys = set()
    if key in held:
        yield
        return
    directory.mkdir(parents=True, exist_ok=True)
    if fcntl is not None:
        fd = os.open(directory, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            held.add(key)
            try:
                yield
            finally:
                held.discard(key)
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
        return
    import msvcrt

    # Lock a byte past end of file: reading it first would hit the lock a
    # competing holder owns, and deny the read instead of waiting. ``LK_LOCK``
    # gives up after ten one-second retries, which a long index build exceeds,
    # so poll ``LK_NBLCK`` without a ceiling.
    with (directory / ".datus_write.lock").open("a+b") as lock:
        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EDEADLK):
                    raise
                time.sleep(0.1)
        held.add(key)
        try:
            yield
        finally:
            held.discard(key)
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


# ---------------------------------------------------------------------------
# LanceDB adapter classes for embedding models
# ---------------------------------------------------------------------------


@register("fastembed")
class _LanceFastEmbedAdapter(TextEmbeddingFunction):
    """LanceDB adapter for FastEmbed embedding models."""

    name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 256

    def ndims(self):
        return self._get_impl().ndims()

    def generate_embeddings(self, texts, *args, **kwargs):
        return self._get_impl().generate_embeddings(texts)

    def _get_impl(self):
        if not hasattr(self, "_impl") or self._impl is None:
            from datus.storage.fastembed_embeddings import FastEmbedEmbeddings

            impl = FastEmbedEmbeddings.create(name=self.name, batch_size=self.batch_size)
            object.__setattr__(self, "_impl", impl)
        return self._impl


@register("openai")
class _LanceOpenAIAdapter(TextEmbeddingFunction):
    """LanceDB adapter for OpenAI embedding models."""

    name: str = "text-embedding-ada-002"
    dim: Optional[int] = None
    send_dimensions: Optional[bool] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    use_azure: bool = False

    def ndims(self):
        return self._get_impl().ndims()

    def generate_embeddings(self, texts, *args, **kwargs):
        return self._get_impl().generate_embeddings(texts)

    def _get_impl(self):
        if not hasattr(self, "_impl") or self._impl is None:
            from datus.storage.embedding_openai import OpenAIEmbeddings

            impl = OpenAIEmbeddings.create(
                name=self.name,
                dim=self.dim,
                base_url=self.base_url,
                api_key=self.api_key,
                use_azure=self.use_azure,
                send_dimensions=self.send_dimensions,
            )
            object.__setattr__(self, "_impl", impl)
        return self._impl


# ---------------------------------------------------------------------------
# Embedding wrapping helper
# ---------------------------------------------------------------------------


def _wrap_embedding(model: EmbeddingFunction) -> TextEmbeddingFunction:
    """Wrap an EmbeddingFunction in a LanceDB-compatible adapter.

    If *model* is already a LanceDB ``EmbeddingFunction``, it is returned as-is.
    Otherwise, a ``_LanceFastEmbedAdapter`` or ``_LanceOpenAIAdapter`` is
    created and the original model is injected as the backing implementation.
    """
    if isinstance(model, LanceDBEmbeddingFunction):
        return model

    from datus.storage.fastembed_embeddings import FastEmbedEmbeddings

    if isinstance(model, FastEmbedEmbeddings):
        adapter = _LanceFastEmbedAdapter.create(name=model.name, batch_size=model.batch_size)
    else:
        adapter = _LanceOpenAIAdapter.create(
            name=getattr(model, "name", ""),
            dim=getattr(model, "dim", None),
            send_dimensions=getattr(model, "send_dimensions", None),
            base_url=getattr(model, "base_url", None),
            api_key=getattr(model, "api_key", None),
            use_azure=getattr(model, "use_azure", False),
        )
    object.__setattr__(adapter, "_impl", model)
    return adapter


# ---------------------------------------------------------------------------
# LanceVectorTable
# ---------------------------------------------------------------------------


class LanceVectorTable(VectorTable):
    """LanceDB implementation of VectorTable wrapping a ``lancedb.Table``."""

    def __init__(self, lance_table: LanceTable) -> None:
        self._table = lance_table
        table_path = _local_path(getattr(lance_table, "uri", None))
        self._lock_dir = table_path.parent if table_path is not None else None

    @property
    def column_names(self) -> List[str]:
        return self._table.schema.names

    # -- Write operations --

    def add(self, data: pd.DataFrame) -> None:
        with lance_write_lock(self._lock_dir):
            self._table.add(data)

    def merge_insert(self, data: pd.DataFrame, on_column: str) -> None:
        with lance_write_lock(self._lock_dir):
            self._table.merge_insert(on_column).when_matched_update_all().when_not_matched_insert_all().execute(data)

    def delete(self, where: WhereExpr) -> None:
        compiled = build_where(where)
        if compiled:
            with lance_write_lock(self._lock_dir):
                self._table.delete(compiled)

    def update(self, where: WhereExpr, values: Dict[str, Any]) -> None:
        compiled = build_where(where)
        if not compiled:
            raise DatusException(
                ErrorCode.STORAGE_FAILED,
                message="update() requires a non-empty where clause to prevent accidental full-table updates",
            )
        with lance_write_lock(self._lock_dir):
            self._table.update(where=compiled, values=values)

    # -- Search operations --

    def search_vector(
        self,
        query_text: str,
        vector_column: str,
        top_n: int,
        where: WhereExpr = None,
        select_fields: Optional[List[str]] = None,
    ) -> pa.Table:
        compiled = build_where(where)
        query_builder = self._table.search(query=query_text, query_type="vector", vector_column_name=vector_column)
        query_builder = self._fill_query(query_builder, select_fields, compiled)
        return query_builder.limit(top_n).to_arrow()

    def search_hybrid(
        self,
        query_text: str,
        vector_column: str,
        top_n: int,
        where: WhereExpr = None,
        select_fields: Optional[List[str]] = None,
    ) -> pa.Table:
        compiled = build_where(where)
        query_builder = self._table.search(query=query_text, query_type="hybrid", vector_column_name=vector_column)
        query_builder = self._fill_query(query_builder, select_fields, compiled)
        reranker = LinearCombinationReranker()
        return query_builder.limit(top_n * 2).rerank(reranker).to_arrow()

    def search_fts(
        self,
        query_text: str,
        fts_spec: FtsSpecInput,
        top_n: int,
        where: WhereExpr = None,
        select_fields: Optional[List[str]] = None,
    ) -> pa.Table:
        compiled = build_where(where)
        fts_spec = normalize_fts_spec(fts_spec)
        if len(fts_spec.fields) == 1:
            field = fts_spec.fields[0]
            query = MatchQuery(query_text, field.name, boost=field.boost)
        else:
            query = MultiMatchQuery(query_text, fts_spec.columns, boosts=fts_spec.boosts)
        query_builder = self._table.search(query=query)
        query_builder = self._fill_query(query_builder, select_fields, compiled)
        return query_builder.limit(top_n).to_arrow()

    def search_all(
        self,
        where: WhereExpr = None,
        select_fields: Optional[List[str]] = None,
        limit: Optional[int] = None,
    ) -> pa.Table:
        compiled = build_where(where)
        query_builder = self._table.search()
        if compiled:
            query_builder = query_builder.where(compiled)
        if select_fields:
            query_builder = query_builder.select(select_fields)
        if limit is None:
            limit = self._table.count_rows(compiled) if compiled else self._table.count_rows()
        return query_builder.limit(limit).to_arrow()

    def count_rows(self, where: WhereExpr = None) -> int:
        compiled = build_where(where)
        if compiled:
            return self._table.count_rows(compiled)
        return self._table.count_rows()

    # -- Index operations --

    def create_vector_index(self, column: str, metric: str = "cosine", **kwargs) -> None:
        with lance_write_lock(self._lock_dir):
            self._table.create_index(metric=metric, vector_column_name=column, **kwargs)

    def create_fts_index(self, spec: FtsSpecInput) -> None:
        with lance_write_lock(self._lock_dir):
            for field in normalize_fts_spec(spec).fields:
                config = FTS(
                    base_tokenizer=field.tokenizer,
                    ngram_min_length=field.ngram_min_length,
                    ngram_max_length=field.ngram_max_length,
                    stem=False,
                    remove_stop_words=False,
                    ascii_folding=False,
                )
                self._table.create_index(field.name, config=config, replace=True)

    def supports_fts(self) -> bool:
        return True

    def fts_index_status(self, spec: FtsSpec) -> FtsIndexStatus:
        if self._legacy_fts_path() is not None:
            return FtsIndexStatus.LEGACY
        index_by_field = {}
        for index in self._table.list_indices():
            index_type = getattr(index, "index_type", "")
            index_type = getattr(index_type, "value", index_type)
            if str(index_type).upper() == "FTS":
                columns = getattr(index, "fields", getattr(index, "columns", []))
                for column in columns:
                    index_by_field[column] = index
        if not set(spec.columns).issubset(index_by_field):
            return FtsIndexStatus.MISSING
        for field in spec.fields:
            details = getattr(index_by_field[field.name], "index_details", {}) or {}
            if details.get("base_tokenizer") != field.tokenizer:
                return FtsIndexStatus.VERSION_MISMATCH
            if field.tokenizer == "ngram" and (
                details.get("min_ngram_length") != field.ngram_min_length
                or details.get("max_ngram_length") != field.ngram_max_length
            ):
                return FtsIndexStatus.VERSION_MISMATCH
        return FtsIndexStatus.READY

    def remove_legacy_fts_index(self) -> bool:
        with lance_write_lock(self._lock_dir):
            legacy_path = self._legacy_fts_path()
            if legacy_path is None:
                return False
            shutil.rmtree(legacy_path)
            return True

    def create_scalar_index(self, column: str) -> None:
        with lance_write_lock(self._lock_dir):
            self._table.create_scalar_index(column, replace=True)

    def ensure_columns(self, expressions: Dict[str, str]) -> None:
        """Add missing columns using Lance SQL expressions."""

        self.ensure_columns_with_nullability(expressions, [])

    def ensure_columns_with_nullability(self, expressions: Dict[str, str], nullable: List[str]) -> None:
        """Add columns and restore declared nullability under one write lock."""
        with lance_write_lock(self._lock_dir):
            # Another handle may have migrated the table while this one waited for the lock.
            checkout_latest = getattr(self._table, "checkout_latest", None)
            if checkout_latest is not None:
                checkout_latest()
            names = self._table.schema.names
            missing = {name: expr for name, expr in expressions.items() if name not in names}
            if missing:
                self._table.add_columns(missing)
            # Literal defaults infer NOT NULL. Also repair interrupted migrations.
            if nullable:
                schema = self._table.schema
                changes = [{"path": name, "nullable": True} for name in nullable if not schema.field(name).nullable]
                if changes:
                    self._table.alter_columns(*changes)

    def update_column_expressions(self, where: WhereExpr, expressions: Dict[str, str]) -> None:
        """Update derived values in one scoped table mutation."""
        compiled = build_where(where)
        if not compiled:
            raise ValueError("Updating column expressions requires a scope")
        with lance_write_lock(self._lock_dir):
            self._table.update(where=compiled, values_sql=expressions)

    # -- Maintenance --

    def optimize(self) -> None:
        """Incrementally add changed fragments to existing indices."""
        with lance_write_lock(self._lock_dir):
            self._table.optimize()

    def compact_files(self) -> None:
        with lance_write_lock(self._lock_dir):
            self._table.compact_files()

    def cleanup_old_versions(self) -> None:
        with lance_write_lock(self._lock_dir):
            self._table.cleanup_old_versions()

    # -- Internal helpers --

    def _legacy_fts_path(self) -> Optional[Path]:
        table_path = _local_path(str(getattr(self._table, "uri", "")))
        if table_path is None:
            return None
        legacy_path = table_path / "_indices" / "fts"
        return legacy_path if legacy_path.exists() else None

    @staticmethod
    def _fill_query(
        query_builder: LanceQueryBuilder,
        select_fields: Optional[List[str]] = None,
        where: Optional[str] = None,
    ) -> LanceQueryBuilder:
        if where:
            query_builder = query_builder.where(where, True)
        if select_fields and len(select_fields) > 0:
            query_builder = query_builder.select(select_fields)
        return query_builder


# ---------------------------------------------------------------------------
# LanceVectorDatabase
# ---------------------------------------------------------------------------


class LanceVectorDatabase(VectorDatabase):
    """LanceDB implementation of VectorDatabase wrapping a ``lancedb.DBConnection``."""

    def __init__(self, db_connection: DBConnection) -> None:
        self._db = db_connection
        self._lock_dir = _local_path(getattr(db_connection, "uri", None))

    def supports_fts(self) -> bool:
        return True

    @staticmethod
    def _is_missing_table_error(exc: Exception) -> bool:
        if isinstance(exc, FileNotFoundError):
            return True
        exc_name = type(exc).__name__.lower()
        exc_text = str(exc).lower()
        if "filedoesnotexist" in exc_name or "filedoesnotexist" in exc_text:
            return True
        if "tablenotfound" in exc_name:
            return True
        if "table not found" in exc_text or "table does not exist" in exc_text:
            return True
        if isinstance(exc, ValueError) and ("not found" in exc_text or "does not exist" in exc_text):
            return True
        return False

    def table_exists(self, table_name: str) -> bool:
        try:
            self._db.open_table(table_name)
            return True
        except Exception as exc:
            if self._is_missing_table_error(exc):
                return False
            raise

    def table_names(self, limit: int = 100) -> List[str]:
        return self._db.table_names(limit=limit)

    def create_table(
        self,
        table_name: str,
        schema: Optional[pa.Schema] = None,
        embedding_function: Optional[EmbeddingFunction] = None,
        vector_column: str = "",
        source_column: str = "",
        exist_ok: bool = True,
        unique_columns: Optional[List[str]] = None,
    ) -> LanceVectorTable:
        kwargs: Dict[str, Any] = {"exist_ok": exist_ok}
        if schema is not None:
            kwargs["schema"] = schema
        if embedding_function is not None:
            lance_fn = _wrap_embedding(embedding_function)
            kwargs["embedding_functions"] = [
                EmbeddingFunctionConfig(
                    vector_column=vector_column,
                    source_column=source_column,
                    function=lance_fn,
                )
            ]
        with lance_write_lock(self._lock_dir):
            raw_table = self._db.create_table(table_name, **kwargs)
        return LanceVectorTable(raw_table)

    def open_table(
        self,
        table_name: str,
        embedding_function: Optional[EmbeddingFunction] = None,
        vector_column: str = "",
        source_column: str = "",
    ) -> LanceVectorTable:
        # LanceDB persists embedding config in Arrow schema metadata,
        # so the embedding_function parameter is intentionally ignored here.
        raw_table = self._db.open_table(table_name)
        return LanceVectorTable(raw_table)

    def drop_table(self, table_name: str, ignore_missing: bool = False) -> None:
        with lance_write_lock(self._lock_dir):
            self._db.drop_table(table_name, ignore_missing=ignore_missing)

    def refresh_table(
        self,
        table_name: str,
        embedding_function: Optional[EmbeddingFunction] = None,
        vector_column: str = "",
        source_column: str = "",
    ) -> LanceVectorTable:
        return self.open_table(table_name)

    def close(self) -> None:
        pass  # LanceDB connections are lightweight, no explicit close needed


# ---------------------------------------------------------------------------
# LanceVectorBackend (slim lifecycle-only class)
# ---------------------------------------------------------------------------


_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


def _safe_path_segment(value: str, field_name: str) -> str:
    """Validate a filesystem path segment to prevent directory traversal."""
    if not _SEGMENT_RE.fullmatch(value):
        raise DatusException(
            ErrorCode.STORAGE_FAILED,
            message=f"Invalid {field_name}: {value!r}. Only alphanumeric, underscore, dot, and hyphen are allowed.",
        )
    return value


class LanceVectorBackend(BaseVectorBackend):
    """LanceDB implementation of the vector backend.

    Stateless with respect to project: ``initialize(config)`` only records
    ``data_dir``; the active project arrives on every ``connect(project)``
    so one instance can serve many projects. Each project gets its own
    directory at ``{data_dir}/{project}/datus_db``.
    """

    def initialize(self, config: Dict[str, Any]) -> None:
        self._data_dir = config.get("data_dir", "")

    def connect(self, project: str) -> LanceVectorDatabase:
        if not project:
            raise DatusException(
                ErrorCode.STORAGE_FAILED,
                message="LanceVectorBackend.connect() requires a non-empty project.",
            )
        safe_project = _safe_path_segment(project, "project")
        raw_db = lancedb.connect(os.path.join(self._data_dir, safe_project, "datus_db"))
        return LanceVectorDatabase(raw_db)

    def close(self) -> None:
        pass  # LanceDB connections are lightweight
