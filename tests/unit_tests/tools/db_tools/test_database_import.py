# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

import json

import duckdb
import pytest

from datus.tools.db_tools.database_import import (
    DatabaseImportError,
    _dependency_order,
    import_duckdb_file,
    read_generator_meta,
)

SOURCE_DDL = """
CREATE TABLE products (
    product_id BIGINT PRIMARY KEY,
    sku VARCHAR UNIQUE,
    product_name VARCHAR NOT NULL,
    list_price DECIMAL(18, 2)
);
CREATE TABLE orders (
    order_id BIGINT PRIMARY KEY,
    product_id BIGINT REFERENCES products(product_id),
    paid_amount DECIMAL(18, 2)
);
"""


@pytest.fixture
def source_db(tmp_path, request):
    """A small two-table source carrying every constraint kind plus comments."""
    path = tmp_path / "source.duckdb"
    con = duckdb.connect(str(path))
    con.execute(SOURCE_DDL.replace("REFERENCES products", f"REFERENCES {getattr(request, 'param', 'products')}"))
    con.execute("INSERT INTO products VALUES (1, 'SKU-1', 'Widget', 9.90), (2, 'SKU-2', 'Gadget', 19.90)")
    con.execute("INSERT INTO orders VALUES (10, 1, 9.90), (11, 2, 19.90), (12, 1, 9.90)")
    con.execute("COMMENT ON TABLE orders IS 'Order header'")
    con.execute("COMMENT ON COLUMN orders.paid_amount IS 'Amount actually paid'")
    con.close()
    return path


@pytest.fixture
def target(tmp_path):
    con = duckdb.connect(str(tmp_path / "target.duckdb"))
    yield con
    con.close()


def _constraints(con):
    return {
        (t, ctype)
        for t, ctype in con.execute(
            "SELECT table_name, constraint_type FROM duckdb_constraints() WHERE database_name = current_database()"
        ).fetchall()
    }


@pytest.mark.acceptance
def test_import_copies_rows(source_db, target):
    out = import_duckdb_file(target, source_db)

    assert out["imported"] == {"products": 2, "orders": 3}
    assert out["total_rows"] == 5
    assert out["degraded"] == []
    assert target.execute("SELECT count(*) FROM orders").fetchone()[0] == 3


@pytest.mark.acceptance
@pytest.mark.parametrize("source_db", ["products", "PRODUCTS"], indirect=True)
def test_import_preserves_declared_constraints(source_db, target):
    """The whole point of replaying the DDL: CREATE TABLE AS SELECT would drop all of these."""
    import_duckdb_file(target, source_db)

    found = _constraints(target)
    assert ("products", "PRIMARY KEY") in found
    assert ("products", "UNIQUE") in found
    assert ("orders", "PRIMARY KEY") in found
    assert ("orders", "FOREIGN KEY") in found

    with pytest.raises(duckdb.ConstraintException):
        target.execute("INSERT INTO products VALUES (1, 'SKU-9', 'Dup', 1.0)")
    with pytest.raises(duckdb.ConstraintException):
        target.execute("INSERT INTO orders VALUES (13, 99, 9.90)")


@pytest.mark.acceptance
def test_import_without_constraints_when_disabled(source_db, target):
    import_duckdb_file(target, source_db, keep_constraints=False)

    assert target.execute("SELECT count(*) FROM orders").fetchone()[0] == 3
    assert not [c for c in _constraints(target) if c[1] in ("PRIMARY KEY", "FOREIGN KEY", "UNIQUE")]


@pytest.mark.acceptance
def test_import_copies_comments(source_db, target):
    import_duckdb_file(target, source_db)

    table_note = target.execute(
        "SELECT comment FROM duckdb_tables() WHERE table_name = 'orders' AND database_name = current_database()"
    ).fetchone()[0]
    column_note = target.execute(
        "SELECT comment FROM duckdb_columns() "
        "WHERE table_name = 'orders' AND column_name = 'paid_amount' "
        "AND database_name = current_database()"
    ).fetchone()[0]

    assert table_note == "Order header"
    assert column_note == "Amount actually paid"


@pytest.mark.acceptance
def test_import_detaches_source_so_it_can_run_twice(source_db, target):
    import_duckdb_file(target, source_db)
    out = import_duckdb_file(target, source_db)

    assert out["imported"] == {"products": 2, "orders": 3}
    attached = [r[0] for r in target.execute("SELECT database_name FROM duckdb_databases()").fetchall()]
    assert not [a for a in attached if a.startswith("datus_import_")]


@pytest.mark.acceptance
def test_skip_existing_leaves_target_untouched(source_db, target):
    target.execute("CREATE TABLE products (product_id BIGINT, note VARCHAR)")
    target.execute("INSERT INTO products VALUES (99, 'mine')")

    out = import_duckdb_file(target, source_db, mode="skip_existing")

    assert out["skipped"] == ["products"]
    assert "products" not in out["imported"]
    assert target.execute("SELECT note FROM products").fetchall() == [("mine",)]


@pytest.mark.acceptance
def test_subset_import(source_db, target):
    out = import_duckdb_file(target, source_db, tables=["products"])

    assert list(out["imported"]) == ["products"]
    assert target.execute("SELECT count(*) FROM duckdb_tables() WHERE table_name = 'orders'").fetchone()[0] == 0


@pytest.mark.acceptance
def test_unknown_table_is_reported(source_db, target):
    with pytest.raises(DatabaseImportError, match="nope"):
        import_duckdb_file(target, source_db, tables=["nope"])


@pytest.mark.acceptance
def test_missing_file(tmp_path, target):
    with pytest.raises(DatabaseImportError, match="not found"):
        import_duckdb_file(target, tmp_path / "absent.duckdb")


@pytest.mark.acceptance
def test_unknown_mode(source_db, target):
    with pytest.raises(DatabaseImportError, match="Unknown mode"):
        import_duckdb_file(target, source_db, mode="merge")


@pytest.mark.acceptance
def test_dependency_order_puts_parents_first():
    order = _dependency_order(["order_items", "orders", "products"], {"order_items": {"orders", "products"}})

    assert order.index("orders") < order.index("order_items")
    assert order.index("products") < order.index("order_items")


@pytest.mark.acceptance
def test_dependency_order_survives_a_cycle():
    order = _dependency_order(["a", "b"], {"a": {"b"}, "b": {"a"}})

    assert sorted(order) == ["a", "b"]


@pytest.mark.acceptance
def test_read_generator_meta(tmp_path):
    db = tmp_path / "datasource.duckdb"
    db.write_bytes(b"")
    (tmp_path / ".datasource.meta.json").write_text(json.dumps({"roles": {"orders": "fact"}}), encoding="utf-8")

    assert read_generator_meta(db) == {"roles": {"orders": "fact"}}
    assert read_generator_meta(tmp_path / "other.duckdb") is None


@pytest.mark.acceptance
def test_existing_table_probe_ignores_other_catalogs(source_db, target, tmp_path):
    """A connector may ATTACH another catalog (an Iceberg REST catalog, a staging database).

    Counting its tables as "already here" made skip_existing skip a table the target does not have,
    and report success while importing nothing.
    """
    other = tmp_path / "other.duckdb"
    con = duckdb.connect(str(other))
    con.execute("CREATE TABLE products (x BIGINT)")
    con.close()
    target.execute(f"ATTACH '{other}' AS lake (READ_ONLY)")

    out = import_duckdb_file(target, source_db, mode="skip_existing")

    assert out["skipped"] == []
    assert out["imported"] == {"products": 2, "orders": 3}


@pytest.mark.acceptance
def test_dependency_order_ignores_out_of_scope_parents():
    """A subset import must not fall into the cycle branch because a parent was left out - the
    tables that do have an in-scope parent still need parents-first ordering."""
    order = _dependency_order(["order_items", "orders"], {"order_items": {"orders", "products"}})

    assert order.index("orders") < order.index("order_items")


@pytest.mark.acceptance
def test_refused_table_is_not_reported_as_degraded(target, tmp_path):
    """`degraded` means "imported, constraints lost". A table that was not imported at all is a
    different outcome and the caller has to be able to tell them apart."""
    src = tmp_path / "odd.duckdb"
    con = duckdb.connect(str(src))
    con.execute('CREATE TABLE "weird-name" (id BIGINT)')
    con.execute('INSERT INTO "weird-name" VALUES (1)')
    con.close()

    out = import_duckdb_file(target, src)

    assert out["imported"] == {}
    assert out["degraded"] == []
    assert out["refused"] and "weird-name" in out["refused"][0]


class TestImportTool:
    """The tool layer around ``import_duckdb_file``.

    The function itself is covered above; this covers the wrapper an agent actually calls - path
    resolution, the DuckDB-only gate, and the shape of what comes back.
    """

    @pytest.fixture
    def tool(self, tmp_path, monkeypatch):
        from datus.tools.db_tools.config import DuckDBConfig
        from datus.tools.db_tools.duckdb_connector import DuckdbConnector
        from datus.tools.func_tool.database import DBFuncTool

        monkeypatch.chdir(tmp_path)
        connector = DuckdbConnector(DuckDBConfig(db_path=str(tmp_path / "target.duckdb"), enable_external_access=True))
        return DBFuncTool(connector)

    @pytest.fixture
    def build_db(self, tmp_path):
        """A generated database sitting where the skill puts it, relative to the workspace."""
        build = tmp_path / "data" / "_build"
        build.mkdir(parents=True)
        con = duckdb.connect(str(build / "datasource.duckdb"))
        con.execute(SOURCE_DDL)
        con.execute("INSERT INTO products VALUES (1, 'SKU-1', 'Widget', 9.90)")
        con.execute("INSERT INTO orders VALUES (10, 1, 9.90)")
        con.execute("COMMENT ON TABLE orders IS 'Order header'")
        con.close()
        return "data/_build/datasource.duckdb"

    @pytest.mark.acceptance
    def test_import_reports_what_landed(self, tool, build_db):
        result = tool.import_database_file(path=build_db)

        assert result.success == 1
        assert result.result["tables"] == {"products": 1, "orders": 1}
        assert result.result["table_count"] == 2
        assert result.result["total_rows"] == 2
        assert "degraded" not in result.result
        with tool.connector.exclusive_connection() as con:
            assert con.execute("SELECT count(*) FROM orders").fetchone()[0] == 1

    def test_whole_datasource_operations_refuse_additional_scope(self, tool, build_db):
        from datus.tools.func_tool.database import DBFuncTool

        scoped = DBFuncTool(tool.connector, additional_scoped_tables=["orders"])
        result = scoped.import_database_file(path=build_db)
        assert result.success == 0
        assert "operates on the whole datasource" in result.error

        result = scoped.check_datasource_quality()
        assert result.success == 0
        assert "operates on the whole datasource" in result.error

    @pytest.mark.acceptance
    def test_import_preserves_keys_through_the_tool(self, tool, build_db):
        tool.import_database_file(path=build_db)

        with tool.connector.exclusive_connection() as con:
            found = {
                (t, k)
                for t, k in con.execute(
                    "SELECT table_name, constraint_type FROM duckdb_constraints() "
                    "WHERE database_name = current_database()"
                ).fetchall()
            }
        assert ("products", "PRIMARY KEY") in found
        assert ("orders", "FOREIGN KEY") in found

    @pytest.mark.acceptance
    def test_subset_and_mode_are_passed_through(self, tool, build_db):
        result = tool.import_database_file(path=build_db, tables=["products"], mode="replace")

        assert list(result.result["tables"]) == ["products"]

    @pytest.mark.acceptance
    def test_missing_file_is_reported(self, tool):
        result = tool.import_database_file(path="data/_build/absent.duckdb")

        assert result.success == 0
        assert "not found" in (result.error or "").lower()

    @pytest.mark.acceptance
    def test_unknown_table_is_reported(self, tool, build_db):
        result = tool.import_database_file(path=build_db, tables=["nope"])

        assert result.success == 0
        assert "nope" in (result.error or "")

    @pytest.mark.acceptance
    def test_refused_table_is_surfaced_to_the_caller(self, tool, tmp_path):
        """A table left out has to reach the agent, or it silently ships an incomplete datasource."""
        build = tmp_path / "data" / "_build"
        build.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect(str(build / "odd.duckdb"))
        con.execute('CREATE TABLE "weird-name" (id BIGINT)')
        con.close()

        result = tool.import_database_file(path="data/_build/odd.duckdb")

        assert result.success == 1
        assert result.result["refused"]
        assert "weird-name" in result.result["refused"][0]
        assert "NOT imported" in result.result["note"]

    @pytest.mark.acceptance
    def test_refused_and_degraded_notes_both_survive(self, tool, tmp_path):
        """They are different problems with different fixes; one must not overwrite the other.

        `weird-name` is refused outright, and `child`'s foreign key to it then cannot be created,
        so the same import produces both outcomes.
        """
        build = tmp_path / "data" / "_build"
        build.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect(str(build / "both.duckdb"))
        con.execute('CREATE TABLE "weird-name" (id BIGINT PRIMARY KEY)')
        con.execute('INSERT INTO "weird-name" VALUES (1)')
        con.execute('CREATE TABLE child (cid BIGINT PRIMARY KEY, pid BIGINT REFERENCES "weird-name"(id))')
        con.execute("INSERT INTO child VALUES (10, 1)")
        con.close()

        result = tool.import_database_file(path="data/_build/both.duckdb")

        assert result.result["refused"], "the unsafe name must be reported"
        assert result.result["degraded"], "the child lost its foreign key"
        assert "NOT imported" in result.result["note"]
        assert "without their constraints" in result.result["note"]

    @pytest.mark.acceptance
    def test_replace_is_refused_when_an_outside_table_depends_on_the_target(self, tool, build_db):
        """Detected before anything is dropped: discovering it mid-import leaves the datasource
        half-replaced, and the CREATE OR REPLACE fallback is blocked by the same dependency."""
        with tool.connector.exclusive_connection() as con:
            con.execute("CREATE TABLE products (product_id BIGINT PRIMARY KEY)")
            con.execute("CREATE TABLE report (r BIGINT PRIMARY KEY, p BIGINT REFERENCES products(product_id))")
            before = con.execute(
                "SELECT count(*) FROM duckdb_tables() WHERE database_name = current_database()"
            ).fetchone()[0]

        result = tool.import_database_file(path=build_db)

        assert result.success == 0
        assert "referenced by report" in (result.error or "")
        with tool.connector.exclusive_connection() as con:
            after = con.execute(
                "SELECT count(*) FROM duckdb_tables() WHERE database_name = current_database()"
            ).fetchone()[0]
        assert after == before, "nothing may be dropped when the import is refused"

    @pytest.mark.acceptance
    def test_meta_path_accepts_the_metadata_file_itself(self, tmp_path):
        """The documented contract is the .meta.json path; deriving a sidecar from a sidecar
        silently yielded nothing, so the roles and keys never reached the checker."""
        from datus.tools.db_tools.database_import import read_generator_meta

        (tmp_path / "datasource.duckdb").write_bytes(b"")
        (tmp_path / ".datasource.meta.json").write_text(json.dumps({"roles": {"orders": "fact"}}), encoding="utf-8")

        assert read_generator_meta(tmp_path / ".datasource.meta.json") == {"roles": {"orders": "fact"}}
        assert read_generator_meta(tmp_path / "datasource.duckdb") == {"roles": {"orders": "fact"}}


class TestImportingTheDatasourceItself:
    """The source cannot be the file the datasource is already open on.

    DuckDB answers with `Binder Error: Unique file handle conflict`, which names neither the cause
    nor the fix. A production run generated its "canonical artifact" straight onto the live
    datasource path, failed importing it back with that error, and left a 19 MB `.nfs*` orphan
    where the old file had been unlinked while still open.
    """

    def test_importing_the_open_database_is_refused_with_a_reason(self, tmp_path):
        import duckdb

        from datus.tools.db_tools.database_import import DatabaseImportError, import_duckdb_file

        live = tmp_path / "datasource.duckdb"
        con = duckdb.connect(str(live))
        try:
            con.execute("CREATE TABLE t (id BIGINT)")

            with pytest.raises(DatabaseImportError) as excinfo:
                import_duckdb_file(con, live)

            message = str(excinfo.value)
            assert "IS the file this datasource is open on" in message
            assert "data/_build/" in message, "say where to generate instead"
        finally:
            con.close()

    def test_a_different_file_still_imports(self, tmp_path):
        import duckdb

        from datus.tools.db_tools.database_import import import_duckdb_file

        source = tmp_path / "build.duckdb"
        src = duckdb.connect(str(source))
        src.execute("CREATE TABLE t (id BIGINT PRIMARY KEY); INSERT INTO t VALUES (1), (2)")
        src.close()

        con = duckdb.connect(str(tmp_path / "datasource.duckdb"))
        try:
            outcome = import_duckdb_file(con, source)
            assert outcome["imported"] == {"t": 2}
        finally:
            con.close()


class TestTheSelfImportGuardDegrades:
    """The guard produces a better error message; it must never become a new failure mode.

    Each case asserts the observable consequence rather than "nothing was raised": the import
    proceeds past the guard, so what comes back is the ATTACH-stage failure - or a successful
    import - and never the guard's own refusal.
    """

    def _con_answering(self, rows):
        """A connection that answers ``duckdb_databases()`` with ``rows`` and refuses to ATTACH."""

        class _Result:
            def __init__(self, data):
                self._data = data

            def fetchall(self):
                return self._data

        class _Stub:
            def execute(self, sql):
                if "duckdb_databases" in sql:
                    return _Result(rows)
                raise RuntimeError("ATTACH reached")

        return _Stub()

    def _a_real_source(self, tmp_path):
        """The source has to exist: the not-found check runs before the guard."""
        import duckdb

        source = tmp_path / "build.duckdb"
        con = duckdb.connect(str(source))
        con.execute("CREATE TABLE t (id BIGINT)")
        con.close()
        return source

    def test_a_connection_that_cannot_answer_reaches_the_attach(self, tmp_path):
        from datus.tools.db_tools.database_import import DatabaseImportError, import_duckdb_file

        class _Stub:
            def execute(self, sql):
                if "duckdb_databases" in sql:
                    raise RuntimeError("duckdb_databases() unavailable")
                raise RuntimeError("ATTACH reached")

        with pytest.raises(DatabaseImportError) as excinfo:
            import_duckdb_file(_Stub(), self._a_real_source(tmp_path))

        assert "Cannot attach" in str(excinfo.value), "the guard must not swallow the real failure"
        assert "IS the file this datasource is open on" not in str(excinfo.value)

    def test_a_database_with_no_file_path_reaches_the_attach(self, tmp_path):
        from datus.tools.db_tools.database_import import DatabaseImportError, import_duckdb_file

        with pytest.raises(DatabaseImportError) as excinfo:
            import_duckdb_file(self._con_answering([(None,)]), self._a_real_source(tmp_path))

        assert "Cannot attach" in str(excinfo.value)
        assert "IS the file this datasource is open on" not in str(excinfo.value)

    def test_an_in_memory_database_still_imports(self, tmp_path):
        """``:memory:`` is not a path; resolving it must not stop a perfectly valid import."""
        import duckdb

        from datus.tools.db_tools.database_import import import_duckdb_file

        source = tmp_path / "build.duckdb"
        src = duckdb.connect(str(source))
        src.execute("CREATE TABLE t (id BIGINT PRIMARY KEY); INSERT INTO t VALUES (1), (2), (3)")
        src.close()

        con = duckdb.connect(":memory:")
        try:
            outcome = import_duckdb_file(con, source)
            assert outcome["imported"] == {"t": 3}
        finally:
            con.close()
