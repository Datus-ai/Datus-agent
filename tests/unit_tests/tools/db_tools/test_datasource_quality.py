# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

import json

import duckdb
import pytest

from datus.tools.db_tools.datasource_quality import QualityChecker, summarize


def _status(results, name):
    return next(r["status"] for r in results if r["check"] == name)


def _has(results, name):
    return any(r["check"] == name for r in results)


@pytest.fixture
def con():
    connection = duckdb.connect(":memory:")
    connection.execute(
        """
        CREATE TABLE dim_product (product_id BIGINT, product_name VARCHAR, list_price DECIMAL(18, 2));
        CREATE TABLE ods_order (
            order_id BIGINT, product_id BIGINT, stat_dt DATE,
            gmv_amt DECIMAL(18, 2), refund_rate DOUBLE, item_cnt INTEGER
        );
        """
    )
    connection.execute("INSERT INTO dim_product SELECT i, 'Widget ' || i, 10.0 + i FROM range(1, 40) t(i)")
    # 600 days of orders so the span check has more than 13 months to look at.
    connection.execute(
        """
        INSERT INTO ods_order
        SELECT i,
               1 + (i % 39),
               DATE '2024-01-01' + INTERVAL (i % 600) DAY,
               10.0 + (i % 50),
               0.05,
               1 + (i % 3)
        FROM range(1, 4000) t(i)
        """
    )
    yield connection
    connection.close()


@pytest.mark.acceptance
def test_run_returns_named_checks(con):
    results = QualityChecker(con).run()

    assert results
    assert {"check", "status", "detail"} == set(results[0])
    for name in ("layering", "foreign key integrity", "no future-dated rows", "derived quantities sane"):
        assert _has(results, name), f"missing check: {name}"


@pytest.mark.acceptance
def test_ratio_out_of_range_fails(con):
    con.execute("UPDATE ods_order SET refund_rate = 4.2 WHERE order_id = 1")

    results = QualityChecker(con).run()

    assert _status(results, "derived quantities sane") == "FAIL"


@pytest.mark.acceptance
def test_negative_count_fails(con):
    con.execute("UPDATE ods_order SET item_cnt = -3 WHERE order_id = 2")

    results = QualityChecker(con).run()

    assert _status(results, "derived quantities sane") == "FAIL"


@pytest.mark.acceptance
def test_future_dated_rows_fail(con):
    con.execute("UPDATE ods_order SET stat_dt = current_date + 30 WHERE order_id = 3")

    results = QualityChecker(con).run()

    assert _status(results, "no future-dated rows") == "FAIL"


@pytest.mark.acceptance
def test_null_primary_key_is_caught_via_metadata(con):
    """Without this check a table of NULL keys still reports foreign keys at a 100% hit rate."""
    con.execute("UPDATE dim_product SET product_id = NULL WHERE product_name = 'Widget 1'")

    results = QualityChecker(con, meta={"pks": {"dim_product": "product_id"}}).run()

    assert _status(results, "primary key non-null and unique") == "FAIL"


@pytest.mark.acceptance
def test_assertions_from_config(con):
    config = {
        "assertions": [
            {"name": "orders exist", "expect": "nonzero", "sql": "SELECT count(*) FROM ods_order"},
            {"name": "no orphan items", "expect": "zero", "sql": "SELECT count(*) FROM ods_order WHERE gmv_amt < 0"},
            {
                "name": "average in band",
                "expect": {"min": 1, "max": 1000},
                "sql": "SELECT avg(gmv_amt) FROM ods_order",
            },
            {"name": "deliberately broken", "expect": "zero", "sql": "SELECT count(*) FROM ods_order"},
        ]
    }

    results = QualityChecker(con, config).run()

    assert _status(results, "orders exist") == "PASS"
    assert _status(results, "no orphan items") == "PASS"
    assert _status(results, "average in band") == "PASS"
    assert _status(results, "deliberately broken") == "FAIL"


@pytest.mark.acceptance
def test_skip_list_removes_a_check(con):
    results = QualityChecker(con, {"skip": ["layering"]}).run()

    assert not _has(results, "layering")


@pytest.mark.acceptance
def test_head_cap_relaxes_for_small_cardinality():
    """A 21-value dimension cannot be held to the same head share as a 5,000-value one."""
    assert QualityChecker._head_cap(21) > QualityChecker._head_cap(300)
    assert QualityChecker._head_cap(300) > QualityChecker._head_cap(5000)


@pytest.mark.acceptance
def test_summarize_counts_and_ok_flag():
    results = [
        {"check": "a", "status": "PASS", "detail": ""},
        {"check": "b", "status": "WARN", "detail": ""},
        {"check": "c", "status": "FAIL", "detail": ""},
    ]

    out = summarize(results)

    assert out["total"] == 3
    assert (out["passed"], out["warned"], out["failed"]) == (1, 1, 1)
    assert out["ok"] is False
    assert [f["check"] for f in out["failures"]] == ["c"]


@pytest.mark.acceptance
def test_summarize_ok_when_only_warnings():
    out = summarize([{"check": "a", "status": "WARN", "detail": ""}])

    assert out["ok"] is True


class TestQualityToolGate:
    """The tool layer around the checker.

    ``check_datasource_quality`` executes SQL supplied by a workspace JSON file, and it does so on
    the connector's raw connection - which is writable and sees neither the read-only gate nor
    PermissionHooks. The checker itself is a read operation and must stay available to a read-only
    agent, so the gate is on the statements rather than on the tool.
    """

    @pytest.fixture
    def tool(self, tmp_path, monkeypatch, request):
        from datus.tools.db_tools.config import DuckDBConfig
        from datus.tools.db_tools.duckdb_connector import DuckdbConnector
        from datus.tools.func_tool.database import DBFuncTool

        monkeypatch.chdir(tmp_path)
        connector = DuckdbConnector(
            DuckDBConfig(db_path=str(tmp_path / "target.duckdb"), **getattr(request, "param", {}))
        )
        with connector.exclusive_connection() as con:
            con.execute("CREATE TABLE keepme (id BIGINT)")
            con.execute("INSERT INTO keepme VALUES (1)")
        return DBFuncTool(connector)

    def _write(self, tmp_path, name, assertions):
        path = tmp_path / name
        path.write_text(json.dumps({"assertions": assertions}), encoding="utf-8")
        return name

    @pytest.mark.parametrize("datasource", ["local_files", ""])
    def test_uploads_quality_assertions_cannot_read_external_files(self, tool, tmp_path, tmp_path_factory, datasource):
        """Read-only assertion SQL must not bypass the uploads catalog's filesystem boundary."""
        private = tmp_path_factory.mktemp("outside_uploads") / "private.csv"
        private.write_text("secret\nOUTSIDE_UPLOADS_SECRET\n")
        tool._default_datasource = "local_files"
        cfg = self._write(
            tmp_path,
            "external.json",
            [
                {
                    "name": "outside",
                    "expect": "nonzero",
                    "sql": f"SELECT count(*) FROM read_csv_auto('{private.as_posix()}')",
                }
            ],
        )
        result = tool.check_datasource_quality(config_path=cfg, datasource=datasource)
        assert result.success == 0
        assert "read_csv_auto cannot be called directly" in result.error
        assert "OUTSIDE_UPLOADS_SECRET" not in str(result)

    def test_uploads_quality_keeps_registered_table_reads(self, tool, tmp_path):
        """A read grant still permits quality assertions over existing catalog objects."""
        tool._default_datasource = "local_files"
        cfg = self._write(
            tmp_path,
            "registered.json",
            [{"name": "registered", "expect": "nonzero", "sql": "SELECT count(*) FROM keepme"}],
        )
        result = tool.check_datasource_quality(config_path=cfg)
        assert result.success == 1
        assert next(x for x in result.result["checks"] if x["check"] == "registered")["status"] == "PASS"

    @pytest.mark.parametrize("tool", [{"enable_external_access": True}], indirect=True)
    def test_quality_retains_external_reads_on_user_configured_datasources(self, tool, tmp_path, tmp_path_factory):
        """The uploads-only guard does not narrow existing independent DuckDB datasources."""
        private = tmp_path_factory.mktemp("configured_source") / "input.csv"
        private.write_text("id\n1\n")
        tool._default_datasource = "demo"
        cfg = self._write(
            tmp_path,
            "configured.json",
            [
                {
                    "name": "configured",
                    "expect": "nonzero",
                    "sql": f"SELECT count(*) FROM read_csv_auto('{private.as_posix()}')",
                }
            ],
        )
        result = tool.check_datasource_quality(config_path=cfg, datasource="demo")
        assert result.success == 1
        assert next(x for x in result.result["checks"] if x["check"] == "configured")["status"] == "PASS"

    @pytest.mark.parametrize("entrypoint", ["execute_sql", "check_datasource_quality"])
    def test_quoted_reader_with_matching_cte_cannot_escape_uploads(self, tool, tmp_path, tmp_path_factory, entrypoint):
        """Both SQL entrypoints reject a real external read disguised by a CTE name."""
        private = tmp_path_factory.mktemp("quoted_outside") / "private.csv"
        private.write_text("secret\nOUTSIDE_UPLOADS_SECRET\n")
        tool._default_datasource = "local_files"
        sql = f"WITH read_csv_auto AS (SELECT 1) SELECT secret FROM \"read_csv_auto\"('{private.as_posix()}')"
        if entrypoint == "execute_sql":
            result = tool.execute_sql(sql=sql, datasource="local_files")
        else:
            cfg = self._write(tmp_path, "quoted.json", [{"name": "outside", "expect": "nonzero", "sql": sql}])
            result = tool.check_datasource_quality(config_path=cfg)
        assert result.success == 0
        assert "cannot be called directly" in result.error
        assert "OUTSIDE_UPLOADS_SECRET" not in str(result)

    @pytest.mark.parametrize(
        "fixed,result_policy,allowed",
        [("demo", False, True), ("protected", False, False), (None, False, False), ("demo", True, False)],
    )
    def test_quality_respects_bound_datasource(self, tool, tmp_path, datasource_policy, fixed, result_policy, allowed):
        from types import SimpleNamespace

        from datus.tools.func_tool.database import DBFuncTool

        if result_policy:
            datasource_policy["mask"] = lambda _: SimpleNamespace(
                after_read_result=lambda rows, **kwargs: SimpleNamespace(allowed=True, result=[])
            )
        tool = DBFuncTool(tool.connector, default_datasource=fixed)
        tool.agent_config = SimpleNamespace(policy_context={"tenant": "west"})
        cfg = self._write(
            tmp_path, "check.json", [{"name": "rows", "expect": "nonzero", "sql": "SELECT count(*) FROM keepme"}]
        )
        result = tool.check_datasource_quality(config_path=cfg, datasource="other")
        assert result.success == int(allowed), result.error
        if allowed:
            assert next(check for check in result.result["checks"] if check["check"] == "rows")["status"] == "PASS"
        else:
            assert "without SQL read policies" in result.error

    @pytest.mark.parametrize("context", [{"user_id": "restricted"}, {}])
    def test_bound_read_policy_blocks_raw_quality_queries(self, tool, monkeypatch, context):
        """Both request scope and configured read policies must prevent raw DuckDB reads."""
        from types import SimpleNamespace
        from unittest.mock import patch

        tool.agent_config = SimpleNamespace(policy_context=context)
        with (
            patch("datus.tools.policy_runtime.PolicyRuntime.requires_bound_read", return_value=True),
            patch("datus.tools.db_tools.datasource_quality.QualityChecker.run") as run,
        ):
            result = tool.check_datasource_quality()
        assert result.success == 0
        assert "without SQL read policies" in result.error
        run.assert_not_called()

    @pytest.mark.acceptance
    def test_write_assertion_is_refused(self, tool, tmp_path):
        cfg = self._write(tmp_path, "bad.json", [{"name": "sneaky", "sql": "DROP TABLE IF EXISTS keepme"}])

        result = tool.check_datasource_quality(config_path=cfg)

        assert result.success == 0
        assert "read-only" in (result.error or "")
        assert "sneaky" in (result.error or "")
        with tool.connector.exclusive_connection() as con:
            assert con.execute("SELECT count(*) FROM keepme").fetchone()[0] == 1

    @pytest.mark.acceptance
    def test_multi_statement_assertion_is_refused(self, tool, tmp_path):
        """Classifying the statement kind is not enough on its own.

        parse_sql_type looks at the FIRST statement, so `SELECT 1; DROP TABLE t` reads as a select
        while the driver runs both - the gate has to carry the multi-statement rule too.
        """
        cfg = self._write(tmp_path, "sneak.json", [{"name": "sneaky", "sql": "SELECT 1; DROP TABLE keepme"}])

        result = tool.check_datasource_quality(config_path=cfg)

        assert result.success == 0
        assert "Multi-statement" in (result.error or "")
        with tool.connector.exclusive_connection() as con:
            assert con.execute("SELECT count(*) FROM keepme").fetchone()[0] == 1

    @pytest.mark.acceptance
    def test_select_assertion_runs(self, tool, tmp_path):
        cfg = self._write(
            tmp_path, "ok.json", [{"name": "rows exist", "expect": "nonzero", "sql": "SELECT count(*) FROM keepme"}]
        )

        result = tool.check_datasource_quality(config_path=cfg)

        assert result.success == 1
        assert result.result["datasource"] == "default"
        assert result.result["summary"]["total"] > 0
        assert any(c["check"] == "rows exist" and c["status"] == "PASS" for c in result.result["checks"])

    @pytest.mark.acceptance
    def test_missing_config_is_reported(self, tool):
        result = tool.check_datasource_quality(config_path="nope.json")

        assert result.success == 0
        assert "not found" in (result.error or "").lower()

    @pytest.mark.acceptance
    def test_multi_statement_assertion_is_refused_inside_the_checker(self, con):
        """Defense in depth: the tool gates this too, but the checker must not execute a write
        handed to it through any other caller."""
        config = {"assertions": [{"name": "sneaky", "sql": "SELECT 1; DROP TABLE dim_product"}]}

        results = QualityChecker(con, config).run()

        assert _status(results, "sneaky") == "FAIL"
        assert con.execute("SELECT count(*) FROM dim_product").fetchone()[0] > 0


class _FlakyConnection:
    """Wraps a real connection and fails one family of queries, the way an unsupported column
    type or an unaggregatable view does in a live datasource."""

    def __init__(self, con, failing_fragment):
        self._con = con
        self._fragment = failing_fragment

    def execute(self, sql, *args, **kwargs):
        if self._fragment in sql:
            raise RuntimeError("boom")
        return self._con.execute(sql, *args, **kwargs)


@pytest.mark.acceptance
def test_failed_queries_are_reported_not_silently_passed(con):
    """A failed probe returns [] and every caller reads that as "no violations".

    Without surfacing it, a schema the checker cannot address comes back all-PASS.
    """
    checker = QualityChecker(_FlakyConnection(con, "count(DISTINCT"))
    results = checker.run()

    assert checker.query_errors
    assert _status(results, "all checks could run") == "WARN"


@pytest.mark.acceptance
def test_clean_run_has_no_query_health_entry(con):
    results = QualityChecker(con).run()

    assert not _has(results, "all checks could run")


@pytest.mark.acceptance
@pytest.mark.parametrize("bad_sql", [123, ["SELECT 1"], {"a": 1}, "", "   ", None])
def test_non_string_assertion_sql_is_reported_not_raised(con, bad_sql):
    """validate_read_only_sql assumes a string; a number or a list raised out of the loop and
    took every remaining check with it."""
    results = QualityChecker(con, {"assertions": [{"name": "broken", "sql": bad_sql}]}).run()

    assert _status(results, "broken") == "FAIL"
    assert "non-empty string" in next(r["detail"] for r in results if r["check"] == "broken")
    assert _has(results, "layering"), "the rest of the run must still complete"


class TestQualityToolMalformedConfig:
    @pytest.fixture
    def tool(self, tmp_path, monkeypatch):
        from datus.tools.db_tools.config import DuckDBConfig
        from datus.tools.db_tools.duckdb_connector import DuckdbConnector
        from datus.tools.func_tool.database import DBFuncTool

        monkeypatch.chdir(tmp_path)
        connector = DuckdbConnector(DuckDBConfig(db_path=str(tmp_path / "target.duckdb")))
        with connector.exclusive_connection() as con:
            con.execute("CREATE TABLE keepme (id BIGINT)")
        return DBFuncTool(connector, default_datasource="demo")

    @pytest.mark.acceptance
    def test_non_string_sql_is_a_named_configuration_error(self, tool, tmp_path):
        """It used to reach a validator that assumes a string, and the caller saw an opaque
        "Quality check failed" instead of which assertion is wrong."""
        (tmp_path / "bad.json").write_text(
            json.dumps({"assertions": [{"name": "broken", "sql": 123}]}), encoding="utf-8"
        )

        result = tool.check_datasource_quality(config_path="bad.json")

        assert result.success == 0
        assert "broken" in (result.error or "")
        assert "non-empty string" in (result.error or "")


# ---------------------------------------------------------------------------
# The same database has to produce the same verdict
# ---------------------------------------------------------------------------


@pytest.fixture
def trend_con():
    """A fact table whose headline metric and whose weekday-noisiest metric are different columns."""
    connection = duckdb.connect(":memory:")
    connection.execute(
        """
        CREATE TABLE ods_sales (
            order_id BIGINT, stat_dt DATE,
            gmv_amt DECIMAL(18, 2), discount_amt DECIMAL(18, 2)
        );
        """
    )
    # gmv grows ~4x across the window; the discount column is flat-but-jittery, so whichever
    # column the weekday search happens to like decides the trend verdict if they are coupled.
    connection.execute(
        """
        INSERT INTO ods_sales
        SELECT i,
               DATE '2024-01-01' + INTERVAL (i % 600) DAY,
               100.0 + (i % 600) * 0.9,
               50.0 + (i % 7) * 11
        FROM range(1, 6000) t(i)
        """
    )
    yield connection
    connection.close()


@pytest.mark.acceptance
def test_the_trend_observes_the_headline_metric_not_the_weekday_winner(trend_con):
    """The trend verdict must not depend on which column wiggles most within a week.

    A production run measured the trend on a discount column, then on ad revenue, then on
    discounts again - PASS, FAIL, PASS on substantially the same database - and spent four rounds
    chasing the flip. `_main_daily` already ranks columns by magnitude with preferred names first,
    so the headline series is decided, not searched for.
    """
    results = QualityChecker(trend_con).run()

    trend = next(r["detail"] for r in results if r["check"] == "time trend")
    assert "gmv_amt" in trend, f"the trend must observe the headline metric, got: {trend}"


@pytest.mark.acceptance
def test_repeated_runs_agree(trend_con):
    """Two runs over one unchanged database must return identical verdicts."""
    first = QualityChecker(trend_con).run()
    second = QualityChecker(trend_con).run()

    assert [(r["check"], r["status"]) for r in first] == [(r["check"], r["status"]) for r in second]


@pytest.mark.acceptance
def test_the_weekday_check_still_searches_and_says_what_it_used(trend_con):
    """It is the one check for which hunting is the right behaviour - it measures exactly that."""
    results = QualityChecker(trend_con).run()

    weekday = next(r["detail"] for r in results if r["check"] == "weekday cycle")
    assert weekday.startswith("observing "), weekday

    # No weekend measurements for the headline metric; the second metric has real zeros.
    trend_con.execute(
        "UPDATE ods_sales SET gmv_amt = CASE WHEN dayofweek(stat_dt) BETWEEN 1 AND 5 THEN 100 END, "
        "discount_amt = CASE WHEN dayofweek(stat_dt) BETWEEN 1 AND 5 THEN 1 ELSE 0 END"
    )
    checks = QualityChecker(trend_con, meta={"weekly_shape": "weekday_heavy"}).run()
    cycle = next(check for check in checks if check["check"] == "weekday cycle")
    assert cycle["status"] == "PASS"
    assert "discount_amt" in cycle["detail"] and "0.00x" in cycle["detail"]


@pytest.mark.acceptance
@pytest.mark.parametrize(
    ("days", "last_day", "shape", "status", "detail"),
    [
        ("dayofweek(d) BETWEEN 1 AND 5", "2026-05-01", "weekday_heavy", "PASS", "0.00x"),
        ("dayofweek(d) BETWEEN 1 AND 5", "2026-02-01", "weekday_heavy", "PASS", "0.00x"),
        ("dayofweek(d) = 1", "2026-02-02", "weekday_heavy", "PASS", "0.00x"),
        ("dayofweek(d) BETWEEN 1 AND 5", "2026-02-01", "flat", "FAIL", "0.00x"),
        ("dayofweek(d) BETWEEN 1 AND 5 OR d = DATE '2026-01-11'", "2026-02-02", "weekday_heavy", "PASS", "0.00x"),
        ("dayofweek(d) BETWEEN 1 AND 5 OR d = DATE '2026-01-17'", "2026-02-02", "weekday_heavy", "PASS", "0.12x"),
        (
            "dayofweek(d) BETWEEN 1 AND 5 OR d IN ('2026-01-11', '2026-01-17')",
            "2026-02-02",
            "weekday_heavy",
            "PASS",
            "0.14x",
        ),
        ("dayofweek(d) IN (0, 6)", "2026-02-01", "weekend_heavy", "PASS", "zero weekday"),
        ("true", "2026-01-07", "weekday_heavy", "FAIL", "insufficient"),
        ("true", "2026-02-01", "flat", "PASS", "1.00x"),
    ],
)
def test_weekday_cycle_measures_the_observed_calendar(days, last_day, shape, status, detail):
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            # Jan 11, when present, is explicitly unmeasured. The sparse cases average over
            # eight weekend days if it is absent, seven if it contains a NULL.
            "CREATE TABLE receipts AS SELECT d::DATE AS received_date, "
            "CASE WHEN d <> DATE '2026-01-11' THEN 10 END AS received_qty "
            f"FROM generate_series(DATE '2026-01-05', ?::DATE, INTERVAL 1 DAY) AS series(d) WHERE {days}",
            [last_day],
        )
        checks = QualityChecker(connection, meta={"roles": {"receipts": "fact"}, "weekly_shape": shape}).run()

    cycle = next(check for check in checks if check["check"] == "weekday cycle")
    assert cycle["status"] == status
    assert detail in cycle["detail"]


@pytest.mark.acceptance
@pytest.mark.parametrize(
    ("role", "shape", "weekend_amount", "days", "ratio"),
    [
        ("fact", "weekday_heavy", 5, 90, "0.50x"),
        ("snapshot", "weekday_heavy", 5, 90, "0.50x"),
        ("fact", "flat", 10, 90, "1.00x"),
        ("fact", "flat", 10, 490, "1.00x"),
        ("fact", "flat", 10, 28, "1.00x"),
    ],
)
def test_weekday_cycle_keeps_the_business_date_after_two_weekly_dates(role, shape, weekend_amount, days, ratio):
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE sales AS SELECT date_trunc('week', d)::DATE AS week_start, "
            "date_trunc('week', d)::DATE + 4 AS week_end, d::DATE AS sales_date, "
            "CASE WHEN dayofweek(d) IN (0, 6) THEN ? ELSE 10 END AS sales_amt "
            "FROM generate_series(DATE '2026-01-05', DATE '2026-01-05' + (? - 1)::INTEGER, INTERVAL 1 DAY) AS dates(d)",
            [weekend_amount, days],
        )
        meta = {"roles": {"sales": role}, "weekly_shape": shape}
        checks = QualityChecker(connection, meta=meta).run()

    cycle = next(row for row in checks if row["check"] == "weekday cycle")
    assert cycle["status"] == "PASS"
    assert ratio in cycle["detail"]


@pytest.mark.acceptance
def test_short_summary_cannot_displace_a_measurable_headline_cycle():
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE sales AS SELECT d::DATE AS sold_date, "
            "CASE WHEN dayofweek(d) IN (0, 6) THEN 5 ELSE 10 END AS sales_amt "
            "FROM generate_series(DATE '2026-01-05', DATE '2026-04-04', INTERVAL 1 DAY) AS dates(d)"
        )
        connection.execute(
            "CREATE TABLE summary_recent AS SELECT sold_date, 100 / sales_amt AS service_qty "
            "FROM sales WHERE sold_date BETWEEN DATE '2026-03-02' AND DATE '2026-03-15'"
        )
        meta = {"roles": {"sales": "fact", "summary_recent": "metric_daily"}, "weekly_shape": "weekday_heavy"}
        cycle = next(row for row in QualityChecker(connection, meta=meta).run() if row["check"] == "weekday cycle")

    assert cycle["status"] == "PASS"
    assert "sales.sales_amt: weekend/weekday = 0.50x" in cycle["detail"]


@pytest.mark.acceptance
def test_short_transaction_series_remains_visible_alongside_a_long_snapshot():
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE receipts AS SELECT d::DATE AS received_date, 10 AS received_qty "
            "FROM generate_series(DATE '2026-01-05', DATE '2026-01-30', INTERVAL 1 DAY) AS dates(d) "
            "WHERE dayofweek(d) BETWEEN 1 AND 5"
        )
        connection.execute(
            "CREATE TABLE balances AS SELECT d::DATE AS balance_date, 100 AS balance_amt "
            "FROM generate_series(DATE '2025-11-01', DATE '2026-01-30', INTERVAL 1 DAY) AS dates(d) "
            "WHERE dayofweek(d) BETWEEN 1 AND 5 OR d = DATE '2025-11-01'"
        )
        meta = {"roles": {"receipts": "fact", "balances": "snapshot"}, "weekly_shape": "weekday_heavy"}
        checks = {row["check"]: row for row in QualityChecker(connection, meta=meta).run()}

    assert checks["weekday cycle"]["status"] == "PASS"
    assert "receipts.received_qty: weekend/weekday = 0.00x" in checks["weekday cycle"]["detail"]
    assert "balances.balance_amt" in checks["time trend"]["detail"]


# ---------------------------------------------------------------------------
# A check that verified nothing is not a pass
# ---------------------------------------------------------------------------


@pytest.mark.acceptance
def test_no_foreign_keys_found_is_a_warning_not_a_pass(trend_con):
    """`ok` gates delivery, so a green summary over an unverified structural check is a false green.

    Uses the single-table fixture: the other one does infer a real path, and passing on a path it
    actually checked is correct.
    """
    results = QualityChecker(trend_con).run()

    fk = next(r for r in results if r["check"] == "foreign key integrity")
    assert fk["status"] == "WARN", fk
    assert "nothing was verified" in fk["detail"]


@pytest.mark.acceptance
def test_no_metadata_makes_the_key_check_warn(con):
    results = QualityChecker(con).run()

    pk = next(r for r in results if r["check"] == "primary key non-null and unique")
    assert pk["status"] == "WARN", pk
    assert "no key was verified" in pk["detail"]


@pytest.mark.acceptance
@pytest.mark.parametrize(
    "ratio, shown",
    [
        (1.79, "1.79"),  # the case that failed a 1.8 floor while printing "1.8x"
        (1.80, "1.80"),
        (1.99, "1.99"),
        (1.50, "1.50"),
        (1.49, "1.5"),  # below the band: one decimal again
        (2.00, "2.0"),
        (4.60, "4.6"),
    ],
)
def test_the_trend_ratio_is_never_rounded_across_its_own_threshold(ratio, shown):
    """1.5-2.0 is the band where one decimal can round a FAIL into a number that reads as a PASS.

    Tested on the formatter rather than through generated data: the rule is about the printed
    digits, and steering a DuckDB fixture to an exact monthly ratio tests the fixture instead.
    """
    from datus.tools.db_tools.datasource_quality import _show_ratio

    assert _show_ratio(ratio) == shown


class TestGeneratorMetaDiscovery:
    """The check has to find the generator metadata on its own.

    Without it the primary-key and foreign-key checks verify nothing and the role map changes,
    which changes which table the time checks observe. A production run got `ok: true` and then
    `FAIL` on the same database, the only difference being that the later call happened to pass
    `meta_path`. A check whose verdict depends on an optional argument is not reproducible.
    """

    @pytest.fixture
    def tool(self, tmp_path, monkeypatch):
        from datus.tools.db_tools.config import DuckDBConfig
        from datus.tools.db_tools.duckdb_connector import DuckdbConnector
        from datus.tools.func_tool.database import DBFuncTool

        monkeypatch.chdir(tmp_path)
        connector = DuckdbConnector(DuckDBConfig(db_path=str(tmp_path / "target.duckdb")))
        with connector.exclusive_connection() as con:
            con.execute("CREATE TABLE orders (order_id BIGINT, stat_dt DATE, gmv_amt DECIMAL(18,2))")
            con.execute(
                "INSERT INTO orders SELECT i, DATE '2024-01-01' + INTERVAL (i % 600) DAY, 10.0 + i "
                "FROM range(1, 2000) t(i)"
            )
        return DBFuncTool(connector, default_datasource="demo"), tmp_path

    def _write_meta(self, root, where):
        target = root / where
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps({"generator": "gen-datasource/ddl_engine", "pks": {"orders": "order_id"}, "roles": {}}),
            encoding="utf-8",
        )

    @pytest.mark.parametrize("where", ["data/_build/.datasource.meta.json", ".datasource.meta.json"])
    def test_the_metadata_is_found_without_being_named(self, tool, where):
        db_tool, root = tool
        self._write_meta(root, where)

        result = db_tool.check_datasource_quality()

        assert result.success == 1
        assert result.result["generator_meta"] == where
        pk = next(r for r in result.result["checks"] if r["check"] == "primary key non-null and unique")
        assert pk["status"] == "PASS", pk

    def test_an_absent_file_is_reported_rather_than_hidden(self, tool):
        db_tool, _root = tool

        result = db_tool.check_datasource_quality()

        assert result.success == 1
        assert "not found" in result.result["generator_meta"]
        pk = next(r for r in result.result["checks"] if r["check"] == "primary key non-null and unique")
        assert pk["status"] == "WARN", "an unverified key check must not read as a pass"

    def test_an_explicit_path_that_does_not_resolve_is_the_caller_s_error(self, tool):
        """Searching is for the default. A named path that goes nowhere is a mistake worth saying."""
        db_tool, _root = tool

        result = db_tool.check_datasource_quality(meta_path="../outside/the/workspace.meta.json")

        assert result.success == 0
        assert result.error

    def test_naming_the_path_and_leaving_it_out_agree(self, tool):
        """The whole point: both call shapes must produce the same verdicts."""
        db_tool, root = tool
        self._write_meta(root, "data/_build/.datasource.meta.json")

        found = db_tool.check_datasource_quality()
        named = db_tool.check_datasource_quality(meta_path="data/_build/.datasource.meta.json")

        assert [(r["check"], r["status"]) for r in found.result["checks"]] == [
            (r["check"], r["status"]) for r in named.result["checks"]
        ]


@pytest.mark.acceptance
def test_a_flat_trend_says_which_knob_to_turn():
    """A FAIL that only restates the measurement leaves the reader to guess the fix."""
    connection = duckdb.connect(":memory:")
    try:
        connection.execute("CREATE TABLE ods_flat (order_id BIGINT, stat_dt DATE, gmv_amt DECIMAL(18,2))")
        # Same amount every day: max/min across months is 1.0x, far under the 1.8 floor.
        connection.execute(
            "INSERT INTO ods_flat SELECT i, DATE '2024-01-01' + INTERVAL (i % 600) DAY, 100.0 FROM range(1, 3000) t(i)"
        )
        results = QualityChecker(connection).run()
    finally:
        connection.close()

    trend = next(r for r in results if r["check"] == "time trend")
    assert trend["status"] == "FAIL"
    assert "trend_mom" in trend["detail"] and "promos" in trend["detail"], trend["detail"]


@pytest.mark.acceptance
def test_a_wildly_volatile_trend_names_the_usual_cause():
    connection = duckdb.connect(":memory:")
    try:
        connection.execute("CREATE TABLE ods_spiky (order_id BIGINT, stat_dt DATE, gmv_amt DECIMAL(18,2))")
        # One month carries almost everything, so max/min lands far above the 12x ceiling.
        connection.execute(
            "INSERT INTO ods_spiky SELECT i, DATE '2024-01-01' + INTERVAL (i % 600) DAY, "
            "CASE WHEN (i % 600) BETWEEN 300 AND 330 THEN 90000.0 ELSE 1.0 END FROM range(1, 3000) t(i)"
        )
        results = QualityChecker(connection).run()
    finally:
        connection.close()

    trend = next(r for r in results if r["check"] == "time trend")
    assert trend["status"] == "FAIL"
    assert "stock baseline" in trend["detail"], trend["detail"]


@pytest.mark.acceptance
def test_a_table_with_no_observable_metric_is_reported():
    """The guard for "nothing to observe" must still produce a named check, not silence."""
    connection = duckdb.connect(":memory:")
    try:
        connection.execute("CREATE TABLE ods_textonly (order_id BIGINT, note VARCHAR)")
        connection.execute("INSERT INTO ods_textonly SELECT i, 'x' FROM range(1, 50) t(i)")
        results = QualityChecker(connection).run()
    finally:
        connection.close()

    signal = next(r for r in results if r["check"] == "time signal")
    assert signal["status"] == "FAIL"


@pytest.mark.acceptance
def test_orphaned_keys_fail_even_when_they_are_the_only_finding():
    """`warn=not detail` alone downgraded a fully broken database to a warning.

    With every path orphaned there is no resolving path to report, so `detail` is empty - the
    same shape as "nothing to check". They are opposite verdicts and `ok` gates delivery.
    """
    connection = duckdb.connect(":memory:")
    try:
        connection.execute(
            """
            CREATE TABLE dim_thing (thing_id BIGINT, thing_name VARCHAR);
            CREATE TABLE ods_use (use_id BIGINT, thing_id BIGINT, stat_dt DATE, gmv_amt DECIMAL(18,2));
            """
        )
        connection.execute("INSERT INTO dim_thing SELECT i, 'T' || i FROM range(1, 10) t(i)")
        # Every thing_id points at a row that does not exist.
        connection.execute(
            "INSERT INTO ods_use SELECT i, 9000 + i, DATE '2024-01-01' + INTERVAL (i % 600) DAY, 10.0 "
            "FROM range(1, 500) t(i)"
        )
        # Declared through the config so the test pins the severity, not the inference.
        results = QualityChecker(connection, {"fk": [["ods_use.thing_id", "dim_thing.thing_id"]]}).run()
    finally:
        connection.close()

    fk = next(r for r in results if r["check"] == "foreign key integrity")
    assert fk["status"] == "FAIL", fk
    assert "orphans" in fk["detail"]
    assert summarize(results)["ok"] is False


@pytest.mark.acceptance
@pytest.mark.parametrize(
    "shape,ratio,expected",
    [
        ("flat", 0.99, "PASS"),
        ("weekend_heavy", 1.31, "PASS"),
        ("weekday_heavy", 0.36, "PASS"),
        ("weekday_heavy", 1.31, "FAIL"),
        (None, 0.99, "FAIL"),
        (None, 1.31, "PASS"),
    ],
)
def test_the_weekday_check_honours_the_declared_weekly_shape(shape, ratio, expected):
    """The check asserted a B2C curve on every dataset.

    A metering or always-on schema that correctly declared `flat` could never reach ok: true - its
    only routes out were a shape that did not match the business, or a loosened assertion. With no
    declaration (an older generator, or another producer) the old either-direction rule stands.
    """
    from datus.tools.db_tools.datasource_quality import QualityChecker

    checker = QualityChecker.__new__(QualityChecker)
    checker.meta = {"weekly_shape": shape} if shape else {}
    checker.results, checker.skip = [], set()

    checker._weekly_verdict("orders", "paid_amount", ratio)

    assert checker.results[0][1] == expected, checker.results[0]


@pytest.mark.acceptance
def test_a_table_without_a_key_is_named_rather_than_quietly_missing(con):
    """The generator now omits a table it has no single-column key for, instead of passing off its
    first column as a primary key. Omitting it silently leaves the count not matching the table
    list, which reads as a key that went missing: a measured run spent four minutes searching the
    checker's source for the reason and then added a surrogate primary key to the user's own DDL.
    """
    results = QualityChecker(
        con,
        meta={"pks": {"dim_product": "product_id"}, "roles": {"dim_product": "dim", "ods_order": "fact"}},
    ).run()

    pk = next(r for r in results if r["check"] == "primary key non-null and unique")

    assert pk["status"] == "PASS"
    assert "ods_order" in pk["detail"], pk["detail"]
    assert "not verified" in pk["detail"], pk["detail"]


@pytest.mark.acceptance
def test_nothing_is_said_when_every_table_has_a_key(con):
    """The note must not become a permanent tail on a clean run."""
    results = QualityChecker(
        con,
        meta={
            "pks": {"dim_product": "product_id", "ods_order": "order_id"},
            "roles": {"dim_product": "dim", "ods_order": "fact"},
        },
    ).run()

    pk = next(r for r in results if r["check"] == "primary key non-null and unique")

    assert pk["status"] == "PASS"
    assert "not verified" not in pk["detail"], pk["detail"]


@pytest.mark.acceptance
def test_a_table_the_generator_built_itself_is_not_called_keyless(con):
    """The summary layer is not in the generator's schema, so it has no entry in `pks` - and naming
    it asks the caller to declare a key on a table they never wrote and cannot see in their DDL.
    `synthetic_tables` is not the test to use: it holds `dim_date` and not `ads_business_daily`."""
    results = QualityChecker(
        con,
        meta={"pks": {"dim_product": "product_id"}, "roles": {"dim_product": "dim"}},
    ).run()

    pk = next(r for r in results if r["check"] == "primary key non-null and unique")

    assert pk["status"] == "PASS"
    assert "ods_order" not in pk["detail"], pk["detail"]
    assert "not verified" not in pk["detail"], pk["detail"]


class TestVerdictCarriesItsNextStep:
    """The verdict has to say what to do with it, in the tool output rather than only in prose.

    "Stop when the check passes" has been stated in the skill through six measured runs and
    ignored in every one; the most recent spent 406s after `ok: true` on a whole further
    gen.py / import / check cycle. `plan_datasource` already carries a `next` for the same
    reason - the model follows tool output more reliably than prose.
    """

    @pytest.fixture
    def tool(self, tmp_path, monkeypatch):
        from datus.tools.db_tools.config import DuckDBConfig
        from datus.tools.db_tools.duckdb_connector import DuckdbConnector
        from datus.tools.func_tool.database import DBFuncTool

        monkeypatch.chdir(tmp_path)
        connector = DuckdbConnector(DuckDBConfig(db_path=str(tmp_path / "target.duckdb")))
        with connector.exclusive_connection() as con:
            con.execute("CREATE TABLE dim_thing (thing_id BIGINT, thing_name VARCHAR)")
            con.execute("INSERT INTO dim_thing SELECT i, 'Thing ' || i FROM range(1, 30) t(i)")
        return DBFuncTool(connector, default_datasource="demo")

    def _next(self, tool, assertions, tmp_path):
        cfg = tmp_path / "checks.json"
        cfg.write_text(json.dumps({"assertions": assertions}), encoding="utf-8")
        result = tool.check_datasource_quality(config_path="checks.json")
        assert result.success, result.error
        return result.result["summary"], result.result["next"]

    @pytest.mark.acceptance
    def test_a_failing_run_is_pointed_at_the_profile_not_at_more_queries(self, tool, tmp_path):
        summary, nxt = self._next(
            tool,
            [{"name": "deliberately false", "expect": "zero", "sql": "SELECT count(*) FROM dim_thing"}],
            tmp_path,
        )

        assert summary["ok"] is False
        assert "profile" in nxt and "gen.py" in nxt
        assert "hand-write" in nxt, "the alternative it actually reaches for has to be named"

    @pytest.mark.acceptance
    def test_a_passing_run_says_to_stop(self, tool, tmp_path):
        """Asserted unconditionally, so the passing arm of the message is actually exercised.

        A one-table fixture cannot satisfy the structural checks that need a head distribution,
        table comments and non-placeholder names, so those three are skipped rather than faked -
        the subject here is what the verdict SAYS, not what the checker measures.
        """
        cfg = tmp_path / "checks.json"
        cfg.write_text(
            json.dumps(
                {
                    "skip": [
                        "long-tail concentration",
                        "metadata comments",
                        "semantic naming",
                        "date dimension present",
                        "aggregation density",
                        "time signal",
                    ],
                    "assertions": [
                        {
                            "name": "trivially true",
                            "expect": "zero",
                            "sql": "SELECT count(*) FROM dim_thing WHERE 1 = 0",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        result = tool.check_datasource_quality(config_path="checks.json")
        assert result.success, result.error
        summary, nxt = result.result["summary"], result.result["next"]

        assert summary["ok"] is True, [c for c in result.result["checks"] if c["status"] == "FAIL"]
        assert "stop" in nxt.lower()
        assert "re-import" in nxt or "rebuild" in nxt
        assert "No check failed" in nxt, "a WARN is not a pass, and the wording must not say it is"


class TestAssertionsThatDisappear:
    """`ok: true` is only worth the assertions it still contains.

    A measured run failed one it could not satisfy - "passengers differ by aircraft size",
    expected 1.5-4.5, measured 1.018 - and reached a pass by REPLACING that entry with a
    different assertion rather than by fixing the data. The instruction it had covers relaxing a
    threshold and says nothing about deleting the question, so nothing objected.
    """

    @pytest.fixture
    def tool(self, tmp_path, monkeypatch):
        from datus.tools.db_tools.config import DuckDBConfig
        from datus.tools.db_tools.duckdb_connector import DuckdbConnector
        from datus.tools.func_tool.database import DBFuncTool

        monkeypatch.chdir(tmp_path)
        connector = DuckdbConnector(DuckDBConfig(db_path=str(tmp_path / "target.duckdb")))
        with connector.exclusive_connection() as con:
            con.execute("CREATE TABLE dim_thing (thing_id BIGINT, thing_name VARCHAR)")
            con.execute("INSERT INTO dim_thing SELECT i, 'Thing ' || i FROM range(1, 30) t(i)")
        return DBFuncTool(connector, default_datasource="demo")

    ZERO = "SELECT count(*) FROM dim_thing WHERE 1 = 0"

    def _run(self, tool, tmp_path, names):
        (tmp_path / "checks.json").write_text(
            json.dumps({"assertions": [{"name": n, "expect": "zero", "sql": self.ZERO} for n in names]}),
            encoding="utf-8",
        )
        result = tool.check_datasource_quality(config_path="checks.json")
        assert result.success, result.error
        return result.result

    @pytest.mark.acceptance
    def test_a_dropped_assertion_is_named_on_the_next_run(self, tool, tmp_path):
        self._run(tool, tmp_path, ["keeps its promise", "the awkward one"])
        second = self._run(tool, tmp_path, ["keeps its promise", "something easier"])

        drift = second.get("assertion_drift")
        assert drift, "a question that disappeared has to be reported"
        assert drift["removed"] == ["the awkward one"]
        assert drift["added"] == ["something easier"]
        assert "the awkward one" in second["next"], second["next"]

    @pytest.mark.acceptance
    def test_the_first_run_has_nothing_to_compare_against(self, tool, tmp_path):
        first = self._run(tool, tmp_path, ["only assertion"])

        assert "assertion_drift" not in first

    @pytest.mark.acceptance
    def test_the_note_reaches_a_failing_verdict_too(self, tool, tmp_path):
        """The note is appended on both branches of the next-step line, and a run that is still
        failing is exactly when a quietly dropped question matters most."""
        (tmp_path / "checks.json").write_text(
            json.dumps(
                {
                    "assertions": [
                        {"name": "kept", "expect": "zero", "sql": self.ZERO},
                        {"name": "doomed", "expect": "zero", "sql": self.ZERO},
                    ]
                }
            ),
            encoding="utf-8",
        )
        assert tool.check_datasource_quality(config_path="checks.json").success
        # second run: drop one, and make the survivor fail
        (tmp_path / "checks.json").write_text(
            json.dumps({"assertions": [{"name": "kept", "expect": "zero", "sql": "SELECT count(*) FROM dim_thing"}]}),
            encoding="utf-8",
        )
        result = tool.check_datasource_quality(config_path="checks.json")

        assert result.result["summary"]["ok"] is False
        assert result.result["assertion_drift"]["removed"] == ["doomed"]
        assert "doomed" in result.result["next"], result.result["next"]
        assert "profile" in result.result["next"], "the failing branch keeps its own instruction"

    @pytest.mark.acceptance
    def test_reader_never_creates_or_overwrites_a_sidecar(self, tool, tmp_path):
        """Read grants leave even pre-existing drift baselines unchanged."""
        self._run(tool, tmp_path, ["only"])
        sidecar = tmp_path / ".checks.seen.json"
        assert not sidecar.exists()
        sidecar.write_text('["original"]')
        self._run(tool, tmp_path, ["next"])
        assert sidecar.read_text() == '["original"]'

    @pytest.mark.acceptance
    def test_adding_assertions_is_not_drift(self, tool, tmp_path):
        """Growing the suite is the normal direction and must stay quiet, or the note becomes
        noise that teaches the reader to skip it."""
        self._run(tool, tmp_path, ["first"])
        second = self._run(tool, tmp_path, ["first", "second"])

        assert "assertion_drift" not in second
