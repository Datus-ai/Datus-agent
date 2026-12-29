import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from datus.schemas.node_models import ExecuteSQLResult
from datus.tools.func_tool.database import DBFuncTool
from datus.tools.policy_runtime import PolicyRuntime
from datus.utils.exceptions import DatusException, ErrorCode


def test_complete_result_hooks_preserve_order_and_apply_batch_only_hooks():
    import pyarrow as pa

    runtime = PolicyRuntime(None)
    calls = []

    def batch_hook(result, **kwargs):
        calls.append("batch")
        return SimpleNamespace(
            allowed=True,
            result=result.set_column(0, "value", pa.array(["masked"])),
            applied_policies=["mask"],
        )

    def whole_hook(result, **kwargs):
        calls.append("whole")
        return SimpleNamespace(allowed=True, result=[*result, {"value": "authorized"}], applied_policies=["scope"])

    runtime._runtimes = [
        ("batch-only", SimpleNamespace(after_read_batch=batch_hook)),
        ("whole", SimpleNamespace(after_read_result=whole_hook)),
    ]
    assert runtime.supports_streaming_results is False
    result = runtime.after_read_result(
        [{"value": "private"}],
        sql="SELECT 1",
        datasource="warehouse",
        dialect="duckdb",
        policy_context={},
    )
    assert calls == ["batch", "whole"]
    assert result.result == [{"value": "masked"}, {"value": "authorized"}]
    assert result.applied_policies == ["mask", "scope"]


class FakeRuntime:
    def __init__(
        self,
        *,
        sql: str | None = None,
        result: Any = None,
        allowed: bool = True,
        result_allowed: bool | None = None,
        reason: str | None = None,
    ) -> None:
        self.sql = sql
        self.result = result
        self.allowed = allowed
        self.result_allowed = allowed if result_allowed is None else result_allowed
        self.reason = reason
        self.contexts: list[dict[str, Any]] = []

    def validate_context(self, policy_context: dict[str, Any]) -> SimpleNamespace:
        self.contexts.append(policy_context)
        return SimpleNamespace(allowed=self.allowed, reason=self.reason)

    def before_sql_read(
        self,
        sql: str,
        *,
        datasource: str,
        dialect: str,
        policy_context: dict[str, Any],
    ) -> SimpleNamespace:
        self.contexts.append(policy_context)
        return SimpleNamespace(
            allowed=self.allowed,
            sql=self.sql or sql,
            reason=self.reason,
            applied_policies=["row_scope"] if self.sql else [],
        )

    def after_read_result(
        self,
        result: Any,
        *,
        sql: str,
        datasource: str,
        dialect: str,
        policy_context: dict[str, Any],
    ) -> SimpleNamespace:
        self.contexts.append(policy_context)
        return SimpleNamespace(
            allowed=self.result_allowed,
            result=result if self.result is None else self.result,
            reason=self.reason,
            applied_policies=["email_mask"] if self.result is not None else [],
        )


def config(policy_context: dict[str, Any] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        active_plugin_names=lambda: {"sql-policy"},
        get_plugin_profile=lambda name: {"policies": []},
        policy_context=policy_context or {},
        active_model=lambda: SimpleNamespace(model="test-model"),
    )


def runtime_with(fake: Any, monkeypatch: pytest.MonkeyPatch, profile=None) -> PolicyRuntime:
    monkeypatch.setattr(
        "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
        lambda active: {"sql-policy": lambda profile: fake},
    )
    cfg = config()
    if profile is not None:
        cfg.get_plugin_profile = lambda _: profile
    return PolicyRuntime(cfg)


@pytest.mark.parametrize("streaming", [False, True])
def test_batch_only_plugin_factory_initializes_and_enforces_results(monkeypatch, streaming):
    import pyarrow as pa

    calls = []

    def mask(table, **kwargs):
        calls.append(table.num_rows)
        return SimpleNamespace(
            allowed=True,
            result=table.set_column(0, "secret", pa.array(["masked"] * table.num_rows)),
            applied_policies=["mask"],
        )

    runtime = runtime_with(SimpleNamespace(after_read_batch=mask), monkeypatch)
    assert runtime.runtime_names == ("sql-policy",)
    assert runtime.supports_streaming_results is True
    table = pa.table({"secret": ["private", "private"]})
    kwargs = dict(sql="SELECT secret FROM orders", datasource="warehouse", dialect="duckdb", policy_context={})
    result = runtime.after_read_batch(table, **kwargs) if streaming else runtime.after_read_result(table, **kwargs)
    assert result.allowed is True
    assert calls == [2]
    assert result.result.to_pylist() == [{"secret": "masked"}, {"secret": "masked"}]
    assert result.applied_policies == ["mask"]


def test_batch_only_mask_preserves_ordinary_row_format_and_other_value_types(monkeypatch):
    from datetime import date
    from decimal import Decimal

    import pyarrow as pa

    rows = [
        {
            "id": "0012345678901234567",
            "secret": "private",
            "amount": Decimal("123.4500"),
            "day": date(2026, 1, 1),
            "absent": None,
            "tags": ["a", "b"],
            "details": {"code": "01"},
        }
    ]

    def mask(table, **kwargs):
        return SimpleNamespace(allowed=True, result=table.set_column(1, "secret", pa.array(["masked"])))

    runtime = runtime_with(SimpleNamespace(after_read_batch=mask), monkeypatch)
    decision = runtime.after_read_result(
        rows, sql="SELECT * FROM orders", datasource="warehouse", dialect="duckdb", policy_context={}
    )
    assert decision.allowed is True
    assert decision.result == [{**rows[0], "secret": "masked"}]
    assert str(decision.result[0]["amount"]) == "123.4500"
    assert rows[0]["secret"] == "private"


def test_batch_only_ordinary_rows_preserve_nan(monkeypatch):
    import math

    def allow(table, **kwargs):
        return SimpleNamespace(allowed=True, result=table)

    runtime = runtime_with(SimpleNamespace(after_read_batch=allow), monkeypatch)
    decision = runtime.after_read_result(
        [{"value": float("nan")}],
        sql="SELECT * FROM orders",
        datasource="warehouse",
        dialect="duckdb",
        policy_context={},
    )
    assert decision.allowed is True
    assert len(decision.result) == 1
    assert math.isnan(decision.result[0]["value"])


@pytest.mark.parametrize(
    "rows",
    [
        [{"id": 1}, {"id": 2, "secret": "private"}],
        [{"id": 1}, {"id": "private"}],
        [{"id": 9007199254740993}, {"id": 0.5}],
        [{"id": 2**64 - 1}],
    ],
)
def test_batch_only_conversion_fails_closed_instead_of_dropping_or_coercing_rows(monkeypatch, rows):
    hook = Mock()
    runtime = runtime_with(SimpleNamespace(after_read_batch=hook), monkeypatch)
    with pytest.raises(DatusException, match="cannot convert query rows to an Arrow batch"):
        runtime.after_read_result(
            rows, sql="SELECT * FROM orders", datasource="warehouse", dialect="duckdb", policy_context={}
        )
    hook.assert_not_called()


def test_no_policy_runtime_is_pass_through(monkeypatch):
    monkeypatch.setattr("datus.tools.policy_runtime.collect_plugin_policy_runtime_factories", lambda active: {})
    runtime = PolicyRuntime(config())
    assert runtime.validate_context({}).allowed
    assert (
        runtime.before_sql_read("SELECT 1", datasource="warehouse", dialect="postgres", policy_context={}).sql
        == "SELECT 1"
    )


def test_effective_snapshot_without_provider_fails_closed(monkeypatch):
    monkeypatch.setattr("datus.tools.policy_runtime.collect_plugin_policy_runtime_factories", lambda active: {})
    runtime = PolicyRuntime(config())
    context = {"sql_policy": {"version": "v1", "policies": {}}}
    with pytest.raises(DatusException, match="no implementation is loaded"):
        runtime.before_sql_read("SELECT 1", datasource="warehouse", dialect="duckdb", policy_context=context)
    with pytest.raises(DatusException) as denied:
        runtime.bind_metadata_filter(connector=None, datasource="warehouse", policy_context=context)
    assert denied.value.code is ErrorCode.POLICY_DENIED


@pytest.mark.parametrize("active_names", [None, {"sql-policy"}])
def test_configured_but_missing_plugin_fails_closed(monkeypatch, active_names):
    monkeypatch.setattr("datus.tools.policy_runtime.collect_plugin_policy_runtime_factories", lambda active: {})
    cfg = config()
    cfg.active_plugin_names = lambda: active_names
    cfg.get_plugin_profile = lambda _: {
        "column_masking": [{"column": "db.main.orders.phone", "mask": "redact", "n": 4}]
    }
    with pytest.raises(DatusException, match="Required SQL policy plugin"):
        PolicyRuntime(cfg)


@pytest.mark.parametrize(
    "profiles", [{"custom/a": []}, {"财务组": [{"column": "orders.phone", "mask": "redact", "n": 4}]}]
)
def test_named_profiles_require_the_policy_plugin_even_for_an_empty_ruleset(monkeypatch, profiles):
    monkeypatch.setattr("datus.tools.policy_runtime.collect_plugin_policy_runtime_factories", lambda _: {})
    cfg = config()
    cfg.get_plugin_profile = lambda _: {"policy_revision": "v1", "masking_profiles": profiles}
    with pytest.raises(DatusException, match="Required SQL policy plugin"):
        PolicyRuntime(cfg)


def test_request_selection_without_a_plugin_is_denied(monkeypatch):
    monkeypatch.setattr("datus.tools.policy_runtime.collect_plugin_policy_runtime_factories", lambda _: {})
    runtime = PolicyRuntime(config())
    with pytest.raises(DatusException, match="no implementation is loaded"):
        runtime.validate_context({"masking_profile": "custom/a", "policy_revision": "v1"})


def test_request_selection_requires_a_native_provider(monkeypatch):
    runtime = runtime_with(FakeRuntime(), monkeypatch)
    with pytest.raises(DatusException, match="native source-policy provider"):
        runtime.validate_context({"masking_profile": "custom/a", "policy_revision": "v1"})


@pytest.mark.parametrize("required", [True, False])
def test_request_context_requirement_is_owned_by_the_plugin(monkeypatch, required):
    fake = FakeRuntime()
    fake.requires_request_context = lambda: required
    runtime = runtime_with(fake, monkeypatch)
    assert runtime.requires_request_context() is required
    assert fake.contexts == []


def test_request_context_requirement_falls_back_to_existing_validation(monkeypatch):
    assert runtime_with(FakeRuntime(allowed=False), monkeypatch).requires_request_context()
    assert not runtime_with(FakeRuntime(allowed=True), monkeypatch).requires_request_context()


def test_no_plugin_needs_no_request_context(monkeypatch):
    monkeypatch.setattr("datus.tools.policy_runtime.collect_plugin_policy_runtime_factories", lambda _: {})
    assert not PolicyRuntime(config()).requires_request_context()


@pytest.mark.parametrize("answer", [None, "yes", 1, {}])
def test_invalid_plugin_context_requirements_fail_closed(monkeypatch, answer):
    fake = FakeRuntime()
    fake.requires_request_context = lambda: answer
    runtime = runtime_with(fake, monkeypatch)
    with pytest.raises(DatusException, match="Invalid policy context requirement"):
        runtime.requires_request_context()


def test_empty_legacy_metric_provider_needs_no_connection(monkeypatch):
    legacy = SimpleNamespace(policies=[], before_metric_read=Mock(), before_sql_read=Mock(), after_read_result=Mock())
    runtime = runtime_with(legacy, monkeypatch)
    assert not runtime.requires_bound_read({})
    assert runtime.bind_read(connector=None, datasource="warehouse", policy_context={}) is None
    assert not runtime.protects_raw_reads({}, datasource="warehouse")
    assert runtime.protects_raw_reads({"region": "west"}, datasource="warehouse")


@pytest.mark.parametrize(
    "sql",
    [
        "SHOW TABLES",
        "SELECT * FROM information_schema.tables",
        "SHOW CREATE TABLE main.orders",
        "DESCRIBE main.orders",
        'DESCRIBE main."orders"',
        "DESCRIBE main.orders /*!50000 WHERE 1 = 1 */",
        "DESCRIBE SELECT * FROM orders",
        "PRAGMA storage_info('orders')",
        "SHOW TABLES; SELECT * FROM orders",
        "EXPLAIN ANALYZE SELECT * FROM orders",
    ],
)
@pytest.mark.parametrize("capable", [False, True], ids=["legacy", "metadata-visibility"])
def test_bound_policy_rewrites_metadata_and_query_bodies(monkeypatch, sql, capable):
    bound = SimpleNamespace(target=object(), rewrite_sql=Mock(return_value="SELECT 1"), verify_context=Mock())
    provider = FakeRuntime()
    if capable:
        provider.supports_metadata_visibility = True
    provider.bind_read = Mock(return_value=bound)
    runtime = runtime_with(provider, monkeypatch)

    decision = runtime.before_sql_read(
        sql, datasource="warehouse", dialect="duckdb", policy_context={}, connector=connector()
    )

    bound.rewrite_sql.assert_called_once_with(sql, bound.target)
    assert decision.allowed and decision.sql == "SELECT 1"
    assert decision.verify_context is bound.verify_context


@pytest.mark.parametrize("source", ["profile", "row_filters", "row_selectors"])
def test_legacy_metadata_rejects_mapping_before_binding(monkeypatch, source):
    provider = FakeRuntime()
    bound = SimpleNamespace(
        target="sqlite", rewrite_sql=Mock(return_value="SELECT 1 FROM orders"), verify_context=Mock()
    )
    provider.bind_read = Mock(return_value=bound)
    profile = {"policies": [{"condition": {"operator": " IN_MAPPING "}}]} if source == "profile" else {}
    snapshot = {"policies": {source: [{"mapping": {"table": {"table": "grants"}}}]}}
    runtime = runtime_with(provider, monkeypatch, profile)
    context = {} if profile else {"sql_policy": snapshot}
    kwargs = dict(connector=connector(), datasource="warehouse", policy_context=context)
    with pytest.raises(DatusException) as metadata:
        runtime.bind_metadata_filter(**kwargs)
    assert metadata.value.code is ErrorCode.POLICY_DENIED
    provider.bind_read.assert_not_called()

    decision = runtime.before_sql_read("SELECT * FROM orders", dialect="sqlite", **kwargs)
    bound.rewrite_sql.assert_called_once_with("SELECT * FROM orders", bound.target)
    assert decision.allowed and decision.sql == "SELECT 1 FROM orders"


@pytest.mark.parametrize("snapshot_kind", [None, "row_filters", "row_selectors"])
def test_legacy_mapping_follows_effective_datasource(monkeypatch, snapshot_kind):
    provider = FakeRuntime()
    bound = SimpleNamespace(target="sqlite", rewrite_sql=Mock(return_value="SELECT 1"), verify_context=Mock())
    provider.bind_read = Mock(return_value=bound)
    rule = {"condition": {"operator": "in_mapping"}, "applies_to": {"datasources": ["A"]}}
    runtime = runtime_with(provider, monkeypatch, {"policies": [rule]})
    context = {}
    protected, unrestricted = "A", "B"
    if snapshot_kind:
        protected, unrestricted = "B", "A"
        effective = {"target": {"datasource": protected}, "mapping": {"table": {"table": "grants"}}}
        context = {"sql_policy": {"policies": {snapshot_kind: [effective]}}}

    kwargs = dict(connector=connector(), policy_context=context)
    for source in (protected, None, ""):
        with pytest.raises(DatusException) as denied:
            runtime.bind_metadata_filter(datasource=source, **kwargs)
        assert denied.value.code is ErrorCode.POLICY_DENIED
    assert runtime.bind_metadata_filter(datasource=unrestricted, **kwargs) is None
    provider.bind_read.assert_not_called()

    for source in (protected, unrestricted):
        bound.rewrite_sql.reset_mock()
        decision = runtime.before_sql_read("SELECT 1", dialect="sqlite", datasource=source, **kwargs)
        assert decision.allowed and decision.sql == "SELECT 1"
        bound.rewrite_sql.assert_called_once_with("SELECT 1", bound.target)


def test_metadata_fast_path_validates_without_binding(monkeypatch):
    provider = FakeRuntime()
    provider.supports_metadata_visibility = True
    provider.requires_metadata_filtering = Mock(return_value=False)
    provider.bind_read = Mock()
    runtime = runtime_with(provider, monkeypatch)
    assert runtime.bind_metadata_filter(connector=None, datasource="other", policy_context={}) is None
    provider.requires_metadata_filtering.assert_called_once_with({}, datasource="other")
    for source, context in [("other", {"access_mode": "denied"}), ("other", []), (None, {})]:
        with pytest.raises(DatusException) as denied:
            runtime.bind_metadata_filter(connector=None, datasource=source, policy_context=context)
        assert denied.value.code is ErrorCode.POLICY_DENIED
    provider.requires_metadata_filtering.side_effect = ValueError("invalid policy mode")
    with pytest.raises(DatusException) as invalid:
        runtime.bind_metadata_filter(connector=None, datasource="other", policy_context={"row_filter": {}})
    assert invalid.value.code is ErrorCode.POLICY_DENIED
    provider.bind_read.assert_not_called()


@pytest.mark.parametrize("answer", [[], [True, False], [1], ValueError("private metadata")])
def test_metadata_batch_fails_closed_on_invalid_decisions(monkeypatch, answer):
    provider = FakeRuntime()
    provider.supports_metadata_visibility = True
    provider.requires_metadata_filtering = Mock(return_value=True)
    visibility = Mock(side_effect=answer) if isinstance(answer, Exception) else Mock(return_value=answer)
    provider.bind_read = Mock(
        return_value=SimpleNamespace(metadata_fingerprint="a" * 64, metadata_visibility=visibility)
    )
    runtime = runtime_with(provider, monkeypatch)
    bound = runtime.bind_metadata_filter(connector=connector(), datasource="warehouse", policy_context={})
    with pytest.raises(DatusException) as denied:
        bound.filter_visible(["orders"])
    assert denied.value.code is ErrorCode.POLICY_DENIED
    assert "private metadata" not in str(denied.value)


def test_runtime_chains_sql_and_result_hooks(monkeypatch):
    first = FakeRuntime(sql="SELECT 1 WHERE tenant_id = 1")
    second = FakeRuntime(result=[{"email": "***"}])
    monkeypatch.setattr(
        "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
        lambda active: {"row": lambda profile: first, "mask": lambda profile: second},
    )
    cfg = SimpleNamespace(
        active_plugin_names=lambda: {"row", "mask"},
        get_plugin_profile=lambda name: {},
    )
    runtime = PolicyRuntime(cfg)
    sql = runtime.before_sql_read("SELECT 1", datasource="warehouse", dialect="postgres", policy_context={})
    assert sql.sql == "SELECT 1 WHERE tenant_id = 1"
    assert sql.applied_policies == ["row_scope"]
    result = runtime.after_read_result(
        [{"email": "a@example.com"}],
        sql=sql.sql,
        datasource="warehouse",
        dialect="postgres",
        policy_context={},
    )
    assert result.result == [{"email": "***"}]
    assert result.applied_policies == ["email_mask"]


def test_denial_stops_runtime_chain(monkeypatch):
    runtime = runtime_with(FakeRuntime(allowed=False, reason="access denied"), monkeypatch)
    result = runtime.before_sql_read("SELECT 1", datasource="warehouse", dialect="postgres", policy_context={})
    assert not result.allowed
    assert result.reason == "access denied"


def test_invalid_runtime_decision_fails_closed(monkeypatch):
    class InvalidRuntime:
        def validate_context(self, policy_context):
            return SimpleNamespace(allowed="yes")

    runtime = runtime_with(InvalidRuntime(), monkeypatch)
    with pytest.raises(DatusException, match="boolean allowed"):
        runtime.validate_context({})


def make_db_tool(connector, agent_config, *, default_datasource=None):
    with (
        patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
        patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
    ):
        mock_rag.return_value.schema_store.table_size.return_value = 0
        mock_sem.return_value.get_size.return_value = 0
        return DBFuncTool(connector, agent_config=agent_config, default_datasource=default_datasource)


def connector():
    value = Mock()
    value.dialect = "sqlite"
    value.get_databases.return_value = []
    value.execute_query.return_value = SimpleNamespace(
        success=True,
        sql_return=[{"email": "a@example.com"}],
        error=None,
    )
    return value


@pytest.mark.parametrize("allowed", [False, True])
@pytest.mark.parametrize("emails", [[], ["a@example.com"]])
def test_db_read_cannot_skip_a_batch_only_policy(monkeypatch, allowed, emails):
    import pyarrow as pa

    received = []

    def hook(table, **kwargs):
        received.append(table.to_pylist())
        return SimpleNamespace(
            allowed=allowed,
            result=table.set_column(0, "masked_email", pa.array(["masked"] * table.num_rows, type=pa.string())),
            reason="Batch policy denied read",
            applied_policies=["mask"],
        )

    monkeypatch.setattr(
        "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
        lambda active: {"sql-policy": lambda profile: SimpleNamespace(after_read_batch=hook)},
    )
    db = connector()
    db.execute_query.return_value = ExecuteSQLResult(
        success=True,
        sql_return=pa.table({"email": pa.array(emails, type=pa.string())}),
        result_format="arrow",
        column_names=["email"] if not emails else None,
    )
    result = make_db_tool(db, config()).execute_read_enforced("SELECT * FROM orders", db)
    assert received == [[{"email": email} for email in emails]]
    if allowed:
        assert result.success is True
        assert result.sql_return == [{"masked_email": "masked"} for _ in emails]
        assert result.column_names == ["masked_email"]
    else:
        assert result.success is False
        assert result.error == "Batch policy denied read"
        assert result.sql_return is None


@pytest.mark.parametrize("discard_projection", [False, True])
def test_db_read_keeps_only_the_final_authoritative_arrow_projection(monkeypatch, discard_projection):
    import pyarrow as pa
    from datus_db_core.models import ExecuteSQLResult as ConnectorResult

    def project(result, **kwargs):
        return SimpleNamespace(allowed=True, result=pa.table({"masked_email": pa.array([], type=pa.string())}))

    def discard(result, **kwargs):
        return SimpleNamespace(allowed=True, result=[])

    received_columns = []

    def pass_batch(table, **kwargs):
        received_columns.append(table.column_names)
        return SimpleNamespace(allowed=True, result=table)

    policies = {"project": lambda profile: SimpleNamespace(after_read_result=project)}
    if discard_projection:
        policies["discard"] = lambda profile: SimpleNamespace(after_read_result=discard)
    policies["batch"] = lambda profile: SimpleNamespace(after_read_batch=pass_batch)
    monkeypatch.setattr("datus.tools.policy_runtime.collect_plugin_policy_runtime_factories", lambda active: policies)

    db = connector()
    db.execute_query.return_value = ConnectorResult(
        success=True, sql_return=pa.table({"email": pa.array([], type=pa.string())}), result_format="arrow"
    )
    result = make_db_tool(db, config()).execute_read_enforced("SELECT email FROM orders WHERE 1 = 0", db)

    assert result.success is True
    assert result.sql_return == []
    if discard_projection:
        assert received_columns == [[]]
        assert getattr(result, "column_names", None) is None
    else:
        assert received_columns == [["masked_email"]]
        assert result.column_names == ["masked_email"]


def test_db_read_applies_before_and_after_hooks(monkeypatch):
    fake = FakeRuntime(sql="SELECT * FROM orders WHERE store_id = 1", result=[{"email": "***"}])
    monkeypatch.setattr(
        "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
        lambda active: {"sql-policy": lambda profile: fake},
    )
    cfg = config({"row_filter": {"access_mode": "scoped", "store_ids": [1]}})
    db = connector()
    result = make_db_tool(db, cfg).execute_read_enforced("SELECT * FROM orders", db, datasource="warehouse")
    assert result.success is True
    assert db.execute_query.call_args.args[0] == "SELECT * FROM orders WHERE store_id = 1"
    assert result.sql_return == [{"email": "***"}]
    assert fake.contexts[-1] == cfg.policy_context


@pytest.mark.parametrize("replacement, expected_columns", [(None, ["email"]), ([], None)])
def test_db_read_carries_empty_projection_only_for_original_result(monkeypatch, replacement, expected_columns):
    fake = FakeRuntime(result=replacement)
    monkeypatch.setattr(
        "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
        lambda active: {"sql-policy": lambda profile: fake},
    )
    db = connector()
    db.execute_query.return_value = ExecuteSQLResult(
        success=True, sql_return=[], result_format="list", column_names=["email"]
    )

    result = make_db_tool(db, config()).execute_read_enforced("SELECT email FROM orders WHERE 1 = 0", db)

    assert result.success is True
    assert result.sql_return == []
    assert result.column_names == expected_columns


@pytest.mark.parametrize("level", [logging.DEBUG, logging.INFO])
def test_sql_debug_logs_match_the_statement_sent_to_the_connector(monkeypatch, caplog, level):
    original = "SELECT * FROM orders"
    rewritten = "SELECT * FROM orders WHERE store_id = 1"
    fake = FakeRuntime(sql=rewritten)
    monkeypatch.setattr(
        "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
        lambda active: {"sql-policy": lambda profile: fake},
    )
    cfg = config({"row_filter": {"access_mode": "scoped", "store_ids": [1]}, "private_marker": "not-for-logs"})
    db = connector()
    with caplog.at_level(level):
        result = make_db_tool(db, cfg).execute_read_enforced(original, db, datasource="warehouse")
    assert result.success is True
    db.execute_query.assert_called_once_with(rewritten, result_format="list")
    messages = [record.getMessage() for record in caplog.records]
    sql_logs = [message for message in messages if "sql.policy.rewrite" in message or "sql.execute" in message]
    if level == logging.INFO:
        assert sql_logs == []
    else:
        assert len(sql_logs) == 2
        assert original in sql_logs[0] and rewritten in sql_logs[0]
        assert rewritten in sql_logs[1]
        assert "not-for-logs" not in "\n".join(sql_logs)


def test_db_policy_denial_does_not_execute(monkeypatch):
    fake = FakeRuntime(allowed=False, reason="access denied")
    monkeypatch.setattr(
        "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
        lambda active: {"sql-policy": lambda profile: fake},
    )
    db = connector()
    result = make_db_tool(db, config()).execute_read_enforced("SELECT * FROM orders", db)
    assert not result.success
    assert "access denied" in result.error
    db.execute_query.assert_not_called()


def test_db_policy_denial_is_coded_and_unprefixed(monkeypatch):
    """A refusal has to be distinguishable from a broken query.

    Both used to arrive as ``TOOL_INVALID_INPUT`` inside a string, so the only
    way to tell "you may not see this" from "your SQL is wrong" was to match
    the sentence — and an API surface has to tell them apart to know whether a
    retry button means anything.
    """
    fake = FakeRuntime(allowed=False, reason="you have no value for store_id")
    monkeypatch.setattr(
        "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
        lambda active: {"sql-policy": lambda profile: fake},
    )
    db = connector()
    result = make_db_tool(db, config()).execute_read_enforced("SELECT * FROM orders", db)

    assert result.error_code == ErrorCode.POLICY_DENIED.code
    # Reaches the reader as written, without the wire prefix in front of it.
    assert result.error == "you have no value for store_id"


def test_db_result_policy_denial_is_coded_too(monkeypatch):
    fake = FakeRuntime(result_allowed=False, reason="you may not see these rows")
    monkeypatch.setattr(
        "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
        lambda active: {"sql-policy": lambda profile: fake},
    )
    db = connector()
    result = make_db_tool(db, config()).execute_read_enforced("SELECT * FROM orders", db)

    assert result.error_code == ErrorCode.POLICY_DENIED.code
    assert result.error == "you may not see these rows"


def test_db_non_policy_failure_keeps_the_prefixed_form(monkeypatch):
    """Only a refusal is unwrapped — everything else keeps what the logs expect."""
    db = connector()
    result = make_db_tool(db, config()).execute_read_enforced("SELECT 1; DROP TABLE t", db)

    assert result.success is False
    assert result.error_code is None
    db.execute_query.assert_not_called()


def test_db_result_policy_denial_fails_after_one_execution(monkeypatch):
    fake = FakeRuntime(result_allowed=False, reason="result denied")
    monkeypatch.setattr(
        "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
        lambda active: {"sql-policy": lambda profile: fake},
    )
    db = connector()
    result = make_db_tool(db, config()).execute_read_enforced("SELECT * FROM orders", db)
    assert result.success is False
    assert "result denied" in result.error
    assert result.sql_return is None
    db.execute_query.assert_called_once()


def test_db_revalidates_policy_rewrite(monkeypatch):
    fake = FakeRuntime(sql="DROP TABLE orders")
    monkeypatch.setattr(
        "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
        lambda active: {"sql-policy": lambda profile: fake},
    )
    db = connector()
    result = make_db_tool(db, config()).execute_read_enforced("SELECT * FROM orders", db)
    assert not result.success
    assert "Only read-only queries" in result.error
    db.execute_query.assert_not_called()


def test_db_rejects_empty_policy_rewrite(monkeypatch):
    class EmptyRewriteRuntime(FakeRuntime):
        def before_sql_read(self, sql, *, datasource, dialect, policy_context):
            return SimpleNamespace(allowed=True, sql="", applied_policies=["broken_rewrite"])

    monkeypatch.setattr(
        "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
        lambda active: {"sql-policy": lambda profile: EmptyRewriteRuntime()},
    )
    db = connector()
    result = make_db_tool(db, config()).execute_read_enforced("SELECT * FROM orders", db)
    assert not result.success
    assert "Only read-only queries" in result.error
    db.execute_query.assert_not_called()


class TestDenialExplanation:
    """SaaS knows why a caller was denied; the plugin does not.

    A plugin can only report that context validation failed. "Policy context
    denies all data reads" is true and useless: the reader cannot tell a gap in
    their own profile from a misconfigured policy, and has nothing to ask for.
    Datus-backend attaches the reason to the context under a key the plugins
    ignore, and it is appended here.
    """

    DENIED = {
        "row_filter": {"access_mode": "denied"},
        "x_saas_denial": "you have no value for store_ids, which this project's row policies filter by.",
    }

    def test_validate_context_appends_it(self, monkeypatch):
        rt = runtime_with(FakeRuntime(allowed=False, reason="Policy context denies all data reads"), monkeypatch)

        decision = rt.validate_context(self.DENIED)

        assert decision.allowed is False
        assert "denies all data reads" in decision.reason
        assert "store_ids" in decision.reason

    def test_before_sql_read_appends_it(self, monkeypatch):
        rt = runtime_with(FakeRuntime(allowed=False, reason="Policy context denies all data reads"), monkeypatch)

        decision = rt.before_sql_read(
            "SELECT * FROM orders", datasource="w", dialect="postgres", policy_context=self.DENIED
        )

        assert decision.allowed is False
        assert "store_ids" in decision.reason

    def test_without_the_key_the_reason_is_untouched(self, monkeypatch):
        rt = runtime_with(FakeRuntime(allowed=False, reason="Policy context denies all data reads"), monkeypatch)

        decision = rt.validate_context({"row_filter": {"access_mode": "denied"}})

        assert decision.reason == "Policy context denies all data reads"

    @pytest.mark.parametrize("junk", [None, "", "   ", 42, {"a": 1}])
    def test_a_malformed_key_is_ignored(self, monkeypatch, junk):
        """It arrives over the wire; it must not be able to break a refusal."""
        rt = runtime_with(FakeRuntime(allowed=False, reason="denied"), monkeypatch)

        decision = rt.validate_context({"row_filter": {"access_mode": "denied"}, "x_saas_denial": junk})

        assert decision.allowed is False
        assert decision.reason == "denied"

    def test_an_allowed_context_is_unaffected(self, monkeypatch):
        rt = runtime_with(FakeRuntime(), monkeypatch)

        assert rt.validate_context({"row_filter": {"access_mode": "unrestricted"}, "x_saas_denial": "unused"}).allowed


@pytest.mark.parametrize("initial_where", [None, "amount > 0"])
@pytest.mark.parametrize("returned_fields", [{}, {"where": None}])
def test_metric_hook_without_rewrite_preserves_input(monkeypatch, initial_where, returned_fields):
    hook = Mock(return_value=SimpleNamespace(allowed=True, **returned_fields))
    runtime = runtime_with(SimpleNamespace(before_metric_read=hook), monkeypatch)

    result = runtime.before_metric_read(datasets={"orders"}, where=initial_where, policy_context={})

    assert result.allowed
    assert result.where == initial_where


def test_metric_hook_none_preserves_earlier_policy_filters(monkeypatch):
    original = "amount > 0"
    scoped = "(amount > 0) AND store_id = 7"
    first = Mock(return_value=SimpleNamespace(allowed=True, where=scoped, applied_policies=["store_scope"]))
    second = Mock(return_value=SimpleNamespace(allowed=True, where=None))
    third = Mock(return_value=SimpleNamespace(allowed=True))
    monkeypatch.setattr(
        "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
        lambda _: {
            "scope": lambda _: SimpleNamespace(before_metric_read=first),
            "check": lambda _: SimpleNamespace(before_metric_read=second),
            "observe": lambda _: SimpleNamespace(before_metric_read=third),
        },
    )
    runtime = PolicyRuntime(config())

    result = runtime.before_metric_read(datasets={"orders"}, where=original, policy_context={})

    assert first.call_args.kwargs["where"] == original
    assert second.call_args.kwargs["where"] == scoped
    assert third.call_args.kwargs["where"] == scoped
    assert result.where == scoped
    assert result.applied_policies == ["store_scope"]


@pytest.mark.parametrize("invalid_where", [False, 0, [], {}])
def test_metric_hook_rejects_non_string_filters(monkeypatch, invalid_where):
    hook = Mock(return_value=SimpleNamespace(allowed=True, where=invalid_where))
    runtime = runtime_with(SimpleNamespace(before_metric_read=hook), monkeypatch)

    with pytest.raises(DatusException, match="non-string filter") as exc:
        runtime.before_metric_read(datasets={"orders"}, where="amount > 0", policy_context={})

    assert exc.value.code == ErrorCode.COMMON_CONFIG_ERROR


@pytest.mark.parametrize("fixed,allowed", [("protected", False), ("native", True), (None, False)])
def test_single_connector_policy_uses_bound_identity(datasource_policy, fixed, allowed):
    cfg = config({"tenant": "west"})
    cfg.services = SimpleNamespace(default_datasource="native")
    db = connector()
    tool = make_db_tool(db, cfg, default_datasource=fixed)
    result = tool.execute_read_enforced("SELECT 1", db, datasource="other")
    assert result.success is allowed
    if allowed:
        db.execute_query.assert_called_once_with("SELECT 1", result_format="list")
    else:
        assert result.error_code == ErrorCode.POLICY_DENIED.code
        assert ("returned no bound policy" if fixed else "confirm the datasource") in result.error
        db.execute_query.assert_not_called()


@pytest.mark.parametrize("hook", ["before_sql_read", "after_read_result", "after_read_batch"])
def test_raw_reads_respect_an_independent_read_hook(datasource_policy, hook):
    # The native provider explicitly allows this source. Another policy still needs its hook to run.
    datasource_policy["other"] = lambda _: SimpleNamespace(**{hook: Mock()})
    runtime = PolicyRuntime(config())
    assert runtime.protects_raw_reads({"region": "west"}, datasource="native")
    assert runtime.protects_raw_reads({}, datasource="native")
    assert runtime.bind_read(connector=None, datasource="native", policy_context={"region": "west"}) is None


def test_inactive_bound_provider_preserves_other_hooks(datasource_policy):
    class Other:
        def requires_bound_read(self, context):
            return True

        def validate_context(self, context):
            return SimpleNamespace(allowed=True)

        def before_sql_read(self, sql, **kwargs):
            return SimpleNamespace(allowed=True, sql=sql + " LIMIT 1")

        def before_metric_read(self, *, datasource, where, **kwargs):
            return SimpleNamespace(allowed=True, where=f"{where} AND source = '{datasource}'")

    datasource_policy["other"] = lambda _: Other()
    runtime = PolicyRuntime(config())
    assert runtime.requires_bound_read({}, datasource="native")
    assert runtime.bind_read(connector=None, datasource="native", policy_context={}) is None
    sql = runtime.before_sql_read("SELECT * FROM orders", datasource="native", dialect="sqlite", policy_context={})
    assert sql.allowed and sql.sql == "SELECT * FROM orders LIMIT 1" and sql.verify_context is None
    metric = runtime.before_metric_read(datasets={"orders"}, where="n > 0", policy_context={}, datasource="native")
    assert metric.allowed and metric.where == "n > 0 AND source = 'native'"


@pytest.mark.parametrize("context", [{"row_filter": {"access_mode": "denied"}}, {"sql_policy": []}, []])
def test_invalid_or_denied_context_blocks_native_reads(datasource_policy, context):
    db = connector()
    cfg = config()
    result = make_db_tool(db, cfg, default_datasource="native").execute_read_enforced(
        "SELECT 1", db, policy_context=context
    )
    assert not result.success
    db.execute_query.assert_not_called()


def test_multi_connector_policy_follows_routing(datasource_policy):
    from datus.tools.db_tools.db_manager import DBManager

    connections = {"protected": connector(), "native": connector()}
    manager = Mock(spec=DBManager)
    manager.get_conn.side_effect = lambda source, database, **kwargs: connections[source]
    cfg = config()
    cfg.current_datasource = "protected"
    cfg.current_db_configs = lambda: connections
    tool = make_db_tool(manager, cfg)
    result = tool.read_query("SELECT * FROM orders", datasource="native", compress=False)
    assert result.success == 1, result.error
    connections["native"].execute_query.assert_called_once_with("SELECT * FROM orders", result_format="list")
    for source in ("protected", "native", "unknown"):
        refused = tool.execute_read_enforced("SELECT * FROM orders", tool.connector, datasource=source)
        assert refused.error_code == ErrorCode.POLICY_DENIED.code
    connections["protected"].execute_query.assert_not_called()


def test_requirement_hook_failure_is_not_retried_without_datasource(monkeypatch):
    class FailingProvider:
        def validate_context(self, context):
            return SimpleNamespace(allowed=True)

        def requires_bound_read(self, context, **kwargs):
            if "datasource" in kwargs:
                raise TypeError("failed inside provider")
            return False

    runtime = runtime_with(FailingProvider(), monkeypatch)
    with pytest.raises(DatusException, match="failed inside provider"):
        runtime.requires_bound_read({}, datasource="native")


@pytest.mark.parametrize("relation", ["orders", "orders_view"])
def test_matched_provider_rewrites_and_verifies_the_actual_read(monkeypatch, relation):
    db = connector()
    verify = Mock()
    scoped_sql = f"SELECT * FROM {relation} WHERE tenant_id = 7"

    class Provider:
        def validate_context(self, context, *, datasource=None):
            return SimpleNamespace(allowed=datasource == "warehouse")

        def requires_bound_read(self, context, *, datasource=None):
            return datasource == "warehouse"

        def bind_read(self, *, read_context, policy_context):
            assert read_context.connector is db and read_context.datasource == "warehouse"
            return SimpleNamespace(
                target=7, rewrite_sql=lambda sql, target: f"{sql} WHERE tenant_id = {target}", verify_context=verify
            )

    runtime_with(Provider(), monkeypatch)
    cfg = config()
    tool = make_db_tool(db, cfg, default_datasource="warehouse")
    result = tool.execute_read_enforced(f"SELECT * FROM {relation}", db, datasource="other")
    assert result.success is True, result.error
    db.execute_query.assert_called_once_with(scoped_sql, result_format="list")
    verify.assert_called_once_with()
