# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Additional unit tests for datus/configuration/agent_config.py

Covers: resolve_env, file_stem_from_uri, DbConfig.filter_kwargs,
BenchmarkConfig.validate, DocumentConfig.from_dict/merge_cli_args,
load_model_config, AgentConfig helper methods.

CI-level: zero external deps, zero network.
"""

import argparse
from unittest.mock import patch

import pytest

from datus.configuration.agent_config import (
    AgentConfig,
    BenchmarkConfig,
    DashboardConfig,
    DatasetDbConfig,
    DbConfig,
    DocumentConfig,
    KbSearchConfig,
    ModelConfig,
    NodeConfig,
    ServicesConfig,
    ValidationConfig,
    _apply_runtime_db_context_to_dosi_profile,
    _db_config_to_dosi_profile,
    _parse_single_file_db,
    file_stem_from_uri,
    load_model_config,
    resolve_env,
)
from datus.utils.exceptions import DatusException, ErrorCode

pytestmark = pytest.mark.ci


@pytest.mark.parametrize("name, value", [("max_rows", 100_001), ("max_bytes", 100_000_001)])
def test_agent_config_rejects_export_limits_above_hard_ceilings(name, value):
    with pytest.raises(ValueError, match=rf"bulk_query\.{name} must not exceed {value - 1}"):
        AgentConfig(nodes={}, bulk_query={name: value})


class TestMCPExecutionConfig:
    @pytest.mark.parametrize("raw", [True, 8, "invalid", [1], [("max_workers", 2)]])
    def test_malformed_mcp_execution_shape_uses_defaults(self, tmp_path, raw):
        config = AgentConfig(
            nodes={},
            home=str(tmp_path),
            target="mock",
            models={"mock": {"type": "openai", "api_key": "unused", "model": "unused"}},
            skip_init_dirs=True,
            mcp_tool_execution=raw,
        )
        assert config.mcp_tool_execution == {}

    def test_valid_mcp_execution_mapping_is_copied(self, tmp_path):
        from collections import UserDict

        raw = UserDict({"max_workers": "2", "max_queue_size": 0})
        config = AgentConfig(
            nodes={},
            home=str(tmp_path),
            target="mock",
            models={"mock": {"type": "openai", "api_key": "unused", "model": "unused"}},
            skip_init_dirs=True,
            mcp_tool_execution=raw,
        )
        raw["max_workers"] = 9
        assert config.mcp_tool_execution == {"max_workers": "2", "max_queue_size": 0}


# ---------------------------------------------------------------------------
# resolve_env
# ---------------------------------------------------------------------------


class TestResolveEnv:
    def test_plain_string_unchanged(self):
        assert resolve_env("hello") == "hello"

    def test_env_var_substituted(self, monkeypatch):
        monkeypatch.setenv("MY_TEST_KEY", "secret123")
        result = resolve_env("${MY_TEST_KEY}")
        assert result == "secret123"

    def test_missing_env_var_returns_placeholder(self, monkeypatch):
        # Make sure this env var is not set
        monkeypatch.delenv("DATUS_NONEXISTENT_VAR_XYZ", raising=False)
        result = resolve_env("${DATUS_NONEXISTENT_VAR_XYZ}")
        assert result == "<MISSING:DATUS_NONEXISTENT_VAR_XYZ>"

    def test_missing_env_var_with_default_uses_default(self, monkeypatch):
        monkeypatch.delenv("DATUS_NONEXISTENT_VAR_XYZ", raising=False)
        result = resolve_env("${DATUS_NONEXISTENT_VAR_XYZ:-false}")
        assert result == "false"

    def test_env_var_with_default_uses_env_value(self, monkeypatch):
        monkeypatch.setenv("DATUS_ENV_WITH_DEFAULT", "true")
        result = resolve_env("${DATUS_ENV_WITH_DEFAULT:-false}")
        assert result == "true"

    def test_multiple_env_vars_in_string(self, monkeypatch):
        monkeypatch.setenv("HOST_VAR", "localhost")
        monkeypatch.setenv("PORT_VAR", "5432")
        result = resolve_env("${HOST_VAR}:${PORT_VAR}")
        assert result == "localhost:5432"

    def test_none_returns_none(self):
        assert resolve_env(None) is None

    def test_empty_string_returns_empty(self):
        assert resolve_env("") == ""

    def test_non_string_returns_as_is(self):
        assert resolve_env(42) == 42

    def test_file_db_extra_resolves_nested_env_values(self, monkeypatch):
        monkeypatch.setenv("ICEBERG_URI", "http://iceberg-rest:8181")
        monkeypatch.setenv("WAREHOUSE", "s3://warehouse/")
        monkeypatch.setenv("REGION", "us-east-1")

        cfg = _parse_single_file_db(
            {
                "uri": ":memory:",
                "iceberg": {
                    "catalog_uri": "${ICEBERG_URI}",
                    "warehouse": "${WAREHOUSE}",
                    "regions": ["${REGION}"],
                    "tuple_value": ("${REGION}",),
                },
            },
            "duckdb",
        )

        assert cfg.extra["iceberg"]["catalog_uri"] == "http://iceberg-rest:8181"
        assert cfg.extra["iceberg"]["warehouse"] == "s3://warehouse/"
        assert cfg.extra["iceberg"]["regions"] == ["us-east-1"]
        assert cfg.extra["iceberg"]["tuple_value"] == ("us-east-1",)


# ---------------------------------------------------------------------------
# file_stem_from_uri
# ---------------------------------------------------------------------------


class TestFileStemFromUri:
    def test_sqlite_uri(self):
        assert file_stem_from_uri("sqlite:////tmp/foo.db") == "foo"

    def test_duckdb_uri(self):
        assert file_stem_from_uri("duckdb:///path/to/demo.duckdb") == "demo"

    def test_plain_path(self):
        assert file_stem_from_uri("/abs/path/bar.duckdb") == "bar"

    def test_relative_path(self):
        assert file_stem_from_uri("foo.db") == "foo"

    def test_empty_string(self):
        assert file_stem_from_uri("") == ""

    def test_no_extension(self):
        result = file_stem_from_uri("mydb")
        assert result == "mydb"


# ---------------------------------------------------------------------------
# DbConfig.filter_kwargs
# ---------------------------------------------------------------------------


class TestDbConfigFilterKwargs:
    def test_valid_fields_mapped(self):
        kwargs = {"type": "sqlite", "uri": "sqlite:///test.db", "database": "test"}
        cfg = DbConfig.filter_kwargs(DbConfig, kwargs)
        assert cfg.type == "sqlite"
        assert "test.db" in cfg.uri

    def test_unknown_fields_go_to_extra(self):
        kwargs = {"type": "mysql", "host": "localhost", "custom_option": "value123"}
        cfg = DbConfig.filter_kwargs(DbConfig, kwargs)
        assert cfg.extra == {"custom_option": "value123"}

    @pytest.mark.parametrize("overrides", [{}, {"aurora": True, "timeout": 5}])
    def test_explicit_extra_mapping_reaches_runtime_profile(self, monkeypatch, overrides):
        monkeypatch.setenv("TEST_AWS_REGION", "us-east-1")
        extra = {"aws": {"region": "${TEST_AWS_REGION}"}, "timeout": 2, "ssl_verify_cert": False}
        db = DbConfig.filter_kwargs(DbConfig, {"type": "postgresql", "extra": extra, **overrides})
        expected = {**extra, "aws": {"region": "us-east-1"}, **overrides}
        assert db.extra == expected
        assert all(_db_config_to_dosi_profile(db)[key] == value for key, value in expected.items())
        assert extra["aws"]["region"] == "${TEST_AWS_REGION}"

    def test_snowflake_auth_fields_are_first_class(self):
        kwargs = {
            "type": "snowflake",
            "account": "sf_account",
            "username": "sf_user",
            "role": "ANALYST",
            "private_key_file": "/tmp/rsa_key.p8",
            "private_key_file_pwd": 1234,
            "custom_option": "value123",
        }
        cfg = DbConfig.filter_kwargs(DbConfig, kwargs)
        assert cfg.role == "ANALYST"
        assert cfg.private_key_file == "/tmp/rsa_key.p8"
        assert cfg.private_key_file_pwd == "1234"
        assert cfg.extra == {"custom_option": "value123"}

    def test_name_kwarg_is_ignored(self):
        # ``name`` is an internal field used as the datasource key elsewhere; it is not
        # stored on DbConfig and must not leak into ``extra``.
        kwargs = {"type": "sqlite", "uri": "sqlite:///db.db", "name": "my_alias"}
        cfg = DbConfig.filter_kwargs(DbConfig, kwargs)
        assert not cfg.extra or "name" not in cfg.extra

    def test_sqlite_extracts_database_stem(self):
        kwargs = {"type": "sqlite", "uri": "sqlite:///path/mydata.db"}
        cfg = DbConfig.filter_kwargs(DbConfig, kwargs)
        assert cfg.database == "mydata"

    def test_duckdb_extracts_database_stem(self):
        kwargs = {"type": "duckdb", "uri": "duckdb:///warehouse.duckdb"}
        cfg = DbConfig.filter_kwargs(DbConfig, kwargs)
        assert cfg.database == "warehouse"

    def test_extra_with_unknown_fields(self):
        # Unknown fields without existing 'extra' go into extra dict
        kwargs = {
            "type": "mysql",
            "new_custom": "new_val",
            "another_key": "another_val",
        }
        cfg = DbConfig.filter_kwargs(DbConfig, kwargs)
        assert cfg.extra["new_custom"] == "new_val"
        assert cfg.extra["another_key"] == "another_val"

    def test_none_values_ignored_for_extra(self):
        kwargs = {"type": "sqlite", "uri": "x.db", "some_none_field": None}
        cfg = DbConfig.filter_kwargs(DbConfig, kwargs)
        # None values should not be added to extra
        assert cfg.extra is None

    def test_unknown_string_fields_expand_env_vars(self, monkeypatch):
        monkeypatch.setenv("CUSTOM_TOKEN", "token-value")
        kwargs = {"type": "postgresql", "host": "localhost", "custom_option": "${CUSTOM_TOKEN}"}
        cfg = DbConfig.filter_kwargs(DbConfig, kwargs)
        assert cfg.extra["custom_option"] == "token-value"


class TestDosiDbProfile:
    def test_databricks_uses_the_native_schema_in_the_dosi_profile(self):
        db = DbConfig.filter_kwargs(
            DbConfig,
            {
                "type": "databricks",
                "host": "workspace",
                "warehouse_id": "wh",
                "catalog": "main",
                "schema": "analytics",
                "auth_mode": "oauth_m2m",
                "client_id": "test-id",
                "client_secret": "test-secret",
            },
        )
        original = _db_config_to_dosi_profile(db)
        assert original == {
            "type": "databricks",
            "host": "workspace",
            "warehouse_id": "wh",
            "catalog": "main",
            "schema": "analytics",
            "auth_mode": "oauth_m2m",
            "client_id": "test-id",
            "client_secret": "test-secret",
        }
        for selection in ({"catalog": "other"}, {"catalog_name": "other", "schema_name": ""}):
            cleared = _apply_runtime_db_context_to_dosi_profile(original, selection)
            assert cleared["catalog"] == "other"
            assert "schema" not in cleared and "database" not in cleared
        selected = _apply_runtime_db_context_to_dosi_profile(original, {"catalog": "other", "schema": "orders"})
        assert selected == {**original, "catalog": "other", "schema": "orders"}

    @pytest.mark.parametrize("adapter,dialect", [("greenplum", "postgres"), ("spark", "hive")])
    def test_compatible_wire_profiles_use_the_engine_dialect(self, adapter, dialect):
        from datus.tools.semantic_tools.dosi.dialects import resolve_profile_dialect

        cfg = DbConfig(type=adapter, host="localhost", database="analytics", extra={"schema_name": "sales"})
        result = _db_config_to_dosi_profile(cfg)
        assert result["type"] == dialect
        assert result["database"] == "analytics"
        assert result["schema"] == "sales"
        assert "schema_name" not in result
        assert resolve_profile_dialect({"type": adapter}, ["postgres", "hive"]) == dialect

    @pytest.mark.parametrize("adapter", ["trino", "gaussdb", "hana"])
    def test_schema_alias_is_replaced_without_mutating_the_adapter_configuration(self, adapter):
        cfg = DbConfig(type=adapter, host="localhost", extra={"schema_name": "sales"})
        result = _db_config_to_dosi_profile(cfg)
        assert result["schema"] == "sales"
        assert "schema_name" not in result
        assert cfg.extra == {"schema_name": "sales"}

    def test_explicit_schema_wins_over_schema_name_alias(self):
        cfg = DbConfig(type="trino", host="localhost", extra={"schema": "sales", "schema_name": "other"})
        result = _db_config_to_dosi_profile(cfg)
        assert result["schema"] == "sales"
        assert "schema_name" not in result

    @pytest.mark.parametrize(
        "adapter,database,expected",
        [
            ("oracle", None, "FREEPDB1"),
            ("oracle", "legacy_alias", "FREEPDB1"),
            ("external_sql", "", "FREEPDB1"),
            ("external_sql", "explicit_db", "explicit_db"),
        ],
    )
    def test_service_name_maps_to_the_engine_connection_database(self, adapter, database, expected):
        cfg = DbConfig(
            type=adapter,
            host="localhost",
            database=database,
            extra={"service_name": "FREEPDB1", "schema_name": "SALES"},
        )
        profile = _db_config_to_dosi_profile(cfg)
        assert profile["service_name"] == "FREEPDB1"
        assert profile["database"] == expected
        assert profile["schema"] == "SALES"
        assert "schema_name" not in profile

    @pytest.mark.parametrize("auth", [{"auth_mode": "iam"}, {"secret_ref": "test/database"}])
    def test_aurora_settings_keep_types_and_are_independent(self, monkeypatch, auth):
        monkeypatch.setenv("TEST_AWS_REGION", "us-east-1")
        cfg = DbConfig.filter_kwargs(
            DbConfig,
            {
                "type": "postgresql",
                "host": "writer.example",
                "database": "configured_db",
                "aurora": True,
                "aws": {"region": "${TEST_AWS_REGION}", "profile": "test"},
                "ssl_verify_cert": False,
                "secret_cache_ttl_seconds": 300,
                **auth,
            },
        )

        profile = _db_config_to_dosi_profile(cfg)
        result = _apply_runtime_db_context_to_dosi_profile(profile, {"database": "runtime_db"})

        assert result["aurora"] is True
        assert result["ssl_verify_cert"] is False
        assert result["secret_cache_ttl_seconds"] == 300
        assert isinstance(result["secret_cache_ttl_seconds"], int)
        assert result["aws"] == {"region": "us-east-1", "profile": "test"}
        assert result["database"] == "runtime_db"
        assert profile["database"] == "configured_db"
        for key, value in auth.items():
            assert result[key] == value
        result["aws"]["region"] = "eu-west-1"
        assert cfg.extra["aws"]["region"] == "us-east-1"

    def test_explicit_fields_win_over_extra(self):
        cfg = DbConfig(type="mysql", host="configured", extra={"host": "other", "port": 3306})
        result = _db_config_to_dosi_profile(cfg)
        assert result["host"] == "configured"
        assert result["port"] == 3306
        assert "extra" not in result

    def test_db_config_conversion_preserves_catalog(self):
        cfg = DbConfig(type="trino", host="trino-host", catalog="hive", database="college_exam")

        result = _db_config_to_dosi_profile(cfg)

        assert result["catalog"] == "hive"
        assert result["database"] == "college_exam"

    def test_runtime_context_overlay_uses_generic_aliases(self):
        db_config = {"type": "mysql", "host": "localhost", "database": "configured_db"}

        result = _apply_runtime_db_context_to_dosi_profile(
            db_config,
            {
                "catalog_name": "runtime_catalog",
                "database_name": "runtime_db",
                "db_schema": "runtime_schema",
            },
        )

        assert result == {
            "type": "mysql",
            "host": "localhost",
            "catalog": "runtime_catalog",
            "database": "runtime_db",
            "schema": "runtime_schema",
        }

    def test_runtime_context_normalizes_aliases(self, tmp_path):
        cfg = AgentConfig(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            target="mock",
            models={"mock": {"type": "openai", "api_key": "k", "model": "m"}},
            skip_init_dirs=True,
        )

        cfg.set_runtime_db_context(
            {
                "catalog_name": "runtime_catalog",
                "database_name": "runtime_db",
                "db_schema": "runtime_schema",
            }
        )

        assert cfg.runtime_db_context() == {
            "datasource": "",
            "catalog_name": "runtime_catalog",
            "catalog": "runtime_catalog",
            "database_name": "runtime_db",
            "database": "runtime_db",
            "db_schema": "runtime_schema",
            "schema": "runtime_schema",
            "schema_name": "runtime_schema",
        }

        cfg.set_runtime_db_context({"schema_name": "runtime_schema_name"})
        assert cfg.runtime_db_context() == {
            "datasource": "",
            "catalog": "",
            "catalog_name": "",
            "database": "",
            "database_name": "",
            "schema_name": "runtime_schema_name",
            "schema": "runtime_schema_name",
            "db_schema": "runtime_schema_name",
        }

    def test_runtime_context_keyword_overrides_replace_inherited_aliases(self, tmp_path):
        cfg = AgentConfig(
            nodes={},
            home=str(tmp_path),
            skip_init_dirs=True,
            services={"datasources": {"warehouse": {"type": "external_sql", "service_name": "svc"}}},
        )
        cfg.set_runtime_db_context(datasource="warehouse", schema="sales")
        cfg.set_runtime_db_context(cfg.runtime_db_context(), catalog_name="reporting")
        snapshot = cfg.runtime_db_context()
        assert snapshot["database"] == snapshot["database_name"] == "svc"

        cfg.set_runtime_db_context(snapshot, database="", schema_name="orders")
        updated = cfg.runtime_db_context()
        assert updated["database"] == updated["database_name"] == ""
        assert updated["schema"] == updated["db_schema"] == updated["schema_name"] == "orders"
        assert updated["catalog"] == "reporting"

    def test_explicitly_cleared_runtime_fields_remove_profile_defaults(self):
        profile = {"type": "postgresql", "database": "analytics", "schema": "tenant_a"}
        cleared = _apply_runtime_db_context_to_dosi_profile(profile, {"database": "analytics", "schema": ""})
        assert cleared == {"type": "postgresql", "database": "analytics"}
        assert profile["schema"] == "tenant_a"

    @pytest.mark.parametrize(
        "overrides,expected_schema",
        [
            ({"database_name": "analytics"}, "tenant_a"),
            ({"catalog_name": "cat_a"}, "tenant_a"),
            ({"database_name": "analytics", "schema_name": "", "catalog_name": None}, "tenant_a"),
            ({"schema_name": "tenant_b"}, "tenant_b"),
        ],
    )
    def test_cli_partial_overrides_preserve_unspecified_configured_coordinates(
        self, tmp_path, overrides, expected_schema
    ):
        configured = DbConfig(type="postgresql", database="analytics", catalog="cat_a", schema="tenant_a", default=True)
        cfg = AgentConfig(
            nodes={},
            home=str(tmp_path),
            target="mock",
            models={"mock": {"type": "openai", "api_key": "unused", "model": "unused"}},
            services={"datasources": {"warehouse": configured.to_dict()}},
            skip_init_dirs=True,
        )
        cfg.override_by_args(**overrides)
        context = cfg.runtime_db_context()
        assert context["database"] == "analytics"
        assert context["catalog"] == "cat_a"
        assert context["schema"] == expected_schema
        compiler = _apply_runtime_db_context_to_dosi_profile(
            _db_config_to_dosi_profile(cfg.current_db_config()), context
        )
        assert compiler["database"] == "analytics"
        assert compiler["catalog"] == "cat_a"
        assert compiler["schema"] == expected_schema
        assert cfg.current_db_config().schema == "tenant_a"


# ---------------------------------------------------------------------------
# DatasetDbConfig — BI serving-layer config aligned with DbConfig
# ---------------------------------------------------------------------------


class TestDatasetDbConfig:
    def test_dataset_db_parses_ref_form(self):
        """dataset_db YAML carries datasource_ref + bi_database_name only —
        the actual DB connection lives under services.datasources.<ref>."""
        cfg = DatasetDbConfig.from_dict({"datasource_ref": "serving_pg", "bi_database_name": "analytics_pg"})
        assert isinstance(cfg, DatasetDbConfig)
        assert cfg.datasource_ref == "serving_pg"
        assert cfg.bi_database_name == "analytics_pg"

    def test_bi_database_name_optional(self):
        """bi_database_name is optional; absence yields None."""
        cfg = DatasetDbConfig.from_dict({"datasource_ref": "serving_pg"})
        assert cfg.datasource_ref == "serving_pg"
        assert cfg.bi_database_name is None

    def test_bi_database_name_blank_is_unset(self):
        cfg = DatasetDbConfig.from_dict({"datasource_ref": "serving_pg", "bi_database_name": "   "})
        assert cfg.bi_database_name is None

    def test_bi_database_name_must_be_string(self):
        with pytest.raises(DatusException):
            DatasetDbConfig.from_dict({"datasource_ref": "serving_pg", "bi_database_name": 123})

    def test_datasource_ref_required(self):
        """Missing datasource_ref must raise — no silent fallback to a default."""
        with pytest.raises(DatusException):
            DatasetDbConfig.from_dict({"bi_database_name": "analytics_pg"})

    def test_datasource_ref_must_be_string(self):
        with pytest.raises(DatusException):
            DatasetDbConfig.from_dict({"datasource_ref": ["serving_pg"]})

    def test_inline_db_fields_rejected(self):
        """Old inline forms (uri / host / port / database / username / schema / type)
        must be rejected with an actionable error — not silently ignored."""
        legacy_forms = [
            {"uri": "postgresql+psycopg2://u:p@h:5432/d"},
            {"datasource_ref": "serving_pg", "host": "127.0.0.1"},
            {"datasource_ref": "serving_pg", "type": "postgresql"},
            {"datasource_ref": "serving_pg", "database": "x"},
            {"datasource_ref": "serving_pg", "username": "u"},
            {"datasource_ref": "serving_pg", "schema": "public"},
        ]
        for raw in legacy_forms:
            with pytest.raises(DatusException, match="datasource_ref"):
                DatasetDbConfig.from_dict(raw)

    def test_dataset_db_used_by_dashboard_config(self):
        """DashboardConfig.dataset_db holds a DatasetDbConfig pointing at the
        datasource_ref."""
        dash = DashboardConfig(platform="superset")
        dash.dataset_db = DatasetDbConfig.from_dict(
            {"datasource_ref": "serving_pg", "bi_database_name": "analytics_pg"}
        )
        assert dash.dataset_db.datasource_ref == "serving_pg"
        assert dash.dataset_db.bi_database_name == "analytics_pg"

    def test_init_dashboard_validates_datasource_ref_exists(self):
        """When init_dashboard runs, an unknown datasource_ref must surface a
        clear error listing the configured datasources."""
        from datus.configuration.agent_config import AgentConfig

        ac = AgentConfig.__new__(AgentConfig)
        ac.services = ServicesConfig(datasources={"serving_pg": DbConfig(type="postgresql", host="h", database="d")})

        ac.init_dashboard(
            {
                "superset": {
                    "type": "superset",
                    "api_base_url": "http://x",
                    "dataset_db": {"datasource_ref": "serving_pg"},
                }
            }
        )
        assert ac.dashboard_config["superset"].dataset_db.datasource_ref == "serving_pg"

        with pytest.raises(DatusException, match="datasource_ref"):
            ac.init_dashboard(
                {
                    "superset": {
                        "type": "superset",
                        "api_base_url": "http://x",
                        "dataset_db": {"datasource_ref": "nonexistent_ds"},
                    }
                }
            )


# ---------------------------------------------------------------------------
# BenchmarkConfig.validate
# ---------------------------------------------------------------------------


class TestBenchmarkConfigValidate:
    def test_valid_config_passes(self):
        cfg = BenchmarkConfig(
            question_key="question",
            question_file="dev.json",
            question_id_key="id",
        )
        assert cfg.validate() is None
        assert cfg.question_key == "question"
        assert cfg.question_file == "dev.json"
        assert cfg.question_id_key == "id"

    def test_missing_question_key_raises(self):
        cfg = BenchmarkConfig(question_file="dev.json", question_id_key="id")
        with pytest.raises(DatusException):
            cfg.validate()

    def test_missing_question_file_raises(self):
        cfg = BenchmarkConfig(question_key="question", question_id_key="id")
        with pytest.raises(DatusException):
            cfg.validate()

    def test_missing_question_id_key_raises(self):
        cfg = BenchmarkConfig(question_key="question", question_file="dev.json")
        with pytest.raises(DatusException):
            cfg.validate()

    def test_filter_kwargs_keeps_valid_fields(self):
        data = {
            "question_key": "q",
            "question_file": "f.json",
            "question_id_key": "id",
            "datasource_key": "__datus_datasource",
            "catalog_key": "__datus_catalog",
            "database_key": "__datus_database",
            "schema_key": "__datus_schema",
            "unknown_field": "ignored",
        }
        cfg = BenchmarkConfig.filter_kwargs(BenchmarkConfig, data)
        assert cfg.question_key == "q"
        assert cfg.datasource_key == "__datus_datasource"
        assert cfg.catalog_key == "__datus_catalog"
        assert cfg.database_key == "__datus_database"
        assert cfg.schema_key == "__datus_schema"
        assert not hasattr(cfg, "unknown_field")


# ---------------------------------------------------------------------------
# DocumentConfig
# ---------------------------------------------------------------------------


class TestDocumentConfig:
    def test_from_dict_basic(self):
        data = {"type": "github", "source": "owner/repo", "version": "1.0"}
        cfg = DocumentConfig.from_dict(data)
        assert cfg.type == "github"
        assert cfg.source == "owner/repo"
        assert cfg.version == "1.0"

    def test_from_dict_ignores_unknown_fields(self):
        data = {"type": "local", "unknown_field": "ignored"}
        cfg = DocumentConfig.from_dict(data)
        assert cfg.type == "local"

    def test_defaults(self):
        cfg = DocumentConfig.from_dict({})
        assert cfg.type == "local"
        assert cfg.chunk_size == 1024
        assert cfg.max_depth == 2

    def test_merge_cli_args_overrides_type(self):
        cfg = DocumentConfig.from_dict({"type": "local"})
        args = argparse.Namespace(
            source_type="github",
            source=None,
            version=None,
            github_ref=None,
            github_token=None,
            paths=None,
            chunk_size=None,
            max_depth=None,
            include_patterns=None,
            exclude_patterns=None,
        )
        merged = cfg.merge_cli_args(args)
        assert merged.type == "github"

    def test_merge_cli_args_none_values_not_override(self):
        cfg = DocumentConfig.from_dict({"type": "website", "version": "2.0"})
        args = argparse.Namespace(
            source_type=None,
            source=None,
            version=None,
            github_ref=None,
            github_token=None,
            paths=None,
            chunk_size=None,
            max_depth=None,
            include_patterns=None,
            exclude_patterns=None,
        )
        merged = cfg.merge_cli_args(args)
        # None args should not override existing values
        assert merged.type == "website"
        assert merged.version == "2.0"

    def test_merge_cli_args_resolves_env_for_strings(self, monkeypatch):
        monkeypatch.setenv("DOC_SOURCE", "myrepo/docs")
        cfg = DocumentConfig.from_dict({})
        args = argparse.Namespace(
            source_type=None,
            source="${DOC_SOURCE}",
            version=None,
            github_ref=None,
            github_token=None,
            paths=None,
            chunk_size=None,
            max_depth=None,
            include_patterns=None,
            exclude_patterns=None,
        )
        merged = cfg.merge_cli_args(args)
        assert merged.source == "myrepo/docs"


# ---------------------------------------------------------------------------
# load_model_config
# ---------------------------------------------------------------------------


class TestLoadModelConfig:
    def test_basic_config(self):
        data = {
            "type": "openai",
            "api_key": "sk-test",
            "model": "gpt-4",
        }
        cfg = load_model_config(data)
        assert cfg.type == "openai"
        assert cfg.model == "gpt-4"
        assert cfg.max_retry == 3
        assert cfg.retry_interval == 2.0
        assert cfg.reasoning_effort is None

    @pytest.mark.parametrize("raw, expected", [(" XHIGH ", "xhigh"), ("none", "none"), ("max", "max"), (" ", None)])
    def test_reasoning_effort(self, raw, expected):
        cfg = load_model_config({"type": "openai", "model": "test", "reasoning_effort": raw})
        assert cfg.reasoning_effort == expected

    def test_yaml_reasoning_effort_off(self):
        import yaml

        cfg = load_model_config(yaml.safe_load("type: openai\nmodel: test\nreasoning_effort: off"))
        assert cfg.reasoning_effort == "off"

    @pytest.mark.parametrize("raw", [True, ["high"], 3], ids=["bool", "list", "int"])
    def test_invalid_reasoning_effort(self, raw):
        with patch("datus.configuration.agent_config.logger.warning") as warning:
            cfg = load_model_config({"type": "openai", "model": "test", "reasoning_effort": raw})
        assert cfg.reasoning_effort is None
        warning.assert_called_once()
        assert "reasoning_effort" in warning.call_args.args[0]

    def test_custom_retry_settings(self):
        data = {
            "type": "openai",
            "api_key": "sk-test",
            "model": "gpt-4",
            "max_retry": 5,
            "retry_interval": 1.0,
        }
        cfg = load_model_config(data)
        assert cfg.max_retry == 5
        assert cfg.retry_interval == 1.0

    def test_temperature_and_top_p(self):
        data = {
            "type": "openai",
            "api_key": "sk-test",
            "model": "kimi-k2.5",
            "temperature": 1.0,
            "top_p": 0.95,
        }
        cfg = load_model_config(data)
        assert cfg.temperature == 1.0
        assert cfg.top_p == 0.95

    def test_none_temperature_by_default(self):
        data = {"type": "openai", "api_key": "sk", "model": "gpt-4"}
        cfg = load_model_config(data)
        assert cfg.temperature is None
        assert cfg.top_p is None

    def test_enable_thinking(self):
        data = {
            "type": "anthropic",
            "api_key": "sk",
            "model": "claude-3-5",
            "enable_thinking": True,
        }
        cfg = load_model_config(data)
        assert cfg.enable_thinking is True

    def test_default_headers(self):
        data = {
            "type": "openai",
            "api_key": "sk",
            "model": "gpt-4",
            "default_headers": {"X-Custom": "value"},
        }
        cfg = load_model_config(data)
        assert cfg.default_headers == {"X-Custom": "value"}

    def test_base_url_resolved(self, monkeypatch):
        monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com")
        data = {
            "type": "openai",
            "api_key": "sk",
            "model": "gpt-4",
            "base_url": "${LLM_BASE_URL}",
        }
        cfg = load_model_config(data)
        assert cfg.base_url == "https://api.example.com"

    def test_to_dict(self):
        cfg = ModelConfig(type="openai", api_key="sk", model="gpt-4")
        d = cfg.to_dict()
        assert d["type"] == "openai"
        assert d["model"] == "gpt-4"

    def test_ssl_verify_defaults_none(self):
        cfg = ModelConfig(type="openai", api_key="sk", model="gpt-4")
        assert cfg.ssl_verify is None
        assert cfg.to_dict()["ssl_verify"] is None

    def test_load_ssl_verify_passthrough(self):
        cfg = load_model_config({"type": "claude", "model": "claude", "ssl_verify": "/etc/ssl/ca.pem"})
        assert cfg.ssl_verify == "/etc/ssl/ca.pem"

    def test_load_ssl_verify_absent_is_none(self):
        cfg = load_model_config({"type": "claude", "model": "claude"})
        assert cfg.ssl_verify is None

    def test_load_ssl_verify_env_substitution(self, monkeypatch):
        monkeypatch.setenv("MY_CA", "/etc/ssl/from-env.pem")
        cfg = load_model_config({"type": "claude", "model": "claude", "ssl_verify": "${MY_CA}"})
        assert cfg.ssl_verify == "/etc/ssl/from-env.pem"

    @pytest.mark.parametrize("value", [123, ["x"], {"a": 1}])
    def test_load_ssl_verify_invalid_type_raises(self, value):
        with pytest.raises(DatusException):
            load_model_config({"type": "claude", "model": "claude", "ssl_verify": value})

    @pytest.mark.parametrize("value", ["/etc/ssl/ca.pem", True, False])
    def test_ssl_verify_round_trips(self, value):
        cfg = ModelConfig(type="claude", api_key="sk", model="claude", ssl_verify=value)
        assert cfg.ssl_verify == value
        assert cfg.to_dict()["ssl_verify"] == value


class TestAgentConfigServiceSelectors:
    def _make(self, tmp_path, *, services=None, agentic_nodes=None):
        return AgentConfig(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            target="mock",
            models={
                "mock": {
                    "type": "openai",
                    "api_key": "k",
                    "model": "m",
                    "base_url": "http://localhost:0",
                }
            },
            services=services or {"datasources": {}},
            agentic_nodes=agentic_nodes or {},
            skip_init_dirs=True,
        )

    def test_legacy_semantic_layer_is_ignored_with_warning(self, tmp_path):
        with patch("datus.configuration.agent_config.logger.warning") as warning:
            cfg = self._make(tmp_path, services={"datasources": {}, "semantic_layer": {"legacy": None}})
        assert not hasattr(cfg.services, "semantic_layer")
        warning.assert_called_once_with("Ignoring `agent.services.semantic_layer`; Dosi is built in.")

    def test_file_datasource_preserves_adapter_specific_extra_fields(self, tmp_path):
        cfg = self._make(
            tmp_path,
            services={
                "datasources": {
                    "demo_lakehouse": {
                        "type": "duckdb",
                        "uri": "duckdb:///:memory:",
                        "default": True,
                        "iceberg": {
                            "catalog_alias": "lake",
                            "catalog_uri": "http://127.0.0.1:8181",
                            "warehouse": "s3://warehouse/",
                        },
                    }
                }
            },
        )

        datasource = cfg.services.datasources["demo_lakehouse"]
        assert datasource.extra == {
            "iceberg": {
                "catalog_alias": "lake",
                "catalog_uri": "http://127.0.0.1:8181",
                "warehouse": "s3://warehouse/",
            }
        }

    def test_default_scheduler_service_prefers_single_default(self, tmp_path):
        cfg = self._make(
            tmp_path,
            services={
                "datasources": {},
                "schedulers": {
                    "airflow_prod": {"type": "airflow", "default": True},
                    "airflow_dev": {"type": "airflow"},
                },
            },
        )
        assert cfg.default_scheduler_service() == "airflow_prod"

    def test_active_scheduler_overrides_global_default(self, tmp_path):
        """Project-level ``active_scheduler`` outranks ``default: true``."""
        cfg = AgentConfig(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            project_root=str(tmp_path / "proj"),
            target="mock",
            models={
                "mock": {
                    "type": "openai",
                    "api_key": "k",
                    "model": "m",
                    "base_url": "http://localhost:0",
                }
            },
            services={
                "datasources": {},
                "schedulers": {
                    "airflow_prod": {"type": "airflow", "default": True},
                    "airflow_dev": {"type": "airflow"},
                },
            },
            active_scheduler="airflow_dev",
            skip_init_dirs=True,
        )
        # Explicit name still wins over project override.
        assert cfg.get_scheduler_config("airflow_prod")["name"] == "airflow_prod"
        # No explicit name → project override beats the global default flag.
        chosen = cfg.get_scheduler_config()
        assert chosen.get("name") == "airflow_dev"

    def test_active_scheduler_stale_falls_back_to_global_default(self, tmp_path, caplog):
        cfg = AgentConfig(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            project_root=str(tmp_path / "proj"),
            target="mock",
            models={
                "mock": {
                    "type": "openai",
                    "api_key": "k",
                    "model": "m",
                    "base_url": "http://localhost:0",
                }
            },
            services={
                "datasources": {},
                "schedulers": {
                    "airflow_prod": {"type": "airflow", "default": True},
                },
            },
            active_scheduler="never_configured",
            skip_init_dirs=True,
        )
        with caplog.at_level("WARNING"):
            chosen = cfg.get_scheduler_config()
        assert chosen.get("name") == "airflow_prod"
        joined = " ".join(r.message for r in caplog.records)
        assert "never_configured" in joined

    def test_set_active_dashboard_persists_to_project_override(self, tmp_path):
        cfg = AgentConfig(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            project_root=str(tmp_path / "proj"),
            target="mock",
            models={
                "mock": {
                    "type": "openai",
                    "api_key": "k",
                    "model": "m",
                    "base_url": "http://localhost:0",
                }
            },
            services={"datasources": {}},
            skip_init_dirs=True,
        )
        cfg.set_active_dashboard("superset")
        assert cfg.active_dashboard() == "superset"

        from datus.configuration.project_config import ProjectOverride, load_project_override

        loaded = load_project_override(cwd=str(tmp_path / "proj"))
        assert isinstance(loaded, ProjectOverride)
        assert loaded.dashboard == "superset"

        cfg.set_active_dashboard(None)
        assert cfg.active_dashboard() is None
        loaded = load_project_override(cwd=str(tmp_path / "proj"))
        # Cleared field is omitted on disk.
        assert loaded == ProjectOverride()

    def test_set_active_scheduler_persists_to_project_override(self, tmp_path):
        cfg = AgentConfig(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            project_root=str(tmp_path / "proj"),
            target="mock",
            models={
                "mock": {
                    "type": "openai",
                    "api_key": "k",
                    "model": "m",
                    "base_url": "http://localhost:0",
                }
            },
            services={"datasources": {}},
            skip_init_dirs=True,
        )
        cfg.set_active_scheduler("airflow")
        assert cfg.active_scheduler() == "airflow"

        from datus.configuration.project_config import ProjectOverride, load_project_override

        loaded = load_project_override(cwd=str(tmp_path / "proj"))
        assert isinstance(loaded, ProjectOverride)
        assert loaded.scheduler == "airflow"

    def test_file_datasource_uri_expands_env_vars(self, tmp_path, monkeypatch):
        db_dir = tmp_path / "db"
        db_dir.mkdir()
        monkeypatch.setenv("DATUS_TEST_DB_DIR", str(db_dir))

        cfg = self._make(
            tmp_path,
            services={
                "datasources": {
                    "duck": {
                        "type": "duckdb",
                        "uri": "duckdb:///${DATUS_TEST_DB_DIR}/warehouse.duckdb",
                        "default": True,
                    }
                }
            },
        )

        assert cfg.services.datasources["duck"].uri == f"duckdb:///{db_dir}/warehouse.duckdb"

    def test_file_datasource_path_pattern_expands_env_vars(self, tmp_path, monkeypatch):
        db_dir = tmp_path / "db"
        db_dir.mkdir()
        db_file = db_dir / "sample.duckdb"
        db_file.write_bytes(b"")
        monkeypatch.setenv("DATUS_TEST_DB_DIR", str(db_dir))

        cfg = self._make(
            tmp_path,
            services={
                "datasources": {
                    "duck_files": {
                        "type": "duckdb",
                        "path_pattern": "${DATUS_TEST_DB_DIR}/*.duckdb",
                    }
                }
            },
        )

        # A path_pattern datasource is ONE multi-database datasource (keyed by the declared
        # name); its databases are the matched files, enumerated via list_databases.
        ds_cfg = cfg.services.datasources["duck_files"]
        assert ds_cfg.path_pattern == f"{db_dir}/*.duckdb"  # env var expanded
        assert cfg.list_databases("duck_files") == ["sample"]

    def test_scheduler_config_expands_env_vars(self, tmp_path, monkeypatch):
        dag_dir = tmp_path / "dags"
        monkeypatch.setenv("DATUS_TEST_DAGS_DIR", str(dag_dir))

        cfg = self._make(
            tmp_path,
            services={
                "datasources": {},
                "schedulers": {
                    "airflow_prod": {
                        "type": "airflow",
                        "dags_folder": "${DATUS_TEST_DAGS_DIR}",
                        "connections": {"duck": "${DATUS_TEST_CONN_ID}"},
                    }
                },
            },
        )

        assert cfg.get_scheduler_config("airflow_prod")["dags_folder"] == str(dag_dir)
        assert cfg.get_scheduler_config("airflow_prod")["connections"]["duck"] == "<MISSING:DATUS_TEST_CONN_ID>"

    def test_default_scheduler_service_rejects_multiple_defaults(self, tmp_path):
        with pytest.raises(DatusException, match="Multiple scheduler services are marked"):
            self._make(
                tmp_path,
                services={
                    "datasources": {},
                    "schedulers": {
                        "airflow_prod": {"type": "airflow", "default": True},
                        "airflow_dev": {"type": "airflow", "default": True},
                    },
                },
            )

    def test_get_scheduler_config_requires_explicit_choice_when_multiple_instances_exist(self, tmp_path):
        cfg = self._make(
            tmp_path,
            services={
                "datasources": {},
                "schedulers": {
                    "airflow_prod": {"type": "airflow"},
                    "airflow_dev": {"type": "airflow"},
                },
            },
        )
        with pytest.raises(DatusException, match="set `scheduler_service` on the scheduler node"):
            cfg.get_scheduler_config()

    def test_get_scheduler_config_returns_requested_instance(self, tmp_path):
        cfg = self._make(
            tmp_path,
            services={
                "datasources": {},
                "schedulers": {
                    "airflow_prod": {"type": "airflow", "api_base_url": "http://prod"},
                    "airflow_dev": {"type": "airflow", "api_base_url": "http://dev"},
                },
            },
        )
        assert cfg.get_scheduler_config("airflow_dev")["api_base_url"] == "http://dev"

    def test_init_scheduler_services_requires_declared_type(self, tmp_path):
        with pytest.raises(DatusException, match="must declare a scheduler `type`"):
            self._make(
                tmp_path,
                services={
                    "datasources": {},
                    "schedulers": {
                        "airflow_prod": {"api_base_url": "http://prod"},
                    },
                },
            )

    # ── default_dashboard_service ─────────────────────────────────────

    def test_default_dashboard_service_returns_none_for_empty_section(self, tmp_path):
        cfg = self._make(tmp_path, services={"datasources": {}})
        assert cfg.default_dashboard_service() is None

    def test_default_dashboard_service_uses_unique_entry(self, tmp_path):
        cfg = self._make(
            tmp_path,
            services={
                "datasources": {},
                "bi_platforms": {
                    "superset": {"type": "superset", "api_base_url": "http://x"},
                },
            },
        )
        assert cfg.default_dashboard_service() == "superset"

    def test_default_dashboard_service_picks_default_flag(self, tmp_path):
        cfg = self._make(
            tmp_path,
            services={
                "datasources": {},
                "bi_platforms": {
                    "superset": {"type": "superset", "api_base_url": "http://prod"},
                    "grafana": {"type": "grafana", "api_base_url": "http://dev", "default": True},
                },
            },
        )
        assert cfg.default_dashboard_service() == "grafana"

    def test_default_dashboard_service_rejects_multiple_defaults(self, tmp_path):
        cfg = self._make(
            tmp_path,
            services={
                "datasources": {},
                "bi_platforms": {
                    "superset": {"type": "superset", "default": True, "api_base_url": "http://a"},
                    "grafana": {"type": "grafana", "default": True, "api_base_url": "http://b"},
                },
            },
        )
        with pytest.raises(DatusException, match="Multiple BI services are marked"):
            cfg.default_dashboard_service()

    def test_default_dashboard_service_returns_none_when_multiple_no_default(self, tmp_path):
        cfg = self._make(
            tmp_path,
            services={
                "datasources": {},
                "bi_platforms": {
                    "superset": {"type": "superset", "api_base_url": "http://a"},
                    "grafana": {"type": "grafana", "api_base_url": "http://b"},
                },
            },
        )
        assert cfg.default_dashboard_service() is None


# ---------------------------------------------------------------------------
# AgentConfig.api_config
# ---------------------------------------------------------------------------


class TestAgentConfigApiSection:
    def _make(self, tmp_path, api=None):
        from datus.configuration.agent_config import AgentConfig, NodeConfig

        kwargs = dict(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            target="mock",
            models={
                "mock": {
                    "type": "openai",
                    "api_key": "k",
                    "model": "m",
                    "base_url": "http://localhost:0",
                }
            },
            skip_init_dirs=True,
        )
        if api is not None:
            kwargs["api"] = api
        return AgentConfig(**kwargs)

    def test_default_api_config_empty(self, tmp_path):
        cfg = self._make(tmp_path)
        assert cfg.api_config == {}

    def test_api_config_parsed(self, tmp_path):
        api = {"auth_provider": {"class": "pkg.mod.Cls", "kwargs": {"a": 1}}}
        cfg = self._make(tmp_path, api=api)
        assert cfg.api_config == api


class TestAgentConfigKnowledgeBase:
    def _make(self, tmp_path, knowledge_base=None, kb=None):
        kwargs = dict(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            target="mock",
            models={
                "mock": {
                    "type": "openai",
                    "api_key": "k",
                    "model": "m",
                    "base_url": "http://localhost:0",
                }
            },
            skip_init_dirs=True,
        )
        if knowledge_base is not None:
            kwargs["knowledge_base"] = knowledge_base
        if kb is not None:
            kwargs["kb"] = kb
        return AgentConfig(**kwargs)

    def test_knowledge_base_config_resolves_nested_env_values(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DATUS_PROVENANCE_ENABLED", "true")
        cfg = self._make(
            tmp_path,
            knowledge_base={"provenance": {"enabled": "${DATUS_PROVENANCE_ENABLED}"}},
        )

        assert cfg.knowledge_base["provenance"]["enabled"] == "true"

    def test_knowledge_base_config_rejects_non_dict(self, tmp_path):
        cfg = self._make(tmp_path, knowledge_base="bad")

        assert cfg.knowledge_base == {}

    def test_kb_config_rejects_non_dict(self, tmp_path):
        cfg = self._make(tmp_path, kb="bad")

        assert cfg.kb_search == KbSearchConfig(mode="vector")
        assert cfg.kb_search_mode == "vector"

    def test_kb_search_defaults_to_vector(self, tmp_path):
        cfg = self._make(tmp_path)

        assert cfg.kb_search == KbSearchConfig(mode="vector")
        assert cfg.kb_search_mode == "vector"

    def test_kb_search_ignores_removed_enabled_flag(self, tmp_path):
        cfg = self._make(tmp_path, kb={"search": {"enabled": "false", "mode": "fts"}})

        assert cfg.kb_search == KbSearchConfig(mode="fts")
        assert cfg.kb_search_mode == "fts"

    def test_kb_search_accepts_explicit_fts_mode(self, tmp_path):
        cfg = self._make(tmp_path, kb={"search": {"mode": "fts"}})

        assert cfg.kb_search_mode == "fts"

    def test_kb_search_keeps_legacy_knowledge_base_search_compatibility(self, tmp_path):
        cfg = self._make(tmp_path, knowledge_base={"search": {"mode": "fts"}})

        assert cfg.kb_search_mode == "fts"

    def test_kb_search_rejects_hybrid_mode(self, tmp_path):
        with pytest.raises(DatusException):
            self._make(tmp_path, kb={"search": {"mode": "hybrid"}})

    def test_override_kb_search_mode(self, tmp_path):
        cfg = self._make(tmp_path, kb={"search": {"metric_exact_index": True}})

        cfg.override_by_args(kb_search_mode="fts")

        assert cfg.kb_search == KbSearchConfig(mode="fts", metric_exact_index=True)
        assert cfg.kb_search_mode == "fts"


class TestAgentConfigChannels:
    def _make(self, tmp_path, channels=None):
        kwargs = dict(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            target="mock",
            models={
                "mock": {
                    "type": "openai",
                    "api_key": "k",
                    "model": "m",
                    "base_url": "http://localhost:0",
                }
            },
            skip_init_dirs=True,
        )
        if channels is not None:
            kwargs["channels"] = channels
        return AgentConfig(**kwargs)

    def test_channel_config_resolves_nested_env_values(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SLACK_APP_TOKEN", "xapp-test")
        monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
        cfg = self._make(
            tmp_path,
            channels={
                "slack-main": {
                    "adapter": "slack",
                    "extra": {
                        "app_token": "${SLACK_APP_TOKEN}",
                        "bot_token": "${SLACK_BOT_TOKEN}",
                    },
                }
            },
        )

        extra = cfg.channels_config["slack-main"]["extra"]
        assert extra["app_token"] == "xapp-test"
        assert extra["bot_token"] == "xoxb-test"


class TestAgentConfigObservability:
    def _make(self, tmp_path, observability=None):
        kwargs = dict(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            target="mock",
            models={
                "mock": {
                    "type": "openai",
                    "api_key": "k",
                    "model": "m",
                    "base_url": "http://localhost:0",
                }
            },
            skip_init_dirs=True,
        )
        if observability is not None:
            kwargs["observability"] = observability
        return AgentConfig(**kwargs)

    def test_default_observability_is_not_explicit(self, tmp_path):
        cfg = self._make(tmp_path)

        assert cfg.observability.explicit is False
        assert cfg.observability.tracing.enabled is False

    def test_empty_observability_does_not_make_tracing_explicit(self, tmp_path):
        cfg = self._make(tmp_path, observability={})

        assert cfg.observability.explicit is False
        assert cfg.observability.tracing.explicit is False
        assert cfg.observability.tracing.enabled is False

    def test_tracing_enabled_defaults_to_langfuse_adapter(self, tmp_path):
        cfg = self._make(tmp_path, observability={"tracing": {"enabled": True}})

        assert cfg.observability.tracing.enabled is True
        assert len(cfg.observability.tracing.adapters) == 1
        assert cfg.observability.tracing.adapters[0].type == "langfuse"

    def test_observability_config_resolves_env_values(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OTLP_ENDPOINT", "https://collector.example/v1/traces")
        monkeypatch.setenv("OTLP_HEADERS", "x-api-key=secret")

        cfg = self._make(
            tmp_path,
            observability={
                "tracing": {
                    "enabled": True,
                    "capture_content": True,
                    "capture": {"tool_results": False},
                    "adapters": [
                        {
                            "type": "otlp",
                            "endpoint": "${OTLP_ENDPOINT}",
                            "headers": "${OTLP_HEADERS}",
                        }
                    ],
                }
            },
        )

        assert cfg.observability.tracing.enabled is True
        assert cfg.observability.tracing.capture.tool_results is False
        assert cfg.observability.tracing.adapters[0].endpoint == "https://collector.example/v1/traces"
        assert cfg.observability.tracing.adapters[0].headers == {"x-api-key": "secret"}


class TestNormalizeProjectName:
    """Tests for the _normalize_project_name helper."""

    def test_replaces_slashes(self):
        from datus.configuration.agent_config import _normalize_project_name

        assert _normalize_project_name("/Users/me/proj") == "Users-me-proj"

    def test_strips_leading_dash_only(self):
        from datus.configuration.agent_config import _normalize_project_name

        # Leading slash -> leading '-' which is stripped.
        assert _normalize_project_name("/a/b/c") == "a-b-c"

    def test_root_falls_back_to_underscore_root(self):
        from datus.configuration.agent_config import _normalize_project_name

        assert _normalize_project_name("/") == "_root"

    def test_empty_falls_back_to_underscore_root(self):
        from datus.configuration.agent_config import _normalize_project_name

        assert _normalize_project_name("") == "_root"

    def test_long_path_truncated_with_md5(self):
        import re

        from datus.configuration.agent_config import _PROJECT_NAME_MAX_LEN, _normalize_project_name

        long_cwd = "/" + "/".join("seg" + str(i) for i in range(200))
        name = _normalize_project_name(long_cwd)
        assert len(name) <= _PROJECT_NAME_MAX_LEN
        # Expect "<prefix>-<7 hex chars>" at the tail.
        assert re.search(r"-[0-9a-f]{7}$", name), name

    def test_backslashes_treated_like_slashes(self):
        from datus.configuration.agent_config import _normalize_project_name

        # ``:`` is outside the backend-accepted segment class and is sanitized to ``_``.
        assert _normalize_project_name("C:\\Users\\me\\proj") == "C_-Users-me-proj"

    def test_special_chars_sanitized_to_underscore(self):
        """Chars outside [A-Za-z0-9_.-] are replaced so backend _safe_path_segment accepts the result."""
        from datus.configuration.agent_config import _normalize_project_name

        assert _normalize_project_name("/Users/Felix Liu/proj") == "Users-Felix_Liu-proj"
        assert _normalize_project_name("/a(b)/c@d") == "a_b_-c_d"

    def test_derived_name_passes_backend_segment_check(self):
        """Automatically derived names must pass the backend-side segment validator."""
        from datus.configuration.agent_config import _normalize_project_name
        from datus.storage.rdb.sqlite_backend import _safe_path_segment

        for cwd in [
            "/Users/Felix Liu/proj",
            "/a(b)/c@d",
            "C:\\Users\\me\\proj",
            "/",
            "",
            "/tmp/x.y/z",
        ]:
            name = _normalize_project_name(cwd)
            # Must not raise.
            assert _safe_path_segment(name, "project") == name


class TestAgentConfigProjectLayout:
    """Verify AgentConfig derives project-aware storage paths correctly."""

    def _make(self, tmp_path, *, project_name=None, project_root=None, **extra_kwargs):
        from datus.configuration.agent_config import AgentConfig, NodeConfig

        kwargs = dict(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "datus_home"),
            target="mock",
            models={
                "mock": {
                    "type": "openai",
                    "api_key": "k",
                    "model": "m",
                    "base_url": "http://localhost:0",
                }
            },
            skip_init_dirs=True,
        )
        if project_name is not None:
            kwargs["project_name"] = project_name
        if project_root is not None:
            kwargs["project_root"] = str(project_root)
        kwargs.update(extra_kwargs)
        return AgentConfig(**kwargs)

    def test_sessions_and_data_sharded_by_project_name(self, tmp_path):
        project_root = tmp_path / "my_project"
        cfg = self._make(tmp_path, project_name="demo_project", project_root=project_root)

        datus_home = (tmp_path / "datus_home").resolve()
        # data_dir is the backend root (no project suffix); project sharding
        # is surfaced via project_data_dir and owned by backends.
        assert cfg.path_manager.data_dir == datus_home / "data"
        assert cfg.path_manager.project_data_dir == datus_home / "data" / "demo_project"
        assert cfg.path_manager.sessions_dir == datus_home / "sessions" / "demo_project"

    def test_subject_tree_anchored_to_project_root(self, tmp_path):
        project_root = tmp_path / "my_project"
        cfg = self._make(tmp_path, project_name="demo_project", project_root=project_root)

        subject = project_root.resolve() / "subject"
        assert cfg.path_manager.subject_dir == subject
        assert cfg.path_manager.semantic_models_dir == subject / "semantic_models"
        assert cfg.path_manager.sql_summaries_dir == subject / "sql_summaries"

    def test_project_name_auto_derived_from_cwd_when_absent(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        cfg = self._make(tmp_path)

        # Should be a sanitized version of tmp_path (all '/' replaced with '-')
        assert cfg.project_name
        assert "/" not in cfg.project_name

    def test_knowledge_base_home_kwarg_silently_ignored(self, tmp_path):
        """Removed setting: passing it via YAML/kwargs is silently dropped (no raise, no effect)."""
        cfg = self._make(
            tmp_path,
            project_name="demo_project",
            project_root=tmp_path / "my_project",
            knowledge_base_home=str(tmp_path / "ignored_kb"),
        )
        # KB still anchors to project_root/subject — kwarg is dropped.
        assert cfg.path_manager.subject_dir == (tmp_path / "my_project").resolve() / "subject"
        assert not hasattr(cfg, "knowledge_base_home")

    def test_project_name_is_read_only(self, tmp_path):
        """project_name is immutable post-construction; no runtime switching."""
        cfg = self._make(tmp_path, project_name="first", project_root=tmp_path)
        with pytest.raises(AttributeError):
            cfg.project_name = "second"  # type: ignore[misc]

    def test_invalid_project_name_rejected(self, tmp_path):
        """YAML project_name must match _PROJECT_NAME_RE — slashes are rejected."""
        with pytest.raises(DatusException):
            self._make(tmp_path, project_name="bad/name", project_root=tmp_path)

    def test_overlong_project_name_rejected(self, tmp_path):
        from datus.configuration.agent_config import _PROJECT_NAME_MAX_LEN

        with pytest.raises(DatusException):
            self._make(tmp_path, project_name="a" * (_PROJECT_NAME_MAX_LEN + 1), project_root=tmp_path)


# ---------------------------------------------------------------------------
# AgentConfig.filesystem_strict
# ---------------------------------------------------------------------------


class TestAgentConfigFilesystemStrict:
    """``filesystem_strict`` is the process-wide fail-closed switch for
    FilesystemFuncTool EXTERNAL access. It has three input channels
    (``agent.filesystem.strict`` in YAML, ``--filesystem-strict`` CLI flag
    via ``override_by_args``, direct setter from API/gateway bootstraps) and
    all three must land on the same underlying property.
    """

    def _make(self, tmp_path, **extra_kwargs):
        from datus.configuration.agent_config import AgentConfig, NodeConfig

        kwargs = dict(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            target="mock",
            models={
                "mock": {
                    "type": "openai",
                    "api_key": "k",
                    "model": "m",
                    "base_url": "http://localhost:0",
                }
            },
            skip_init_dirs=True,
        )
        kwargs.update(extra_kwargs)
        return AgentConfig(**kwargs)

    def test_default_false(self, tmp_path):
        cfg = self._make(tmp_path)
        assert cfg.filesystem_strict is False

    def test_from_yaml_true(self, tmp_path):
        cfg = self._make(tmp_path, filesystem={"strict": True})
        assert cfg.filesystem_strict is True

    def test_from_yaml_false_explicit(self, tmp_path):
        cfg = self._make(tmp_path, filesystem={"strict": False})
        assert cfg.filesystem_strict is False

    def test_from_yaml_missing_key_defaults_false(self, tmp_path):
        # ``agent.filesystem: {}`` (empty dict) must still default to False,
        # not crash on a missing ``strict`` key.
        cfg = self._make(tmp_path, filesystem={})
        assert cfg.filesystem_strict is False

    def test_setter_coerces_to_bool(self, tmp_path):
        cfg = self._make(tmp_path)
        cfg.filesystem_strict = 1
        assert cfg.filesystem_strict is True
        cfg.filesystem_strict = 0
        assert cfg.filesystem_strict is False
        cfg.filesystem_strict = True
        assert cfg.filesystem_strict is True

    def test_override_by_args_true_flips(self, tmp_path):
        cfg = self._make(tmp_path, filesystem={"strict": False})
        cfg.override_by_args(filesystem_strict=True)
        assert cfg.filesystem_strict is True

    def test_override_by_args_false_flips(self, tmp_path):
        # --no-filesystem-strict must be able to override a YAML True.
        cfg = self._make(tmp_path, filesystem={"strict": True})
        cfg.override_by_args(filesystem_strict=False)
        assert cfg.filesystem_strict is False

    def test_override_by_args_none_preserves_yaml(self, tmp_path):
        # When neither CLI flag is passed, argparse leaves filesystem_strict=None
        # and the YAML-derived value must survive.
        cfg = self._make(tmp_path, filesystem={"strict": True})
        cfg.override_by_args(filesystem_strict=None)
        assert cfg.filesystem_strict is True


class TestAgentConfigFilesystemAllowlist:
    """``agent.filesystem.allow_read``/``allow_write`` → ``filesystem_allowlist``.

    The allowlist is what lets a strict deployment reach directories mounted
    outside the project root (e.g. the Airflow DAGs folder) — it must survive
    alongside ``strict`` in the same config section.
    """

    _make = TestAgentConfigFilesystemStrict._make

    def test_default_is_empty(self, tmp_path):
        cfg = self._make(tmp_path)
        assert bool(cfg.filesystem_allowlist) is False
        assert cfg.filesystem_allowlist.read == ()
        assert cfg.filesystem_allowlist.write == ()

    def test_parsed_alongside_strict(self, tmp_path):
        dags = tmp_path / "dags"
        cfg = self._make(tmp_path, filesystem={"strict": True, "allow_write": [str(dags)]})
        assert cfg.filesystem_strict is True
        assert cfg.filesystem_allowlist.write == (dags.resolve(),)

    def test_read_and_write_kept_separate(self, tmp_path):
        cfg = self._make(
            tmp_path,
            filesystem={"allow_read": [str(tmp_path / "ro")], "allow_write": [str(tmp_path / "rw")]},
        )
        assert cfg.filesystem_allowlist.read == ((tmp_path / "ro").resolve(),)
        assert cfg.filesystem_allowlist.write == ((tmp_path / "rw").resolve(),)

    def test_setter_accepts_dict_and_none(self, tmp_path):
        cfg = self._make(tmp_path)
        cfg.filesystem_allowlist = {"allow_write": [str(tmp_path / "dags")]}
        assert cfg.filesystem_allowlist.write == ((tmp_path / "dags").resolve(),)
        cfg.filesystem_allowlist = None
        assert bool(cfg.filesystem_allowlist) is False

    def test_setter_accepts_allowlist_instance(self, tmp_path):
        from datus.tools.func_tool.fs_path_policy import PathAllowlist

        cfg = self._make(tmp_path)
        allowlist = PathAllowlist.from_dict({"allow_read": [str(tmp_path / "shared")]})
        cfg.filesystem_allowlist = allowlist
        assert cfg.filesystem_allowlist is allowlist

    def test_override_by_args_missing_preserves_yaml(self, tmp_path):
        # override_by_args is also called without a filesystem_strict key
        # (e.g. in non-CLI code paths). That must not reset the flag.
        cfg = self._make(tmp_path, filesystem={"strict": True})
        cfg.override_by_args()
        assert cfg.filesystem_strict is True


# ---------------------------------------------------------------------------
# AgentConfig.bash_tool_enabled
# ---------------------------------------------------------------------------


class TestAgentConfigBashToolEnabled:
    """``bash_tool_enabled`` toggles whether agentic nodes instantiate
    :class:`BashTool`. Sourced from ``agent.bash.enabled`` in YAML and
    settable at runtime; default is ``True`` so the historical behaviour
    is preserved when the key is absent.
    """

    def _make(self, tmp_path, **extra_kwargs):
        from datus.configuration.agent_config import AgentConfig, NodeConfig

        kwargs = dict(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            target="mock",
            models={
                "mock": {
                    "type": "openai",
                    "api_key": "k",
                    "model": "m",
                    "base_url": "http://localhost:0",
                }
            },
            skip_init_dirs=True,
        )
        kwargs.update(extra_kwargs)
        return AgentConfig(**kwargs)

    def test_default_true(self, tmp_path):
        cfg = self._make(tmp_path)
        assert cfg.bash_tool_enabled is True

    def test_from_yaml_false(self, tmp_path):
        cfg = self._make(tmp_path, bash={"enabled": False})
        assert cfg.bash_tool_enabled is False

    def test_from_yaml_true_explicit(self, tmp_path):
        cfg = self._make(tmp_path, bash={"enabled": True})
        assert cfg.bash_tool_enabled is True

    def test_from_yaml_missing_key_defaults_true(self, tmp_path):
        # ``agent.bash: {}`` (empty dict) must still default to True so
        # the default-on guarantee survives stub config blocks.
        cfg = self._make(tmp_path, bash={})
        assert cfg.bash_tool_enabled is True

    def test_setter_coerces_to_bool(self, tmp_path):
        cfg = self._make(tmp_path)
        cfg.bash_tool_enabled = 0
        assert cfg.bash_tool_enabled is False
        cfg.bash_tool_enabled = 1
        assert cfg.bash_tool_enabled is True

    @pytest.mark.parametrize("yaml_value", ["false", "False", "FALSE", "0", "no", "off"])
    def test_string_false_disables(self, tmp_path, yaml_value):
        # YAML-loaded scalars frequently arrive as strings. ``bool("false")``
        # is ``True`` in Python, which would silently enable BashTool when
        # the operator intended to turn it off.
        cfg = self._make(tmp_path, bash={"enabled": yaml_value})
        assert cfg.bash_tool_enabled is False

    @pytest.mark.parametrize("yaml_value", ["true", "True", "1", "yes", "on"])
    def test_string_true_enables(self, tmp_path, yaml_value):
        cfg = self._make(tmp_path, bash={"enabled": yaml_value})
        assert cfg.bash_tool_enabled is True

    def test_non_mapping_bash_section_falls_back_to_default(self, tmp_path):
        # If ``agent.bash`` is a non-mapping truthy value (e.g. accidentally
        # set to a string), AgentConfig must not raise — it falls back to
        # the default-on behaviour rather than crashing config load.
        cfg = self._make(tmp_path, bash="false")
        assert cfg.bash_tool_enabled is True

    def test_setter_accepts_string_false(self, tmp_path):
        cfg = self._make(tmp_path)
        cfg.bash_tool_enabled = "false"
        assert cfg.bash_tool_enabled is False
        cfg.bash_tool_enabled = "true"
        assert cfg.bash_tool_enabled is True


class TestAgentConfigBashAllowedPatterns:
    """``bash_allowed_patterns`` restricts which commands the general-purpose
    ``BashTool`` accepts. Sourced from ``agent.bash.allowed_patterns`` in YAML
    and settable at runtime (the API surface sets ``["datus*"]`` for web
    clients); default is ``["*"]`` — unrestricted at the execution layer.
    """

    _make = TestAgentConfigBashToolEnabled._make

    def test_default_unrestricted(self, tmp_path):
        cfg = self._make(tmp_path)
        assert cfg.bash_allowed_patterns == ["*"]

    def test_from_yaml_list(self, tmp_path):
        cfg = self._make(tmp_path, bash={"allowed_patterns": ["datus*", "git status"]})
        assert cfg.bash_allowed_patterns == ["datus*", "git status"]

    def test_yaml_entries_stripped_and_blanks_dropped(self, tmp_path):
        cfg = self._make(tmp_path, bash={"allowed_patterns": [" datus* ", "", "   "]})
        assert cfg.bash_allowed_patterns == ["datus*"]

    @pytest.mark.parametrize("bad_value", ["datus*", 42, {"a": 1}, [], [42, None]])
    def test_malformed_yaml_falls_back_to_default(self, tmp_path, bad_value):
        # A non-list value, an empty list, or a list without a single valid
        # string entry must not silently hide the tool — fall back to the
        # unrestricted default where the permission profile gates calls.
        cfg = self._make(tmp_path, bash={"allowed_patterns": bad_value})
        assert cfg.bash_allowed_patterns == ["*"]

    def test_runtime_setter_overrides(self, tmp_path):
        cfg = self._make(tmp_path)
        cfg.bash_allowed_patterns = ["datus*"]
        assert cfg.bash_allowed_patterns == ["datus*"]

    def test_runtime_setter_rejects_malformed(self, tmp_path):
        cfg = self._make(tmp_path)
        cfg.bash_allowed_patterns = ["datus*"]
        cfg.bash_allowed_patterns = None
        assert cfg.bash_allowed_patterns == ["*"]


class TestAgentConfigBashSandbox:
    """``bash.sandbox`` parses into a shared, mutable ``SandboxSettings``
    driving the OS-level sandbox around ``BashTool``. Default is disabled so
    existing deployments see zero behavior change.
    """

    _make = TestAgentConfigBashToolEnabled._make

    def test_default_disabled_with_empty_lists(self, tmp_path):
        cfg = self._make(tmp_path)
        assert cfg.bash_sandbox.enabled is False
        assert cfg.bash_sandbox.allow_read == []
        assert cfg.bash_sandbox.allow_write == []

    def test_from_yaml_full_section(self, tmp_path):
        cfg = self._make(
            tmp_path,
            bash={"sandbox": {"enabled": True, "allow_read": ["/data"], "allow_write": ["/scratch"]}},
        )
        assert cfg.bash_sandbox.enabled is True
        assert cfg.bash_sandbox.allow_read == ["/data"]
        assert cfg.bash_sandbox.allow_write == ["/scratch"]
        assert cfg.bash_sandbox.mode == "normal"
        assert cfg.bash_sandbox.deny_network is False

    def test_from_yaml_strict_tier(self, tmp_path):
        cfg = self._make(
            tmp_path,
            bash={"sandbox": {"enabled": True, "mode": "strict", "deny_network": True}},
        )
        assert cfg.bash_sandbox.is_strict is True
        assert cfg.bash_sandbox.deny_network is True

    @pytest.mark.parametrize("yaml_value", ["true", "1", "yes", "on", True])
    def test_string_true_enables(self, tmp_path, yaml_value):
        cfg = self._make(tmp_path, bash={"sandbox": {"enabled": yaml_value}})
        assert cfg.bash_sandbox.enabled is True

    def test_non_mapping_sandbox_section_defaults_disabled(self, tmp_path):
        cfg = self._make(tmp_path, bash={"sandbox": "true"})
        assert cfg.bash_sandbox.enabled is False

    def test_settings_object_is_shared_and_mutable(self, tmp_path):
        # /sandbox on|off mutates the object in place; BashTool holds the
        # same reference, so identity across reads is the contract here.
        cfg = self._make(tmp_path)
        settings = cfg.bash_sandbox
        settings.enabled = True
        assert cfg.bash_sandbox is settings
        assert cfg.bash_sandbox.enabled is True


class TestAgentConfigTavilyApiKey:
    """``document.tavily_api_key`` resolution prefers the YAML value, falls
    back to ``TAVILY_API_KEY`` env only when the key is absent, and never
    persists unresolved ``${ENV}`` placeholders.
    """

    def _make(self, tmp_path, **extra_kwargs):
        from datus.configuration.agent_config import AgentConfig, NodeConfig

        kwargs = dict(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            target="mock",
            models={
                "mock": {
                    "type": "openai",
                    "api_key": "k",
                    "model": "m",
                    "base_url": "http://localhost:0",
                }
            },
            skip_init_dirs=True,
        )
        kwargs.update(extra_kwargs)
        return AgentConfig(**kwargs)

    def test_absent_key_falls_back_to_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "env-key")
        cfg = self._make(tmp_path)
        assert cfg.tavily_api_key == "env-key"

    def test_absent_key_without_env_is_none(self, tmp_path, monkeypatch):
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        cfg = self._make(tmp_path)
        assert cfg.tavily_api_key is None

    def test_explicit_none_disables_key(self, tmp_path, monkeypatch):
        # Explicit ``tavily_api_key: ~`` must NOT fall through to the env var
        # — the user asked for no key, period.
        monkeypatch.setenv("TAVILY_API_KEY", "env-key")
        cfg = self._make(tmp_path, document={"tavily_api_key": None})
        assert cfg.tavily_api_key is None

    def test_explicit_empty_string_disables_key(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "env-key")
        cfg = self._make(tmp_path, document={"tavily_api_key": ""})
        assert cfg.tavily_api_key is None

    def test_unresolved_placeholder_is_dropped(self, tmp_path, monkeypatch):
        # ``${MISSING_VAR}`` resolves to ``<MISSING:MISSING_VAR>``. That
        # placeholder must not be persisted as a real API key.
        monkeypatch.delenv("DEFINITELY_UNSET_TAVILY_VAR", raising=False)
        cfg = self._make(
            tmp_path,
            document={"tavily_api_key": "${DEFINITELY_UNSET_TAVILY_VAR}"},
        )
        assert cfg.tavily_api_key is None

    def test_resolved_placeholder_is_kept(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY_FROM_ENV", "resolved-secret")
        cfg = self._make(
            tmp_path,
            document={"tavily_api_key": "${TAVILY_API_KEY_FROM_ENV}"},
        )
        assert cfg.tavily_api_key == "resolved-secret"

    def test_literal_value_is_kept(self, tmp_path):
        cfg = self._make(tmp_path, document={"tavily_api_key": "literal-key"})
        assert cfg.tavily_api_key == "literal-key"


class TestAgentConfigLanguage:
    """``agent.language`` is the default response language for all agentic
    nodes. Chat API requests may override it per-task on the cloned config.
    """

    def _make(self, tmp_path, **extra_kwargs):
        kwargs = dict(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            target="mock",
            models={
                "mock": {
                    "type": "openai",
                    "api_key": "k",
                    "model": "m",
                    "base_url": "http://localhost:0",
                }
            },
            skip_init_dirs=True,
        )
        kwargs.update(extra_kwargs)
        return AgentConfig(**kwargs)

    def test_default_language_is_none(self, tmp_path):
        """Unset language lets the model choose its own response language."""
        cfg = self._make(tmp_path)
        assert cfg.language is None

    def test_custom_language_preserved(self, tmp_path):
        cfg = self._make(tmp_path, language="zh")
        assert cfg.language == "zh"

    def test_runtime_override_sets_language(self, tmp_path):
        cfg = self._make(tmp_path, language="en")
        cfg.language = "ja"
        assert cfg.language == "ja"


class TestAgentConfigPolicyContext:
    @staticmethod
    def _base_kwargs(tmp_path):
        return {
            "nodes": {"test": NodeConfig(model="test-model", input=None)},
            "home": str(tmp_path / "h"),
            "target": "mock",
            "models": {
                "mock": {
                    "type": "openai",
                    "api_key": "k",
                    "model": "m",
                    "base_url": "http://localhost:0",
                }
            },
            "skip_init_dirs": True,
        }

    def test_legacy_sql_policy_config_is_rejected(self, tmp_path):
        with (
            patch("datus.plugins.store.activate") as activate,
            pytest.raises(DatusException, match="agent.sql_policy has been removed") as exc_info,
        ):
            AgentConfig(
                nodes={"test": NodeConfig(model="test-model", input=None)},
                home=str(tmp_path / "h"),
                target="mock",
                models={
                    "mock": {
                        "type": "openai",
                        "api_key": "k",
                        "model": "m",
                        "base_url": "http://localhost:0",
                    }
                },
                sql_policy={"enabled": True},
                skip_init_dirs=True,
            )
        assert exc_info.value.code == ErrorCode.COMMON_CONFIG_ERROR
        activate.assert_not_called()

    def test_default_workflow_is_fixed(self, tmp_path):
        cfg = AgentConfig(**self._base_kwargs(tmp_path))
        assert cfg.workflow_plan == "fixed"

    @pytest.mark.parametrize(
        ("configured", "expected"),
        [(None, "en"), ("en", "en"), ("zh", "zh"), ("cn", "zh")],
    )
    def test_date_parsing_language_config(self, tmp_path, configured, expected):
        kwargs = self._base_kwargs(tmp_path)
        if configured is not None:
            kwargs["date_parsing"] = {"language": configured}

        config = AgentConfig(**kwargs)

        assert config.date_parsing_language == expected


class TestServicesConfigFromDict:
    def test_bi_platforms_key_is_parsed(self):
        cfg = ServicesConfig.from_dict({"bi_platforms": {"superset": {"type": "superset"}}})
        assert cfg.bi_platforms == {"superset": {"type": "superset"}}

    def test_legacy_bi_tools_key_is_accepted_with_deprecation_warning(self):
        with pytest.warns(DeprecationWarning, match="services.bi_tools is deprecated"):
            cfg = ServicesConfig.from_dict({"bi_tools": {"superset": {"type": "superset"}}})
        assert cfg.bi_platforms == {"superset": {"type": "superset"}}

    def test_bi_platforms_takes_precedence_over_legacy_key(self):
        cfg = ServicesConfig.from_dict(
            {
                "bi_platforms": {"superset": {"type": "superset"}},
                "bi_tools": {"grafana": {"type": "grafana"}},
            }
        )
        assert cfg.bi_platforms == {"superset": {"type": "superset"}}

    def test_legacy_databases_key_is_rejected(self):
        """Old 'services.databases' layout must raise and point users at the migrator."""
        with pytest.raises(DatusException, match="services.databases has been renamed to services.datasources"):
            ServicesConfig.from_dict({"databases": {"my_db": {"type": "sqlite"}}})

    def test_datasources_key_without_legacy_parses_cleanly(self):
        """With only 'datasources' present, from_dict returns an empty dataclass (entries populated later)."""
        cfg = ServicesConfig.from_dict({"datasources": {"my_db": {"type": "sqlite"}}})
        # from_dict intentionally leaves datasources empty — AgentConfig._init_services_config fills it.
        assert cfg.datasources == {}


# ---------------------------------------------------------------------------
# Provider-level configuration (new schema)
# ---------------------------------------------------------------------------


class TestProviderConfigurationDispatch:
    """Cover ``ProviderConfig`` + the three-way dispatch in ``active_model()``.

    Scenarios exercised:
      - legacy string ``target`` continues to index ``agent.models``.
      - structured ``(provider, model)`` synthesizes a ``ModelConfig``
        from ``agent.providers`` plus the injected catalog.
      - ``set_active_*`` helpers mutate in-memory state and persist to
        ``./.datus/config.yml``.
      - ``provider_available`` returns ``True`` when credentials are
        present in overrides or env.
    """

    def _stub_catalog(self):
        return {
            "providers": {
                "openai": {
                    "type": "openai",
                    "base_url": "https://api.openai.com/v1",
                    "api_key_env": "OPENAI_API_KEY",
                    "default_model": "gpt-4.1",
                    "models": ["gpt-4.1", "gpt-4o"],
                },
                "kimi": {
                    "type": "kimi",
                    "base_url": "https://api.moonshot.cn/v1",
                    "api_key_env": "KIMI_API_KEY",
                    "default_model": "kimi-k2.5",
                },
                "openrouter": {
                    "type": "openrouter",
                    "base_url": "https://openrouter.ai/api/v1",
                    "api_key_env": "OPENROUTER_API_KEY",
                    "default_model": "anthropic/claude-sonnet-4",
                    "models": ["anthropic/claude-sonnet-4", "openai/gpt-4o"],
                },
            },
            "model_overrides": {
                "kimi-k2.5": {"temperature": 1.0, "top_p": 0.95},
            },
        }

    def _make(self, tmp_path, **extra):
        """Build an :class:`AgentConfig` with the stub catalog pre-injected."""
        kwargs = dict(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "datus_home"),
            target="legacy",
            models={
                "legacy": {
                    "type": "openai",
                    "api_key": "legacy-key",
                    "model": "legacy-model",
                    "base_url": "https://legacy.example.com",
                }
            },
            project_root=str(tmp_path),
            skip_init_dirs=True,
        )
        kwargs.update(extra)
        cfg = AgentConfig(**kwargs)
        cfg.set_provider_catalog(self._stub_catalog())
        return cfg

    # ── Legacy dispatch unchanged ──────────────────────────────────

    def test_active_model_legacy_path_unchanged(self, tmp_path):
        cfg = self._make(tmp_path)
        active = cfg.active_model()
        assert isinstance(active, ModelConfig)
        assert active.model == "legacy-model"
        assert active.api_key == "legacy-key"

    # ── Provider-level dispatch ────────────────────────────────────

    def test_provider_level_target_synthesizes_model_config(self, tmp_path):
        cfg = self._make(
            tmp_path,
            providers={"openai": {"api_key": "sk-test"}},
            target_provider="openai",
            target_model="gpt-4.1",
        )
        active = cfg.active_model()
        assert active.type == "openai"
        assert active.api_key == "sk-test"
        assert active.model == "gpt-4.1"
        assert active.base_url == "https://api.openai.com/v1"

    def test_openrouter_provider_synthesizes_openrouter_model_config(self, tmp_path):
        """A provider whose catalog ``type`` is ``openrouter`` resolves to an
        openrouter ModelConfig that drives ``OpenRouterModel`` via MODEL_TYPE_MAP,
        keeping the full ``vendor/slug`` model name."""
        cfg = self._make(
            tmp_path,
            providers={"openrouter": {"api_key": "sk-or-test"}},
            target_provider="openrouter",
            target_model="openai/gpt-4o",
        )
        active = cfg.active_model()
        assert active.type == "openrouter"
        assert active.api_key == "sk-or-test"
        assert active.model == "openai/gpt-4o"
        assert active.base_url == "https://openrouter.ai/api/v1"

    def test_model_overrides_applied_when_synthesizing(self, tmp_path):
        cfg = self._make(
            tmp_path,
            providers={"kimi": {"api_key": "km-test"}},
            target_provider="kimi",
            target_model="kimi-k2.5",
        )
        active = cfg.active_model()
        assert active.temperature == 1.0
        assert active.top_p == 0.95

    def test_env_fallback_used_when_user_api_key_empty(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "env-secret")
        cfg = self._make(
            tmp_path,
            providers={"openai": {}},  # no explicit api_key
            target_provider="openai",
            target_model="gpt-4.1",
        )
        active = cfg.active_model()
        assert active.api_key == "env-secret"

    def test_active_model_raises_when_nothing_is_configured(self, tmp_path):
        cfg = self._make(tmp_path, target="", models={})
        with pytest.raises(DatusException) as exc_info:
            cfg.active_model()
        assert "/model" in exc_info.value.message
        assert "datus init" not in exc_info.value.message
        # A host UI branches on this code to offer "add a model", so it must
        # stay distinct from the generic missing-field code.
        assert exc_info.value.code is ErrorCode.MODEL_NOT_SELECTED

    # ── Setters ────────────────────────────────────────────────────

    def test_set_active_provider_model_writes_project_config(self, tmp_path):
        cfg = self._make(tmp_path)
        cfg.set_active_provider_model("openai", "gpt-4.1")
        # In-memory target now routes through provider synthesis.
        assert cfg._target_provider == "openai"
        assert cfg._target_model == "gpt-4.1"

        project_cfg = tmp_path / ".datus" / "config.yml"
        import yaml

        payload = yaml.safe_load(project_cfg.read_text(encoding="utf-8"))
        assert payload["target"] == {"provider": "openai", "model": "gpt-4.1"}

    def test_set_active_custom_writes_custom_target(self, tmp_path):
        cfg = self._make(tmp_path)
        cfg.set_active_custom("legacy")
        assert cfg.target == "legacy"
        assert cfg._target_provider is None

        project_cfg = tmp_path / ".datus" / "config.yml"
        import yaml

        payload = yaml.safe_load(project_cfg.read_text(encoding="utf-8"))
        assert payload["target"] == {"custom": "legacy"}

    def test_set_active_custom_rejects_unknown_name(self, tmp_path):
        cfg = self._make(tmp_path)
        with pytest.raises(DatusException) as excinfo:
            cfg.set_active_custom("not-registered")

        # Remote front-ends match on this error_type to recover a stale
        # model selection, so keep both the code and the listing stable.
        assert excinfo.value.code is ErrorCode.MODEL_NOT_CONFIGURED
        assert "Unknown custom model `not-registered`" in str(excinfo.value)
        assert "legacy" in str(excinfo.value)

    def test_set_provider_config_mutates_in_memory(self, tmp_path):
        cfg = self._make(tmp_path)
        cfg.set_provider_config("kimi", api_key="km-new", base_url="https://custom", persist=False)
        assert cfg.providers["kimi"].api_key == "km-new"
        assert cfg.providers["kimi"].base_url == "https://custom"

    # ── provider_available ─────────────────────────────────────────

    def test_provider_available_true_when_user_api_key_set(self, tmp_path):
        cfg = self._make(tmp_path, providers={"openai": {"api_key": "sk-test"}})
        assert cfg.provider_available("openai") is True

    def test_provider_available_true_when_env_fallback_set(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "env-secret")
        cfg = self._make(tmp_path)
        assert cfg.provider_available("openai") is True

    def test_provider_available_false_when_no_credentials(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        cfg = self._make(tmp_path)
        assert cfg.provider_available("openai") is False

    # ── reasoning_effort ───────────────────────────────────────────

    def test_target_reasoning_effort_overrides_legacy_model(self, tmp_path):
        cfg = self._make(tmp_path, target_reasoning_effort="high")
        active = cfg.active_model()
        assert active.reasoning_effort == "high"

    def test_target_reasoning_effort_overrides_synthesized_model(self, tmp_path):
        cfg = self._make(
            tmp_path,
            providers={"openai": {"api_key": "sk-test"}},
            target_provider="openai",
            target_model="gpt-4.1",
            target_reasoning_effort="low",
        )
        active = cfg.active_model()
        assert active.reasoning_effort == "low"

    def test_target_reasoning_effort_off_clears_enable_thinking(self, tmp_path):
        cfg = self._make(
            tmp_path,
            models={
                "legacy": {
                    "type": "openai",
                    "api_key": "k",
                    "model": "legacy-model",
                    "enable_thinking": True,
                }
            },
            target_reasoning_effort="off",
        )
        active = cfg.active_model()
        assert active.reasoning_effort == "off"
        assert active.enable_thinking is False

    def test_global_reasoning_effort_kwarg_falls_back(self, tmp_path):
        """Top-level ``reasoning_effort`` in agent.yml acts as a default when
        no project-level override is set."""
        cfg = self._make(tmp_path, reasoning_effort="medium")
        active = cfg.active_model()
        assert active.reasoning_effort == "medium"

    def test_project_reasoning_effort_wins_over_global(self, tmp_path):
        cfg = self._make(
            tmp_path,
            reasoning_effort="medium",
            target_reasoning_effort="high",
        )
        active = cfg.active_model()
        assert active.reasoning_effort == "high"

    def test_set_active_reasoning_effort_persists_to_project_config(self, tmp_path):
        cfg = self._make(tmp_path)
        cfg.set_active_reasoning_effort("high")
        assert cfg._target_reasoning_effort == "high"

        project_cfg = tmp_path / ".datus" / "config.yml"
        import yaml

        payload = yaml.safe_load(project_cfg.read_text(encoding="utf-8"))
        assert payload["reasoning_effort"] == "high"

    def test_set_active_reasoning_effort_rejects_invalid_value(self, tmp_path):
        cfg = self._make(tmp_path)
        with pytest.raises(DatusException):
            cfg.set_active_reasoning_effort("nuclear")

    def test_set_active_reasoning_effort_none_clears_override(self, tmp_path):
        cfg = self._make(
            tmp_path,
            models={
                "legacy": {
                    "type": "openai",
                    "model": "legacy-model",
                    "reasoning_effort": "high",
                    "enable_thinking": True,
                }
            },
        )
        cfg.set_active_reasoning_effort("off", persist=False)
        active = cfg.active_model()
        assert (active.reasoning_effort, active.enable_thinking) == ("off", False)
        named = cfg.model_config("legacy")
        assert (named.reasoning_effort, named.enable_thinking) == ("high", True)
        cfg.set_active_reasoning_effort(None, persist=False)
        assert cfg._target_reasoning_effort is None
        restored = cfg.active_model()
        assert (restored.reasoning_effort, restored.enable_thinking) == ("high", True)

    def test_model_overrides_reasoning_effort_picked_up(self, tmp_path):
        """``providers.yml`` ``model_overrides.<model>.reasoning_effort`` flows
        through ``_synthesize_model`` into the resolved :class:`ModelConfig`."""
        cfg = self._make(
            tmp_path,
            providers={"openai": {"api_key": "sk"}},
            target_provider="openai",
            target_model="gpt-4.1",
        )
        # Inject a reasoning_effort override for gpt-4.1 in the catalog.
        catalog = cfg.provider_catalog
        catalog.setdefault("model_overrides", {})["gpt-4.1"] = {"reasoning_effort": "high"}
        cfg.set_provider_catalog(catalog)
        active = cfg.active_model()
        assert active.reasoning_effort == "high"


# ---------------------------------------------------------------------------
# set_agentic_node_override
# ---------------------------------------------------------------------------


class TestSetAgenticNodeOverride:
    """Exercises the override helper wired to the unified agent TUI.

    Only the in-memory contract is asserted here (``persist=False``). The
    on-disk path is exercised indirectly via ``_persist_agentic_node_override``
    tests below.
    """

    def _make(self, tmp_path, **extra):
        kwargs = dict(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "home"),
            target="legacy",
            models={"legacy": {"type": "openai", "api_key": "k", "model": "legacy-model"}},
            project_root=str(tmp_path),
            skip_init_dirs=True,
        )
        kwargs.update(extra)
        return AgentConfig(**kwargs)

    def test_write_both_fields_from_empty(self, tmp_path):
        cfg = self._make(tmp_path)
        cfg.set_agentic_node_override("gen_sql", model="legacy", max_turns=25, persist=False)
        entry = cfg.agentic_nodes["gen_sql"]
        assert entry["model"] == "legacy"
        assert entry["max_turns"] == 25
        # ``system_prompt`` is auto-filled so the YAML stays round-trippable.
        assert entry["system_prompt"] == "gen_sql"

    def test_builtin_gen_sql_default_system_prompt_is_gen_sql(self, tmp_path):
        cfg = self._make(tmp_path, agentic_nodes={"gen_sql": {}})
        assert cfg.agentic_nodes["gen_sql"]["system_prompt"] == "gen_sql"

    def test_override_builtin_gen_sql_default_system_prompt_is_gen_sql(self, tmp_path):
        cfg = self._make(tmp_path)
        cfg.set_agentic_node_override("gen_sql", model="legacy", max_turns=25, persist=False)
        assert cfg.agentic_nodes["gen_sql"]["system_prompt"] == "gen_sql"

    def test_clear_model_preserves_max_turns(self, tmp_path):
        """Passing ``model=None`` clears only that key; max_turns stays
        put unless it is also set to ``None``."""
        cfg = self._make(
            tmp_path,
            agentic_nodes={"gen_sql": {"system_prompt": "gen_sql", "model": "legacy", "max_turns": 25}},
        )
        cfg.set_agentic_node_override("gen_sql", model=None, max_turns=42, persist=False)
        entry = cfg.agentic_nodes["gen_sql"]
        assert "model" not in entry
        assert entry["max_turns"] == 42

    def test_clear_max_turns_preserves_model(self, tmp_path):
        cfg = self._make(
            tmp_path,
            agentic_nodes={"gen_sql": {"system_prompt": "gen_sql", "model": "legacy", "max_turns": 25}},
        )
        cfg.set_agentic_node_override("gen_sql", model="legacy", max_turns=None, persist=False)
        entry = cfg.agentic_nodes["gen_sql"]
        assert entry["model"] == "legacy"
        assert "max_turns" not in entry

    def test_existing_sibling_keys_are_preserved(self, tmp_path):
        """Overrides must never clobber user-authored fields under the
        same node (``tools``, ``rules``, ``scoped_context``)."""
        cfg = self._make(
            tmp_path,
            agentic_nodes={
                "my_custom": {
                    "system_prompt": "my_custom",
                    "tools": "db_tools",
                    "rules": ["r1"],
                    "scoped_context": {"datasource": "ds1"},
                }
            },
        )
        cfg.set_agentic_node_override("my_custom", model="legacy", max_turns=15, persist=False)
        entry = cfg.agentic_nodes["my_custom"]
        assert entry["tools"] == "db_tools"
        assert entry["rules"] == ["r1"]
        assert entry["scoped_context"] == {"datasource": "ds1"}
        assert entry["model"] == "legacy"
        assert entry["max_turns"] == 15

    def test_max_turns_coerced_to_int(self, tmp_path):
        cfg = self._make(tmp_path)
        cfg.set_agentic_node_override("gen_sql", model=None, max_turns="30", persist=False)  # type: ignore[arg-type]
        assert cfg.agentic_nodes["gen_sql"]["max_turns"] == 30


class TestValidationConfigFromDict:
    """``ValidationConfig.from_dict`` must survive malformed YAML input.

    YAML can produce non-mapping values for ``validation:`` (``false``,
    ``[]``, a stray scalar). Those must fall back to defaults — otherwise
    AgentConfig construction crashes with a raw AttributeError when the
    user pastes a broken config (reviewer feedback, PR #657).
    """

    def test_none_returns_defaults(self):
        cfg = ValidationConfig.from_dict(None)
        assert cfg.skill_validators_enabled is True
        assert cfg.max_retries == 3

    def test_empty_dict_returns_defaults(self):
        cfg = ValidationConfig.from_dict({})
        assert cfg.skill_validators_enabled is True
        assert cfg.max_retries == 3

    def test_false_scalar_does_not_crash(self):
        # YAML: ``validation: false``  → caller hands us ``False``.
        cfg = ValidationConfig.from_dict(False)
        assert cfg.skill_validators_enabled is True
        assert cfg.max_retries == 3

    def test_list_does_not_crash(self):
        # YAML: ``validation: []``
        cfg = ValidationConfig.from_dict([])
        assert cfg.skill_validators_enabled is True
        assert cfg.max_retries == 3

    def test_string_does_not_crash(self):
        cfg = ValidationConfig.from_dict("yes please")
        assert cfg.skill_validators_enabled is True
        assert cfg.max_retries == 3

    def test_valid_dict_read_correctly(self):
        cfg = ValidationConfig.from_dict({"skill_validators_enabled": False, "max_retries": 5})
        assert cfg.skill_validators_enabled is False
        assert cfg.max_retries == 5

    def test_negative_retries_clamped(self):
        cfg = ValidationConfig.from_dict({"max_retries": -4})
        assert cfg.max_retries == 0

    def test_non_numeric_retries_falls_back_to_default(self):
        cfg = ValidationConfig.from_dict({"max_retries": "oops"})
        assert cfg.max_retries == 3


class TestAgentConfigModelExtras:
    """``AgentConfig.model_extras`` + ``get_model_extra`` resolution."""

    def _make(self, tmp_path, *, model_extras=None, target="primary"):
        return AgentConfig(
            nodes={"chat": NodeConfig(model="primary", input=None)},
            home=str(tmp_path / "h"),
            target=target,
            models={
                "primary": {"type": "openai", "api_key": "k", "model": "m", "base_url": "http://x"},
                "secondary": {"type": "openai", "api_key": "k2", "model": "m2", "base_url": "http://y"},
            },
            model_extras=model_extras,
            services={"datasources": {}},
            skip_init_dirs=True,
        )

    def test_default_extras_is_empty_dict(self, tmp_path):
        cfg = self._make(tmp_path)
        assert cfg.model_extras == {}

    def test_extras_normalized_to_plain_dict(self, tmp_path):
        cfg = self._make(
            tmp_path,
            model_extras={"primary": {"foo": "bar", "n": 1}},
        )
        assert cfg.model_extras == {"primary": {"foo": "bar", "n": 1}}

    def test_get_extra_for_custom_model_string(self, tmp_path):
        cfg = self._make(
            tmp_path,
            model_extras={"primary": {"foo": "bar"}},
        )
        assert cfg.get_model_extra("custom/primary") == {"foo": "bar"}

    def test_get_extra_falls_back_to_target_when_model_blank(self, tmp_path):
        cfg = self._make(
            tmp_path,
            target="secondary",
            model_extras={"secondary": {"foo": "baz"}},
        )
        assert cfg.get_model_extra(None) == {"foo": "baz"}
        assert cfg.get_model_extra("") == {"foo": "baz"}

    def test_get_extra_skips_non_custom_provider(self, tmp_path):
        cfg = self._make(
            tmp_path,
            model_extras={"primary": {"foo": "bar"}},
        )
        # Only ``custom/<name>`` carries sidecar extras; provider models
        # come from providers.yml so we must return {} there.
        assert cfg.get_model_extra("openai/gpt-4o-mini") == {}

    def test_get_extra_returns_copy_not_alias(self, tmp_path):
        cfg = self._make(
            tmp_path,
            model_extras={"primary": {"foo": "bar"}},
        )
        out = cfg.get_model_extra("custom/primary")
        out["mutated"] = True
        # Mutating the returned dict must not leak into the cached state.
        assert "mutated" not in cfg.model_extras["primary"]

    def test_get_extra_unknown_name_returns_empty(self, tmp_path):
        cfg = self._make(tmp_path, model_extras={"primary": {"foo": "bar"}})
        assert cfg.get_model_extra("custom/unknown") == {}


class TestPluginProfiles:
    """``init_plugin_services`` parsing + ``get_plugin_profile`` resolution."""

    def _make(self, tmp_path, plugins=None, active_plugins=None):
        return AgentConfig(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            target="mock",
            models={"mock": {"type": "openai", "api_key": "k", "model": "m"}},
            plugins=plugins or {},
            active_plugins=active_plugins,
            skip_init_dirs=True,
        )

    def test_parses_profiles_and_interpolates_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AF_PW", "s3cret")
        cfg = self._make(
            tmp_path,
            plugins={
                "hello": {
                    "prod": {"api_base_url": "http://h/api/v1", "password": "${AF_PW}"},
                    "staging": {"api_base_url": "http://s/api/v1"},
                }
            },
        )
        assert set(cfg.plugin_services["hello"]) == {"prod", "staging"}
        # ``name`` is defaulted to the profile key; ``${VAR}`` is expanded.
        assert cfg.plugin_services["hello"]["prod"]["name"] == "prod"
        assert cfg.plugin_services["hello"]["prod"]["password"] == "s3cret"

    def test_skips_malformed_entries(self, tmp_path):
        cfg = self._make(
            tmp_path,
            plugins={"hello": {"good": {"api_base_url": "x"}, "bad": "not-a-mapping"}, "junk": "nope"},
        )
        assert set(cfg.plugin_services["hello"]) == {"good"}
        # A non-mapping plugin section is skipped entirely.
        assert "junk" not in cfg.plugin_services

    def test_explicit_profile_wins(self, tmp_path):
        cfg = self._make(
            tmp_path,
            plugins={"hello": {"prod": {"api_base_url": "p"}, "staging": {"api_base_url": "s"}}},
        )
        assert cfg.get_plugin_profile("hello", "staging")["api_base_url"] == "s"

    def test_explicit_missing_profile_raises(self, tmp_path):
        cfg = self._make(tmp_path, plugins={"hello": {"prod": {"api_base_url": "p"}}})
        with pytest.raises(DatusException):
            cfg.get_plugin_profile("hello", "nope")

    def test_project_pin_between_flag_and_default(self, tmp_path):
        cfg = self._make(
            tmp_path,
            plugins={"hello": {"prod": {"api_base_url": "p"}, "staging": {"api_base_url": "s"}}},
            active_plugins={"hello": "staging"},
        )
        # No explicit profile → project pin selects ``staging``.
        assert cfg.get_plugin_profile("hello")["api_base_url"] == "s"

    def test_default_flag_selected(self, tmp_path):
        cfg = self._make(
            tmp_path,
            plugins={
                "hello": {
                    "prod": {"api_base_url": "p", "default": True},
                    "staging": {"api_base_url": "s"},
                }
            },
        )
        assert cfg.get_plugin_profile("hello")["api_base_url"] == "p"

    def test_multiple_defaults_raises(self, tmp_path):
        cfg = self._make(
            tmp_path,
            plugins={
                "hello": {
                    "a": {"api_base_url": "a", "default": True},
                    "b": {"api_base_url": "b", "default": True},
                }
            },
        )
        with pytest.raises(DatusException):
            cfg.get_plugin_profile("hello")

    def test_sole_profile_selected(self, tmp_path):
        cfg = self._make(tmp_path, plugins={"hello": {"only": {"api_base_url": "o"}}})
        assert cfg.get_plugin_profile("hello")["api_base_url"] == "o"

    def test_ambiguous_without_default_raises(self, tmp_path):
        cfg = self._make(
            tmp_path,
            plugins={"hello": {"a": {"api_base_url": "a"}, "b": {"api_base_url": "b"}}},
        )
        with pytest.raises(DatusException):
            cfg.get_plugin_profile("hello")

    def test_no_config_returns_empty_dict(self, tmp_path):
        cfg = self._make(tmp_path, plugins={})
        # A plugin with no ``agent.plugins`` section → config-free, returns {}.
        assert cfg.get_plugin_profile("hello") == {}

    def test_stale_pin_falls_back_to_default(self, tmp_path):
        cfg = self._make(
            tmp_path,
            plugins={"hello": {"prod": {"api_base_url": "p", "default": True}}},
            active_plugins={"hello": "deleted"},
        )
        # Pin points at a profile that no longer exists → fall back to default.
        assert cfg.get_plugin_profile("hello")["api_base_url"] == "p"


class TestPluginActivation:
    """Project-level activation accessors + ``set_plugin_activation``."""

    def _make(self, tmp_path, active_plugins=None, plugins=None):
        from datus.configuration.project_config import PluginActivation  # noqa: F401 (import kept local)

        return AgentConfig(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            project_root=str(tmp_path),
            target="mock",
            models={"mock": {"type": "openai", "api_key": "k", "model": "m"}},
            plugins=plugins or {},
            active_plugins=active_plugins,
            skip_init_dirs=True,
        )

    def test_section_absent_activates_everything(self, tmp_path):
        cfg = self._make(tmp_path, active_plugins=None)
        assert cfg.plugins_section_present() is False
        assert cfg.active_plugin_names() is None  # no filter
        assert cfg.plugin_active("anything") is True
        assert cfg.active_plugin_profiles("anything") is None

    def test_whitelist_gates_unlisted_plugins(self, tmp_path):
        cfg = self._make(
            tmp_path,
            active_plugins={"alpha": {"enabled": True}, "beta": {"enabled": False}},
        )
        assert cfg.plugins_section_present() is True
        assert cfg.active_plugin_names() == {"alpha"}
        assert cfg.plugin_active("alpha") is True
        assert cfg.plugin_active("beta") is False
        assert cfg.plugin_active("gamma") is False  # unlisted

    def test_active_profiles_narrowing(self, tmp_path):
        cfg = self._make(tmp_path, active_plugins={"alpha": {"enabled": True, "active_profile": ["prod"]}})
        assert cfg.active_plugin_profiles("alpha") == ["prod"]
        # Disabled / unlisted → empty list (inactive).
        assert cfg.active_plugin_profiles("missing") == []

    def test_master_switch_off_disables_all(self, tmp_path):
        cfg = self._make(tmp_path, active_plugins={"alpha": {"enabled": True}})
        cfg.plugins_enabled = False
        assert cfg.active_plugin_names() == set()
        assert cfg.plugin_active("alpha") is False

    def test_get_plugin_profile_single_active_becomes_default(self, tmp_path):
        cfg = AgentConfig(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            project_root=str(tmp_path),
            target="mock",
            models={"mock": {"type": "openai", "api_key": "k", "model": "m"}},
            plugins={"hello": {"prod": {"api_base_url": "p"}, "staging": {"api_base_url": "s"}}},
            active_plugins={"hello": {"enabled": True, "active_profile": ["staging"]}},
            skip_init_dirs=True,
        )
        # A single active profile is the CLI default.
        assert cfg.get_plugin_profile("hello")["api_base_url"] == "s"

    def test_set_plugin_activation_seeds_and_persists(self, tmp_path, monkeypatch):
        # Section absent → seeding pulls in all installed plugins so toggling
        # one does not silently deactivate the rest.
        class _EP:
            def __init__(self, name):
                self.name = name

        monkeypatch.setattr(
            "datus.plugins.registry.iter_plugin_entry_points",
            lambda: [_EP("alpha"), _EP("beta")],
        )
        # Keep the managed-store scan hermetic (no dependence on ~/.datus).
        monkeypatch.setattr("datus.plugins.store.iter_installed", lambda: [])
        cfg = self._make(tmp_path, active_plugins=None)
        cfg.set_plugin_activation("alpha", enabled=False)

        from datus.configuration.project_config import load_project_override

        override = load_project_override(cwd=str(tmp_path))
        assert set(override.plugins) == {"alpha", "beta"}
        assert override.plugins["alpha"].enabled is False
        assert override.plugins["beta"].enabled is True
        # In-memory state flipped to whitelist mode.
        assert cfg.plugins_section_present() is True
        assert cfg.plugin_active("beta") is True
        assert cfg.plugin_active("alpha") is False

    def test_set_plugin_activation_seed_includes_managed_store(self, tmp_path, monkeypatch):
        # Entry-point discovery empty (e.g. a managed plugin dir not yet on
        # sys.path) must NOT collapse the seed to a single-entry whitelist that
        # deactivates every other installed plugin — the managed store is merged.
        monkeypatch.setattr("datus.plugins.registry.iter_plugin_entry_points", lambda: [])
        monkeypatch.setattr(
            "datus.plugins.store.iter_installed",
            lambda: [{"name": "airflow"}, {"name": "statsig"}],
        )
        cfg = self._make(tmp_path, active_plugins=None)
        cfg.set_plugin_activation("airflow", enabled=False)

        from datus.configuration.project_config import load_project_override

        override = load_project_override(cwd=str(tmp_path))
        assert set(override.plugins) == {"airflow", "statsig"}
        assert override.plugins["airflow"].enabled is False
        assert override.plugins["statsig"].enabled is True

    def test_set_plugin_activation_profiles(self, tmp_path):
        cfg = self._make(tmp_path, active_plugins={"alpha": {"enabled": True}})
        cfg.set_plugin_activation("alpha", enabled=True, active_profiles=["prod", "dev"])
        assert cfg.active_plugin_profiles("alpha") == ["prod", "dev"]
        cfg.set_plugin_activation("alpha", enabled=True, clear_profiles=True)
        assert cfg.active_plugin_profiles("alpha") is None

    def test_save_and_delete_plugin_profile(self, tmp_path, monkeypatch):
        # Route the global config writes through a ConfigurationManager backed
        # by a temp agent.yml so the CRUD round-trips without touching ~/.datus.
        import datus.configuration.agent_config_loader as loader

        agent_yml = tmp_path / "agent.yml"
        agent_yml.write_text("agent:\n  plugins: {}\n")
        mgr = loader.ConfigurationManager(str(agent_yml))
        monkeypatch.setattr(loader, "configuration_manager", lambda *a, **k: mgr)

        cfg = self._make(tmp_path)
        cfg.save_plugin_profile("hello", "prod", {"api_base_url": "http://h"})
        assert cfg.plugin_services["hello"]["prod"]["api_base_url"] == "http://h"
        assert mgr.get("plugins")["hello"]["prod"]["api_base_url"] == "http://h"

        assert cfg.delete_plugin_profile("hello", "prod") is True
        assert "hello" not in cfg.plugin_services
        # Deleting a missing profile returns False.
        assert cfg.delete_plugin_profile("hello", "prod") is False

    def test_save_plugin_profile_raises_on_persist_failure(self, tmp_path, monkeypatch):
        # A failed disk write must propagate (not silently update in-memory
        # state that would vanish on restart).
        import datus.configuration.agent_config_loader as loader
        from datus.utils.exceptions import DatusException

        class _FailingMgr:
            def get(self, key, default=None):
                return {}

            def update_item(self, *args, **kwargs):
                return False  # save failed

        monkeypatch.setattr(loader, "configuration_manager", lambda *a, **k: _FailingMgr())
        cfg = self._make(tmp_path)
        with pytest.raises(DatusException):
            cfg.save_plugin_profile("hello", "prod", {"api_base_url": "http://h"})
        # In-memory plugin services were NOT mutated.
        assert "hello" not in cfg.plugin_services


class TestPluginsEnabledSwitch:
    """``agent.plugins_enabled`` master switch for the plugin system."""

    def _make(self, tmp_path, **extra):
        return AgentConfig(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            target="mock",
            models={"mock": {"type": "openai", "api_key": "k", "model": "m"}},
            skip_init_dirs=True,
            **extra,
        )

    def test_defaults_to_enabled(self, tmp_path):
        cfg = self._make(tmp_path)
        assert cfg.plugins_enabled is True

    @pytest.mark.parametrize("value", [False, "false", "no", "off", "0"])
    def test_disabled_values(self, tmp_path, value):
        cfg = self._make(tmp_path, plugins_enabled=value)
        assert cfg.plugins_enabled is False

    @pytest.mark.parametrize("value", [True, "true", "yes", "on", "1"])
    def test_enabled_values(self, tmp_path, value):
        cfg = self._make(tmp_path, plugins_enabled=value)
        assert cfg.plugins_enabled is True

    def test_disabled_ignores_plugins_section(self, tmp_path):
        cfg = self._make(
            tmp_path,
            plugins_enabled=False,
            plugins={"hello": {"prod": {"api_base_url": "p", "default": True}}},
        )
        # The whole ``agent.plugins`` section is ignored when disabled.
        assert cfg.plugin_services == {}
        assert cfg.get_plugin_profile("hello") == {}


class TestConfigMutable:
    """``config_mutable`` — read-only config mode for API/gateway surfaces."""

    def _make(self, tmp_path, **extra):
        return AgentConfig(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            target="mock",
            models={"mock": {"type": "openai", "api_key": "k", "model": "m"}},
            skip_init_dirs=True,
            **extra,
        )

    def test_defaults_to_mutable(self, tmp_path):
        assert self._make(tmp_path).config_mutable is True

    @pytest.mark.parametrize("value", [False, "false", "no", "off", "0"])
    def test_immutable_values(self, tmp_path, value):
        assert self._make(tmp_path, config_mutable=value).config_mutable is False

    def test_setter_coerces_to_bool(self, tmp_path):
        cfg = self._make(tmp_path)
        cfg.config_mutable = 0
        assert cfg.config_mutable is False
        cfg.config_mutable = "yes"
        assert cfg.config_mutable is True

    def test_deepcopy_isolates_the_clone(self, tmp_path):
        import copy

        cfg = self._make(tmp_path)
        clone = copy.deepcopy(cfg)
        clone.config_mutable = False
        assert clone.config_mutable is False
        assert cfg.config_mutable is True


class TestSqlReadOnly:
    """``sql_read_only`` — deployment-wide hard read-only posture."""

    def _make(self, tmp_path, **extra):
        return AgentConfig(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            target="mock",
            models={"mock": {"type": "openai", "api_key": "k", "model": "m"}},
            skip_init_dirs=True,
            **extra,
        )

    def test_defaults_to_false(self, tmp_path):
        assert self._make(tmp_path).sql_read_only is False

    @pytest.mark.parametrize("value", [True, "true", "yes", "on", "1"])
    def test_read_only_values(self, tmp_path, value):
        assert self._make(tmp_path, sql_read_only=value).sql_read_only is True

    @pytest.mark.parametrize("value", [False, "false", "no", "off", "0", ""])
    def test_writable_values(self, tmp_path, value):
        """``"false"`` is the one that matters: a naive ``bool()`` would read it
        as True and silently invert a security switch.
        """
        assert self._make(tmp_path, sql_read_only=value).sql_read_only is False

    def test_harden_turns_it_on(self, tmp_path):
        cfg = self._make(tmp_path)
        cfg.harden_sql_read_only()
        assert cfg.sql_read_only is True

    def test_hardening_twice_is_idempotent(self, tmp_path):
        cfg = self._make(tmp_path, sql_read_only=True)
        cfg.harden_sql_read_only()
        assert cfg.sql_read_only is True

    def test_there_is_no_way_to_relax_it(self, tmp_path):
        """One-way by construction: the posture is exposed as a read-only
        property, so nothing sharing the process — a plugin, a tool transformer,
        third-party code — can undo a yaml-level ``true``. Assignment raises
        rather than silently doing nothing, which is why this is a method and
        not a tighten-only setter.
        """
        cfg = self._make(tmp_path, sql_read_only=True)

        with pytest.raises(AttributeError):
            cfg.sql_read_only = False

        assert cfg.sql_read_only is True

    def test_deepcopy_isolates_the_clone(self, tmp_path):
        import copy

        cfg = self._make(tmp_path)
        clone = copy.deepcopy(cfg)
        clone.harden_sql_read_only()
        assert clone.sql_read_only is True
        assert cfg.sql_read_only is False

    def test_excluded_from_asdict_so_the_fingerprint_stays_stable(self, tmp_path):
        """The flag is stored as a private attribute behind a property and is
        deliberately NOT a dataclass field: ``compute_fingerprint`` runs
        ``dataclasses.asdict``, which does ``getattr(obj, field.name)`` and would
        raise on a declared-but-unstored ``sql_read_only``, silently collapsing
        every config's fingerprint to the ``id:`` fallback.
        """
        from datus.api.services.datus_service import DatusService

        fingerprint = DatusService.compute_fingerprint(self._make(tmp_path, sql_read_only=True))
        assert not fingerprint.startswith("id:")


class TestPluginPathsConfig:
    """``agent.plugin_paths`` — extra plugin-level directory mounts."""

    def _make(self, tmp_path, **extra):
        return AgentConfig(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            target="mock",
            models={"mock": {"type": "openai", "api_key": "k", "model": "m"}},
            skip_init_dirs=True,
            **extra,
        )

    def test_defaults_to_empty(self, tmp_path):
        assert self._make(tmp_path).plugin_paths == []

    def test_keeps_string_entries_stripped(self, tmp_path):
        cfg = self._make(tmp_path, plugin_paths=["/opt/plugins/foo", "  ~/dev/bar  ", "", "   ", 42, None])
        assert cfg.plugin_paths == ["/opt/plugins/foo", "~/dev/bar"]

    def test_non_list_value_ignored_with_warning(self, tmp_path, caplog):
        with caplog.at_level("WARNING"):
            cfg = self._make(tmp_path, plugin_paths="/opt/plugins/foo")
        assert cfg.plugin_paths == []
        assert "plugin_paths must be a list" in caplog.text

    def test_activates_request_plugin_paths_during_construction(self, tmp_path, monkeypatch):
        """Direct AuthProvider construction must not depend on the YAML loader."""
        calls = []

        def activate(active_names, plugins_enabled=True, extra_paths=None):
            calls.append((active_names, plugins_enabled, extra_paths))
            return []

        monkeypatch.setattr("datus.plugins.store.activate", activate)

        self._make(
            tmp_path,
            plugin_paths=[" /srv/tenant/plugin "],
            active_plugins={"tenant-plugin": {"enabled": True}},
        )

        assert calls == [({"tenant-plugin"}, True, ["/srv/tenant/plugin"])]


class TestPluginStateSignature:
    """``plugin_state_signature`` — the plugin half of the SaaS config fingerprint.

    ``DatusService.compute_fingerprint`` hashes ``dataclasses.asdict`` plus this
    snapshot; every plugin input lives in instance attributes that ``asdict``
    cannot see, so these tests pin that each one reaches the payload.
    """

    def _make(self, tmp_path, **extra):
        return AgentConfig(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            project_root=str(tmp_path),
            target="mock",
            models={"mock": {"type": "openai", "api_key": "k", "model": "m"}},
            skip_init_dirs=True,
            **extra,
        )

    def test_reports_config_side_plugin_state(self, tmp_path):
        cfg = self._make(
            tmp_path,
            plugin_paths=["/srv/tenant/plugin"],
            plugins={"hello": {"prod": {"api_base_url": "https://prod"}}},
            active_plugins={"hello": {"enabled": True, "active_profile": ["prod"]}},
        )

        signature = cfg.plugin_state_signature()

        assert signature["enabled"] is True
        assert signature["section_present"] is True
        assert signature["paths"] == ["/srv/tenant/plugin"]
        assert signature["activation"] == {"hello": {"enabled": True, "active_profile": ["prod"]}}
        assert signature["profiles"]["hello"]["prod"]["api_base_url"] == "https://prod"

    def test_absent_section_reports_no_whitelist(self, tmp_path):
        signature = self._make(tmp_path).plugin_state_signature()
        assert signature["section_present"] is False
        assert signature["activation"] == {}
        assert signature["paths"] == []

    def test_unpinned_plugin_keeps_active_profile_none(self, tmp_path):
        """``None`` (all profiles) must stay distinct from ``[]`` (none pinned)."""
        cfg = self._make(tmp_path, active_plugins={"hello": {"enabled": True}})
        assert cfg.plugin_state_signature()["activation"] == {"hello": {"enabled": True, "active_profile": None}}

    def test_master_switch_reported(self, tmp_path):
        cfg = self._make(tmp_path, plugins_enabled=False)
        assert cfg.plugin_state_signature()["enabled"] is False

    def test_is_json_serializable(self, tmp_path):
        """The host hashes it through ``json.dumps`` — no dataclass leaks."""
        import json

        cfg = self._make(
            tmp_path,
            plugin_paths=["/srv/tenant/plugin"],
            plugins={"hello": {"prod": {"api_base_url": "https://prod"}}},
            active_plugins={"hello": {"enabled": True, "active_profile": ["prod"]}},
        )

        assert json.loads(json.dumps(cfg.plugin_state_signature())) == cfg.plugin_state_signature()

    def test_reads_no_filesystem_state(self, tmp_path):
        """Runs on every API request — it must stay a pure in-memory read.

        A managed-store scan here would cost I/O per request and buy nothing: the
        rebuild it triggers reuses the same AgentConfig and the process keeps its
        already-loaded manifests.
        """
        from datus.plugins import store

        cfg = self._make(tmp_path, active_plugins={"hello": {"enabled": True}})
        store.write_meta(cfg.path_manager.plugins_dir / "hello", {"name": "hello", "version": "1.0"})
        before = cfg.plugin_state_signature()

        store.write_meta(cfg.path_manager.plugins_dir / "hello", {"name": "hello", "version": "2.0"})

        assert cfg.plugin_state_signature() == before


class TestPromptManagerAttribute:
    """``AgentConfig.prompt_manager`` — the runtime prompt-template override.

    It is an instance attribute rather than a dataclass field on purpose; these
    tests pin the two properties that choice buys, so a future refactor that
    promotes it to a field fails loudly instead of silently degrading the SaaS
    service cache.
    """

    @staticmethod
    def _make(tmp_path):
        return AgentConfig(
            nodes={"test": NodeConfig(model="test-model", input=None)},
            home=str(tmp_path / "h"),
            target="mock",
            models={"mock": {"type": "openai", "api_key": "k", "model": "m"}},
            skip_init_dirs=True,
        )

    def test_defaults_to_none(self, tmp_path):
        """Unset means "derive the template dir from home" — the CLI path."""
        assert self._make(tmp_path).prompt_manager is None

    def test_get_prompt_manager_falls_back_to_path_manager_when_unset(self, tmp_path):
        from datus.prompts.prompt_manager import get_prompt_manager

        cfg = self._make(tmp_path)
        pm = get_prompt_manager(agent_config=cfg)

        assert pm.user_templates_dir == cfg.path_manager.template_dir

    def test_attached_manager_overrides_the_home_derived_one(self, tmp_path):
        """A host whose templates live outside ``home`` attaches its own manager."""
        from datus.prompts.prompt_manager import PromptManager, get_prompt_manager
        from datus.utils.path_manager import DatusPathManager

        cfg = self._make(tmp_path)
        elsewhere = tmp_path / "elsewhere"
        cfg.prompt_manager = PromptManager(path_manager=DatusPathManager(str(elsewhere)))

        pm = get_prompt_manager(agent_config=cfg)

        assert pm is cfg.prompt_manager
        assert pm.user_templates_dir == elsewhere.resolve() / "template"
        assert pm.user_templates_dir != cfg.path_manager.template_dir

    def test_excluded_from_asdict_so_the_fingerprint_stays_stable(self, tmp_path):
        """``DatusService.compute_fingerprint`` hashes ``dataclasses.asdict``.

        A PromptManager stringifies to a memory address, so if it ever entered the
        payload the fingerprint would differ on every rebuild and the cached service
        would be evicted mid-session.
        """
        import dataclasses

        from datus.prompts.prompt_manager import PromptManager
        from datus.utils.path_manager import DatusPathManager

        cfg = self._make(tmp_path)
        before = dataclasses.asdict(cfg)

        cfg.prompt_manager = PromptManager(path_manager=DatusPathManager(str(tmp_path / "elsewhere")))
        after = dataclasses.asdict(cfg)

        assert "prompt_manager" not in after
        assert "prompt_manager" not in AgentConfig.__dataclass_fields__
        assert after == before

    def test_survives_deepcopy(self, tmp_path):
        """Hosts clone the config per request (e.g. chat_task_manager)."""
        import copy

        from datus.prompts.prompt_manager import PromptManager, get_prompt_manager
        from datus.utils.path_manager import DatusPathManager

        cfg = self._make(tmp_path)
        elsewhere = tmp_path / "elsewhere"
        cfg.prompt_manager = PromptManager(path_manager=DatusPathManager(str(elsewhere)))

        cloned = copy.deepcopy(cfg)

        assert isinstance(cloned.prompt_manager, PromptManager)
        # A real clone, not a shared reference back into the original config.
        assert cloned.prompt_manager is not cfg.prompt_manager
        assert get_prompt_manager(agent_config=cloned).user_templates_dir == elsewhere.resolve() / "template"


class TestCompactConfigMidTurnKeys:
    """The mid-turn compaction knobs round-trip through ``CompactConfig.from_dict``."""

    def test_defaults(self):
        from datus.configuration.agent_config import CompactConfig

        cfg = CompactConfig.from_dict(None)
        assert cfg.major.mid_turn_enabled is True
        assert cfg.major.user_message_max_chars == 10_000
        assert cfg.minor.mid_turn_enabled is True
        assert cfg.minor.mid_turn_token_threshold == 0.75
        assert cfg.minor.keep_recent_tool_results == 5

    def test_yaml_strings_are_coerced(self):
        from datus.configuration.agent_config import CompactConfig

        cfg = CompactConfig.from_dict(
            {
                "major": {"mid_turn_enabled": "false", "token_threshold": "0.8", "user_message_max_chars": "2048"},
                "minor": {"mid_turn_enabled": "no", "mid_turn_token_threshold": "0.6", "keep_recent_tool_results": "3"},
            }
        )
        assert cfg.major.mid_turn_enabled is False
        assert cfg.major.token_threshold == 0.8
        assert cfg.major.user_message_max_chars == 2048
        assert cfg.minor.mid_turn_enabled is False
        assert cfg.minor.mid_turn_token_threshold == 0.6
        assert cfg.minor.keep_recent_tool_results == 3

    @pytest.mark.parametrize("invalid", [-1, "many", 2.5, True, None])
    def test_invalid_history_budget_uses_default(self, invalid):
        from datus.configuration.agent_config import CompactConfig

        cfg = CompactConfig.from_dict({"major": {"user_message_max_chars": invalid}})
        assert cfg.major.user_message_max_chars == 10_000

    def test_unknown_keys_are_ignored_and_existing_keys_unchanged(self):
        from datus.configuration.agent_config import CompactConfig

        cfg = CompactConfig.from_dict({"major": {"bogus": 1}, "minor": {"keep_recent_user_turns": 2}})
        assert cfg.minor.keep_recent_user_turns == 2
        assert cfg.minor.keep_recent_tool_results == 5


@pytest.mark.parametrize(
    "adapter,overrides,expected",
    [
        ("postgresql", {"catalog_name": "cat_b"}, ("cat_b", "", "")),
        ("postgresql", {"database_name": "next_db"}, ("cat_a", "next_db", "")),
        ("databricks", {"schema_name": ""}, ("cat_a", "", "")),
        ("databricks", {"schema_name": "orders"}, ("cat_a", "", "orders")),
        ("databricks", {"catalog_name": "cat_b"}, ("cat_b", "", "")),
    ],
)
def test_cli_parent_changes_do_not_splice_configured_children(tmp_path, adapter, overrides, expected):
    cfg = AgentConfig(
        nodes={},
        home=str(tmp_path),
        skip_init_dirs=True,
        services={
            "datasources": {
                "warehouse": {
                    "type": adapter,
                    **({"http_path": "/sql/1.0/warehouses/wh"} if adapter == "databricks" else {}),
                    "catalog": "cat_a",
                    "database": "" if adapter == "databricks" else "analytics",
                    "schema": "tenant_a",
                    "default": True,
                },
            }
        },
    )
    cfg.override_by_args(**overrides)
    actual = cfg.runtime_db_context()
    assert tuple(actual[k] for k in ("catalog", "database", "schema")) == expected


@pytest.mark.parametrize("engine", ["sqlite", "duckdb"])
def test_cli_schema_override_resolves_the_glob_database_first(tmp_path, engine):
    import sqlite3

    import duckdb

    path = tmp_path / ("analytics.sqlite" if engine == "sqlite" else "analytics.duckdb")
    with sqlite3.connect(str(path)) if engine == "sqlite" else duckdb.connect(str(path)):
        pass
    cfg = AgentConfig(
        nodes={},
        home=str(tmp_path / "home"),
        skip_init_dirs=True,
        services={
            "datasources": {
                "warehouse": {
                    "type": engine,
                    "path_pattern": str(tmp_path / ("*.sqlite" if engine == "sqlite" else "*.duckdb")),
                    "default": True,
                },
            }
        },
    )
    cfg.override_by_args(schema_name="tenant_a")
    assert cfg.runtime_db_context()["database"] == "analytics"
    assert cfg.runtime_db_context()["schema"] == "tenant_a"


@pytest.mark.parametrize("engine", ["sqlite", "duckdb"])
@pytest.mark.parametrize("database", ["", "analytics"])
def test_file_database_default_uses_the_real_file_name_without_a_connector(tmp_path, engine, database):
    from datus.configuration.agent_config import AgentConfig, DbConfig

    config = object.__new__(AgentConfig)
    profile = DbConfig(type=engine, uri=str(tmp_path / "analytics.db"), database=database)
    config.current_db_config = lambda datasource="": profile
    assert config.default_database_name("warehouse") == "analytics"
    assert profile.database == database


@pytest.mark.parametrize("dialect", ["sqlite", "duckdb"])
@pytest.mark.parametrize("source_kind", ["uri", "path_pattern"])
def test_file_datasource_keeps_artifact_identity_out_of_adapter_options(tmp_path, dialect, source_kind):
    db = tmp_path / f"warehouse.{dialect}"
    db.touch()
    source = {
        "type": dialect,
        "datasource_id": "saas-stable",
        source_kind: str(tmp_path / f"*.{dialect}") if source_kind == "path_pattern" else str(db),
    }
    config = AgentConfig(
        nodes={},
        home=str(tmp_path),
        skip_init_dirs=True,
        services={"datasources": {"warehouse": source}},
    )
    entry = config.services.datasources["warehouse"]
    assert entry.datasource_id == "saas-stable"
    assert "datasource_id" not in (entry.extra or {})
    assert "datasource_id" not in entry.to_dict()
    assert list(config.services.datasources) == ["warehouse"]
