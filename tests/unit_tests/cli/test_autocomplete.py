# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Unit tests for datus/cli/autocomplete.py.

The slash command completer has its own dedicated test module
(``tests/unit_tests/cli/test_slash_completer.py``). This module focuses on
SQLCompleter, AtReferenceCompleter, DynamicAtReferenceCompleter, and shared
helpers.

NO MOCK EXCEPT LLM.
"""

from unittest.mock import MagicMock

import pytest
from prompt_toolkit.document import Document

from datus.cli.autocomplete import (
    AtReferenceCompleter,
    AtReferenceParser,
    BangCompleter,
    CustomPygmentsStyle,
    CustomSqlLexer,
    DynamicAtReferenceCompleter,
    SQLCompleter,
    _ContinuousPathCompleter,
    insert_into_dict,
    insert_into_dict_with_dict,
)
from datus.cli.input_modes import InputMode
from datus.plugins.base import PluginCommand, PluginCommandArg, PluginManifest

# ---------------------------------------------------------------------------
# SQLCompleter
# ---------------------------------------------------------------------------


class TestSQLCompleterInit:
    def test_default_state(self):
        import datus.cli as cli

        assert "SQLCompleter" in dir(cli)
        c = cli.SQLCompleter()
        assert "SELECT" in c.keywords
        assert "COUNT" in c.functions
        assert "INT" in c.types
        assert c.tables == {}
        assert c.database_name == ""
        assert c.schema_name == ""


class TestSQLCompleterUpdateMethods:
    def test_update_tables(self):
        c = SQLCompleter()
        c.update_tables({"users": ["id", "name"], "orders": ["id", "amount"]})
        assert "users" in c.tables
        assert "orders" in c.tables
        assert c.table_aliases == {}  # reset on update

    def test_update_db_info(self):
        c = SQLCompleter()
        c.update_db_info("mydb", "public")
        assert c.database_name == "mydb"
        assert c.schema_name == "public"


class TestSQLCompleterGetCompletions:
    def test_slash_prefix_returns_nothing(self):
        c = SQLCompleter()
        doc = Document("/help", cursor_position=5)
        completions = list(c.get_completions(doc))
        assert completions == []

    def test_bang_prefix_yields_no_command_completions(self):
        """``!`` is the one-shot SQL prefix now (chat mode only), not a
        tool-command prefix, so the SQL completer no longer suggests
        ``!sl``/``!bash``/etc."""
        c = SQLCompleter()
        doc = Document("!sl", cursor_position=3)
        completions = list(c.get_completions(doc))
        assert completions == []

    def test_dot_prefix_yields_nothing(self):
        """Dot-prefix completions are no longer exposed by SQLCompleter; the
        slash-prefix completer handles command discovery now."""
        c = SQLCompleter()
        doc = Document(".he", cursor_position=3)
        completions = list(c.get_completions(doc))
        texts = [comp.text for comp in completions]
        assert all(not t.startswith(".") for t in texts)

    def test_dot_notation_table_column(self):
        c = SQLCompleter()
        c.update_tables({"users": ["id", "name", "email"]})
        # "SELECT users.n" -> should suggest "name"
        doc = Document("SELECT users.n", cursor_position=14)
        completions = list(c.get_completions(doc))
        texts = [comp.text for comp in completions]
        assert "name" in texts

    def test_from_context_suggests_tables(self):
        c = SQLCompleter()
        c.update_tables({"users": ["id"], "orders": ["id"]})
        # "FROM " with empty word_before_cursor -> _get_previous_word returns "FROM"
        # The cursor is at end of "SELECT * FROM "
        doc = Document("SELECT * FROM u", cursor_position=15)
        completions = list(c.get_completions(doc))
        texts = [comp.text for comp in completions]
        # "users" starts with "u"
        assert "users" in texts

    def test_join_context_suggests_tables(self):
        c = SQLCompleter()
        c.update_tables({"users": ["id"], "orders": ["id"]})
        doc = Document("SELECT * FROM orders JOIN u")
        completions = list(c.get_completions(doc))
        texts = [comp.text for comp in completions]
        assert "users" in texts

    def test_select_context_suggests_columns(self):
        """In a SELECT projection context the completer should surface
        registered column names matching the current prefix — that's the
        whole point of feeding ``update_tables`` ahead of completion."""
        c = SQLCompleter()
        c.update_tables({"users": ["id", "name"]})
        doc = Document("SELECT n", cursor_position=8)
        completions = list(c.get_completions(doc))
        texts = [comp.text for comp in completions]
        assert "name" in texts

    def test_keyword_completion(self):
        c = SQLCompleter()
        doc = Document("SEL", cursor_position=3)
        completions = list(c.get_completions(doc))
        texts = [comp.text for comp in completions]
        assert "SELECT" in texts

    def test_function_completion(self):
        c = SQLCompleter()
        doc = Document("CO", cursor_position=2)
        completions = list(c.get_completions(doc))
        texts = [comp.text for comp in completions]
        assert any(t.startswith("COUNT") for t in texts)

    def test_empty_word_no_crash(self):
        c = SQLCompleter()
        doc = Document("", cursor_position=0)
        completions = list(c.get_completions(doc))
        # Empty should return no completions (no word to match)
        assert isinstance(completions, list)


class TestGetPreviousWord:
    def test_empty_text(self):
        c = SQLCompleter()
        assert c._get_previous_word("") == ""

    def test_single_word(self):
        c = SQLCompleter()
        assert c._get_previous_word("SELECT") == ""

    def test_two_words(self):
        c = SQLCompleter()
        assert c._get_previous_word("SELECT *") == "SELECT"

    def test_multiple_words(self):
        c = SQLCompleter()
        assert c._get_previous_word("SELECT * FROM") == "*"


class TestDetectAliases:
    def test_from_alias_detected(self):
        c = SQLCompleter()
        c.update_tables({"users": ["id", "name"]})
        c._detect_aliases("SELECT u.name FROM users u")
        assert "u" in c.table_aliases
        assert c.table_aliases["u"] == "users"

    def test_no_alias_no_entry(self):
        c = SQLCompleter()
        c.update_tables({"users": ["id"]})
        c._detect_aliases("SELECT * FROM users")
        # "WHERE" is not a valid alias so nothing should be added incorrectly
        assert "WHERE" not in c.table_aliases


# ---------------------------------------------------------------------------
# insert_into_dict helper
# ---------------------------------------------------------------------------


class TestInsertIntoDict:
    def test_single_key(self):
        data = {}
        insert_into_dict(data, ["users"], "table_a")
        assert data == {"users": ["table_a"]}

    def test_nested_keys(self):
        data = {}
        insert_into_dict(data, ["catalog", "db", "schema"], "my_table")
        assert data["catalog"]["db"]["schema"] == ["my_table"]

    def test_multiple_inserts_same_path(self):
        data = {}
        insert_into_dict(data, ["catalog", "db"], "table1")
        insert_into_dict(data, ["catalog", "db"], "table2")
        assert "table1" in data["catalog"]["db"]
        assert "table2" in data["catalog"]["db"]


# ---------------------------------------------------------------------------
# insert_into_dict_with_dict helper
# ---------------------------------------------------------------------------


class TestInsertIntoDictWithDict:
    def test_basic_insert(self):
        data = {}
        insert_into_dict_with_dict(data, ["Finance"], "revenue", "Total revenue metric")
        assert data["Finance"]["revenue"] == "Total revenue metric"

    def test_nested_insert(self):
        data = {}
        insert_into_dict_with_dict(data, ["Finance", "Q1"], "profit", "Net profit")
        assert data["Finance"]["Q1"]["profit"] == "Net profit"


# ---------------------------------------------------------------------------
# AtReferenceParser
# ---------------------------------------------------------------------------


class TestAtReferenceParser:
    def test_parse_empty_text(self):
        parser = AtReferenceParser()
        result = parser.parse_input("")
        assert result == {"tables": [], "metrics": [], "sqls": [], "agent": None}

    def test_parse_table_reference(self):
        parser = AtReferenceParser()
        result = parser.parse_input("@Table users")
        assert "users" in result["tables"]

    def test_parse_metrics_reference(self):
        parser = AtReferenceParser()
        result = parser.parse_input("@Metrics Finance.revenue")
        assert result["metrics"] == ["Finance.revenue"]

    def test_parse_sql_reference(self):
        parser = AtReferenceParser()
        result = parser.parse_input("@Sql Finance.get_revenue")
        assert result["sqls"] == ["Finance.get_revenue"]

    def test_parse_multiple_references(self):
        parser = AtReferenceParser()
        result = parser.parse_input("@Table orders @Table users @Metrics revenue")
        assert len(result["tables"]) == 2
        assert len(result["metrics"]) == 1

    def test_parse_dotted_path(self):
        parser = AtReferenceParser()
        result = parser.parse_input("@Table catalog.database.schema.my_table")
        assert result["tables"] == ["catalog.database.schema.my_table"]


# ---------------------------------------------------------------------------
# CustomSqlLexer and CustomPygmentsStyle: smoke tests
# ---------------------------------------------------------------------------


class TestCustomLexerAndStyle:
    def test_custom_sql_lexer_importable(self):
        lexer = CustomSqlLexer()
        assert lexer.name == "SQL"

    def test_custom_pygments_style_importable(self):
        from pygments.token import Token

        assert hasattr(CustomPygmentsStyle, "styles")
        assert Token.AtTables in CustomPygmentsStyle.styles

    def test_custom_sql_lexer_has_root_tokens(self):
        assert "root" in CustomSqlLexer.tokens
        # Should contain @Table pattern
        patterns = [str(p[0]) for p in CustomSqlLexer.tokens["root"]]
        assert any("Table" in p for p in patterns)


# ---------------------------------------------------------------------------
# DynamicAtReferenceCompleter (base class) tests
# ---------------------------------------------------------------------------


class _StubCompleter(DynamicAtReferenceCompleter):
    """Concrete subclass for testing the abstract DynamicAtReferenceCompleter."""

    def __init__(self, data=None, **kwargs):
        super().__init__(**kwargs)
        self._stub_data = data or {}

    def _build_snapshot(self):
        # Return a fresh flatten dict so reloads can replace prior snapshots
        # without mutating the live instance state.
        flatten = {}
        if isinstance(self._stub_data, dict):
            for key in self._stub_data:
                flatten[key] = self._stub_data[key]
        return self._stub_data, flatten, 2


class _FailingCompleter(DynamicAtReferenceCompleter):
    def _build_snapshot(self):
        raise RuntimeError("storage unavailable")


class TestDynamicAtReferenceCompleterInit:
    def test_init_defaults(self):
        c = _StubCompleter()
        assert c._data == {}
        assert c.flatten_data == {}
        assert c._loaded is False
        assert c.max_completions == 10

    def test_init_custom_max_completions(self):
        c = _StubCompleter(max_completions=5)
        assert c.max_completions == 5


class TestDynamicAtReferenceCompleterClear:
    def test_clear_resets_state(self):
        c = _StubCompleter(data={"key": "val"})
        c._ensure_loaded()
        assert c._loaded is True
        assert c.flatten_data == {"key": "val"}

        c.clear()
        assert c._data == {}
        assert c.flatten_data == {}
        assert c._loaded is False


class TestDynamicAtReferenceCompleterEnsureLoaded:
    def test_ensure_loaded_loads_once(self):
        c = _StubCompleter(data={"a": 1})
        c._ensure_loaded()
        assert c._loaded is True
        assert c._data == {"a": 1}

    def test_ensure_loaded_idempotent(self):
        call_count = 0
        original_build = _StubCompleter._build_snapshot

        def counting_build(self):
            nonlocal call_count
            call_count += 1
            return original_build(self)

        c = _StubCompleter(data={"a": 1})
        c._build_snapshot = lambda: counting_build(c)
        c._ensure_loaded()
        c._ensure_loaded()
        assert call_count == 1

    def test_ensure_loaded_failure_marks_completer_unavailable(self):
        c = _FailingCompleter()

        c._ensure_loaded()

        assert c._loaded is True
        assert c._data == {}
        assert c.flatten_data == {}
        assert c.max_level == 0
        assert c.last_error == "storage unavailable"


class TestDynamicAtReferenceCompleterReloadData:
    def test_reload_clears_flatten_data(self):
        c = _StubCompleter(data={"old_key": "old_val"})
        c._ensure_loaded()
        assert "old_key" in c.flatten_data

        # Change stub data and reload
        c._stub_data = {"new_key": "new_val"}
        c.reload_data()
        assert "old_key" not in c.flatten_data
        assert "new_key" in c.flatten_data
        assert c._loaded is True

    def test_reload_is_atomic_under_concurrency(self):
        """A reader threaded against concurrent reload_data() calls must
        always observe the flatten_data of exactly one complete snapshot
        — never a mix of old and new keys — and must never crash on dict
        iteration.
        """
        import threading

        snapshots = [
            {f"snap0_{i}": {} for i in range(50)},
            {f"snap1_{i}": {} for i in range(50)},
            {f"snap2_{i}": {} for i in range(50)},
            {f"snap3_{i}": {} for i in range(50)},
        ]
        c = _StubCompleter(data=snapshots[0])
        c._ensure_loaded()

        stop = threading.Event()
        errors = []

        def reader():
            try:
                while not stop.is_set():
                    # fuzzy_match iterates flatten_data; if reload mutated
                    # the underlying dict in place, CPython may raise
                    # "dictionary changed size during iteration".
                    c.fuzzy_match("snap")
            except Exception as exc:  # pragma: no cover - defensive
                errors.append(exc)

        def writer():
            try:
                for i in range(30):
                    c._stub_data = snapshots[i % len(snapshots)]
                    c.reload_data()
            except Exception as exc:  # pragma: no cover - defensive
                errors.append(exc)

        r = threading.Thread(target=reader)
        w1 = threading.Thread(target=writer)
        w2 = threading.Thread(target=writer)
        r.start()
        w1.start()
        w2.start()
        w1.join()
        w2.join()
        stop.set()
        r.join()
        # Final read on the main thread to ensure no torn state survives
        # past join — mirrors the reader contract without depending on
        # wall-clock timing (the previous time.sleep(0.05) was a debug
        # artifact that made the test flaky on busy CI hosts).
        c.fuzzy_match("snap")

        assert errors == []
        # Final snapshot must be one of the valid ones (all keys share the
        # same ``snapN_`` prefix), never a torn mix.
        prefixes = {k.split("_")[0] for k in c.flatten_data.keys()}
        assert len(prefixes) == 1, f"Torn snapshot: {prefixes}"

    def test_reload_swaps_flatten_data_reference(self):
        """reload_data must install a fresh dict so readers that captured a
        reference to the old flatten_data still iterate their old snapshot
        consistently (no in-place mutation of the previously returned
        dict).
        """
        c = _StubCompleter(data={"key_a": {}})
        c._ensure_loaded()
        captured = c.flatten_data  # reader captures pre-reload reference

        c._stub_data = {"key_b": {}}
        c.reload_data()

        # The captured dict must be untouched (still holds only the old key)
        # and c.flatten_data must now point at a distinct dict.
        assert "key_a" in captured and "key_b" not in captured
        assert c.flatten_data is not captured
        assert "key_b" in c.flatten_data

    def test_reload_failure_marks_completer_unavailable(self):
        c = _FailingCompleter()

        c.reload_data()

        assert c._loaded is True
        assert c.flatten_data == {}
        assert c.last_error == "storage unavailable"


class TestDynamicAtReferenceCompleterGetData:
    def test_get_data_lazy_loads(self):
        c = _StubCompleter(data={"x": 1})
        assert c._loaded is False
        result = c.get_data()
        assert c._loaded is True
        assert result == {"x": 1}


class TestDynamicAtReferenceCompleterLoadDataShim:
    """The base class keeps ``load_data()`` as a shim over ``_build_snapshot``
    for callers that still invoke the legacy API directly.
    """

    def test_load_data_returns_data_and_applies_snapshot(self):
        c = _StubCompleter(data={"a": {}, "b": {}})
        result = c.load_data()
        assert result == {"a": {}, "b": {}}
        # Side-effect: flatten_data + max_level are populated.
        assert set(c.flatten_data.keys()) == {"a", "b"}
        assert c.max_level == 2

    def test_load_data_overwrites_prior_state(self):
        c = _StubCompleter(data={"first": {}})
        c._ensure_loaded()
        # Swap stub data and re-invoke load_data directly.
        c._stub_data = {"second": {}}
        result = c.load_data()
        assert "second" in result
        assert "first" not in c.flatten_data


class TestDynamicAtReferenceCompleterGetCompletions:
    """Exercise the lock-protected snapshot read in get_completions."""

    def test_get_completions_bails_out_beyond_max_level(self):
        from prompt_toolkit.document import Document

        c = _StubCompleter(data={"top": {"leaf": []}})
        # Stub sets max_level=2 (see _StubCompleter). "x.y.z" has 3 levels.
        doc = Document(text="a.b.c")
        completions = list(c.get_completions(doc, None))
        assert completions == []

    def test_get_completions_yields_prefix_matches(self):
        from prompt_toolkit.document import Document

        c = _StubCompleter(data={"alpha": {}, "alabama": {}, "beta": {}})
        doc = Document(text="al")
        texts = [comp.text for comp in c.get_completions(doc, None)]
        # Non-leaf completions append the separator so Tab keeps descending.
        assert "alpha." in texts
        assert "alabama." in texts
        assert not any(t.startswith("beta") for t in texts)

    def test_get_completions_non_leaf_appends_separator(self):
        """Selecting a non-leaf level must produce ``name.`` so the next Tab
        fires the downstream completer without manual separator input.
        """
        from prompt_toolkit.document import Document

        c = _StubCompleter(data={"catalog": {"db": []}})
        doc = Document(text="cat")
        completions = list(c.get_completions(doc, None))
        assert [comp.text for comp in completions] == ["catalog."]

    def test_get_completions_substring_fallback(self):
        """Typed chars that do not prefix-match any key should still surface
        keys containing the substring, ranked after prefix hits.
        """
        from prompt_toolkit.document import Document

        c = _StubCompleter(
            data={
                "california_schools": {},
                "schools_meta": {},
                "orders": {},
            }
        )
        doc = Document(text="sch")
        texts = [comp.text for comp in c.get_completions(doc, None)]
        # Prefix hit first, substring hit second; ``orders`` lacks ``sch``.
        assert texts == ["schools_meta.", "california_schools."]

    def test_get_completions_cross_level_fuzzy_fallback(self):
        """When nothing at the current level matches, fall back to
        ``flatten_data`` so a single fragment can descend arbitrarily deep.
        """
        from prompt_toolkit.document import Document

        class _DeepStub(DynamicAtReferenceCompleter):
            def _build_snapshot(self):
                data = {"my_cat": {"my_db": {"california_schools": []}}}
                flatten = {"my_cat.my_db.california_schools": {"table_name": "california_schools"}}
                return data, flatten, 3

        c = _DeepStub()
        doc = Document(text="sch")
        texts = [comp.text for comp in c.get_completions(doc, None)]
        # ``sch`` matches nothing at the top level (``my_cat``) — fallback
        # yields the full dotted path so Tab fills it in one shot.
        assert texts == ["my_cat.my_db.california_schools"]


class TestContinuousPathCompleter:
    """Wrapper must mirror ``display``'s trailing ``/`` onto ``text`` so Tab
    keeps descending into nested directories without manual separator input.
    """

    def test_directory_completion_text_gets_trailing_slash(self, tmp_path):
        from prompt_toolkit.completion import PathCompleter

        (tmp_path / "subdir").mkdir()
        (tmp_path / "file.txt").write_text("x")

        inner = PathCompleter(get_paths=lambda: [str(tmp_path)])
        wrapper = _ContinuousPathCompleter(inner)
        doc = Document(text="")
        comps = list(wrapper.get_completions(doc, None))
        by_text = {c.text: c for c in comps}
        assert "subdir/" in by_text
        assert "file.txt" in by_text
        assert not by_text["file.txt"].text.endswith("/")

    def test_already_slashed_text_is_passed_through(self):
        """Inner completers that already emit ``text`` with ``/`` (e.g. future
        refactors of PathCompleter) must not get double slashes.
        """
        from prompt_toolkit.completion import Completer, Completion

        class _Static(Completer):
            def get_completions(self, document, complete_event):
                yield Completion(text="dir/", start_position=0, display="dir/")

        wrapper = _ContinuousPathCompleter(_Static())
        comps = list(wrapper.get_completions(Document(text=""), None))
        assert [c.text for c in comps] == ["dir/"]


class TestTableCompleterBuildSnapshotByDbType:
    """Exercise TableCompleter._build_snapshot against different connector
    shapes so each hierarchy branch (catalog/database/schema/table,
    database->schema->table, schema->table) is covered without a real
    LanceDB.
    """

    @staticmethod
    def _pyarrow_table(**cols):
        import pyarrow as pa

        return pa.table(cols)

    def _mock_rag(self, monkeypatch, schema_table):
        fake_storage = MagicMock()
        fake_storage.search_all_schemas.return_value = schema_table
        monkeypatch.setattr(
            "datus.storage.schema_metadata.create_metadata_rag",
            lambda *a, **kw: fake_storage,
        )

    def _table_completer(self, db_type: str):
        from datus.cli.autocomplete import TableCompleter

        agent_config = MagicMock()
        agent_config.db_type = db_type
        tc = TableCompleter(agent_config)
        return tc

    def test_snapshot_empty_table_returns_empty(self, monkeypatch):
        # No rows → data is an empty list, flatten is empty, max_level=0.
        empty = self._pyarrow_table(
            catalog_name=[],
            database_name=[],
            schema_name=[],
            table_name=[],
            table_type=[],
            definition=[],
            identifier=[],
        )
        self._mock_rag(monkeypatch, empty)
        tc = self._table_completer(db_type="sqlite")
        data, flatten, max_level = tc._build_snapshot()
        assert data == []
        assert flatten == {}
        assert max_level == 0

    def test_snapshot_sqlite_table_scoped(self, monkeypatch):
        table = self._pyarrow_table(
            catalog_name=["", ""],
            database_name=["", ""],
            schema_name=["", ""],
            table_name=["t1", "t2"],
            table_type=["BASE TABLE", "BASE TABLE"],
            definition=["CREATE TABLE t1", "CREATE TABLE t2"],
            identifier=["t1", "t2"],
        )
        self._mock_rag(monkeypatch, table)
        tc = self._table_completer(db_type="sqlite")
        data, flatten, max_level = tc._build_snapshot()
        # SQLite default is table-only, not database-prefixed.
        assert max_level == 1
        assert set(flatten.keys()) == {"t1", "t2"}
        assert data == ["t1", "t2"]

    def test_snapshot_catches_storage_error_and_returns_empty(self, monkeypatch):
        """A failure inside SchemaWithValueRAG.search_all_schemas must be
        swallowed so the completer degrades to "no suggestions" instead of
        propagating a startup-time LanceDB failure to the user.
        """
        fake_storage = MagicMock()
        fake_storage.search_all_schemas.side_effect = RuntimeError("boom")
        monkeypatch.setattr(
            "datus.storage.schema_metadata.create_metadata_rag",
            lambda *a, **kw: fake_storage,
        )
        tc = self._table_completer(db_type="sqlite")
        data, flatten, max_level = tc._build_snapshot()
        assert data == []
        assert flatten == {}
        assert max_level == 0


class TestDynamicAtReferenceCompleterFuzzyMatch:
    def test_fuzzy_match_finds_substring(self):
        c = _StubCompleter(data={"Finance/Revenue": {}, "Marketing/Budget": {}})
        c._ensure_loaded()
        results = c.fuzzy_match("rev")
        assert "Finance/Revenue" in results

    def test_fuzzy_match_empty_text(self):
        c = _StubCompleter(data={"Finance/Revenue": {}})
        c._ensure_loaded()
        results = c.fuzzy_match("")
        assert results == []

    def test_fuzzy_match_defaults_to_max_completions(self):
        data = {f"item_{i}": {} for i in range(20)}
        c = _StubCompleter(data=data)
        c._ensure_loaded()
        # Default limit should match ``max_completions`` (10), not the old
        # hard-coded 5, so short fragments with many hits are not truncated.
        results = c.fuzzy_match("item")
        assert len(results) == c.max_completions

    def test_fuzzy_match_honors_explicit_limit(self):
        data = {f"item_{i}": {} for i in range(20)}
        c = _StubCompleter(data=data)
        c._ensure_loaded()
        results = c.fuzzy_match("item", limit=3)
        assert len(results) == 3


# ---------------------------------------------------------------------------
# AtReferenceCompleter: set_sub_agent, parse_at_context, _detect_sub_agent
# ---------------------------------------------------------------------------


class TestAtReferenceCompleterSetSubAgent:
    def test_set_sub_agent_changes_context(self, real_agent_config):
        completer = AtReferenceCompleter(real_agent_config)
        completer.set_sub_agent("gen_sql")
        assert completer._sub_agent_name == "gen_sql"
        assert completer.table_completer.sub_agent_name == "gen_sql"
        assert completer.metric_completer.sub_agent_name == "gen_sql"
        assert completer.sql_completer.sub_agent_name == "gen_sql"

    def test_set_sub_agent_noop_same_name(self, real_agent_config):
        completer = AtReferenceCompleter(real_agent_config, sub_agent_name="gen_sql")
        # Should not clear completers if same name
        completer.table_completer._loaded = True
        completer.set_sub_agent("gen_sql")
        assert completer.table_completer._loaded is True  # not cleared

    def test_set_sub_agent_clears_completers(self, real_agent_config):
        completer = AtReferenceCompleter(real_agent_config)
        completer.table_completer._loaded = True
        completer.set_sub_agent("gen_sql")
        assert completer.table_completer._loaded is False


class TestAtReferenceCompleterDetectSubAgent:
    def test_no_slash_returns_empty(self, real_agent_config):
        completer = AtReferenceCompleter(real_agent_config, available_subagents={"gen_sql", "compare"})
        assert completer._detect_sub_agent_from_input("hello world") == ""

    def test_slash_with_known_subagent(self, real_agent_config):
        completer = AtReferenceCompleter(real_agent_config, available_subagents={"gen_sql", "compare"})
        result = completer._detect_sub_agent_from_input("/gen_sql @Table users")
        assert result == "gen_sql"

    def test_slash_with_unknown_subagent(self, real_agent_config):
        completer = AtReferenceCompleter(real_agent_config, available_subagents={"gen_sql"})
        assert completer._detect_sub_agent_from_input("/unknown @Table users") == ""

    def test_slash_without_space(self, real_agent_config):
        completer = AtReferenceCompleter(real_agent_config, available_subagents={"gen_sql"})
        assert completer._detect_sub_agent_from_input("/gen_sql") == ""

    def test_empty_subagents_returns_empty(self, real_agent_config):
        completer = AtReferenceCompleter(real_agent_config, available_subagents=set())
        assert completer._detect_sub_agent_from_input("/gen_sql @Table users") == ""


class TestAtReferenceCompleterParseAtContext:
    def test_parse_empty_input(self, real_agent_config):
        completer = AtReferenceCompleter(real_agent_config)
        tables, metrics, sqls, agent = completer.parse_at_context("")
        assert tables == []
        assert metrics == []
        assert sqls == []
        assert agent is None

    def test_parse_triggers_ensure_loaded(self, real_agent_config):
        completer = AtReferenceCompleter(real_agent_config)
        assert completer.table_completer._loaded is False
        completer.parse_at_context("@Table users")
        assert completer.table_completer._loaded is True

    def test_reload_data_isolates_reference_type_failures(self, real_agent_config):
        completer = AtReferenceCompleter(real_agent_config)
        completer.table_completer._build_snapshot = lambda: (_ for _ in ()).throw(
            RuntimeError("table storage unavailable")
        )
        completer.metric_completer._build_snapshot = lambda: ({}, {"Finance.revenue": {"name": "revenue"}}, 2)
        completer.sql_completer._build_snapshot = lambda: ({}, {"Finance.sql": {"name": "sql", "sql": "select 1"}}, 2)

        completer.reload_data()

        assert completer.table_completer.last_error == "table storage unavailable"
        assert completer.metric_completer.flatten_data == {"Finance.revenue": {"name": "revenue"}}
        assert completer.sql_completer.flatten_data == {"Finance.sql": {"name": "sql", "sql": "select 1"}}

    def test_parse_at_context_skips_unavailable_type_and_returns_available(self, real_agent_config):
        completer = AtReferenceCompleter(real_agent_config)
        completer.table_completer._build_snapshot = lambda: (_ for _ in ()).throw(
            RuntimeError("table storage unavailable")
        )
        completer.metric_completer._build_snapshot = lambda: (
            {},
            {"Finance.revenue": {"name": "revenue", "description": "Revenue metric"}},
            2,
        )

        tables, metrics, sqls, agent = completer.parse_at_context("@Table users @Metrics Finance.revenue")

        assert tables == []
        assert [metric.name for metric in metrics] == ["revenue"]
        assert sqls == []
        assert agent is None
        assert completer.table_completer.last_error == "table storage unavailable"

    def test_parse_unknown_agent_drops_silently(self, real_agent_config):
        """A misspelt agent name must NOT be returned as a routing hint —
        otherwise the chat agent would try to delegate to a nonexistent
        subagent. The visibility provider gates this so typos surface as
        a no-op (with a logger warning) rather than a hard failure."""
        completer = AtReferenceCompleter(
            real_agent_config,
            visibility_provider=lambda: {"gen_sql"},
        )
        _t, _m, _s, agent = completer.parse_at_context("@Agent unknown_xxx do something")
        assert agent is None

    def test_parse_known_agent_returned(self, real_agent_config):
        completer = AtReferenceCompleter(
            real_agent_config,
            visibility_provider=lambda: {"gen_sql", "gen_visual_report"},
        )
        _t, _m, _s, agent = completer.parse_at_context("@Agent gen_sql write me a query")
        assert agent == "gen_sql"


class TestAtReferenceCompleterGetCompletions:
    """The TUI refactor routes bare chat input (no leading ``/``) to the
    default agent, so @Table completion must fire without a slash prefix.
    """

    def test_bare_at_triggers_type_candidate(self, real_agent_config):
        completer = AtReferenceCompleter(real_agent_config)
        doc = Document("@T", cursor_position=2)
        completions = list(completer.get_completions(doc, None))
        texts = [c.text for c in completions]
        assert "Table" in texts

    def test_bare_at_alone_yields_all_type_options(self, real_agent_config):
        completer = AtReferenceCompleter(real_agent_config)
        doc = Document("@", cursor_position=1)
        completions = list(completer.get_completions(doc, None))
        texts = [c.text for c in completions]
        for opt in ("Table", "Metrics", "Sql", "File", "Agent"):
            assert opt in texts

    def test_plain_text_without_at_yields_nothing(self, real_agent_config):
        completer = AtReferenceCompleter(real_agent_config)
        doc = Document("show me schools", cursor_position=15)
        completions = list(completer.get_completions(doc, None))
        assert completions == []

    def test_slash_subagent_prefix_triggers_scope_switch(self, real_agent_config):
        completer = AtReferenceCompleter(real_agent_config, available_subagents={"gen_sql"})
        assert completer._sub_agent_name == ""
        doc = Document("/gen_sql @T", cursor_position=10)
        list(completer.get_completions(doc, None))
        assert completer._sub_agent_name == "gen_sql"

    def test_bare_input_resets_subagent_scope(self, real_agent_config):
        """A fresh bare-chat line has no sub-agent prefix, so scope must
        fall back to the global datasource.
        """
        completer = AtReferenceCompleter(real_agent_config, available_subagents={"gen_sql"}, sub_agent_name="gen_sql")
        doc = Document("@T", cursor_position=2)
        list(completer.get_completions(doc, None))
        assert completer._sub_agent_name == ""

    def test_chat_with_inline_at_table(self, real_agent_config):
        """Natural-language chat with an inline @Table reference should
        surface the type candidate.
        """
        completer = AtReferenceCompleter(real_agent_config)
        text = "help me query @T"
        doc = Document(text, cursor_position=len(text))
        completions = list(completer.get_completions(doc, None))
        texts = [c.text for c in completions]
        assert "Table" in texts


# ---------------------------------------------------------------------------
# AtReferenceCompleter: @Agent fuzzy completion and visibility provider
# ---------------------------------------------------------------------------


class TestAtReferenceCompleterAgent:
    """``@Agent`` is a routing hint, not a path reference: the completer
    must surface the agent name + description regardless of whether the
    user has typed the literal ``@Agent`` prefix or just ``@<fuzzy>``,
    and the visibility provider must gate the catalog so HIDDEN system
    subagents and ``chat`` never appear."""

    def test_visibility_provider_filters_chat_and_hidden(self, real_agent_config):
        completer = AtReferenceCompleter(
            real_agent_config,
            visibility_provider=lambda: {"chat", "gen_sql", "feedback"},
        )
        # ``chat`` is dropped inside _AgentReferenceCompleter regardless of
        # what the provider returns; HIDDEN agents (e.g. ``feedback``) are
        # already filtered upstream by the real provider, so the contract
        # we exercise here is that whatever the provider returns minus
        # ``chat`` is what the completer offers.
        names = completer.agent_completer.visible_names()
        assert "chat" not in names
        assert "gen_sql" in names

    def test_fuzzy_match_returns_matching_agents(self, real_agent_config):
        completer = AtReferenceCompleter(
            real_agent_config,
            visibility_provider=lambda: {"gen_sql", "gen_visual_report", "scheduler"},
        )
        result = completer.agent_completer.fuzzy_match("gen")
        assert set(result) == {"gen_sql", "gen_visual_report"}

    def test_at_prefix_surfaces_agent_completion(self, real_agent_config):
        completer = AtReferenceCompleter(
            real_agent_config,
            visibility_provider=lambda: {"gen_sql"},
        )
        doc = Document("@gen_sq", cursor_position=7)
        completions = list(completer.get_completions(doc, None))
        texts = [c.text for c in completions]
        assert "@Agent gen_sql" in texts

    def test_at_agent_prefix_lists_remaining_agents(self, real_agent_config):
        """Once the user has typed ``@Agent `` the router delegates to
        ``_AgentReferenceCompleter.get_completions`` so the menu shows
        every visible agent — that's the parity behaviour with
        ``@Table ``."""
        completer = AtReferenceCompleter(
            real_agent_config,
            visibility_provider=lambda: {"gen_sql", "gen_visual_report"},
        )
        doc = Document("@Agent ", cursor_position=7)
        completions = list(completer.get_completions(doc, None))
        texts = {c.text for c in completions}
        assert {"gen_sql", "gen_visual_report"}.issubset(texts)


# ---------------------------------------------------------------------------
# BangCompleter (!<tool> / !<plugin>)
# ---------------------------------------------------------------------------


def _fake_tool(name, *, schema=None, description=""):
    tool = MagicMock()
    tool.name = name
    tool.description = description
    tool.params_json_schema = schema if schema is not None else {"properties": {}}
    return tool


def _hello_manifest():
    from pathlib import Path

    return PluginManifest(
        name="hello",
        package_dir=Path("."),
        description="Hello plugin",
        commands=[
            PluginCommand(
                name="sync",
                description="sync tables",
                args=[PluginCommandArg("table", required=True), PluginCommandArg("--limit")],
            ),
            PluginCommand(name="status", description="show status"),
        ],
    )


def _airflow_manifest():
    from pathlib import Path

    return PluginManifest(
        name="airflow",
        package_dir=Path("."),
        description="Airflow plugin",
        commands=[
            PluginCommand(
                name="dags",
                description="DAG operations",
                subcommands=[
                    PluginCommand(
                        name="trigger",
                        args=[PluginCommandArg("dag_id", required=True), PluginCommandArg("--conf")],
                    ),
                    PluginCommand(name="list"),
                ],
            ),
            PluginCommand(name="version"),
        ],
    )


class _FakeBang:
    def __init__(self, tools=None, plugins=None):
        self._tools = tools or {}
        self._plugins = plugins or {}

    def tool_map(self, create=False):
        return self._tools

    def plugin_map(self):
        return self._plugins


def _bang_cli(tools=None, plugins=None, input_mode=InputMode.CHAT):
    from types import SimpleNamespace

    return SimpleNamespace(input_mode=input_mode, bang_command=_FakeBang(tools, plugins))


def _complete(completer, text):
    doc = Document(text, cursor_position=len(text))
    return list(completer.get_completions(doc, None))


class TestBangCompleter:
    def test_lists_tools_before_plugins(self):
        cli = _bang_cli(
            tools={"list_tables": _fake_tool("list_tables", description="List tables")},
            plugins={"hello": _hello_manifest()},
        )
        comps = _complete(BangCompleter(cli), "!")
        texts = [c.text for c in comps]
        assert texts == ["list_tables ", "hello "]
        metas = [c.display_meta_text for c in comps]
        assert metas[0].startswith("tool")
        assert metas[1].startswith("plugin")

    def test_filters_names_by_prefix(self):
        cli = _bang_cli(
            tools={"list_tables": _fake_tool("list_tables"), "search_table": _fake_tool("search_table")},
        )
        texts = [c.text for c in _complete(BangCompleter(cli), "!sea")]
        assert texts == ["search_table "]

    def test_tool_flag_completion(self):
        schema = {"properties": {"query_text": {"type": "string"}, "top_n": {"type": "integer"}}}
        cli = _bang_cli(tools={"search_table": _fake_tool("search_table", schema=schema)})
        texts = [c.text for c in _complete(BangCompleter(cli), "!search_table --")]
        assert "--help" in texts
        assert "--query_text=" in texts
        assert "--top_n=" in texts

    def test_plugin_subcommand_completion(self):
        cli = _bang_cli(plugins={"hello": _hello_manifest()})
        texts = [c.text for c in _complete(BangCompleter(cli), "!hello ")]
        assert texts == ["status ", "sync "]  # sorted

    def test_plugin_flag_completion(self):
        cli = _bang_cli(plugins={"hello": _hello_manifest()})
        texts = [c.text for c in _complete(BangCompleter(cli), "!hello sync --")]
        assert texts == ["--limit="]

    def test_plugin_group_lists_subcommands(self):
        cli = _bang_cli(plugins={"airflow": _airflow_manifest()})
        texts = [c.text for c in _complete(BangCompleter(cli), "!airflow dags ")]
        assert texts == ["list ", "trigger "]  # sorted within the group

    def test_plugin_group_filters_subcommands_by_prefix(self):
        cli = _bang_cli(plugins={"airflow": _airflow_manifest()})
        texts = [c.text for c in _complete(BangCompleter(cli), "!airflow dags tri")]
        assert texts == ["trigger "]

    def test_plugin_leaf_flag_completion(self):
        cli = _bang_cli(plugins={"airflow": _airflow_manifest()})
        texts = [c.text for c in _complete(BangCompleter(cli), "!airflow dags trigger --")]
        assert texts == ["--conf="]

    def test_plugin_top_level_lists_groups(self):
        cli = _bang_cli(plugins={"airflow": _airflow_manifest()})
        texts = [c.text for c in _complete(BangCompleter(cli), "!airflow ")]
        assert texts == ["dags ", "version "]

    def test_silent_outside_chat_mode(self):
        cli = _bang_cli(tools={"list_tables": _fake_tool("list_tables")}, input_mode=InputMode.BASH)
        assert _complete(BangCompleter(cli), "!li") == []

    def test_silent_without_bang_prefix(self):
        cli = _bang_cli(tools={"list_tables": _fake_tool("list_tables")})
        assert _complete(BangCompleter(cli), "list") == []


def test_qualified_metric_round_trip_keeps_leaf_dots(real_agent_config, monkeypatch):
    from datus.storage.metric.store import MetricRAG

    rows = [{"subject_path": ["Sales", "Revenue"], "name": "orders.revenue", "description": "Total"}]
    monkeypatch.setattr(MetricRAG, "search_all_metrics", lambda self: rows)
    completer = AtReferenceCompleter(real_agent_config)
    metrics = completer.metric_completer
    (key,) = metrics.fuzzy_match("revenue")
    assert key == "Sales/Revenue/orders.revenue"
    reference = "@Metrics " + metrics.format_path_for_completion(key)
    assert reference == '@Metrics Sales.Revenue."orders.revenue"'
    assert [c.text for c in metrics.get_completions(Document("revenue"), None)] == [reference.removeprefix("@Metrics ")]
    assert [c.text for c in metrics.get_completions(Document('Sales.Revenue."orders.re'), None)] == ['"orders.revenue"']
    _, matched, _, _ = completer.parse_at_context(reference)
    assert [m.name for m in matched] == ["orders.revenue"]
    (repeat,) = completer.get_completions(Document(reference), None)
    assert reference[: repeat.start_position] + repeat.text == reference


@pytest.mark.parametrize(
    "typed, expected",
    [
        ("Sales.Revenue.orders.re", '"orders.revenue"'),
        ("Sales.Revenue.orders.", '"orders.revenue"'),
        ("orders.re", 'Sales.Revenue."orders.revenue"'),
        ('Sales.Revenue."orders.re', '"orders.revenue"'),
    ],
)
def test_qualified_metric_completion_replaces_entire_leaf(real_agent_config, typed, expected):
    completer = AtReferenceCompleter(real_agent_config)
    completer.metric_completer._apply_snapshot(
        {"Sales": {"Revenue": {"orders.revenue": "Total", "orders_count": "Count"}}},
        {"Sales/Revenue/orders.revenue": {}, "Sales/Revenue/orders_count": {}},
        max_level=3,
    )
    text = f"Show @Metrics {typed}"
    (completion,) = completer.get_completions(Document(text), None)
    assert completion.text == expected
    assert text[: completion.start_position] + completion.text == 'Show @Metrics Sales.Revenue."orders.revenue"'


def test_qualified_metric_without_subject_replaces_unquoted_suffix(real_agent_config):
    completer = AtReferenceCompleter(real_agent_config)
    completer.metric_completer._apply_snapshot({"orders.revenue": "Total"}, {"orders.revenue": {}}, max_level=1)
    text = "@Metrics orders.re"
    (completion,) = completer.get_completions(Document(text), None)
    assert completion.text == '"orders.revenue"'
    assert text[: completion.start_position] + completion.text == '@Metrics "orders.revenue"'


@pytest.mark.parametrize("parent", ["Finance", ""])
def test_empty_quoted_metric_leaf_is_replaced(real_agent_config, parent):
    completer = AtReferenceCompleter(real_agent_config)
    leaves = {"revenue": "Total"}
    prefix = f"{parent}." if parent else ""
    completer.metric_completer._apply_snapshot({parent: leaves} if parent else leaves, {}, max_level=2 if parent else 1)
    text = f'@Metrics {prefix}""'
    (completion,) = completer.get_completions(Document(text), None)
    assert completion.start_position == -2
    assert text[: completion.start_position] + completion.text == f'@Metrics {prefix}"revenue"'


@pytest.mark.parametrize("suffix", list(".,;:!?)]}"))
def test_metric_quoted_terminal_punctuation_round_trip(real_agent_config, monkeypatch, suffix):
    from datus.storage.metric.store import MetricRAG

    name = f"revenue{suffix}"
    rows = [{"subject_path": ["Finance"], "name": leaf, "description": "Total"} for leaf in ("revenue", name)]
    monkeypatch.setattr(MetricRAG, "search_all_metrics", lambda self: rows)
    completer = AtReferenceCompleter(real_agent_config)
    reference = "@Metrics " + completer.metric_completer.format_path_for_completion(f"Finance/{name}")
    _, matched, _, _ = completer.parse_at_context(reference)
    assert [metric.name for metric in matched] == [name]
    _, plain, _, _ = completer.parse_at_context(f"Check @Metrics Finance.{name}")
    assert [metric.name for metric in plain] == ["revenue"]


@pytest.mark.parametrize("root_first", [True, False])
def test_root_metric_and_same_named_subject_coexist(real_agent_config, monkeypatch, root_first):
    from datus.storage.metric.store import MetricRAG

    root = {"subject_path": [], "name": "Finance", "description": "Root metric"}
    child = {"subject_path": ["Finance"], "name": "revenue", "description": "Total"}
    rows = [root, child] if root_first else [child, root]
    monkeypatch.setattr(MetricRAG, "search_all_metrics", lambda self: rows)
    completer = AtReferenceCompleter(real_agent_config)
    metrics = completer.metric_completer
    metrics._ensure_loaded()
    assert metrics.last_error is None
    assert set(metrics.flatten_data) == {"Finance", "Finance/revenue"}
    (completion,) = completer.get_completions(Document("@Metrics Finance."), None)
    assert completion.text == '"revenue"'
    _, matched, _, _ = completer.parse_at_context("@Metrics Finance")
    assert [(metric.name, metric.subject_path) for metric in matched] == [("Finance", [])]
