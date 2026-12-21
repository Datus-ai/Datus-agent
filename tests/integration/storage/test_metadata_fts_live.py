"""Bootstrap SQLite metadata on disk and reopen its real Lance full-text index."""

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import yaml

pytestmark = pytest.mark.nightly


def project(root, name, sample):
    workspace = root / name
    workspace.mkdir()
    source = workspace / "warehouse.sqlite"
    with sqlite3.connect(source) as db:
        db.execute("create table shipment (tracking_id integer primary key, destination text)")
        db.execute("insert into shipment values(1, ?)", (sample,))
    config = workspace / "agent.yml"
    config.write_text(
        yaml.safe_dump(
            {
                "agent": {
                    "home": str(root / "shared-home"),
                    "project_root": str(workspace),
                    "project_name": name,
                    "kb": {"search": {"mode": "fts"}},
                    "services": {"datasources": {"sales": {"type": "sqlite", "uri": str(source)}}},
                }
            }
        )
    )
    return config


def invoke(config, *args):
    return subprocess.run(
        [sys.executable, "-m", *args],
        cwd=config.parent,
        env={
            "HOME": str(config.parent),
            "PATH": os.environ["PATH"],
            "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
            "PYTHON_DOTENV_DISABLED": "1",
            "HF_HUB_OFFLINE": "1",
            "PYTHONFAULTHANDLER": "1",
            "COLUMNS": "240",
        },
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=45,
    )


def bootstrap(config, strategy):
    return invoke(
        config,
        "datus.main",
        "bootstrap-kb",
        "--config",
        str(config),
        "--datasource",
        "sales",
        "--components",
        "metadata",
        "--kb_update_strategy",
        strategy,
        "--pool_size",
        "1",
    )


def search(config, query):
    with TemporaryDirectory(dir=config.parent) as directory:
        output = Path(directory) / "search.json"
        result = invoke(config, "tests.integration.storage.test_metadata_fts_live", str(config), query, str(output))
        assert result.returncode == 0, (
            f"Search worker exited {result.returncode} (result written: {output.is_file()}).\n{result.stdout}"
        )
        return json.loads(output.read_text())


def build(config):
    result = bootstrap(config, "overwrite")
    assert result.returncode == 0, result.stdout
    assert "search_mode=fts" in result.stdout
    assert "schema_size=1" in result.stdout and "value_size=1" in result.stdout


def test_bootstrap_search_incremental_and_project_isolation(tmp_path):
    first = project(tmp_path, "logistics_a", "Zirconium")
    second = project(tmp_path, "logistics_b", "Palladium")
    for config in (first, second):
        build(config)
        check = bootstrap(config, "check")
        assert check.returncode == 0, check.stdout
        assert "search_mode=fts" in check.stdout and "schema_size=1" in check.stdout

    for config, marker, other in [(first, "Zirconium", "Palladium"), (second, "Palladium", "Zirconium")]:
        result = search(config, marker)
        assert result["success"] == 1, result
        rows = result["result"]["metadata"]
        assert len(rows) == 1 and rows[0]["table_name"].split(".")[-1] == "shipment", rows
        assert marker in json.dumps(rows[0]["sample_rows"])
        assert other not in json.dumps(rows)

    with sqlite3.connect(first.parent / "warehouse.sqlite") as db:
        db.execute("create table customs (id integer primary key, cargo text)")
        db.execute("insert into customs values(1, 'Aquamarine')")
    updated = bootstrap(first, "incremental")
    assert updated.returncode == 0, updated.stdout
    assert "schema_size=2" in updated.stdout and "value_size=2" in updated.stdout
    assert search(first, "Aquamarine")["result"]["metadata"][0]["table_name"].split(".")[-1] == "customs"
    # The new table lives under A even though both projects use datasource 'sales'.
    assert all(
        row["table_name"].split(".")[-1] != "customs" for row in search(second, "Aquamarine")["result"]["metadata"]
    )


@pytest.mark.parametrize("status", ["missing", "legacy", "version_mismatch"])
def test_unusable_index_requires_overwrite(tmp_path, status):
    import lancedb
    from lancedb.index import FTS

    config = project(tmp_path, "logistics", "Zirconium")
    build(config)
    store = tmp_path / "shared-home/data/logistics/datus_db"
    table = lancedb.connect(store).open_table("kb_retrieval_document")
    if status == "legacy":
        legacy = store / "kb_retrieval_document.lance/_indices/fts"
        legacy.mkdir(parents=True)
        (legacy / "marker").write_text("historical Tantivy index")
    elif status == "missing":
        index = next(idx for idx in table.list_indices() if idx.columns == ["search_text"])
        table.drop_index(index.name)
    else:
        table.create_index("search_text", config=FTS(base_tokenizer="simple"), replace=True)

    failure = f"is {status}"
    broken = search(config, "Zirconium")
    assert broken["success"] == 0 and failure in broken["error"], broken
    for strategy in ("check", "incremental"):
        check = bootstrap(config, strategy)
        assert check.returncode != 0 and failure in check.stdout, check.stdout
    build(config)
    restored = search(config, "Zirconium")
    assert restored["success"] == 1 and "Zirconium" in json.dumps(restored["result"]["metadata"])


def search_in_fresh_project(config_file, query):
    from datus.configuration.agent_config_loader import load_agent_config
    from datus.tools.db_tools.db_manager import DBManager
    from datus.tools.func_tool.database import DBFuncTool

    config = load_agent_config(config=config_file, datasource="sales")
    with (
        closing(DBManager(config.datasource_configs)) as manager,
        closing(DBFuncTool(manager, agent_config=config)) as tool,
    ):
        return tool.search_table(query).model_dump_json()


if __name__ == "__main__":
    from datus.storage.registry import clear_storage_registry

    try:
        payload = search_in_fresh_project(sys.argv[1], sys.argv[2])
    finally:
        # This worker owns its stores. Release cached native handles while Python is still running.
        clear_storage_registry()
    Path(sys.argv[3]).write_text(payload)
    # Only this one-shot reader skips interpreter teardown: native background threads
    # can race Python finalization. Search, cleanup and file close must all succeed first.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
