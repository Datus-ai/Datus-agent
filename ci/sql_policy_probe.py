"""SQL Policy acceptance. Run against the installed Python host and provider."""

import gzip
import hashlib
import json
import os
import platform
import sqlite3
import sys
import tempfile
import urllib.request
from importlib import metadata
from pathlib import Path

PROTOCOL = {"policyApi": 1, "executionHost": 1, "sqlAst": 1, "nativeAbi": 1}


# The Dosi SQLite path uses DuckDB's signed sqlite_scanner extension.
# Pre-stage it over HTTPS so a clean runner never needs HTTP autoinstall.
SCANNERS = {
    "linux_amd64": "ec474084780c5e596c490822c17f2a6bfd42d1b59c6c0d156ff71629efe6e2ba",
    "linux_arm64": "81135f8c3b4064bc5031c3bc08473a7224851461fa9a2b645ea8f851eba4a621",
    "osx_arm64": "03cd8c788036e974c43fe7c8911f26c638a945fac95301394e27dccad3db3d36",
}


def stage_sqlite(home, *, offline=False):
    system = {"Linux": "linux", "Darwin": "osx"}[platform.system()]
    arch = {"x86_64": "amd64", "arm64": "arm64", "aarch64": "arm64"}[platform.machine()]
    target = f"{system}_{arch}"
    digest = SCANNERS[target]
    asset = f"v1.5.4/{target}/sqlite_scanner.duckdb_extension"
    relative = Path(".duckdb/extensions") / asset
    dest = home / relative
    cache = Path.home() / relative
    if offline or cache.is_file():
        data = (dest if offline else cache).read_bytes()
    else:
        url = f"https://extensions.duckdb.org/{asset}.gz"
        request = urllib.request.Request(url, headers={"User-Agent": "DatusPolicyChecks/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, gzip.GzipFile(fileobj=response) as archive:
            data = archive.read(48 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Invalid SQLite scanner for {target}")
    if not offline:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


def check_protocol(protocol):
    if protocol != PROTOCOL or any(type(v) is not int for v in protocol.values()):
        raise ValueError(f"Unsupported SQL Policy protocol: {protocol!r}")


def expression(sql):
    return {"dialects": [{"dialect": "ANSI_SQL", "expression": sql}]}


def verify_queries(engine, runtime):
    query = {"from": "o", "fields": ["id", "phone"], "order_by": [{"key": "id"}]}
    metric = {"metrics": ["revenue"]}
    for tenant, expected, total in (
        (42, [{"id": 1, "phone": "****5678"}, {"id": 3, "phone": None}], 10),
        (99, [], None),
    ):
        policy = runtime.for_execution({"row_filter": {"access_mode": "scoped", "ids": [tenant]}})
        if policy is None:
            raise ValueError("Missing SQL Policy provider")
        args = {"connection": "warehouse", "policy": policy, "policy_required": True}
        rows = engine.select(query, **args)["rows"]
        if rows != expected:
            raise ValueError(f"SQL Policy row isolation or masking failed for tenant {tenant}: {rows!r}")
        if engine.execute(metric, **args)["rows"] != [{"revenue": total}]:
            raise ValueError("SQL Policy aggregate isolation failed")
    try:
        engine.execute(metric, connection="warehouse", policy_required=True)
    except ValueError as error:
        if "policy" not in str(error).lower():
            raise
    else:
        raise ValueError("Required policy was bypassed without a provider")


def probe():
    import dosi_engine
    from datus_sql_policies import _native
    from datus_sql_policies.runtime import create_runtime

    # Native CLI ABI is checked by the publisher. Python uses the provider API.
    check_protocol(
        {
            **PROTOCOL,
            "policyApi": dosi_engine.POLICY_API_VERSION,
            "executionHost": dosi_engine.POLICY_EXECUTION_HOST_VERSION,
            "sqlAst": dosi_engine.SQL_AST_SCHEMA_VERSION,
        }
    )
    check_protocol({**PROTOCOL, "policyApi": _native.POLICY_API_VERSION})
    fields = [{"name": name, "expression": expression(name)} for name in ("id", "phone", "amount", "tenant_id")]
    model = {
        "version": "0.2.0.dev0",
        "name": "policy_acceptance",
        "datasets": [{"name": "o", "source": "orders", "fields": fields}],
        "metrics": [{"name": "revenue", "expression": expression("SUM(o.amount)")}],
    }
    profile = {
        "policies": [
            {
                "id": "tenant",
                "name": "tenant",
                "type": "row_filter",
                "applies_to": {"tables": ["*"]},
                "condition": {"column": "tenant_id", "operator": "in", "value_from": "policy_context.row_filter.ids"},
            }
        ],
        "column_masking": [{"column": "*.phone", "mask": "redact", "n": 4}],
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "probe.sqlite"
        db = sqlite3.connect(path)
        try:
            db.execute("CREATE TABLE orders(id INTEGER, tenant_id INTEGER, phone TEXT, amount INTEGER)")
            db.executemany(
                "INSERT INTO orders VALUES (?,?,?,?)",
                [(1, 42, "12345678", 7), (2, 77, "87654321", 5), (3, 42, "abcde\x00tail", 3)],
            )
            db.commit()
        finally:
            db.close()
        engine = dosi_engine.Engine(
            model_text=json.dumps(model), connections={"warehouse": {"type": "sqlite", "uri": str(path)}}
        )
        verify_queries(engine, create_runtime(profile))
    return {
        "status": "passed",
        "protocol": PROTOCOL,
        "dosi": metadata.version("dosi-engine"),
        "policy": metadata.version("datus-sql-policies"),
    }


if __name__ == "__main__":
    if "--offline" in sys.argv:
        stage_sqlite(Path.home(), offline=True)
        print(json.dumps(probe()))
    else:
        with tempfile.TemporaryDirectory() as home:
            stage_sqlite(Path(home))
            os.environ["HOME"] = home
            print(json.dumps(probe()))
