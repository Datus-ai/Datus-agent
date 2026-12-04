# Microsoft SQL Server datasource

Use `type: mssql` for a TCP connection with SQL Server authentication.

## Install

Install Microsoft ODBC Driver 18 for SQL Server on the host running Datus.

Run the command in the Python environment that runs Datus. If you used the official Datus installer, replace `pip` with `datus-pip` to install into its managed environment.

```bash
pip install datus-mssql==0.1.0
```

## Connection profile

Set the environment variables for the server and SQL login, then enter the target database and schema in `conf/agent.yml`.

```yaml
agent:
  services:
    datasources:
      sales:
        type: mssql
        host: ${MSSQL_HOST}
        port: 1433
        username: ${MSSQL_USER}
        password: ${MSSQL_PASSWORD}
        database: Sales
        schema: dbo
```

## Parameters

| Key | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `host` | string | yes | — | SQL Server TCP hostname or address. |
| `port` | integer | no | `1433` | TCP port from 1 to 65535. |
| `username` / `password` | string | yes | — | SQL login name and password. |
| `database` | string | no | `master` | Database to open on login. |
| `schema` | string | no | `dbo` | Initial schema used by the adapter for metadata operations. |
| `trust_server_certificate` | boolean | no | `false` | Set to `true` to skip server certificate validation on an encrypted connection. |
| `hostname_in_certificate` | string | no | driver default | Expected hostname on the server certificate when using a connection alias. |
| `timeout_seconds` | integer | no | `30` | Login timeout in seconds. Also supplies the default statement timeout. |
| `query_timeout_seconds` | integer | no | `timeout_seconds` | Positive statement timeout in seconds. |

## Namespaces and TLS

Qualify table names in SQL, for example `sales.Orders`. SQL Server resolves unqualified names using the database user's default schema.

Connections use encryption and validate the server certificate by default. The client must trust the issuing CA. If you connect through an alias, set `hostname_in_certificate` to the hostname on the certificate.

## Verify the connection

```bash
datus --config conf/agent.yml --datasource sales
```

Run `/tables` to verify metadata access, including with `DATUS_TUI=0`. The list can include tables from multiple schemas.

In the interactive TUI, press `Tab` on an empty chat input line. At the `sql>` prompt, run `SELECT DB_NAME() AS database_name` to confirm the database. To check read access, run `SELECT TOP (1) * FROM sales.Orders`, substituting a known table in the target schema.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| ODBC reports that the driver is missing | Check that `ODBC Driver 18 for SQL Server` is installed and registered on the host running Datus. |
| Certificate validation fails | Check the client's trust for the issuing CA and the hostname on the certificate. |
| Login succeeds but SQL reports an invalid object name | Check `DB_NAME()` and qualify the target table with its schema. |

## Reference

- [Microsoft ODBC Driver downloads](https://learn.microsoft.com/en-us/sql/connect/odbc/download-odbc-driver-for-sql-server)
- [SQL Server adapter guide](https://github.com/Datus-ai/datus-db-adapters/blob/9457ba4103ab2f8b298f09c2c0d0153f99a981ab/datus-mssql/README.md)
