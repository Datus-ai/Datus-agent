# Databricks SQL datasource

Connect Datus to a Databricks SQL warehouse. The identity needs permission to use the warehouse and read the target tables.

## Install

Use Python 3.12. On Python 3.13 and later, adapter 0.1.0 and the Agent require incompatible SQLAlchemy versions.

Run the command in the Python environment that runs Datus. If you used the official Datus installer, replace `pip` with `datus-pip` to install into its managed environment.

```bash
pip install datus-databricks==0.1.0
```

## Connection profile

Copy the workspace hostname and warehouse ID from the warehouse connection details. Set the environment variables, then add this service principal profile to `conf/agent.yml`.

```yaml
agent:
  services:
    datasources:
      analytics:
        type: databricks
        host: ${DATABRICKS_HOST}
        warehouse_id: ${DATABRICKS_WAREHOUSE_ID}
        catalog: main
        schema: analytics
        auth_mode: oauth_m2m
        client_id: ${DATABRICKS_CLIENT_ID}
        client_secret: ${DATABRICKS_CLIENT_SECRET}
```

## Parameters

| Key | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `host` | string | yes | — | Workspace hostname from the warehouse connection details. |
| `warehouse_id` / `http_path` | string | one of the two | — | Warehouse ID or HTTP path. If you supply both, the path must match `/sql/1.0/warehouses/<warehouse_id>`. |
| `catalog` / `schema` | string | no | session defaults | Initial catalog and schema. Either can be set independently. |
| `auth_mode` | string | no | `oauth_profile` | Selects the credentials used to connect. |
| `profile` | string | `oauth_profile` | — | Name of a Databricks CLI profile available to the OS user running Datus. |
| `client_id` / `client_secret` | string | `oauth_m2m` | — | Application ID and secret of the service principal. |
| `access_token` | string | `access_token` | — | Personal access token. |
| `timeout_seconds` | integer | no | `30` in Agent | Positive socket timeout in seconds. Using the Python adapter directly defaults to `120`. |

## Namespaces and authentication

Unity Catalog addresses tables as `catalog.schema.table`. Set `schema` for the namespace below the catalog and omit `database`.

Supply credentials for one `auth_mode` per datasource. The example uses a service principal. For interactive login, run `databricks auth login --host https://<workspace-host> --profile dev` as the OS user running Datus, then replace the example's authentication fields with `auth_mode: oauth_profile` and `profile: dev`. For a personal access token, replace them with `auth_mode: access_token` and `access_token: ${DATABRICKS_TOKEN}`.

## Verify the connection

```bash
datus --config conf/agent.yml --datasource analytics
```

Run `/tables` to list visible tables and verify metadata access. This also works with `DATUS_TUI=0`. To check the current namespace with SQL, run the launch command above with `DATUS_TUI=1` in an interactive terminal. Press `Tab` on an empty chat input line, then run `SELECT current_catalog(), current_schema()` at the `sql>` prompt.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Profile validation reports `Unexpected database field` | Move the namespace below the catalog to `schema` and remove `database`. |
| CLI profile is missing or login has expired | Run `databricks auth profiles` as the OS user running Datus, check the workspace and profile name, and sign in again if needed. |
| The CLI connection test times out while the warehouse is starting | Start the warehouse in the workspace, wait until it is running, then reconnect. The CLI clears the connection if its 30-second startup test expires. The adapter has a separate socket timeout set by `timeout_seconds`. |

## Reference

- [Databricks adapter configuration and CLI login](https://github.com/Datus-ai/datus-db-adapters/blob/9457ba4103ab2f8b298f09c2c0d0153f99a981ab/datus-databricks/README.md)
