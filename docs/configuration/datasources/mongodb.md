# MongoDB datasource

Datus can discover collections and read documents in one MongoDB database. For SQL queries, it translates a read-only, single-collection `SELECT` into a MongoDB aggregation pipeline.

## Install

The `sql` extra includes dependencies for Arrow and pandas results.

Run the command in the Python environment that runs Datus. If you used the official Datus installer, replace `pip` with `datus-pip` to install into its managed environment.

```bash
pip install 'datus-mongodb[sql]==0.1.0'
```

## Connection profile

Set `MONGODB_URI` to a connection string for a user with the `read` role on the target database. Add the following profile to `conf/agent.yml`.

```yaml
agent:
  services:
    datasources:
      sales:
        type: mongodb
        uri: ${MONGODB_URI}
        database: sales
        schema_file: /absolute/path/to/sales-schema.json
```

## Parameters

| Key | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `uri` | string | yes | — | A `mongodb://` or `mongodb+srv://` connection string. |
| `database` | string | yes | — | Database to read and top-level key in the schema file. |
| `schema_file` | path | for SQL | — | Local UTF-8 JSON file describing BSON types by database and collection. |
| `timeout_seconds` | integer | no | `30` | Time limit in seconds for server selection and for each MongoDB operation, including executing a query and reading its results. |
| `read_only` | boolean | no | `true` | Only `true` is accepted. |

## Collections and BSON schemas

Collection discovery and native document reads need only `uri` and `database`. SQL translation uses BSON types from `schema_file` to turn a single-collection `SELECT` into an aggregation pipeline.

The example assumes `sales.orders` has an ObjectId `_id` and a 32-bit integer `order_no`. Declare each field you want to query with its actual BSON type. `SELECT DISTINCT *` expands to the fields declared in `properties`. Save the schema as `sales-schema.json` and set `schema_file` to its absolute path.

```json
{
  "sales": {
    "orders": {
      "bsonType": "object",
      "properties": {
        "_id": {"bsonType": "objectId"},
        "order_no": {"bsonType": "int"}
      },
      "required": ["_id", "order_no"],
      "additionalProperties": false
    }
  }
}
```

## Verify the connection

```bash
datus --config conf/agent.yml --datasource sales
```

Run `/tables` to list visible collections and verify metadata access. This also works with `DATUS_TUI=0`. In the interactive TUI, press `Tab` on an empty chat input line and run the following query at the `sql>` prompt.

```sql
SELECT order_no FROM orders ORDER BY order_no LIMIT 5
```

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Collections are listed, but SQL reports a missing or unreadable `schema_file` | Set `schema_file` to a UTF-8 JSON file readable by the Datus process. |
| Translation fails or a result value conflicts with the schema | Check database, collection and field names in the JSON, and compare its BSON types with the stored values. |
| A statement with a join or subquery is rejected | Query one collection directly in a single `SELECT`. |

## Reference

- [MongoDB connection string formats](https://www.mongodb.com/docs/manual/reference/connection-string/)
- [MongoDB adapter guide](https://github.com/Datus-ai/datus-db-adapters/blob/9457ba4103ab2f8b298f09c2c0d0153f99a981ab/datus-mongodb/README.md)
