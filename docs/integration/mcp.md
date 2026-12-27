# Datus MCP Server

Expose Datus's database and context search tools via the **Model Context Protocol (MCP)**, enabling integration with
Claude Desktop, Claude Code, and other MCP-compatible clients.

**Server Modes:**

- **Static Mode**: Single datasource, suitable for Claude Desktop, CLI tools, or single-tenant HTTP/SSE server
- **Dynamic Mode**: Multi-datasource HTTP/SSE server, supports all datasources via URL path

**Supported Transport Modes:**

- `http`: Streamable HTTP (bidirectional, default)
- `sse`: Server-Sent Events over HTTP (for web clients)
- `stdio`: Standard input/output (for Claude Desktop and CLI tools)

## Quick Start

- Install Datus:

```bash
pip install datus-agent
```

By default, standalone HTTP and SSE servers bind to loopback and require a bearer token on every request, including SSE messages and health checks. Set `DATUS_MCP_TOKEN` for the server (for example, `export DATUS_MCP_TOKEN="$(openssl rand -hex 32)"`) and configure the client to send `Authorization: Bearer <token>`.

For local development, run `datus-mcp --dynamic --local-dev`. If `DATUS_MCP_TOKEN` is unset, requests can omit `Authorization`. This mode only binds to `127.0.0.1` or `::1`, enforces a loopback Host allowlist and a same-origin check when Origin is present, and must not be exposed through a proxy or tunnel. These additional checks are specific to `--local-dev`. If a token is set, it is still required.

For deployments, use HTTPS and read-only database credentials. The network MCP SQL policy is an application-level check, not a replacement for database permissions; development does not require a separate read-only account. Local stdio follows the configured database policy. ASGI app factories do not add authentication: the embedding host must protect all routes, including the SSE message endpoint, before exposing them.

- Start the MCP server:

```bash
# Static Mode: Single datasource
uvx --from datus-agent datus-mcp --datasource <your datasource>
uvx --from datus-agent datus-mcp --datasource <your datasource> --transport http --host 127.0.0.1 --port 8000
# Dynamic Mode: Multi-datasource HTTP/SSE server
uvx --from datus-agent datus-mcp --dynamic --transport http --host 127.0.0.1 --port 8000
uvx --from datus-agent datus-mcp --dynamic --transport sse --host 127.0.0.1 --port 8000

# Or run directly
datus-mcp --datasource <your datasource>
# Dynamic Mode: Multi-datasource HTTP/SSE server
datus-mcp --dynamic --transport http --host 127.0.0.1 --port 8000
datus-mcp --dynamic --transport sse --host 127.0.0.1 --port 8000
```

## Blocking tools and capacity

Both server modes execute synchronous tools, plugin argument transformers and
result formatting in a dedicated worker pool. Request ContextVars propagate to
workers; asynchronous tools are awaited on the request's event loop.

Configure the pool in `agent.yml` (shared across tools and datasources within
one server):

```yaml
agent:
  mcp_tool_execution:
    max_workers: 8
    max_queue_size: 16
```

These are the defaults. `max_workers` must be positive and `max_queue_size`
nonnegative. Calls beyond the running-plus-queued limit fail immediately with
an MCP tool error; clients can retry later. This pool is separate from asyncio's
default executor, keeping unrelated HTTP work responsive when tools stall.

Integer strings are accepted for both capacity settings. Unknown keys, boolean
values and fractional values produce configuration errors. Non-mapping
`mcp_tool_execution` values fall back to the defaults.
Warm datasource contexts use a non-blocking cache fast path, so lookups do not
occupy tool workers when the cache lock is available. Cache hits also bypass
datasource initialization locks.

Cancelling a request does **not** terminate a blocking database driver call or
release its capacity: submitted work retains its slot until it actually finishes.
Configure connection and socket/read timeouts in the datasource adapter as well;
an HTTP or asyncio timeout alone cannot stop a stalled StarRocks/PyMySQL read.
Check that the adapter passes timeouts to the driver: a setting named
`timeout_seconds` may only cover pool checkout, not socket reads. Adapter-level
timeout changes belong in the separately versioned database adapter package.
Shutdown stops accepting work without waiting on the event loop for stuck reads.

Dynamic contexts remain pinned while HTTP/SSE requests or queued/running tools
use them. LRU eviction retires a context; connector cleanup runs in the background
only after the last user finishes, including workers whose callers cancelled.
Shutdown retires the cache without waiting for datasource initialization. Any
context created after shutdown is cleaned up rather than cached again.

Static servers also retain connectors until every submitted tool call finishes,
even if its request was cancelled. `close()` retires the tools and schedules
connector cleanup in the background; it does not synchronously close active connections.

Embedding backends using the original asynchronous `get_or_create_context()` /
synchronous `close_all()` manager interface remain supported. The injected
manager keeps its identity and configuration ownership. A compatibility layer
serializes lookups only for the same datasource/subagent key; other keys keep
working while initialization or policy I/O stalls. Previously returned contexts
are pinned before policy refresh, so concurrent eviction cannot close their
connectors. Returned contexts retain a request pin, and their `close()` calls on
eviction defer cleanup until the last user finishes. The manager must start with
an empty cache, route lookups through this server, and publish new cache entries
after initialization/policy I/O, without yielding between publication and return.
Pending lookups finish before `close_all()` runs in the cleanup worker.
Such managers use the default bounded tool capacity; their async lookup method
must keep its own blocking initialization off the event loop.

Deploying this fix to an embedding backend requires updating its Datus-agent
dependency/submodule and rebuilding the backend image.

## Client Integration

### Claude Code

Start the Datus MCP server, then add it to Claude Code:

```bash
# Start server (SSE mode)
datus-mcp --dynamic --transport sse --port 8000

# Add to Claude Code
claude mcp add --scope project --transport sse datus "http://127.0.0.1:8000/sse/<your datasource>" --header 'Authorization: Bearer ${DATUS_MCP_TOKEN}'
```

### Claude Desktop

Claude Desktop requires [mcp-remote](https://www.npmjs.com/package/mcp-remote) to connect to a remote MCP server.

Launch Claude Desktop with `DATUS_MCP_AUTH_HEADER` set in its environment to the full header value, including the `Bearer ` prefix. In a shell that already has the token, use `export DATUS_MCP_AUTH_HEADER="Bearer ${DATUS_MCP_TOKEN}"` (PowerShell: `$env:DATUS_MCP_AUTH_HEADER = "Bearer $env:DATUS_MCP_TOKEN"`). The space-free argument below lets `mcp-remote` expand the variable after `npx` starts, including on Windows.

Start the Datus MCP server, then configure Claude Desktop using the following script:

```bash
# npx may not be found directly by Claude Desktop, so we resolve the full paths
NODE_BIN_DIR=$(dirname $(which node))
NPX_PATH=$(which npx)

cat > ~/Library/Application\ Support/Claude/claude_desktop_config.json << EOF
{
  "mcpServers": {
    "datus-agent": {
      "command": "$NPX_PATH",
      "args": [
        "mcp-remote@latest",
        "http://127.0.0.1:8000/sse/<your datasource>",
        "--transport",
        "sse-only",
        "--header",
        "Authorization:\${DATUS_MCP_AUTH_HEADER}"
      ],
      "env": {
        "PATH": "$NODE_BIN_DIR:/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin"
      }
    }
  }
}
EOF
```

Or manually add the following to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "datus-agent": {
      "command": "npx",
      "args": [
        "mcp-remote@latest",
        "http://127.0.0.1:8000/sse/<your datasource>",
        "--transport",
        "sse-only",
        "--header",
        "Authorization:${DATUS_MCP_AUTH_HEADER}"
      ]
    }
  }
}
```

!!! tip
    Claude Desktop also supports stdio transport directly. See the [Other MCP Clients](#other-mcp-clients) section for stdio configuration.

### Other MCP Clients

For MCP clients that support stdio transport:

- **Using uvx:**

```json
{
  "mcpServers": {
    "datus": {
      "command": "uvx",
      "args": [
        "--from",
        "datus-agent",
        "datus-mcp",
        "--datasource",
        "<your datasource>",
        "--transport",
        "stdio"
      ]
    }
  }
}
```

- **Using python directly:**

```json
{
  "mcpServers": {
    "datus": {
      "command": "python",
      "args": [
        "-m",
        "datus.mcp_server",
        "--datasource",
        "<your datasource>",
        "--transport",
        "stdio"
      ]
    }
  }
}
```

The HTTP/SSE examples below use Datus client syntax. Other clients expand environment variables according to their own configuration format. In Cursor, use `Bearer ${env:DATUS_MCP_TOKEN}` in the Authorization header. [Cursor MCP configuration](https://cursor.com/docs/context/mcp#config-interpolation)

- **SSE:**
```json
{
  "mcpServers": {
    "DatusServer": {
      "url": "http://127.0.0.1:8000/sse/<your datasource>",
      "type": "sse",
      "headers": {"Authorization": "Bearer ${DATUS_MCP_TOKEN}"}
    }
  }
}
```

- **Streamable HTTP:**
```json
{
  "mcpServers": {
    "DatusServer": {
      "url": "http://127.0.0.1:8000/mcp/<your datasource>",
      "type": "http",
      "headers": {"Authorization": "Bearer ${DATUS_MCP_TOKEN}"}
    }
  }
}
```

## HTTP Server Mode

**Static Mode (Single Datasource):**

```bash
# Streamable HTTP (default, bidirectional)
datus-mcp --datasource <your datasource> --transport http --host 127.0.0.1 --port 8000

# SSE mode (for web clients)
datus-mcp --datasource <your datasource> --transport sse --port 8000
```

Connect to:

- Streamable HTTP: `http://localhost:8000/mcp`
- SSE: `http://localhost:8000/sse`

**Dynamic Mode (Multi-Datasource):**

Run a single server that supports all configured datasources via URL path:

```bash
# Start dynamic server with sse mode
datus-mcp --dynamic --host 127.0.0.1 --port 8000 --transport sse

# Start dynamic server with streamable HTTP mode
datus-mcp --dynamic --host 127.0.0.1 --port 8000 --transport http
```

Connect to specific datasource:

- HTTP: `http://localhost:8000/mcp/{datasource}`
- SSE: `http://localhost:8000/sse/{datasource}`
- With subagent: `http://localhost:8000/mcp/{datasource}?subagent={subagent_name}`

Example:

- Streamable HTTP, datasource `bird_sqlite`: `http://localhost:8000/mcp/bird_sqlite`
- SSE, datasource `bird_sqlite`: `http://localhost:8000/sse/bird_sqlite`
- Streamable HTTP, datasource `superset`, subagent `sales_dashboard`: `http://localhost:8000/mcp/superset?subagent=sales_dashboard`

Info endpoints:

- `http://localhost:8000/` - Server info and available datasources
- `http://localhost:8000/health` - Health check

## Available Tools

The MCP server registers these tools. Availability depends on the datasource and configured capabilities; use `tools/list` for the active connection.

| Category | Tools |
| --- | --- |
| **Database** | `check_datasource_quality`, `describe_table`, `execute_sql`, `get_migration_capabilities`, `import_database_file`, `list_databases`, `list_schemas`, `list_tables`, `load_file_as_table`, `plan_datasource`, `search_table`, `suggest_table_layout`, `validate_ddl` |
| **Context Search** | `get_reference_sql`, `list_subject_tree`, `search_metrics`, `search_reference_sql`, `search_semantic_objects` |
| **Semantic** | `attribute_dimensions`, `attribute_metrics`, `get_dataset`, `get_metric`, `list_datasets`, `list_metrics`, `list_models`, `query_metrics`, `validate` |
| **Reference Templates** | `execute_reference_template`, `get_reference_template`, `render_reference_template`, `search_reference_template` |
| **Date Parsing** | `parse_temporal_expressions` |
| **Platform Docs** | `get_document`, `list_document_nav`, `search_document` |
| **Filesystem** | `glob`, `grep`, `read_file`, `read_image` |

The semantic tools answer from metrics: a query can calculate with them, but not aggregate a field of a dataset directly. `select_records` and `compile_select` read other data: a static server offers them only for a subagent whose `tools` name them and that is not limited to some metrics.

## Command Line Options

```bash
datus-mcp --help

Mode Selection (mutually exclusive, one required):
  --dynamic            Run in dynamic mode: support all datasources via /mcp/{datasource} URL
  --datasource, -n      Run in static mode with specified datasource

Static Mode Options:
  --sub-agent, -s      Sub-agent name for scoped context
  --config, -c         Path to agent configuration file
  --transport, -t      Transport type: http (default), sse, stdio

Dynamic Mode Options:
  --transport, -t      Transport type: http (default), sse:
                       http: via /mcp/{datasource} URL
                       sse: via /sse/{datasource} URL

Common Options:
  --config, -c         Path to agent configuration file
  --host               Host to bind for HTTP transports (default: 127.0.0.1)
  --port, -p           Port to bind for HTTP transports (default: 8000)
  --debug              Enable debug logging
  --local-dev          Allow tokenless HTTP/SSE on loopback only
```
