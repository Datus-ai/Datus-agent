# Release notes

## 0.4

### 0.4.7

**New Features**

- **Databricks SQL, SQL Server, and MongoDB Datasources** - Databricks supports SQL Warehouses and Unity Catalog. SQL Server connects through ODBC Driver 18. MongoDB supports collection discovery and read-only SQL queries against a single collection. All three adapters are available on PyPI as version 0.1.0 ([datus-databricks](https://pypi.org/project/datus-databricks/0.1.0/), [datus-mssql](https://pypi.org/project/datus-mssql/0.1.0/), [datus-mongodb](https://pypi.org/project/datus-mongodb/0.1.0/)). ([Databricks PR](https://github.com/Datus-ai/datus-db-adapters/pull/210), [SQL Server PR](https://github.com/Datus-ai/datus-db-adapters/pull/211), [MongoDB PR](https://github.com/Datus-ai/datus-db-adapters/pull/204), [Docs PR](https://github.com/Datus-ai/Datus-agent/pull/1733)) See the [Databricks](https://docs.datus.ai/dev/configuration/datasources/databricks/), [SQL Server](https://docs.datus.ai/dev/configuration/datasources/mssql/), and [MongoDB](https://docs.datus.ai/dev/configuration/datasources/mongodb/) guides.

**Enhancements**

- **Semantic Modeling Upgrades to Ossie 0.3 and Dosi 0.2.3** - New models use portable `expression.sql` by default. Existing 0.2 models remain readable and can migrate on save. Dosi generates expressions for supported `filter` and `compose` derived metrics that can be flattened, reducing mismatches between manually written formulas and expressions. ([#1666](https://github.com/Datus-ai/Datus-agent/pull/1666), [#1765](https://github.com/Datus-ai/Datus-agent/pull/1765)) See [Semantic Modeling](https://docs.datus.ai/dev/subagent/semantic_modeling/).
- **Conversational Follow-ups and Per-Model Delivery in Semantic Modeling** - Ask about metric definitions or discuss a proposal in the same session. When changes are made, the Agent submits the validated draft through a dedicated tool. The diff for each turn shows only the model files changed in that turn. ([#1724](https://github.com/Datus-ai/Datus-agent/pull/1724), [#1732](https://github.com/Datus-ai/Datus-agent/pull/1732), [#1763](https://github.com/Datus-ai/Datus-agent/pull/1763))
- **SQL Dialects and Access Policies Follow the Selected Datasource** - The Agent selects the corresponding SQL dialect skill when the datasource changes. SQL and semantic queries use the policy for the active connection, and dedicated tools make it easier to inspect table schemas and browse the catalog. Explorer reads, renames, and deletes subject tree entries in their owning datasource, protecting entries with the same path in other datasources. ([#1713](https://github.com/Datus-ai/Datus-agent/pull/1713), [#1720](https://github.com/Datus-ai/Datus-agent/pull/1720), [#1717](https://github.com/Datus-ai/Datus-agent/pull/1717), [#1725](https://github.com/Datus-ai/Datus-agent/pull/1725), [#1776](https://github.com/Datus-ai/Datus-agent/pull/1776), [#1781](https://github.com/Datus-ai/Datus-agent/pull/1781), [#1783](https://github.com/Datus-ai/Datus-agent/pull/1783))
- **Source Query Timeouts and Atomic DuckDB Writes for Cross-Database Transfers** - `transfer_query_result` supports source query timeouts, enforces source read policies, and reports which stage failed. DuckDB writes run in a native transaction, so a failed transfer rolls back the entire write and prevents the target table from being emptied or partially populated. ([#1767](https://github.com/Datus-ai/Datus-agent/pull/1767), [#1768](https://github.com/Datus-ai/Datus-agent/pull/1768))
- **Lower Startup, Streaming, and Catalog Overhead** - The CLI does less work on cold start. Feishu and WeCom send the first text chunk immediately and batch subsequent updates. The Knowledge Base can use an exact metric search index. With a database selected, StarRocks tries `SHOW FULL TABLES` first as of adapter version 0.1.16. ([CLI #1761](https://github.com/Datus-ai/Datus-agent/pull/1761), [Gateway #1758](https://github.com/Datus-ai/Datus-agent/pull/1758), [Metric Index #1752](https://github.com/Datus-ai/Datus-agent/pull/1752), [StarRocks #231](https://github.com/Datus-ai/datus-db-adapters/pull/231), [PyPI](https://pypi.org/project/datus-starrocks/0.1.16/))

**Bug Fixes**

- **Token Authentication for Standalone API, Web, and Network MCP Services** - Update your configuration when upgrading. `datus-api` and `datus --web` require `DATUS_API_TOKEN`. By default, standalone MCP over HTTP/SSE binds to loopback and requires bearer authentication with `DATUS_MCP_TOKEN`. Requests can omit the token only when `--local-dev` is enabled, the server binds to loopback, and `DATUS_MCP_TOKEN` is unset. SQL over network MCP is read-only. Replace plaintext credentials in existing `.mcp.json` files with environment variable references. ([#1721](https://github.com/Datus-ai/Datus-agent/pull/1721), [#1760](https://github.com/Datus-ai/Datus-agent/pull/1760)) See [API Deployment](https://docs.datus.ai/dev/API/deployment/), [MCP](https://docs.datus.ai/dev/integration/mcp/), and [MCP Extensions](https://docs.datus.ai/dev/cli/mcp_extensions/).
- **Active CLI Subagents Follow Permission Changes Immediately** - Pending permission prompts are reevaluated under the selected profile, so they do not remain stuck after a switch. ([#1772](https://github.com/Datus-ai/Datus-agent/pull/1772))
- **Fix Leaked SQLite Session Connections** - The Agent closes released SQLite connections when subagents finish and when sessions move or are deleted, reducing the number of open file handles and memory usage over time. Report previews also limit memory use under concurrent reads. ([#1769](https://github.com/Datus-ai/Datus-agent/pull/1769))

### 0.4.6

**New Features**

- **Define Subagents in Project Configuration and Plugins** - Combine prompts, tools, skills, and MCP, and discover and run these subagents from the CLI. The new `configurable` type requires explicit scopes for business data and project files. ([#1667](https://github.com/Datus-ai/Datus-agent/pull/1667)) Docs: [Configurable Subagents](https://docs.datus.ai/dev/subagent/configurable_subagent/).
- **Explain Metric Changes by Formula and Dimension** - `attribute_metrics` breaks down the contributions of formula inputs. `attribute_dimensions` groups contributions by dimension and supports multi-level drill-down. This release upgrades the Dosi engine to 0.2.2. ([#1642](https://github.com/Datus-ai/Datus-agent/pull/1642), [#1665](https://github.com/Datus-ai/Datus-agent/pull/1665)) Docs: [AskMetrics](https://docs.datus.ai/dev/subagent/ask_metrics/).
- **Discover Views in the Datasource Catalog** - The catalog distinguishes tables, views, and materialized views supported by the connector. Chat preserves the selected object's fully qualified path and respects the subagent's access scope. If view enumeration fails, the catalog still shows available tables and marks the result as incomplete. StarRocks 0.1.14 distinguishes listing failures from successful empty results. User documentation is missing. ([Agent #1691](https://github.com/Datus-ai/Datus-agent/pull/1691), [DB #201](https://github.com/Datus-ai/datus-db-adapters/pull/201))

**Enhancements**

- **Set a Timeout for a Single `SELECT`** - On supported connectors, the `timeout` argument to `execute_sql` sets the time limit for one read statement, in seconds. Ordinary SQLite and DuckDB reads can also be interrupted when the default tool deadline expires. If that deadline expires while waiting for a connection lock, the tool does not submit the SQL. See the upgrade notes for adapter versions. ([Agent #1690](https://github.com/Datus-ai/Datus-agent/pull/1690), [Agent #1694](https://github.com/Datus-ai/Datus-agent/pull/1694), [DB #200](https://github.com/Datus-ai/datus-db-adapters/pull/200)) Docs: [Query Timeouts](https://docs.datus.ai/dev/tools/query_exports/#wait-longer-for-a-select).
- **Show More Rows in SQL Result Previews** - The `execute_sql` row truncation threshold rises from 20 to 50. Results with more than 50 rows show the first and last 10 rows by default, subject to a compression budget of approximately 2,048 tokens per call. User documentation is missing. ([#1693](https://github.com/Datus-ai/Datus-agent/pull/1693))
- **Limit Each Query Export to 100,000 Rows and 100 MB** - `export_query` stops the entire export if either limit is exceeded. Reduce any existing settings above these limits. ([#1634](https://github.com/Datus-ai/Datus-agent/pull/1634)) Docs: [Query Result Exports](https://docs.datus.ai/dev/tools/query_exports/).
- **Support Larger Persistent Memory Files and Concurrent Writes** - Writes to `MEMORY.md` are serialized per file to prevent concurrent updates from overwriting one another. The Agent warns that memory should be consolidated above 20,000 bytes and rejects writes that would grow the file beyond 25,000 bytes. Hand-edited files above the limit are loaded up to the last complete line that fits. ([#1697](https://github.com/Datus-ai/Datus-agent/pull/1697)) Docs: [Persistent Memory](https://docs.datus.ai/dev/integration/memory/).
- **Continue the Conversation After a Tool Call Is Denied** - A call denied by the user or policy returns an error for that call. Other authorized calls in the batch and subsequent reasoning can continue. `datus --print` also explains permission handling in unattended mode. ([#1669](https://github.com/Datus-ai/Datus-agent/pull/1669), [#1579](https://github.com/Datus-ai/Datus-agent/pull/1579)) Docs: [CLI](https://docs.datus.ai/dev/cli/introduction/).
- **Support Custom OpenAI-Compatible Embedding Services** - Set the vector width explicitly for a custom model and separately control whether to send the `dimensions` parameter to the API. ([#1633](https://github.com/Datus-ai/Datus-agent/pull/1633)) Docs: [Storage Configuration](https://docs.datus.ai/dev/configuration/storage/).

**Bug Fixes**

- **Keep Messages and Subagent Steps Available After Context Compaction** - Sessions created after the upgrade archive compacted history. The history API can restore subagent steps from that archive. The CLI also fixes repeatedly nested action history that slowed down the end of each turn. ([#1681](https://github.com/Datus-ai/Datus-agent/pull/1681), [#1682](https://github.com/Datus-ai/Datus-agent/pull/1682), [#1649](https://github.com/Datus-ai/Datus-agent/pull/1649))
- **Fix Semantic Model Publishing, Review, and Diagnostics** - Concurrent publishing no longer deadlocks the workspace. Reviews preserve existing metrics when proposing new ones. If the model returns a compilation diagnostic as a blocker code, it gets one attempt to fix the model, and the original diagnostic is preserved if that attempt fails. ([#1672](https://github.com/Datus-ai/Datus-agent/pull/1672), [#1668](https://github.com/Datus-ai/Datus-agent/pull/1668), [#1692](https://github.com/Datus-ai/Datus-agent/pull/1692))

**Upgrade Notes**

- **Update Custom Attribution Configuration** - Replace `semantic_tools.attribution_analyze` with `semantic_tools.attribute_metrics` and `semantic_tools.attribute_dimensions`. The legacy tool name and permission rules are mapped during the transition. ([#1642](https://github.com/Datus-ai/Datus-agent/pull/1642)) Docs: [AskMetrics](https://docs.datus.ai/dev/subagent/ask_metrics/).
- **Check Existing Export Settings** - `bulk_query.max_rows` is capped at 100,000 and `bulk_query.max_bytes` at 100,000,000. Reduce any settings above these limits. ([#1634](https://github.com/Datus-ai/Datus-agent/pull/1634)) Docs: [Query Result Exports](https://docs.datus.ai/dev/tools/query_exports/).
- **Use Compatible Agent and Adapter Versions for Per-Query `SELECT` Timeouts** - PyPI provides `datus-db-core` 0.1.12 and `datus-sqlalchemy` 0.1.14. The released adapter versions are MySQL 0.1.12, StarRocks 0.1.14, Doris 0.1.5, PostgreSQL 0.1.13, ClickHouse 0.1.6, Hive 0.1.6, and Spark 0.1.6. The built-in SQLite and DuckDB connectors require `datus-db-core` 0.1.12 or later for an explicit timeout. ([Agent #1690](https://github.com/Datus-ai/Datus-agent/pull/1690), [DB #200](https://github.com/Datus-ai/datus-db-adapters/pull/200)) [datus-db-core on PyPI](https://pypi.org/project/datus-db-core/0.1.12/). Docs: [Query Timeouts](https://docs.datus.ai/dev/tools/query_exports/#wait-longer-for-a-select).

### 0.4.5

**New Features**

- **Query Metrics, Trends, and Attribution Directly in Chat** - Chat can analyze existing metrics without switching to AskMetrics. When no suitable metric exists, it can use the available read-only SQL tools; metric authoring starts only when explicitly requested. Follow-up questions to a selected business subagent continue its original child session. ([Agent #1612](https://github.com/Datus-ai/Datus-agent/pull/1612)) Docs: [Chat](https://docs.datus.ai/dev/cli/chat_command/), [AskMetrics](https://docs.datus.ai/dev/subagent/ask_metrics/).
- **Export Complete Query Results to Project CSV/Parquet Files** - Adds `export_query`, accepting SQL text or a project SQL file and returning the output path, row count, and completion status without sending the full dataset into model context. Streaming is preferred when both the database adapter and policies support it; otherwise, exports buffer the complete result. Data permissions and policy checks apply in both modes. ([Agent #1611](https://github.com/Datus-ai/Datus-agent/pull/1611), [DB #193](https://github.com/Datus-ai/datus-db-adapters/pull/193)) Docs: [Query Result Exports](https://docs.datus.ai/dev/tools/query_exports/).

**Enhancements**

- **More Complete Database Integration and SQL Guidance** - Athena adds an SQL skill packaged with its adapter; Hive/Inceptor provides syntax and metadata guidance for the actual server product. The adapter repository also provides standalone `datus-duckdb` and `datus-sqlite` packages, plus configuration schema and validation entry points for integration outside the Agent. Agent adoption of those standalone packages is a separate change. ([Agent #1571](https://github.com/Datus-ai/Datus-agent/pull/1571), [DB #184](https://github.com/Datus-ai/datus-db-adapters/pull/184), [#185](https://github.com/Datus-ai/datus-db-adapters/pull/185), [#187](https://github.com/Datus-ai/datus-db-adapters/pull/187)) Docs: [Hive/Inceptor](https://docs.datus.ai/dev/configuration/datasources/hive/).
- **More Reliable Long Tasks and Private Model Execution** - Chat and the chat/agent-creation APIs default to 200 turns while retaining explicit settings. Unknown or private models can use fallback capacity settings when metadata is unavailable. Improves reasoning replay, midstream fallback retries, and output-exhaustion handling. Calls to unavailable tools return errors to the model so it can correct them within the same run. ([Agent #1581](https://github.com/Datus-ai/Datus-agent/pull/1581), [#1626](https://github.com/Datus-ai/Datus-agent/pull/1626), [#1589](https://github.com/Datus-ai/Datus-agent/pull/1589), [#1616](https://github.com/Datus-ai/Datus-agent/pull/1616), [#1567](https://github.com/Datus-ai/Datus-agent/pull/1567), [#1577](https://github.com/Datus-ai/Datus-agent/pull/1577)) Docs: [Agent Capacity Configuration](https://docs.datus.ai/dev/configuration/agent/), [Chat API Turn Limit](https://docs.datus.ai/dev/API/chat/).
- **Unified Skill Creation, Revision, and Review** - `gen_skill` uses one workflow and distinguishes format validity from content correctness. Review-only requests leave the target unchanged, and loading a skill keeps access to its supporting reference files consistent. ([Agent #1589](https://github.com/Datus-ai/Datus-agent/pull/1589)) Docs: [Built-in Subagents](https://docs.datus.ai/dev/subagent/builtin_subagents/).

**Bug Fixes**

- **PostgreSQL Metadata, DDL Reconstruction, and SQL Lineage Compatibility** - Preserves numeric/varchar precision and length, arrays, and user-defined types. Restores foreign keys, cross-schema references, and required indexes without changing multiline defaults; arrays no longer enter unsupported scalar aggregates. The Agent also fixes SQL lineage extraction with SQLGlot 30. ([DB #177](https://github.com/Datus-ai/datus-db-adapters/pull/177), [#181](https://github.com/Datus-ai/datus-db-adapters/pull/181), [#183](https://github.com/Datus-ai/datus-db-adapters/pull/183), [Agent #1576](https://github.com/Datus-ai/Datus-agent/pull/1576))

**Upgrade Notes**

- **Replace the Legacy Report Type** - Change `gen_report` to `gen_visual_report` in configurations, workflows, and calls. There is no compatibility alias, and existing configurations are not rewritten automatically. ([Agent #1570](https://github.com/Datus-ai/Datus-agent/pull/1570)) Docs: [HTML Reports](https://docs.datus.ai/dev/subagent/gen_visual_report/).
- **Check Custom Tool Configuration and Prompts** - `read_tool_result` is removed; use pagination parameters on the original tool. OSI dataset/metric upsert and delete methods move from `filesystem_tools` to `semantic_tools`, and old selections are not converted automatically. Custom native tools must declare `tool_contract` and update the capability catalog. ([Agent #1613](https://github.com/Datus-ai/Datus-agent/pull/1613), [#1609](https://github.com/Datus-ai/Datus-agent/pull/1609), [#1603](https://github.com/Datus-ai/Datus-agent/pull/1603)) Docs: [Tool Pagination](https://docs.datus.ai/dev/configuration/agent/), [Tool Contracts](https://docs.datus.ai/dev/tool-contracts/).
- **Add Metric Tools to Existing Chat Allowlists as Needed** - A non-empty `tools` list replaces the defaults. To enable direct metric analysis, add the required `semantic_tools.<method>` entries. Omitted or empty lists use the default tools. ([Agent #1612](https://github.com/Datus-ai/Datus-agent/pull/1612)) Docs: [Chat](https://docs.datus.ai/dev/cli/chat_command/).

### 0.4.4

**New Features**

- **OntologyAnalyst Subagent for Ontology Q&A** - Uses Apache Ossie ontologies and mappings to understand business concepts, relationship roles, allowed enumeration values, and grouping paths, supporting both metric aggregation and detail-record queries. It uses project-level `subject/ontology/` and binds models for different datasources through the mapping's `semantic_model_ref.iri`. Datasources with only inline-model mappings can also serve standard semantic queries; the modeling Agent explicitly blocks creating a separate model that would overwrite them. ([Agent #1524](https://github.com/Datus-ai/Datus-agent/pull/1524), [#1538](https://github.com/Datus-ai/Datus-agent/pull/1538), [#1539](https://github.com/Datus-ai/Datus-agent/pull/1539)) Docs: [OntologyAnalyst](https://docs.datus.ai/dev/subagent/ontology_analyst/).
- **AWS Athena Database Adapter** - Uses the official boto3 SDK to query Athena and read Glue Catalog metadata. Supports Workgroup-managed query results, pagination, cancellation, execution diagnostics, and list/CSV/pandas/Arrow output. ([DB #154](https://github.com/Datus-ai/datus-db-adapters/pull/154), [Agent #1554](https://github.com/Datus-ai/Datus-agent/pull/1554)) Docs: [Athena Connection Guide](https://docs.datus.ai/dev/configuration/datasources/athena/); [Repository Guide](https://github.com/Datus-ai/datus-db-adapters/blob/main/datus-athena/README.md).
- **SAP HANA Connectivity and Agent Workflows** - Uses the official `hdbcli` driver with password or user-store authentication, encryption and certificate verification by default, metadata, transactions, and multiple result formats. The Agent uses adapter-provided SQL analysis for read-only and table-scope checks and supports initialization with only a schema configured. Also adds common Dosi HANA scalar functions and precise Decimal result handling. ([Agent #1518](https://github.com/Datus-ai/Datus-agent/pull/1518), [DB #156](https://github.com/Datus-ai/datus-db-adapters/pull/156), [#164](https://github.com/Datus-ai/datus-db-adapters/pull/164), [Agent #1554](https://github.com/Datus-ai/Datus-agent/pull/1554)) Docs: [HANA Connection Guide](https://docs.datus.ai/dev/configuration/datasources/hana/); [Repository Guide](https://github.com/Datus-ai/datus-db-adapters/blob/main/datus-hana/README.md).
- **Aurora Authentication and Connection Lifecycle Support in the MySQL/PostgreSQL Adapters** - Keeps the existing datasource types and supports password, IAM, and Secrets Manager authentication. Refreshes IAM tokens for new physical connections, updates connection pools when the Secret version changes, and checks for Aurora writer endpoint role changes. IAM requires CA and hostname verification; application SQL and transactions are not automatically replayed. ([DB #155](https://github.com/Datus-ai/datus-db-adapters/pull/155), [Agent #1554](https://github.com/Datus-ai/Datus-agent/pull/1554)) Docs: [Aurora Connection Guide](https://docs.datus.ai/dev/configuration/datasources/aurora/); [Repository Guide](https://github.com/Datus-ai/datus-db-adapters/blob/main/docs/aurora.md).

**Enhancements**

- **Continue Large-Catalog Initialization and Long Tool Results in One Session** - `/init` uses the standard agentic loop, reads full archived results through pagination as needed, and compacts context within a turn. Capacity checks include complete messages, tool schemas, output reserves, and a safety margin. Private models can optionally configure capacity and a tokenizer, while omitted settings still allow startup. DDL lookup for specified tables restricts metadata queries directly, reducing repeated full-catalog scans. Initialization still reads only metadata and records unconfirmed business interpretations separately. ([Agent #1540](https://github.com/Datus-ai/Datus-agent/pull/1540), [#1546](https://github.com/Datus-ai/Datus-agent/pull/1546), [#1548](https://github.com/Datus-ai/Datus-agent/pull/1548), [DB #176](https://github.com/Datus-ai/datus-db-adapters/pull/176)) Docs: [Init](https://docs.datus.ai/dev/skills/init/), [Capacity Configuration](https://docs.datus.ai/dev/configuration/agent/).
- **Semantic Modeling Based on Original Business Materials and Real Results** - Reads SQL, documents, and engine references through existing file tools. Explicit read-only reference SQL compares complete metric groups and values, rejecting validation evidence from stale or incorrect models. Accepts structured dataset/metric arguments and detects duplicate YAML keys. Database skills retain essential query guidance while moving detailed DDL, writes, loading, and procedure instructions into on-demand references, reducing persistent context. ([Agent #1517](https://github.com/Datus-ai/Datus-agent/pull/1517), [DB #153](https://github.com/Datus-ai/datus-db-adapters/pull/153)) Docs: [Semantic Modeling](https://docs.datus.ai/dev/subagent/semantic_modeling/), [Skills](https://docs.datus.ai/dev/skills/introduction/).
- **Richer Metric Explanations and More Compact AskMetrics Results** - Adds `get_dataset` and exposes expressions, fixed-grain values, relationships, windows, parameters, required grouping, and time requirements. The preview API returns required dimensions and their reasons. Execution results use a text header and CSV rows, preserving warnings, the full cache, and paginated reading; compiled SQL is available through dry run. The bundled Dosi upgrade also adds cross-fact LOD and composite metrics and fixes filtered count, integer division, Decimal, and some time-bucket window calculations. ([Agent #1515](https://github.com/Datus-ai/Datus-agent/pull/1515), [#1533](https://github.com/Datus-ai/Datus-agent/pull/1533), [#1534](https://github.com/Datus-ai/Datus-agent/pull/1534)) Docs: [Metrics](https://docs.datus.ai/dev/knowledge_base/metrics/), [AskMetrics](https://docs.datus.ai/dev/subagent/ask_metrics/).
- **Hive/Inceptor Authentication, Metadata, and Result Protocols** - Supports the Kerberos service name and GSSAPI installation, correctly distinguishes tables from views, and reads column comments. `server_type: inceptor` enables separate result decoding for VARCHAR2, TIME, JSON, GEO, interval, and CURSOR types. The shared SQLAlchemy execution layer preserves SQL literals such as colons and percent signs inside JSON. The Agent can route native Dosi HiveServer2 metric execution by profile and forward timeouts and available cancellation tokens; this path requires a native engine build with the corresponding capabilities. ([Agent #1519](https://github.com/Datus-ai/Datus-agent/pull/1519), [#1527](https://github.com/Datus-ai/Datus-agent/pull/1527), [#1531](https://github.com/Datus-ai/Datus-agent/pull/1531), [DB #158](https://github.com/Datus-ai/datus-db-adapters/pull/158), [#163](https://github.com/Datus-ai/datus-db-adapters/pull/163), [#167](https://github.com/Datus-ai/datus-db-adapters/pull/167)) Docs: [Hive/Inceptor](https://docs.datus.ai/dev/configuration/datasources/hive/).
- **ClickHouse, Trino, and PostgreSQL TLS Configuration** - ClickHouse explicitly selects HTTPS and supports certificate verification and PEM CAs. Trino supports private CAs and validates combinations of protocol and verification settings. Agent configuration preserves TLS settings, and the PostgreSQL guide adds certificate, IAM/Secrets Manager, and `verify-full` configuration. ([Agent #1521](https://github.com/Datus-ai/Datus-agent/pull/1521), [#1522](https://github.com/Datus-ai/Datus-agent/pull/1522), [DB #160](https://github.com/Datus-ai/datus-db-adapters/pull/160), [#161](https://github.com/Datus-ai/datus-db-adapters/pull/161)) Docs: [ClickHouse](https://docs.datus.ai/dev/configuration/datasources/clickhouse/), [Trino](https://docs.datus.ai/dev/configuration/datasources/trino/), [PostgreSQL](https://docs.datus.ai/dev/configuration/datasources/postgresql/).
- **Snowflake Credentials from AWS Secrets Manager** - Supports password and key-pair authentication, JSON field mapping or raw SecretString, and credential caching for up to 300 seconds. New physical logins obtain current credentials; cache expiry does not interrupt existing sessions or transactions. Corrects package versions and the minimum core dependency, and constrains the Snowflake SDK to `<5` and PyArrow to `<26` to prevent import failures from incompatible combinations. This Secret capability belongs to the Python database adapter; these Agent changes do not imply support for the same credential configuration in native Dosi Snowflake. ([Agent #1525](https://github.com/Datus-ai/Datus-agent/pull/1525), [DB #162](https://github.com/Datus-ai/datus-db-adapters/pull/162), [#178](https://github.com/Datus-ai/datus-db-adapters/pull/178), [#151](https://github.com/Datus-ai/datus-db-adapters/pull/151)) Docs: [Snowflake](https://docs.datus.ai/dev/configuration/datasources/snowflake/).
- **Redshift IAM Username Handling and Local Connection Guidance** - Passes the configured username as the driver's required `db_user`. Documents IAM TLS requirements, SSM connections that preserve the original hostname, and the separate scope of driver SSL warnings. ([Agent #1520](https://github.com/Datus-ai/Datus-agent/pull/1520), [DB #157](https://github.com/Datus-ai/datus-db-adapters/pull/157)) Docs: [Redshift](https://docs.datus.ai/dev/configuration/datasources/redshift/).
- **Preserve Dosi Profile Types and Execution Diagnostics** - Shared configuration conversion preserves native boolean, integer, and nested AWS option types and provides adapter namespace guidance to the Agent. Metric and attribution tools retain optional engine `execution_info`, including query IDs, terminal state, scan statistics, and cancellation diagnostics. This passthrough remains compatible with backends that provide no diagnostics. Native Athena/Aurora execution still depends on the installed Dosi build and cannot be inferred from configuration passthrough alone. ([Agent #1523](https://github.com/Datus-ai/Datus-agent/pull/1523), [#1526](https://github.com/Datus-ai/Datus-agent/pull/1526), [#1528](https://github.com/Datus-ai/Datus-agent/pull/1528))
- **Bounded MaxCompute Partition Sampling** - Prefers the latest populated partition from a bounded partition list, avoiding unpartitioned queries when full-table scans are disabled. Uses only size information already returned by the partition list, avoiding large numbers of extra metadata requests caused by PyODPS lazy loading. Adds `ignore_table_patterns` to exclude matching objects before fetching DDL. ([DB #146](https://github.com/Datus-ai/datus-db-adapters/pull/146), [#159](https://github.com/Datus-ai/datus-db-adapters/pull/159))

**Bug Fixes**

- **Bound Database Waits and Show SQL Errors Promptly** - Multiple database adapters propagate timeouts to the actual driver, network I/O, or server execution boundary and invalidate connections after a timeout. Also corrects timeout classification for Doris server-side cancellation. The Agent displays completed SQL errors without waiting for all parallel sibling tools, and approved `execute_sql` calls have a fixed 300-second wait limit. This Agent limit bounds tool/UI waiting; a synchronous driver or remote SQL may still be running, so it does not establish that retrying is safe. ([Agent #1541](https://github.com/Datus-ai/Datus-agent/pull/1541), [DB #166](https://github.com/Datus-ai/datus-db-adapters/pull/166), [#170](https://github.com/Datus-ai/datus-db-adapters/pull/170)) Docs: [Repository Timeout Guide](https://github.com/Datus-ai/datus-db-adapters/blob/main/docs/adapter-timeouts.md) (updated by #170 in this group; the corresponding online page is not yet published). User documentation for the Agent's 300-second limit is missing.
- **Synchronous MCP Tools No Longer Block the Event Loop** - Moves synchronous tools and conversion work to a bounded executor while preserving request context. Health checks and other requests can continue during slow queries. Queue overload is rejected immediately; caller cancellation continues to account for capacity occupied by the real task, and connection cleanup waits for users of the connection to finish. Defaults to 8 workers and 16 queued tasks, both configurable. ([Agent #1530](https://github.com/Datus-ai/Datus-agent/pull/1530)) Docs: [MCP](https://docs.datus.ai/dev/integration/mcp/).

### 0.4.3

**New Features**

- **SQL Lineage Analysis** - `/init` statically analyzes dependencies and joins in SQL scripts and SQL embedded in Python DAGs. It combines project documentation with database schema checks to generate an `AGENTS.md` project map and knowledge files for each business domain. [#1471](https://github.com/Datus-ai/Datus-agent/pull/1471) [Init](https://docs.datus.ai/0.4/skills/init/)

**Enhancements**

- **Dosi Embedded Directly in the Agent** - The Agent pins `dosi-engine==0.1.13` to handle metric discovery, querying, attribution, validation, and Explorer editing. External semantic adapter selection and the legacy `gen_metrics` / `gen_semantic_model` workflows are removed. [#1475](https://github.com/Datus-ai/Datus-agent/pull/1475) [#1503](https://github.com/Datus-ai/Datus-agent/pull/1503) [Dosi Semantic Engine](https://docs.datus.ai/0.4/semantic/dosi_engine/)
- **Initialization Reads Schema Metadata and Writes Sourced Facts** - `/init` now reads only schema metadata: table lists, column information, and DDL. It no longer queries table data. Conclusions that require inference appear as pending questions at the end of the reply and are written only after you confirm them. The bundled skill also replaces fixed steps with concise, goal-oriented guidance. [#1504](https://github.com/Datus-ai/Datus-agent/pull/1504) [Init](https://docs.datus.ai/0.4/skills/init/)
- **More Complete Metric Filters, Parameter Discovery, and Pagination** - `context_filter` controls the population before aggregation and window calculations. `get_metric` returns parameter types, defaults, and allowed values. Result pagination accounts for both row count and content size, reducing oversized responses from wide rows. [#1481](https://github.com/Datus-ai/Datus-agent/pull/1481) [#1488](https://github.com/Datus-ai/Datus-agent/pull/1488) [#1478](https://github.com/Datus-ai/Datus-agent/pull/1478) [Metrics](https://docs.datus.ai/0.4/knowledge_base/metrics/)
- **Broader MCP Tool Coverage and Policy Enforcement** - MCP adds tools for semantic queries, documentation search, date parsing, read-only file access, and database migration assistance. MCP calls apply policy transformations, and file access enforces strict mode. The duplicate `context_search_tools.get_metrics` is removed in favor of `semantic_tools.get_metric`. [#1470](https://github.com/Datus-ai/Datus-agent/pull/1470) [#1479](https://github.com/Datus-ai/Datus-agent/pull/1479) [MCP Integration](https://docs.datus.ai/0.4/integration/mcp/). Dedicated documentation for registering the new tools is not yet available.
- **Standalone Web Pages Upgraded to 2.0.x and Packaging Fixed** - Chatbot and Artifact Renderer use `~2.0.0`, with React loading completed. Packaging failures caused by Artifact file API changes are fixed, and nightly page validation and failure classification are updated. [#1495](https://github.com/Datus-ai/Datus-agent/pull/1495)

**Bug Fixes**

- **Subject Tree Stays Consistent With Semantic YAML** - Directories containing metrics can now be deleted. A new reconcile API synchronizes indexes after files are edited, moved, or deleted, removing stale metrics and directories left empty by the operation. [#1464](https://github.com/Datus-ai/Datus-agent/pull/1464)
- **Session History, Interaction Recovery, and User Isolation** - Session history restores completed `ask_user` questions and answers, subagent execution steps, and saved tool durations. Subsessions are isolated by user and parent session, an empty `session_id` correctly creates a new session, and expired interactions return clear errors. [#1462](https://github.com/Datus-ai/Datus-agent/pull/1462) [#1472](https://github.com/Datus-ai/Datus-agent/pull/1472) [#1473](https://github.com/Datus-ai/Datus-agent/pull/1473) [#1476](https://github.com/Datus-ai/Datus-agent/pull/1476) [#1499](https://github.com/Datus-ai/Datus-agent/pull/1499)
- **Database Dialect Skills Follow the Bound Connection** - Dialect skills are injected automatically only into nodes with database tools bound. Switching dialects or adding or removing database tools refreshes the system prompt snapshot, preventing reuse of prompts from an old connection. [#1496](https://github.com/Datus-ai/Datus-agent/pull/1496)

**Upgrade Notes**

- **Migrate Legacy Semantic Configuration and Calls** - `agent.services.semantic_layer` and project-level `semantic` configuration are ignored with a warning. Use `semantic_modeling` for modeling and replace `context_search_tools.get_metrics` in custom tool configurations with `semantic_tools.get_metric`. [#1475](https://github.com/Datus-ai/Datus-agent/pull/1475) [#1479](https://github.com/Datus-ai/Datus-agent/pull/1479) [Dosi](https://docs.datus.ai/0.4/semantic/dosi_engine/) [MCP](https://docs.datus.ai/0.4/integration/mcp/)
- **Update Dependency Locks** - PyArrow increases to `>=23.0.1` and FastEmbed to `0.8.1`. The lockfile resolves Pillow to `12.3.0` and python-dotenv to `1.2.2`; pandas constraints depend on the Python version. The SQLAlchemy adapter also removes its old PyArrow upper bound, with version `0.1.9` released. [#1465](https://github.com/Datus-ai/Datus-agent/pull/1465) [#1474](https://github.com/Datus-ai/Datus-agent/pull/1474) [datus-db-adapters#147](https://github.com/Datus-ai/datus-db-adapters/pull/147)
- **Existing Session Compatibility Limits** - Subsessions in the old shared directory are not migrated automatically, so restoring them after an upgrade may report that the session cannot be found. Actual tool durations that were never saved cannot be recovered. [#1476](https://github.com/Datus-ai/Datus-agent/pull/1476) [#1499](https://github.com/Datus-ai/Datus-agent/pull/1499)
- **Update the Spider2 Benchmark Data Location** - The Git submodule is removed. Prepare the data separately under `{agent.home}/benchmark/spider2/`. [#1477](https://github.com/Datus-ai/Datus-agent/pull/1477) [Benchmark Manual](https://docs.datus.ai/0.4/benchmark/benchmark_manual/)

### 0.4.2

**New Features**

- **Local Image Reading and Multimodal Conversations** - `filesystem_tools.read_image` sends local PNG, JPEG, and WebP images to the selected multimodal model. Image content or metadata survives session restoration and context compaction, while CLI output and traces omit image bytes. The tool follows filesystem permissions, corrects orientation, and limits image dimensions. [#1412](https://github.com/Datus-ai/Datus-agent/pull/1412) [Image Reading](https://docs.datus.ai/0.4/configuration/image_tool/)

**Enhancements**

- **Population Filters for Metric Queries** - `query_metrics` gains `context_filter`, a filter that always applies before aggregation so a window metric ranks, counts and weighs only the rows it keeps, while `where` keeps the whole population's ranks and now filters result rows when it names a selected metric (`HAVING`). Planner refusals for an unselected metric carry a concrete retry. The Explorer metric preview accepts `context_filter` and hands both filters to metric row policies. [Metrics and Dimensions](https://docs.datus.ai/0.4/knowledge_base/metrics/)
- **Dosi/OSI Attribution and Dimension Discovery** - OSI `Date`, `Time`, `DateTime`, and `DateTimeTz` types map to time dimensions and remain intact when edited. AskMetrics can use Dosi-native `term_wise`, `mix_shift`, and `factor_shapley` attribution. The metric-dimensions API adds grouping recommendations without hiding queryable dimensions; `list_metrics(path=...)` and Subject Tree use consistent Knowledge Base paths, and non-blocking Dosi validation warnings no longer make successful writes appear to fail. [#1421](https://github.com/Datus-ai/Datus-agent/pull/1421) [#1436](https://github.com/Datus-ai/Datus-agent/pull/1436) [#1443](https://github.com/Datus-ai/Datus-agent/pull/1443) [#1447](https://github.com/Datus-ai/Datus-agent/pull/1447) [datus-semantic-adapter#100](https://github.com/Datus-ai/datus-semantic-adapter/pull/100) [#101](https://github.com/Datus-ai/datus-semantic-adapter/pull/101) [#104](https://github.com/Datus-ai/datus-semantic-adapter/pull/104) [#106](https://github.com/Datus-ai/datus-semantic-adapter/pull/106) [#107](https://github.com/Datus-ai/datus-semantic-adapter/pull/107) [Metrics and Dimensions](https://docs.datus.ai/0.4/knowledge_base/metrics/) [Dosi Semantic Adapter](https://docs.datus.ai/0.4/adapters/dosi_semantic_adapter/)
- **Model-Call Observability and Cache Accounting** - CLI, API, Agent, and Gateway use consistent logging configuration. Traces retain provider correlation IDs, tool definitions and selection settings, normalized messages, and results. API/SSE events, sessions, benchmarks, and traces now report prompt cache-write tokens consistently. [#1408](https://github.com/Datus-ai/Datus-agent/pull/1408) [#1418](https://github.com/Datus-ai/Datus-agent/pull/1418) [Agent Configuration](https://docs.datus.ai/0.4/configuration/agent/) [Observability](https://docs.datus.ai/0.4/develop/observability/)
- **Datasource Guides for 21 Databases** - The documentation now has a Datasources section with individual configuration guides for BigQuery, ClickHouse, ClickZetta, Doris, DuckDB, DWS, GaussDB, Greenplum, Hive, Hologres, MaxCompute, MySQL, Oracle, PostgreSQL, Redshift, Snowflake, Spark, SQLite, StarRocks, TiDB, and Trino. Each guide covers relevant fields, defaults, aliases, authentication, namespaces, and TLS behavior. [#1448](https://github.com/Datus-ai/Datus-agent/pull/1448) [Datasource Configuration](https://docs.datus.ai/0.4/configuration/datasources/) [Database Adapters](https://docs.datus.ai/0.4/adapters/db_adapters/)
- **More Efficient Metric Discovery and Queries** - Compact metric catalogs use less context. The new `get_metric` tool returns queryable dimensions, grouping recommendations, time grains, and adapter-provided derivation relationships, expressions, or window requirements in one call. `query_metrics` includes compiled SQL only for `dry_run`, offers a larger result preview, prioritizes requested fields when compressing results, and keeps column metadata aligned with preview data. The CLI shows discovery details, result size, compression state, and validation warnings; derivation expressions and required dimensions appear only when the semantic adapter provides them. [#1444](https://github.com/Datus-ai/Datus-agent/pull/1444) [Metrics and Dimensions](https://docs.datus.ai/0.4/knowledge_base/metrics/) [AskMetrics](https://docs.datus.ai/0.4/subagent/ask_metrics/)

**Bug Fixes**

- **Model Streaming and Reasoning Modes** - Streamed LiteLLM responses no longer re-export the full model-call span for every chunk, which could stall the backend. `OpenAIModel` preserves a configured Kimi thinking mode and handles current Kimi and DeepSeek parameters and output budgets. [#1419](https://github.com/Datus-ai/Datus-agent/pull/1419) [#1435](https://github.com/Datus-ai/Datus-agent/pull/1435)
- **Concurrent File Edits** - `edit_file` calls targeting the same path are serialized and version-checked, preventing simultaneous edits from silently overwriting one another. [#1429](https://github.com/Datus-ai/Datus-agent/pull/1429)
- **Hosted Sessions and Custom Nodes** - Base Agent nodes honor `node_config.system_prompt`; an unbound request-level datasource no longer aborts a chat turn; and context-compaction archives use the configured `session_dir` for deployments with read-only project snapshots. [#1437](https://github.com/Datus-ai/Datus-agent/pull/1437) [#1438](https://github.com/Datus-ai/Datus-agent/pull/1438) [#1439](https://github.com/Datus-ai/Datus-agent/pull/1439)

**Upgrade Notes**

- **`where` Semantics With Dosi 0.1.12** - In a query with a window metric, a `where` condition on group-by fields now filters the result rows instead of the rows being ranked, so the kept rows keep the ranks and partition counts of the whole population. Pass the condition as `context_filter` to get the previous numbers. Row-level metric policies that scope a tenant's population must target `context_filter` for the same reason. [Metrics and Dimensions](https://docs.datus.ai/0.4/knowledge_base/metrics/)
- **Dosi Semantic Dependencies** - Native attribution and dimension recommendations require `datus-semantic-core>=0.2.6` and `datus-semantic-dosi>=0.1.14`; `datus-semantic-dosi 0.1.14` pins `dosi-engine 0.1.11`. [#1421](https://github.com/Datus-ai/Datus-agent/pull/1421) [#1443](https://github.com/Datus-ai/Datus-agent/pull/1443) [datus-semantic-adapter#101](https://github.com/Datus-ai/datus-semantic-adapter/pull/101) [#107](https://github.com/Datus-ai/datus-semantic-adapter/pull/107) [Dosi Semantic Adapter](https://docs.datus.ai/0.4/adapters/dosi_semantic_adapter/)
- **Model SDK Dependencies** - Deployments with independent dependency locks or compatibility patches should use `openai>=2.45,<3`, `openai-agents[litellm]==0.18.1`, `litellm==1.100.1`, and `httpx==0.28.1`. Image reading also requires `Pillow>=10.4`. [#1412](https://github.com/Datus-ai/Datus-agent/pull/1412) [#1418](https://github.com/Datus-ai/Datus-agent/pull/1418) [Image Reading](https://docs.datus.ai/0.4/configuration/image_tool/)

### 0.4.1

**New Features**

- **TiDB, BigQuery, MaxCompute, and GaussDB(DWS) Support** - Database support expands with `datus-bigquery`, `datus-maxcompute`, and `datus-dws` added to the datasource installation interface. Configuration docs cover authentication and namespaces, including BigQuery JSON object credentials and DWS TLS settings. Each conversation turn receives SQL compatibility guidance from the active adapter, and DWS compatibility mode updates when switching datasources. [#1377](https://github.com/Datus-ai/Datus-agent/pull/1377) [#1380](https://github.com/Datus-ai/Datus-agent/pull/1380) [#1383](https://github.com/Datus-ai/Datus-agent/pull/1383) [#1385](https://github.com/Datus-ai/Datus-agent/pull/1385) [#1389](https://github.com/Datus-ai/Datus-agent/pull/1389) [DB adapter docs](https://docs.datus.ai/0.4/adapters/db_adapters/)

**Enhancements**

- **Dosi Modeling and Parameterized Metrics** - Semantic modeling now reads authoring specifications supplied by the engine, and `query_metrics` supports scalar and list parameters. Publishing reuses validated compilation results, synchronizes only changed metrics, preserves unchanged catalog entries, and supports rollback when deletion fails. [#1392](https://github.com/Datus-ai/Datus-agent/pull/1392) [#1393](https://github.com/Datus-ai/Datus-agent/pull/1393)
- **Semantic Keys Declared from DDL** - New key declarations rely only on source table DDL, preserving all columns and their order in composite keys instead of repeatedly scanning entire tables for nulls and duplicates. When usable keys are unavailable, modeling still produces independent models and metrics and explains omitted relationships or dependent metrics. Compact source inspection results retain the original DDL, and existing sessions refresh cached authoring instructions. This replaces the previous key-scanning validation path and its identifier-quoting handling. [#1404](https://github.com/Datus-ai/Datus-agent/pull/1404) [#1397](https://github.com/Datus-ai/Datus-agent/pull/1397)
- **Flink, Kubernetes, and EKS Plugin Guides** - New English and Chinese documentation covers installation of all three plugins and workflows spanning EKS, Kubernetes, and the Flink Operator. [#1359](https://github.com/Datus-ai/Datus-agent/pull/1359)

**Bug Fixes**

- **Model SDK and Reasoning Replay** - Upgraded `openai-agents` to 0.13.4. DeepSeek and Kimi conversations now replay reasoning for the corresponding turn, preventing reasoning from one turn from being copied into others. The default Kimi model is now `kimi-k3`. [#1400](https://github.com/Datus-ai/Datus-agent/pull/1400)
- **Compacted Context Used in Model Requests** - Automatic compaction checks the full input before both initial and subsequent model calls, and subsequent requests use the compacted context. Session history is saved atomically while preserving the current user request, messages added during execution, usage records, and turn numbering. Rewriting history immediately invalidates stale context usage until the next model response measures it again, preventing stale CLI percentages and repeated compaction based on outdated data. [#1394](https://github.com/Datus-ai/Datus-agent/pull/1394) [#1406](https://github.com/Datus-ai/Datus-agent/pull/1406)
- **Session Titles and Plan Mode Persistence** - Compaction preserves the original session title, and later messages no longer rename it unexpectedly. Copying or rewinding a session also preserves its title, while `/clear` lets the next user message set a new one. Plan mode settings and measured context usage are stored in the session database, and deleting a session also removes legacy state files. Copied and rewound sessions inherit only the title, without carrying over the source session's plan mode or context usage state. [#1407](https://github.com/Datus-ai/Datus-agent/pull/1407)
- **Messages Added During Claude and Codex Execution** - Messages entered during native Claude and Codex streaming execution now reach the next model call instead of remaining queued until the entire run finishes. [#1390](https://github.com/Datus-ai/Datus-agent/pull/1390)
- **CLI Startup During Adapter Installation** - Fixed ineffective connection timeouts and duplicate concurrent installations when a database adapter is missing. Startup now displays installation status and actionable errors, and context-loading failures are classified by their actual cause. [#1369](https://github.com/Datus-ai/Datus-agent/pull/1369)

**Upgrade Notes**

- **Legacy Workflows and Nodes Removed** - Configurations and checkpoints using the `reflection`, `dynamic`, or `metric_to_sql` workflows, or the `reasoning`, `reflect`, `search_metrics`, `date_parser`, or `doc_search` nodes, must migrate to `fixed` / `gen_sql_agentic` and the corresponding function tools. Date parsing language configuration moves to `agent.date_parsing.language`. [#1381](https://github.com/Datus-ai/Datus-agent/pull/1381)
- **Semantic Modeling Dependencies and Tools** - Use a Dosi adapter version that provides authoring specifications and compiled validation results. CI dependencies now require `datus-semantic-dosi>=0.1.9`, and the lockfile resolves both the adapter and engine to 0.1.9. The `validate_semantic_key_candidates` tool and the legacy `osi-semantic-authoring` and `semantic-sql-history-profiler` skills have been removed; update custom tool and skill lists to use the current `semantic_modeling` workflow. [#1393](https://github.com/Datus-ai/Datus-agent/pull/1393) [#1404](https://github.com/Datus-ai/Datus-agent/pull/1404)

### 0.4.0

**New Features**

- **Unified Semantic Modeling with Dosi** - Dosi is now the default native semantic adapter, and create, update, delete, validation, and Knowledge Base synchronization workflows converge on `semantic_modeling`. The workflow supports file-based targeting, multi-model routing, safe deletion, and rollback on failure. MetricFlow and legacy OSI projects retain query capabilities but are no longer supported as new authoring paths. [#1237](https://github.com/Datus-ai/Datus-agent/pull/1237) [#1249](https://github.com/Datus-ai/Datus-agent/pull/1249) [#1251](https://github.com/Datus-ai/Datus-agent/pull/1251) [#1282](https://github.com/Datus-ai/Datus-agent/pull/1282) [#1287](https://github.com/Datus-ai/Datus-agent/pull/1287) [#1289](https://github.com/Datus-ai/Datus-agent/pull/1289) [datus-semantic-adapter#69](https://github.com/Datus-ai/datus-semantic-adapter/pull/69) [#76](https://github.com/Datus-ai/datus-semantic-adapter/pull/76) [Dosi adapter docs](https://docs.datus.ai/0.4/adapters/dosi_semantic_adapter/) [Semantic modeling docs](https://docs.datus.ai/0.4/subagent/semantic_modeling/)
- **Dosi as a Standalone Metrics Engine** - DATUS extension 1.4 adds year-over-year and period-over-period comparisons, rolling and cumulative calculations, ranking, LEAD, statistical windows, and filtered and composite derived metrics. Dosi also provides a native MCP server over HTTP and stdio. [osi-engine#29](https://github.com/Datus-ai/osi-engine/pull/29) [#31](https://github.com/Datus-ai/osi-engine/pull/31) [#34](https://github.com/Datus-ai/osi-engine/pull/34) [#35](https://github.com/Datus-ai/osi-engine/pull/35) [#44](https://github.com/Datus-ai/osi-engine/pull/44) [#45](https://github.com/Datus-ai/osi-engine/pull/45) [#46](https://github.com/Datus-ai/osi-engine/pull/46) [datus-semantic-adapter#75](https://github.com/Datus-ai/datus-semantic-adapter/pull/75) [#82](https://github.com/Datus-ai/datus-semantic-adapter/pull/82) [Datus Extensions](https://dosi.datus.ai/datus-extensions/) [Window Metrics](https://dosi.datus.ai/window-extension/) [MCP docs](https://dosi.datus.ai/mcp/)
- **End-to-End Oracle Support** - Datus now supports Oracle through a DB adapter, Oracle 19c-compatible dialect operations, a SQL skill, Dosi SQL lowering and an ODPI-C executor, plus Agent installation and execution integration. [#1272](https://github.com/Datus-ai/Datus-agent/pull/1272) [datus-db-adapters#84](https://github.com/Datus-ai/datus-db-adapters/pull/84) [osi-engine#52](https://github.com/Datus-ai/osi-engine/pull/52) [datus-semantic-adapter#83](https://github.com/Datus-ai/datus-semantic-adapter/pull/83) [DB adapter docs](https://docs.datus.ai/0.4/adapters/db_adapters/) [Dosi connector docs](https://dosi.datus.ai/connectors/)
- **End-to-End GaussDB/openGauss Support** - The integration supports both the official driver and the pure-Python pg8000 driver, SHA-256 authentication, PG/A/B compatibility modes, full TLS `sslmode` and CA verification, and native Dosi execution. [#1279](https://github.com/Datus-ai/Datus-agent/pull/1279) [#1295](https://github.com/Datus-ai/Datus-agent/pull/1295) [datus-db-adapters#96](https://github.com/Datus-ai/datus-db-adapters/pull/96) [#100](https://github.com/Datus-ai/datus-db-adapters/pull/100) [#102](https://github.com/Datus-ai/datus-db-adapters/pull/102) [osi-engine#50](https://github.com/Datus-ai/osi-engine/pull/50) [#57](https://github.com/Datus-ai/osi-engine/pull/57) [#58](https://github.com/Datus-ai/osi-engine/pull/58) [Datasource docs](https://docs.datus.ai/0.4/configuration/datasources/) [Dosi connector docs](https://dosi.datus.ai/connectors/)
- **Portable Project Packaging** - The new `datus package` command exports project configuration, semantic models, skills, templates, and reports as a self-contained ZIP archive with credentials excluded. File tools also no longer enforce a file-extension allowlist, enabling them to work with Dockerfiles, Terraform files, notebooks, and other project files. [#1262](https://github.com/Datus-ai/Datus-agent/pull/1262) [#1260](https://github.com/Datus-ai/Datus-agent/pull/1260) [docs](https://docs.datus.ai/0.4/cli/package_command/)

**Bug Fixes**

- **Semantic Modeling and Query Correctness** - Standardized half-open time ranges and fixed SQL preflight, partial failures in multi-dimensional attribution, preview validation error propagation, the SQLite bridge, Dosi dry-run SQL formatting, and Oracle service-name mapping. [#1238](https://github.com/Datus-ai/Datus-agent/pull/1238) [#1242](https://github.com/Datus-ai/Datus-agent/pull/1242) [#1253](https://github.com/Datus-ai/Datus-agent/pull/1253) [#1292](https://github.com/Datus-ai/Datus-agent/pull/1292) [datus-semantic-adapter#74](https://github.com/Datus-ai/datus-semantic-adapter/pull/74) [#79](https://github.com/Datus-ai/datus-semantic-adapter/pull/79) [#80](https://github.com/Datus-ai/datus-semantic-adapter/pull/80) [#83](https://github.com/Datus-ai/datus-semantic-adapter/pull/83)
- **Runtime Control and Session Reliability** - Subagents now correctly inherit request-level permission profiles, cancellation can terminate tasks waiting on `ask_user`, and fixes address `/chat/history` 500 errors, duplicate text from parallel tool calls, and failed responses being traced as successful. [#1248](https://github.com/Datus-ai/Datus-agent/pull/1248) [#1268](https://github.com/Datus-ai/Datus-agent/pull/1268) [#1273](https://github.com/Datus-ai/Datus-agent/pull/1273) [#1280](https://github.com/Datus-ai/Datus-agent/pull/1280) [#1284](https://github.com/Datus-ai/Datus-agent/pull/1284)
- **Database Compatibility** - StarRocks now falls back to `SHOW` to retrieve tables and columns when `information_schema` times out. GaussDB now connects correctly on macOS and rejects mistakenly loaded PostgreSQL libpq libraries. Dosi no longer returns DOUBLE values as strings. [datus-db-adapters#93](https://github.com/Datus-ai/datus-db-adapters/pull/93) [#98](https://github.com/Datus-ai/datus-db-adapters/pull/98) [#101](https://github.com/Datus-ai/datus-db-adapters/pull/101) [osi-engine#42](https://github.com/Datus-ai/osi-engine/pull/42)

**Upgrade Notes**

- **Dosi-Only Semantic Authoring** - New semantic model authoring is supported only through Dosi. The legacy `gen_semantic_model` and `gen_metrics` entry points remain available for compatibility, but both ultimately route through `semantic_modeling`. [#1287](https://github.com/Datus-ai/Datus-agent/pull/1287) [#1289](https://github.com/Datus-ai/Datus-agent/pull/1289)
- **Dosi Version Requirements** - With Datus Agent 0.4.0, use `datus-semantic-dosi 0.1.7` with `dosi-engine 0.1.7`. Published wheels support Linux x86_64 and aarch64 and macOS arm64; other platforms require a source installation or a compatible wheel. [datus-semantic-adapter#82](https://github.com/Datus-ai/datus-semantic-adapter/pull/82) [osi-engine#64](https://github.com/Datus-ai/osi-engine/pull/64) [Install Dosi](https://dosi.datus.ai/install/)

## 0.3

### 0.3.9

**New Features**

- **Datus Plugin Ecosystem** - Third-party capabilities can now extend Datus without modifying Datus Agent itself. Plugins can provide `datus <plugin>` CLI commands, bundled skills, and additional prompt context. They support installation, upgrades, activation, offline packaging, and export, with per-project activation and profile selection. Version 0.3.9 further completes the declarative `datus-plugin.yml` contract, external-directory mounting, and managed multi-tenant deployment support. [#1125](https://github.com/Datus-ai/Datus-agent/pull/1125) [#1151](https://github.com/Datus-ai/Datus-agent/pull/1151) [#1153](https://github.com/Datus-ai/Datus-agent/pull/1153) [#1155](https://github.com/Datus-ai/Datus-agent/pull/1155) [#1159](https://github.com/Datus-ai/Datus-agent/pull/1159) [#1192](https://github.com/Datus-ai/Datus-agent/pull/1192) [Plugin docs](https://docs.datus.ai/0.3/plugin/introduction/) [Plugin development docs](https://docs.datus.ai/0.3/plugin/development/)
- **Three Input Modes and Direct Tool Execution** - Press `Tab` in the CLI to cycle between chat, SQL, and Bash modes. In chat mode, use `!<tool>` to run an agent tool directly or `!<plugin>` to run an installed plugin CLI, with command and argument completion. All operations follow the existing permission checks, and results are added to the conversation so the agent can continue the analysis. [#1157](https://github.com/Datus-ai/Datus-agent/pull/1157) [#1186](https://github.com/Datus-ai/Datus-agent/pull/1186) [docs](https://docs.datus.ai/0.3/cli/execution_command/)
- **OS-Level Bash Sandbox** - Bash commands can run inside an OS-enforced sandbox backed by macOS `sandbox-exec` or Linux `bubblewrap`, with writes restricted to the workspace, session data, and temporary directories. Enable it with `/sandbox` or `agent.bash.sandbox`; strict mode further limits accessible paths and minimizes the child-process environment, while `deny_network: true` also blocks network access. The sandbox is disabled by default; once enabled, Bash commands are rejected if the current platform has no supported isolation mechanism. [#1181](https://github.com/Datus-ai/Datus-agent/pull/1181) [docs](https://docs.datus.ai/0.3/cli/reference/)

**Enhancements**

- **Fine-Grained `execute_sql` Permissions** - SQL statements are authorized separately as read, write, destructive, or unknown operations. The `auto` profile can now run `INSERT` and `CREATE` directly, while `UPDATE`, `DELETE`, `DROP`, and `TRUNCATE` still require confirmation. Grants remain scoped to the exact statement type; rules can also be customized in `agent.yml`, or a statement can be added to the project allowlist from the confirmation prompt. [#1173](https://github.com/Datus-ai/Datus-agent/pull/1173)
- **Semantic Adapter-Backed Subject Tree Metrics** - The Subject Tree API now reads and writes metrics through the project's active semantic adapter. Native OSI fields such as `expression.dialects`, `ai_context`, and `custom_extensions` are preserved, and creating, editing, or deleting metrics no longer writes MetricFlow-shaped content into OSI models. [#1185](https://github.com/Datus-ai/Datus-agent/pull/1185) [datus-semantic-adapter#56](https://github.com/Datus-ai/datus-semantic-adapter/pull/56)
- **Selection and Copy Across the Entire TUI** - All visible areas can now be selected and copied, including the status bar, Todo sidebar, queue preview, input box, search results, permission dialogs, and embedded wizards. Copied text automatically excludes panel borders and padding. [#1150](https://github.com/Datus-ai/Datus-agent/pull/1150)
- **Multiple OSI Semantic Models per Project** - Semantic-model generation, validation, publishing, retrieval, cleanup, and metric generation are now isolated by model name. Datus selects a stable target from the explicit name, business domain, and core fact table, preventing unrelated models in the same database from being selected or overwritten. [#1168](https://github.com/Datus-ai/Datus-agent/pull/1168) [#1169](https://github.com/Datus-ai/Datus-agent/pull/1169) [#1189](https://github.com/Datus-ai/Datus-agent/pull/1189) [datus-semantic-adapter#53](https://github.com/Datus-ai/datus-semantic-adapter/pull/53) [#55](https://github.com/Datus-ai/datus-semantic-adapter/pull/55)
- **Permission Profile Shortcut** - Press `Ctrl+P` to cycle through `normal` → `auto` → `dangerous`, including while the agent is streaming a response. [#1187](https://github.com/Datus-ai/Datus-agent/pull/1187) [docs](https://docs.datus.ai/0.3/cli/chat_command/)
- **Less Todo Noise from `/init` and `/build-kb`** - Knowledge-base workflows now create fewer intermediate and duplicate Todo items, keeping progress information focused. [#1156](https://github.com/Datus-ai/Datus-agent/pull/1156)

**Bug Fixes**

- **Immediate `Escape` Interruption** - Pressing `Escape` now cancels the active turn immediately instead of waiting for the current model call to return. Partial responses produced before interruption remain in session history, while a turn interrupted before any response restores its input for editing. [#1194](https://github.com/Datus-ai/Datus-agent/pull/1194)
- **DuckDB Version and In-Memory Catalog Fixes** - The DuckDB dependency is consistently pinned to 1.5.2 so extension and Iceberg behavior remains stable. `GET /api/v1/catalog/list` now correctly returns in-memory DuckDB datasources and their attached Iceberg REST catalogs. [#1184](https://github.com/Datus-ai/Datus-agent/pull/1184) [#1191](https://github.com/Datus-ai/Datus-agent/pull/1191)

**Upgrade Notes**

- **`!<sql>` Shortcut Replaced** - The `!` prefix no longer executes SQL. Press `Tab` to switch to `sql>` mode; `!` now runs agent tools or plugin CLIs, with tools taking precedence. [#1157](https://github.com/Datus-ai/Datus-agent/pull/1157) [#1186](https://github.com/Datus-ai/Datus-agent/pull/1186) [docs](https://docs.datus.ai/0.3/cli/execution_command/)
- **Semantic Adapter Version Requirements** - Datus Agent 0.3.9 requires `datus-semantic-core>=0.2.2`. Deployments that install adapters separately should use `datus-semantic-metricflow>=0.2.11`; OSI semantic-model deployments should use `datus-semantic-osi>=0.1.4` for matching multi-model and metric read/write behavior. [#1185](https://github.com/Datus-ai/Datus-agent/pull/1185) [datus-semantic-adapter#53](https://github.com/Datus-ai/datus-semantic-adapter/pull/53) [#56](https://github.com/Datus-ai/datus-semantic-adapter/pull/56)

### 0.3.8

**New Features**

- **[Experimental] Optional Metadata Full-Text Search** - Set `kb.search.mode: fts` to use LanceDB 0.34 native FTS with Chinese n-gram indexing for metadata retrieval. Vector search remains the default; FTS validates index compatibility strictly and supports incremental updates. [#1112](https://github.com/Datus-ai/Datus-agent/pull/1112) [#1141](https://github.com/Datus-ai/Datus-agent/pull/1141) [docs](https://docs.datus.ai/0.3/knowledge_base/metadata_fts/)
- **Semantic SQL History Profiler** - `gen_semantic_model` can use historical SQL and success-story SQL to collect column-usage evidence, data distributions, date spans, join coverage, and common filters for MetricFlow and OSI semantic authoring. The deeper profiling path is enabled for explicit profiling requests and can also be disabled explicitly. [#1082](https://github.com/Datus-ai/Datus-agent/pull/1082) [#1108](https://github.com/Datus-ai/Datus-agent/pull/1108) [docs](https://docs.datus.ai/0.3/subagent/gen_semantic_model/)
- **Project-Level, Spec-Aligned OSI Semantic Layer** - Semantic-model generation, metric generation, AskMetrics, querying, and BI bootstrap now use the project's active semantic adapter. OSI authoring uses the datasource's real SQL dialect, can sync a complete OSI document into the Knowledge Base in one call, and follows structural field roles: only fields with a `dimension` block are queryable dimensions, while primary and unique keys are transcribed from database constraints surfaced by `describe_table`. Metric authoring is isolated from semantic-model writes to prevent structural rewrites and concurrent overwrite. Projects without an explicit adapter still default to MetricFlow. [#1107](https://github.com/Datus-ai/Datus-agent/pull/1107) [#1120](https://github.com/Datus-ai/Datus-agent/pull/1120) [#1128](https://github.com/Datus-ai/Datus-agent/pull/1128) [#1131](https://github.com/Datus-ai/Datus-agent/pull/1131) [#1148](https://github.com/Datus-ai/Datus-agent/pull/1148) [#1160](https://github.com/Datus-ai/Datus-agent/pull/1160) [#1161](https://github.com/Datus-ai/Datus-agent/pull/1161) [datus-semantic-adapter#41](https://github.com/Datus-ai/datus-semantic-adapter/pull/41) [#42](https://github.com/Datus-ai/datus-semantic-adapter/pull/42) [#43](https://github.com/Datus-ai/datus-semantic-adapter/pull/43) [#50](https://github.com/Datus-ai/datus-semantic-adapter/pull/50) [semantic-layer docs](https://docs.datus.ai/0.3/configuration/semantic_layer/) [OSI adapter docs](https://docs.datus.ai/0.3/adapters/osi_semantic_adapter/)

**Enhancements**

- **First-Class Advanced Time Metrics** - Metric generation now authors cumulative, rolling-window, and fixed period-over-period variants as independent metrics instead of treating them as covered by a base metric. Semantic adapters add required `metric_time` grouping and return structured validation guidance, while generated OSI metrics receive the same business-domain `subject_path` behavior as MetricFlow metrics. [#1104](https://github.com/Datus-ai/Datus-agent/pull/1104) [#1111](https://github.com/Datus-ai/Datus-agent/pull/1111) [#1113](https://github.com/Datus-ai/Datus-agent/pull/1113) [#1124](https://github.com/Datus-ai/Datus-agent/pull/1124) [datus-semantic-adapter#38](https://github.com/Datus-ai/datus-semantic-adapter/pull/38) [#39](https://github.com/Datus-ai/datus-semantic-adapter/pull/39) [#40](https://github.com/Datus-ai/datus-semantic-adapter/pull/40)
- **Safer, Observable Bash Tooling** - `execute_command` is renamed to `bash` and now supports real shell pipelines, command-level allow/deny/ask rules, project allowlists, per-call timeouts, and process-group cleanup. Long output is archived with a recoverable preview, elapsed time remains visible while commands run, and commands that read stdin no longer hang the TUI. [#1092](https://github.com/Datus-ai/Datus-agent/pull/1092) [#1094](https://github.com/Datus-ai/Datus-agent/pull/1094) [#1103](https://github.com/Datus-ai/Datus-agent/pull/1103)
- **Consistent Semantic Artifact Refresh** - MetricFlow and OSI YAML can refresh `Observed profile` descriptions from stored table semantic profiles. Semantic models, table profiles, vector rows, and metrics are synchronized within the current artifact scope, and metric sync is now upsert-only so unrelated metrics in the same datasource are preserved. [#1090](https://github.com/Datus-ai/Datus-agent/pull/1090) [Knowledge Base API docs](https://docs.datus.ai/0.3/API/knowledge_base/) [semantic-model docs](https://docs.datus.ai/0.3/knowledge_base/semantic_model/)
- **Inline PEM Content for** `ssl_verify` - Model configuration can store CA certificate content directly instead of depending on a certificate file inside the runtime container. Native httpx paths use an in-memory `SSLContext`, while LiteLLM uses automatically cleaned, content-deduplicated temporary CA bundles. [#1102](https://github.com/Datus-ai/Datus-agent/pull/1102) [docs](https://docs.datus.ai/0.3/configuration/agent/)
- **Server-Side Web File Tools** - Web sessions under the `auto` and `dangerous` profiles run `write_file`, `edit_file`, and `delete_file` on the server, avoiding proxy timeouts when a browser tab is hidden, disconnected, or closed. SSE tool events now expose an explicit `proxied` state, while VS Code continues to use client-side proxy execution. [#1123](https://github.com/Datus-ai/Datus-agent/pull/1123)
- **Independent English and Chinese Documentation Sites** - English and Chinese docs now build as separate MkDocs sites with independent search indexes, version metadata, and canonical URLs. Chinese pages move to `/zh/<version>/`, preventing search results from mixing both languages. [#1152](https://github.com/Datus-ai/Datus-agent/pull/1152) [#1154](https://github.com/Datus-ai/Datus-agent/pull/1154) [docs](https://docs.datus.ai/0.3/develop/)

**Bug Fixes**

- **Database-Scoped Semantic Storage** - Semantic models now use full catalog/database/schema/table identities so same-named tables no longer overwrite each other; stale simple-id rows are cleaned up safely during later syncs. `datus-agent run --task_db_name` also preserves the physical database selected by the caller. [#1115](https://github.com/Datus-ai/Datus-agent/pull/1115) [#1127](https://github.com/Datus-ai/Datus-agent/pull/1127)
- **Recoverable Agent and Gateway Failures** - LLM stream failures return stable error codes and readable messages, missing required tool arguments produce retryable results instead of terminating the turn, and missing custom `gen_sql` prompts fall back to the latest built-in template. Slack and Feishu skip startup when credentials are absent, while invalid Slack credentials fail fast instead of reconnecting forever. [#1116](https://github.com/Datus-ai/Datus-agent/pull/1116) [#1117](https://github.com/Datus-ai/Datus-agent/pull/1117) [#1122](https://github.com/Datus-ai/Datus-agent/pull/1122) [#1134](https://github.com/Datus-ai/Datus-agent/pull/1134) [#1135](https://github.com/Datus-ai/Datus-agent/pull/1135) [#1137](https://github.com/Datus-ai/Datus-agent/pull/1137)
- **Runtime Dependency Compatibility** - Capped `openai` below 2.45.0 to avoid an `openai-agents==0.7.0` Usage-schema failure before every model call, and pinned pandas to 2.1.4 for compatibility with the Snowflake adapter while retaining LanceDB 0.34. [#1130](https://github.com/Datus-ai/Datus-agent/pull/1130) [#1136](https://github.com/Datus-ai/Datus-agent/pull/1136)

**Upgrade Notes**

- **Bash Tool Rename** - Custom subagent tool whitelists, MCP/tool calls, and permission rules that reference `execute_command` must migrate to `bash`; the permission identifier is `bash_tools.bash`. [#1092](https://github.com/Datus-ai/Datus-agent/pull/1092) [#1094](https://github.com/Datus-ai/Datus-agent/pull/1094)
- **Project-Level Semantic Adapter Selection** - OSI and custom semantic-format projects should move adapter selection to project-level semantic configuration. The old node-level semantic-format override no longer determines the authoring path; projects without configuration continue to use MetricFlow. [#1107](https://github.com/Datus-ai/Datus-agent/pull/1107) [#1120](https://github.com/Datus-ai/Datus-agent/pull/1120)
- **Semantic Adapter Versions** - Datus-agent 0.3.8 requires `datus-semantic-core>=0.2.1`. Deployments that install the MetricFlow adapter separately should use `datus-semantic-metricflow>=0.2.9`, and OSI authoring should use `datus-semantic-osi>=0.1.2` for the matching field-role and constraint behavior. [datus-semantic-adapter#50](https://github.com/Datus-ai/datus-semantic-adapter/pull/50)
- **FTS Index Bootstrap** - After setting `kb.search.mode: fts`, run one overwrite metadata bootstrap to create the FTS index. Existing vector data is not migrated automatically, and empty FTS results do not fall back to vector retrieval. [#1112](https://github.com/Datus-ai/Datus-agent/pull/1112)
- **Web File Permissions** - Under the Web `auto` profile, writes outside the workspace now require server-side permission confirmation; `dangerous` behavior is unchanged. [#1123](https://github.com/Datus-ai/Datus-agent/pull/1123)
- **Chinese Documentation URLs** - Chinese documentation moved from `/<version>/zh/...` to `/zh/<version>/...`; update external bookmarks and hard-coded links accordingly. [#1152](https://github.com/Datus-ai/Datus-agent/pull/1152) [#1154](https://github.com/Datus-ai/Datus-agent/pull/1154)

### 0.3.7

**New Features**

- **Unified Web Search and Fetch Tools** - Added `web_tool.web_search` / `web_tool.web_fetch` so the agent can search the web and fetch page content. The backend is selected automatically by the current model provider (Claude native `web_search`/`web_fetch`, OpenAI hosted search, or local Tavily), and results are normalized into one shared structure, so CLI/TUI rendering and the API / `datus -p` event payloads stay consistent regardless of the model. For example, Claude and GPT models prefer their own built-in search tools, models without a built-in search tool fall back to the local Tavily configuration, and without that configuration search is unavailable. [#1050](https://github.com/Datus-ai/Datus-agent/pull/1050) [#1068](https://github.com/Datus-ai/Datus-agent/pull/1068) [#1070](https://github.com/Datus-ai/Datus-agent/pull/1070) [#1081](https://github.com/Datus-ai/Datus-agent/pull/1081) [docs](https://docs.datus.ai/0.3/configuration/web_tool/)

**Enhancements**

- **Unified `execute_sql` Database Tool** - The previously separate `read_query` / `execute_ddl` / `execute_write` tools are merged into a single `execute_sql` that classifies each statement type and authorizes accordingly: read-only queries (SELECT/SHOW/EXPLAIN) pass automatically, while writes and DDL go through permission confirmation (auto-executed only when the permission mode is `dangerous`). The previous restriction on DDL statement types is also lifted, so statements like `CREATE DATABASE` / `TRUNCATE` / `MERGE` can run once confirmed. [#1062](https://github.com/Datus-ai/Datus-agent/pull/1062)
- **`list_tables` Returns Qualified Names** - List items changed from bare `table_name` to `qualified_name` (`[db.][schema.]table`), completing only the namespace levels the caller did not specify, which makes it easier to build valid follow-up query references across databases/schemas. [#1078](https://github.com/Datus-ai/Datus-agent/pull/1078)
- **Improved OSI Metric Generation and the AskMetrics Semantic Pipeline** - OSI semantic models are consolidated at the business-domain level, `describe_table` now syncs and displays a table-level semantic profile, and `ask_metrics` gains stronger metric discovery, cross-table join control, and cumulative/rolling metric querying. [#1061](https://github.com/Datus-ai/Datus-agent/pull/1061) [#1055](https://github.com/Datus-ai/Datus-agent/pull/1055) [docs](https://docs.datus.ai/0.3/adapters/osi_semantic_adapter/)
- **build-kb / init Scan All Text Files** - `/build-kb` and `/init` no longer scan by a fixed extension whitelist; text files are detected by content, so extension-less or uncommon-suffix text files are included, while binaries and oversized files (>~1MB) are skipped automatically. [#1059](https://github.com/Datus-ai/Datus-agent/pull/1059)
- **Readable Permission Prompts** - Tool arguments in permission confirmations are now rendered as markdown blocks (SQL as highlighted code blocks, nested structures as JSON blocks), making it much clearer what you are being asked to approve. [#1069](https://github.com/Datus-ai/Datus-agent/pull/1069)

**Bug Fixes**

- **Tool Failure Display and `write_file` Extensions** - Fixed failed tool executions still showing a green ✓ under the Claude native / Codex backends (now correctly shown as ✗); also removed the `write_file` extension whitelist so files like `.sh` / `.tf` can be written. [#1077](https://github.com/Datus-ai/Datus-agent/pull/1077)
- **catalog/list Scoped to the Datasource's Configured Databases** - `GET /api/v1/catalog/list` no longer lists every database on the server instance; it returns only the databases actually bound to the datasource. [#1064](https://github.com/Datus-ai/Datus-agent/pull/1064)
- **Runtime DB Context for Semantic Adapters** - The selected catalog/database/schema now travels through the API and agent as runtime DB context, and semantic adapter configuration plus SemanticTools are rebuilt automatically when the context switches. [#1066](https://github.com/Datus-ai/Datus-agent/pull/1066)
- **CLI Suppresses LiteLLM Console Logs** - LiteLLM INFO logs are now written to the Datus log file instead of leaking into the TUI. [#1071](https://github.com/Datus-ai/Datus-agent/pull/1071)

**Upgrade Notes**

- **Database SQL Tool Consolidation** - `read_query` / `execute_ddl` / `execute_write` are no longer exposed as separate agent/MCP tools; they are unified into a single `execute_sql`. Custom subagent tool whitelists or scripts referencing the old tool names must migrate to `execute_sql`. [#1062](https://github.com/Datus-ai/Datus-agent/pull/1062)

**Internal**

- **Web Frontend Proxies `delete_file`** - `delete_file` in web sessions is now proxied to the browser side for execution, consistent with `write_file` / `edit_file`, instead of running on the server filesystem. [#1080](https://github.com/Datus-ai/Datus-agent/pull/1080)
- **Metric Retrieval Hook and uid Column** - `tb_metrics` gains a `uid` column and a new metric retrieval hook so the SaaS Semantic Hub can track metric consumption; no end-user impact. [#1072](https://github.com/Datus-ai/Datus-agent/pull/1072)
- **Benchmark Provenance** - The Claude native execution loop now preserves structured tool results for benchmark provenance. [#1056](https://github.com/Datus-ai/Datus-agent/pull/1056)
- **Testing and Release** - Added a MetricFlow nightly integration test, fixed nightly/UT issues, and completed 0.3.6 release-note doc and link fixes plus release preparation. [#1076](https://github.com/Datus-ai/Datus-agent/pull/1076) [#1067](https://github.com/Datus-ai/Datus-agent/pull/1067) [#1065](https://github.com/Datus-ai/Datus-agent/pull/1065) [#1057](https://github.com/Datus-ai/Datus-agent/pull/1057) [#1054](https://github.com/Datus-ai/Datus-agent/pull/1054)

### 0.3.6

**Enhancements**

- **Scoped `/init` and `/build-kb` Runs** - `/init` now accepts optional scope text, and `/build-kb` can skip confirmation for clearly scoped or automated knowledge-base builds. [#1033](https://github.com/Datus-ai/Datus-agent/pull/1033) [init docs](https://docs.datus.ai/0.3/cli/init_command/) [build-kb docs](https://docs.datus.ai/0.3/cli/build_kb_command/)
- **Model-Level SSL Verification** - Model providers can set `ssl_verify` to `true`, `false`, or a CA bundle path for private CA and self-signed LLM endpoints; the model-level setting takes precedence over `SSL_VERIFY` and `SSL_CERT_FILE`. [#1043](https://github.com/Datus-ai/Datus-agent/pull/1043) [docs](https://docs.datus.ai/0.3/configuration/agent/)
- **Runtime Stack Dumps for API Diagnostics** - The API server can dump live async task stacks to logs with `SIGUSR1`, making production hangs easier to diagnose without stopping the process. [#1037](https://github.com/Datus-ai/Datus-agent/pull/1037)

**Bug Fixes**

- **Responsive Session and Catalog APIs** - Slow blocking filesystem or datasource calls in session and catalog endpoints now run off the event loop with bounded timeouts, so one slow request no longer stalls the API process. [#1036](https://github.com/Datus-ai/Datus-agent/pull/1036)
- **Datasource Overrides Preserve Database Context** - Fixed datasource names being treated as physical database names; chat requests now carry datasource overrides and database context separately through connection, gateway, subagent, and validation paths. [#1048](https://github.com/Datus-ai/Datus-agent/pull/1048)
- **Release and Test Stability** - The Prepare Release workflow now regenerates `uv.lock` before locked sync, and BIRD SQLite fixtures are isolated in temporary directories so tests no longer contaminate each other. [#1039](https://github.com/Datus-ai/Datus-agent/pull/1039) [#1047](https://github.com/Datus-ai/Datus-agent/pull/1047)

**Upgrade Notes**

- **Skill Execution** - Skills now execute through `load_skill`; the legacy `skill_execute_command` path and `allowed_commands` in skill config have been removed. [#1033](https://github.com/Datus-ai/Datus-agent/pull/1033)
- **Database Schema Tools** - `get_table_ddl` is no longer exposed as an agent/MCP tool. Use `describe_table` and `read_query` for schema and sample-data inspection. [#1031](https://github.com/Datus-ai/Datus-agent/pull/1031)

### 0.3.5

**New Features**

- **Strict OSI Semantic Authoring** - `gen_semantic_model` and `gen_metrics` can now enter strict OSI authoring mode based on the configured OSI adapter, generate OSI core YAML, validate and dry-run through the adapter, and sync queryable metrics back into the Knowledge Base without leaking MetricFlow-only fields into the source semantic model. [#1007](https://github.com/Datus-ai/Datus-agent/pull/1007) [docs](https://docs.datus.ai/0.3/adapters/osi_semantic_adapter/)
- **Metric Preview API** - Added endpoints for saved-metric dimension discovery and SQL preview, so the metric editor can list queryable dimensions, dry-run compile metric SQL, and return structured preflight feedback for incompatible dimension selections. [#992](https://github.com/Datus-ai/Datus-agent/pull/992)
- **Lightweight `/init` + new `/build-kb`** - `/init` is now a fast project scan that writes an `AGENTS.md` inventory plus file-based knowledge/memory stores, while expensive vector-indexed KB construction moves to `/build-kb` with optional file, table, datasource, or business-domain scope. The new built-in `storage-classify` skill routes semantic models, metrics, reference SQL, knowledge, memory, skills, and `AGENTS.md` updates to the right stores. [#997](https://github.com/Datus-ai/Datus-agent/pull/997) [#1022](https://github.com/Datus-ai/Datus-agent/pull/1022) [docs](https://docs.datus.ai/0.3/cli/build_kb_command/)

**Enhancements**

- **System Prompt Prefix Caching** - AgenticNode snapshots the system prompt on the first LLM call in a session and reuses that prefix on later turns to preserve Anthropic ephemeral cache / OpenAI prompt cache hits; runtime datasource context now travels through the user-turn `<system_reminder>`, and switching models rebuilds the snapshot. [#996](https://github.com/Datus-ai/Datus-agent/pull/996)
- **AskMetrics Query Flow Upgrade** - `ask_metrics` now supports optional final metric-result selection, full `query_metrics` result caching with compressed previews, and automatic expansion of current, previous-period, and delta metrics for period-over-period questions. [#1005](https://github.com/Datus-ai/Datus-agent/pull/1005) [docs](https://docs.datus.ai/0.3/subagent/ask_metrics/)
- **Period-Offset Metric Generation and Querying** - `gen_metrics` can generate `offset_window` derived metrics from LAG SQL, and `ask_metrics` uses offset metadata to select the matching time-grain dimension, reducing missing first-period results from grain mismatches. [#989](https://github.com/Datus-ai/Datus-agent/pull/989)
- **Non-Interactive Plan Mode** - `datus -p` adds `--plan-mode`, allowing print mode and benchmark runs to auto-confirm generated plans instead of blocking on manual confirmation. [#993](https://github.com/Datus-ai/Datus-agent/pull/993)

**Bug Fixes**

- **Concurrent Permission Prompts No Longer Block Each Other** - Permission prompt locks are now scoped per interaction broker instead of per event loop, so independent sessions and sub-agents sharing one API worker no longer hang behind another session's unanswered prompt while preserving one-prompt-at-a-time behavior within a run. [#1035](https://github.com/Datus-ai/Datus-agent/pull/1035)
- **Interactive API Sessions Stay Reachable During Config Churn** - `DatusServiceCache` now keeps a busy service instance alive when the `AgentConfig` fingerprint changes, preventing `/chat/user_interaction` replies from hitting a fresh empty task manager and returning `SESSION_NOT_FOUND`. [#1032](https://github.com/Datus-ai/Datus-agent/pull/1032)
- **Claude Native SDK Path Runs the Full Hook Lifecycle** - The Claude subscription OAuth token path now triggers permission, compact, generation, and lifecycle hooks consistently with the OpenAI Agents SDK Runner path. [#980](https://github.com/Datus-ai/Datus-agent/pull/980)
- **More Stable Metric Queryability and Preview** - Fixed metric preview returning datasource ids instead of physical databases, canonical `metric_time` evidence handling in the queryability publish gate, period-offset metric discovery instability, and authoring-format coupling in offset-derived metric bootstrap. [#1019](https://github.com/Datus-ai/Datus-agent/pull/1019) [#1018](https://github.com/Datus-ai/Datus-agent/pull/1018) [#1017](https://github.com/Datus-ai/Datus-agent/pull/1017) [#1011](https://github.com/Datus-ai/Datus-agent/pull/1011)
- **Anthropic SDK Auth Header Conflict** - Fixed duplicate `Authorization` headers when Anthropic SDK credentials fall back to environment variables. [#991](https://github.com/Datus-ai/Datus-agent/pull/991)
- **Readable Python 3.12 CLI Help** - Migrated `DBType`, `LLMProvider`, `EmbeddingProvider`, and `SQLType` to `StrEnum` so argparse help displays usable enum values instead of raw class names. [#1001](https://github.com/Datus-ai/Datus-agent/pull/1001)
- **Current Date for Non-DB Nodes** - Date injection is now separated from datasource catalog injection, so nodes without database tools such as `gen_visual_report` and `skill_creator` still receive current-date context in their system prompts. [#1026](https://github.com/Datus-ai/Datus-agent/pull/1026)
- **Legacy JSON Array User Messages Parse Correctly** - `extract_user_input()` now recognizes old JSON-array message content and no longer shows raw JSON strings in the Web sidebar. [#888](https://github.com/Datus-ai/Datus-agent/pull/888)
- **Background Tasks Drain on API Shutdown** - Fire-and-forget tasks are now registered and drained during FastAPI lifespan shutdown, with exceptions logged and `DatusServiceCache.shutdown()` called. [#1003](https://github.com/Datus-ai/Datus-agent/pull/1003)
- **Clean CLI Teardown** - Fixed a prompt_toolkit teardown race where `run_in_terminal_sync()` could leave an unawaited coroutine behind during loop shutdown. [#952](https://github.com/Datus-ai/Datus-agent/pull/952)
- **More Robust DBManager Connection State** - `DBManager` now tolerates nulled `_conn_dict` entries and logs `list_databases` tracebacks, reducing connection-state failures in long-running sessions. [#994](https://github.com/Datus-ai/Datus-agent/pull/994)

### 0.3.4

**New Features**

- **AskMetrics Subagent** - A dedicated metric QA agent for KPI, trend, group-by, and attribution questions that reaches for metric-specific tools and prompts instead of raw SQL, with customizable routing, templates, and tools. [#954](https://github.com/Datus-ai/Datus-agent/pull/954) [docs](https://docs.datus.ai/0.3/subagent/ask_metrics/)
- **OpenRouter Provider** - Point a single `OPENROUTER_API_KEY` at the full vendor/model catalog; the `/model` picker now has search filtering and hides the non-canonical `-fast` Claude aliases. [#973](https://github.com/Datus-ai/Datus-agent/pull/973) [#936](https://github.com/Datus-ai/Datus-agent/pull/936) [docs](https://docs.datus.ai/0.3/cli/model_command/)
- **Self-Update Commands** - `datus upgrade` / `datus update` check for and install new versions of your `datus-*` packages from the CLI; interactive sessions flag new versions on startup, and `--check` looks without installing. [#949](https://github.com/Datus-ai/Datus-agent/pull/949)
- **Orchestrator Tools in Print Mode** - `--orchestrator-tools` lets an external orchestrator request issue comments, status updates, human input, blocked flags, and mission completion through proxy tools, with each tool's strict JSON schema preserved. [#950](https://github.com/Datus-ai/Datus-agent/pull/950)

**Enhancements**

- **Queryable Metrics by Default** - Metric generation now extracts a queryability contract and validates it with `query_metrics(dry_run=True)`, so you no longer get metrics that are structurally valid but cannot actually be queried at the original grain. [#943](https://github.com/Datus-ai/Datus-agent/pull/943) [#962](https://github.com/Datus-ai/Datus-agent/pull/962)
- **Scoped Agent Memory** - Each agent gets a per-agent 2000-byte `MEMORY.md` that is write-only through `add_memory` / `edit_memory`; sub-agents inherit it read-only. [#975](https://github.com/Datus-ai/Datus-agent/pull/975) [docs](https://docs.datus.ai/0.3/integration/memory/)
- **Built-in Knowledge Extraction** - External knowledge generation moved off the old `ext_knowledge` vector subsystem to the built-in `extract-knowledge` skill, trimming legacy storage and tooling while keeping the knowledge-base API. [#932](https://github.com/Datus-ai/Datus-agent/pull/932)
- **Stronger Snowflake Support** - Snowflake setups now accept inline PEM private keys, reject unsupported catalog params, and normalize time-grain queries across the DB and MetricFlow adapters; docs clarify that password and private key are mutually exclusive, warehouse is required, and catalog usually should not be set. [#937](https://github.com/Datus-ai/Datus-agent/pull/937) [datus-db-adapters#70](https://github.com/Datus-ai/datus-db-adapters/pull/70) [datus-db-adapters#72](https://github.com/Datus-ai/datus-db-adapters/pull/72) [datus-semantic-adapter#27](https://github.com/Datus-ai/datus-semantic-adapter/pull/27) [datus-semantic-adapter#28](https://github.com/Datus-ai/datus-semantic-adapter/pull/28) [datus-semantic-adapter#29](https://github.com/Datus-ai/datus-semantic-adapter/pull/29) [docs](https://docs.datus.ai/0.3/configuration/datasources/)
- **Unified `gen_sql` Naming** - The SQL-generation node, workflow, config, CLI command (`/gen_sql`), prompt templates, and sub-agent name now share one consistent `gen_sql` naming; projects on the old `generate_sql` / `sql_system` config should migrate. [#935](https://github.com/Datus-ai/Datus-agent/pull/935) [docs](https://docs.datus.ai/0.3/configuration/nodes/)
- **Configurable Metrics Batch Size** - `bootstrap-kb --components metrics` adds `--metrics-batch-size`; set it to `1` when you need per-success-story provenance, or keep the default of `5` for the original throughput. [#976](https://github.com/Datus-ai/Datus-agent/pull/976)

**Bug Fixes**

- **Datasource-Isolated Metrics Bootstrap** - Metrics bootstrap now isolates rows per datasource in multi-datasource projects, so `overwrite` no longer deletes another datasource's KB data, with hardened MetricFlow YAML merge, batch refresh, final metric de-duplication, and CLI long-output truncation. [#974](https://github.com/Datus-ai/Datus-agent/pull/974)
- **Robust Semantic Metric Query & Validation** - Snowflake table coordinates now reach semantic-model generation prompts, multi-metric dimension compatibility gets a preflight with split suggestions, temporary YAML validation no longer scans unrelated parent directories, and non-string / nullable PyArrow results display safely. [#941](https://github.com/Datus-ai/Datus-agent/pull/941) [#946](https://github.com/Datus-ai/Datus-agent/pull/946)
- **Cross-Datasource Subject Node Migration** - Upgrading older SQLite storage migrates the stale `subject_nodes` UNIQUE constraint so same-named subject nodes can coexist across datasources while staying de-duplicated within one. [#964](https://github.com/Datus-ai/Datus-agent/pull/964)
- **One Datasource, Multiple Databases** - A single datasource can now route to multiple databases — file-glob datasources, benchmark tasks, `/database` switching, DB tools, and node execution all select the connection by `(datasource, database)`, and benchmark SQL tasks can name their datasource explicitly. [#961](https://github.com/Datus-ai/Datus-agent/pull/961) [#934](https://github.com/Datus-ai/Datus-agent/pull/934) [datus-db-adapters#71](https://github.com/Datus-ai/datus-db-adapters/pull/71)

### 0.3.3

**New Features**

- **Automatic Session Compaction** - Long conversations now clean up context automatically, reducing interruptions when the context fills up. As a conversation grows, older tool-call records are archived to disk while the active task stays in context; near the limit (about 90%), Datus summarizes the session and keeps the run moving. The `/compact` command also shows progress and a summary panel, with full history persisted for restore and review. [#871](https://github.com/Datus-ai/Datus-agent/pull/871) [#919](https://github.com/Datus-ai/Datus-agent/pull/919) [#933](https://github.com/Datus-ai/Datus-agent/pull/933) [docs](https://docs.datus.ai/0.3/configuration/compact/)
- **Live Token Usage** - Model responses now show newly used and cumulative tokens as they stream, while the status bar tracks current context usage and total capacity. Usage history is saved with the session for restore, cost review, and context audits. [#920](https://github.com/Datus-ai/Datus-agent/pull/920)

**Enhancements**

- **Snowflake Key-Pair Authentication** - Snowflake setups with MFA can now use RSA key-pair authentication instead of passwords. Configure `private_key_file`, optional `private_key_file_pwd`, and `role`; the same credentials are used for SQL execution and MetricFlow metric generation, validation, and querying, with credentials redacted from logs. [#926](https://github.com/Datus-ai/Datus-agent/pull/926) [datus-db-adapters#66](https://github.com/Datus-ai/datus-db-adapters/pull/66) [datus-db-adapters#67](https://github.com/Datus-ai/datus-db-adapters/pull/67) [datus-semantic-adapter#25](https://github.com/Datus-ai/datus-semantic-adapter/pull/25) [docs](https://docs.datus.ai/0.3/configuration/datasources/)
- **Offline Embedding Fallback** - Datus no longer stalls on embedding model downloads in offline, intranet, or Hugging Face-blocked environments. Context search and `@` reference autocomplete temporarily degrade with diagnostics for the model name, cache path, environment variables, and fix steps; database tools and normal chat continue to work. The docs also cover pre-caching models or using an OpenAI-compatible embedding service for offline deployments. [#870](https://github.com/Datus-ai/Datus-agent/pull/870)
- **Codex Prompt Cache Optimization** - When using the ChatGPT subscription-backed Codex backend, multi-step runs can now reuse prompt cache like the official client, reducing wait time and token cost. [#918](https://github.com/Datus-ai/Datus-agent/pull/918)
- **Multi-Turn `datus -p` and `--resume`** - Print mode can now restore and continue a specific session. Use `datus -p '...' --resume <session_id>` to continue from the command line; REPL and API chat also support `--resume` for existing sessions. [#914](https://github.com/Datus-ai/Datus-agent/pull/914)

**Bug Fixes**

- **Custom Ask Subagents Honor Tool Whitelists** - `ask_report` / `ask_dashboard` now only see tools allowed by the subagent's `tools` whitelist. Unauthorized database, bash, and skill tools are no longer exposed to the model, and prompts no longer include the full chat tool directory, reducing unauthorized-tool and context-pollution risk. [#877](https://github.com/Datus-ai/Datus-agent/pull/877) [#878](https://github.com/Datus-ai/Datus-agent/pull/878) [#881](https://github.com/Datus-ai/Datus-agent/pull/881)

### 0.3.2

**New Features**

- **Agent Observability (Configurable Tracing)** - Turn on `agent.observability.tracing` to export run traces to Langfuse, LangSmith, Datadog, Braintrust, or a generic OTLP collector. Optionally capture run content and redact sensitive data, and get stable trace references plus runtime trace grouping that tie benchmark, bootstrap, CLI, and chat runs into a single trace for easy correlation and debugging. [#833](https://github.com/Datus-ai/Datus-agent/pull/833) [#864](https://github.com/Datus-ai/Datus-agent/pull/864) [docs](https://docs.datus.ai/0.3/develop/observability/)
- **Visual Artifacts: Dashboard Support** - The new `gen_visual_dashboard` generates dashboard-style HTML (multi-chart card layouts) right from Chat, just like `gen_visual_report`, with **local interactive preview served by `datus --web`** — filters re-run live against your database, no SaaS backend required. Report and dashboard generation is also noticeably better: cleaner layouts, more reliable chart rendering (concurrent multi-chart queries to DuckDB no longer race), consistent use of the runtime ChartCard primitive, more accurate underlying data queries, support for more complex reports, and multi-round refinement. The compiled HTML's absolute path is now surfaced in the CLI message stream, so you can reopen the artifact after closing the browser tab. [#829](https://github.com/Datus-ai/Datus-agent/pull/829) [#835](https://github.com/Datus-ai/Datus-agent/pull/835) [#842](https://github.com/Datus-ai/Datus-agent/pull/842) [#847](https://github.com/Datus-ai/Datus-agent/pull/847) [#848](https://github.com/Datus-ai/Datus-agent/pull/848) [#849](https://github.com/Datus-ai/Datus-agent/pull/849) [#853](https://github.com/Datus-ai/Datus-agent/pull/853) [#855](https://github.com/Datus-ai/Datus-agent/pull/855) [#863](https://github.com/Datus-ai/Datus-agent/pull/863) [#866](https://github.com/Datus-ai/Datus-agent/pull/866) [#867](https://github.com/Datus-ai/Datus-agent/pull/867) [#869](https://github.com/Datus-ai/Datus-agent/pull/869) [#894](https://github.com/Datus-ai/Datus-agent/pull/894) [#895](https://github.com/Datus-ai/Datus-agent/pull/895) [#901](https://github.com/Datus-ai/Datus-agent/pull/901) [#905](https://github.com/Datus-ai/Datus-agent/pull/905) [#907](https://github.com/Datus-ai/Datus-agent/pull/907) [docs](https://docs.datus.ai/0.3/subagent/gen_visual_dashboard/)
- **Mid-Run User Input** - Send additional instructions while an agent run is still streaming — type in the CLI/TUI or POST to the API; the text is picked up on the model's next step, saved to the session, and shown live as it is inserted, without interrupting the run. [#824](https://github.com/Datus-ai/Datus-agent/pull/824)

**Enhancements**

- **Semantic SQL Metric Extraction** - When mining metrics from historical SQL, Datus tells apart brand-new metrics, metrics derived from existing ones, and plain references to existing metrics, so it won't create duplicates; it also keeps time grain, filters, and literal values. Supported metric types include count, distinct count, sum, average, min/max, conditional (filtered), ratio, expression, cumulative, and derived; for multi-table cases (cross-table calculations, non-equi joins, unions) it first combines the data into a single source and then defines metrics on top. End-to-end verified on a real warehouse (StarRocks): the generated metrics return the same values as the original SQL. [#811](https://github.com/Datus-ai/Datus-agent/pull/811)
- **Smoother CLI Chat & Streaming** - Fixes a duplicated last paragraph in the terminal when streaming through Claude's native API (plus a related session-resume parsing fix); chat history now renders through one unified path, so history, resume/rewind, and mid-run user inserts all display consistently, with user messages shown in a bordered panel for clearer separation. [#837](https://github.com/Datus-ai/Datus-agent/pull/837) [#852](https://github.com/Datus-ai/Datus-agent/pull/852)

**Bug Fixes**

- **Phased Semantic-Model Validation** - A semantic model can be validated before any metrics exist: the expected "no metrics yet" issue no longer aborts the flow, while genuine model errors still fail validation. [#827](https://github.com/Datus-ai/Datus-agent/pull/827) [#850](https://github.com/Datus-ai/Datus-agent/pull/850)
- **Reliable Bootstrap Result Handling** - Bootstrap flows now correctly recognize each step's generation result (including failures), so successful output is no longer dropped and failures are no longer silently swallowed. [#831](https://github.com/Datus-ai/Datus-agent/pull/831)
- **Reference SQL Summary Path Resolution** - Generated reference-SQL summary paths now resolve correctly across the different path forms; out-of-sandbox paths are safely skipped instead of crashing. [#840](https://github.com/Datus-ai/Datus-agent/pull/840)
- **Print Mode No Longer Hangs on Permission Prompts** - `datus -p` (the non-interactive print mode, used in CI and scripting) now runs under the workflow execution mode and dangerous profile — consistent with `/bootstrap` and other non-interactive flows — so ASK/EXTERNAL permission prompts that previously blocked waiting for a human responder short-circuit cleanly. [#891](https://github.com/Datus-ai/Datus-agent/pull/891)

### 0.3.1

**New Features**

- **HTML Report Generation** - New `gen_visual_report` subagent turns a question, a metric reference, or your own SQL into a self-contained HTML report (KPI cards, charts, tables, narrative) with section-by-section editing so you can refine a single chart without rewriting the whole report. [#783](https://github.com/Datus-ai/Datus-agent/pull/783) [#821](https://github.com/Datus-ai/Datus-agent/pull/821) [docs](https://docs.datus.ai/0.3/subagent/gen_visual_report/)
- **Persistent Plan Mode** - Plan Mode now writes `plan.md` to disk and restores it on session resume, so closing the CLI mid-plan no longer loses your work. [#772](https://github.com/Datus-ai/Datus-agent/pull/772) [docs](https://docs.datus.ai/0.3/cli/plan_mode/)
- **CLI / TUI Polish** - Live todo sidebar tracks task progress at a glance, plus an inline command wizard, scroll-back search, mouse-drag selection copy, and a draggable scrollbar for a more native terminal feel. [#772](https://github.com/Datus-ai/Datus-agent/pull/772)

**Enhancements**

- **`/permission` Command** - Renamed `/profile` to `/permission`, with `normal` / `auto` / `dangerous` modes for matching different development workflows. [#769](https://github.com/Datus-ai/Datus-agent/pull/769) [docs](https://docs.datus.ai/0.3/cli/reference/)
- **Custom Subagent Management** - Custom subagents can now be deleted via API or TUI, and the available-tools list per agent type is returned by a single backend source so SaaS and standalone UIs build and edit subagents consistently. [#807](https://github.com/Datus-ai/Datus-agent/pull/807) [#812](https://github.com/Datus-ai/Datus-agent/pull/812) [docs](https://docs.datus.ai/0.3/subagent/customized_subagent/)
- **Per-Request Permission Mode** - Chat requests can pick `normal` / `auto` / `dangerous` per call, so multi-tenant SaaS deployments stop polluting a shared default. [#822](https://github.com/Datus-ai/Datus-agent/pull/822) [docs](https://docs.datus.ai/0.3/integration/skills/)

**Bug Fixes**

- **Claude / Anthropic Parameter Conflict** - Requests on the Claude / Anthropic route no longer fail when both `temperature` and `top_p` are sent in the same call. [#817](https://github.com/Datus-ai/Datus-agent/pull/817)
- **Metric ID Collision Under Missing Subject Path** - Same-named metrics across different subject trees now stay distinct when `subject_path` was previously absent from the metric id. [#819](https://github.com/Datus-ai/Datus-agent/pull/819)

### 0.3.0

**New Features**

***Datus API***

- **FastAPI REST API** - Layered service/model REST API with CLI entry, streaming Chat, task tracking, SQL execution stop, multi-select `ask_user`, success story persistence, knowledge base bootstrap, and request-side proxy source / interactive mode controls. [#520](https://github.com/Datus-ai/Datus-agent/pull/520) [#538](https://github.com/Datus-ai/Datus-agent/pull/538) [#539](https://github.com/Datus-ai/Datus-agent/pull/539) [#551](https://github.com/Datus-ai/Datus-agent/pull/551) [#553](https://github.com/Datus-ai/Datus-agent/pull/553) [#555](https://github.com/Datus-ai/Datus-agent/pull/555) [#606](https://github.com/Datus-ai/Datus-agent/pull/606) [#610](https://github.com/Datus-ai/Datus-agent/pull/610) [docs](https://docs.datus.ai/0.3/API/introduction/)
- **Model Discovery API** - Model discovery, per-request model override, current model metadata, and ISO-8601 UTC timestamps. [#643](https://github.com/Datus-ai/Datus-agent/pull/643) [#649](https://github.com/Datus-ai/Datus-agent/pull/649) [#700](https://github.com/Datus-ai/Datus-agent/pull/700) [docs](https://docs.datus.ai/0.3/API/models/)
- **Chart Recommendation & Visualization API** - Generate dashboard-ready visualizations from Datus Chat and external applications. [#545](https://github.com/Datus-ai/Datus-agent/pull/545) [docs](https://docs.datus.ai/0.3/getting_started/dashboard_copilot/)

***Datus Chat & IM Gateways***

- **Datus Chat (FastAPI Chatbot)** - Replaced the legacy Streamlit chatbot with FastAPI + `@datus/web-chatbot`, adding the Datus Chat module. [#543](https://github.com/Datus-ai/Datus-agent/pull/543) [#554](https://github.com/Datus-ai/Datus-agent/pull/554) [docs](https://docs.datus.ai/0.3/web_chatbot/introduction/)
- **Slack & Feishu/Lark Gateways** - New IM gateways with channel configuration, daemon mode, streaming replies, and feedback actions; `datus-claw` renamed to `datus-gateway`. [#559](https://github.com/Datus-ai/Datus-agent/pull/559) [#562](https://github.com/Datus-ai/Datus-agent/pull/562) [#565](https://github.com/Datus-ai/Datus-agent/pull/565) [#616](https://github.com/Datus-ai/Datus-agent/pull/616) [#623](https://github.com/Datus-ai/Datus-agent/pull/623) [#593](https://github.com/Datus-ai/Datus-agent/pull/593) [docs](https://docs.datus.ai/0.3/gateway/introduction/)

***Project & Workspace Configuration***

- **Project-aware Configure/Init Flow** - Split `setup` into project-aware `configure`/`init` flows with project-level `.datus/config.yml`, project memory, automatic datasource/service setup, and a redesigned `.datus` directory. [#542](https://github.com/Datus-ai/Datus-agent/pull/542) [#578](https://github.com/Datus-ai/Datus-agent/pull/578) [#592](https://github.com/Datus-ai/Datus-agent/pull/592) [#608](https://github.com/Datus-ai/Datus-agent/pull/608) [docs](https://docs.datus.ai/0.3/cli/init_command/)
- **Unified Runtime Services Config** - Unified configuration around `services.datasources`, `services.bi_platforms`, semantic layer, and scheduler; CLI now uses `--datasource`. [#614](https://github.com/Datus-ai/Datus-agent/pull/614) [#633](https://github.com/Datus-ai/Datus-agent/pull/633) [#636](https://github.com/Datus-ai/Datus-agent/pull/636) [#642](https://github.com/Datus-ai/Datus-agent/pull/642) [docs](https://docs.datus.ai/0.3/configuration/datasources/)
- **One-line Installer** - New Linux/macOS `curl | sh` install script with refreshed quickstart and service docs. [#613](https://github.com/Datus-ai/Datus-agent/pull/613) [#611](https://github.com/Datus-ai/Datus-agent/pull/611) [#667](https://github.com/Datus-ai/Datus-agent/pull/667) [docs](https://docs.datus.ai/0.3/getting_started/Quickstart/)

***CLI Experience***

- **Unified `/` Command Prefix** - All interactive commands moved to `/` prefix; added `/model`, `/skill`, `/mcp`, `/agent`, `/subagent`, interactive input, and a streaming `/bootstrap` TUI. [#621](https://github.com/Datus-ai/Datus-agent/pull/621) [#635](https://github.com/Datus-ai/Datus-agent/pull/635) [#650](https://github.com/Datus-ai/Datus-agent/pull/650) [#655](https://github.com/Datus-ai/Datus-agent/pull/655) [#656](https://github.com/Datus-ai/Datus-agent/pull/656) [#659](https://github.com/Datus-ai/Datus-agent/pull/659) [#683](https://github.com/Datus-ai/Datus-agent/pull/683) [docs](https://docs.datus.ai/0.3/cli/reference/)
- **`/language` and `/effort` Commands** - Pin response language with `/language`, control reasoning effort with `/effort`, plus `/<service>.<method>` dispatch for read-only service calls. [#641](https://github.com/Datus-ai/Datus-agent/pull/641) [#653](https://github.com/Datus-ai/Datus-agent/pull/653) [#631](https://github.com/Datus-ai/Datus-agent/pull/631) [docs](https://docs.datus.ai/0.3/cli/language_command/)
- **CLI Print Mode & UX Polish** - Print mode, proxy tools, reworked bottom status bar, fixed streaming/tool status line, improved markdown streaming, and restored `@` reference auto-completion. [#489](https://github.com/Datus-ai/Datus-agent/pull/489) [#501](https://github.com/Datus-ai/Datus-agent/pull/501) [#583](https://github.com/Datus-ai/Datus-agent/pull/583) [#586](https://github.com/Datus-ai/Datus-agent/pull/586) [#654](https://github.com/Datus-ai/Datus-agent/pull/654) [#664](https://github.com/Datus-ai/Datus-agent/pull/664) [#661](https://github.com/Datus-ai/Datus-agent/pull/661) [#662](https://github.com/Datus-ai/Datus-agent/pull/662) [docs](https://docs.datus.ai/0.3/cli/introduction/)
- **New Model & Plan Providers** - Codex OAuth, Claude Subscription, Coding Plan, OpenRouter, MiniMax, GLM, BigModel, Z.AI support, with rebuilt provider-based model configuration and provider catalog. [#487](https://github.com/Datus-ai/Datus-agent/pull/487) [#635](https://github.com/Datus-ai/Datus-agent/pull/635) [#687](https://github.com/Datus-ai/Datus-agent/pull/687) [#693](https://github.com/Datus-ai/Datus-agent/pull/693) [docs](https://docs.datus.ai/0.3/cli/model_command/)
- **Permission Profiles** - New `normal` / `auto` / `dangerous` permission profiles with subagent-aware permission hooks; safe discovery tools relaxed in normal mode. [#646](https://github.com/Datus-ai/Datus-agent/pull/646) [#652](https://github.com/Datus-ai/Datus-agent/pull/652) [docs](https://docs.datus.ai/0.3/integration/skills/)

***Data Engineering Subagents & Skills***

- **Data Engineering Agents & Skills** - Built-in agents and skills for cross-database migration, ETL/job generation, scheduler workflows, table generation, dashboard generation, and BI/scheduler orchestration. [#494](https://github.com/Datus-ai/Datus-agent/pull/494) [#525](https://github.com/Datus-ai/Datus-agent/pull/525) [#564](https://github.com/Datus-ai/Datus-agent/pull/564) [#575](https://github.com/Datus-ai/Datus-agent/pull/575) [#580](https://github.com/Datus-ai/Datus-agent/pull/580) [#639](https://github.com/Datus-ai/Datus-agent/pull/639) [docs](https://docs.datus.ai/0.3/subagent/builtin_subagents/)
- **Deliverable Validation Hooks** - Table deliverable validation hook, shared deliverable node, validation skills, and a publish gate for semantic/metric generation. [#657](https://github.com/Datus-ai/Datus-agent/pull/657) [#663](https://github.com/Datus-ai/Datus-agent/pull/663) [#665](https://github.com/Datus-ai/Datus-agent/pull/665) [docs](https://docs.datus.ai/0.3/integration/validation/)
- **Natural-language Metrics & Skill Creator** - Natural-language metric creation, wheel-bundled built-in skills, skill frontmatter scope, and a `skill-creator` subagent for interactive skill authoring. [#504](https://github.com/Datus-ai/Datus-agent/pull/504) [#526](https://github.com/Datus-ai/Datus-agent/pull/526) [#627](https://github.com/Datus-ai/Datus-agent/pull/627) [#645](https://github.com/Datus-ai/Datus-agent/pull/645) [#676](https://github.com/Datus-ai/Datus-agent/pull/676) [docs](https://docs.datus.ai/0.3/subagent/customized_subagent/)

***Memory & Reference Template***

- **Auto Memory** - New `MEMORY.md`-based Auto Memory with an emergent topic tree, empty-memory prompt, and project/session isolation. [#498](https://github.com/Datus-ai/Datus-agent/pull/498) [#620](https://github.com/Datus-ai/Datus-agent/pull/620) [#595](https://github.com/Datus-ai/Datus-agent/pull/595) [#523](https://github.com/Datus-ai/Datus-agent/pull/523) [#594](https://github.com/Datus-ai/Datus-agent/pull/594) [docs](https://docs.datus.ai/0.3/integration/memory/)
- **Reference Template** - New Reference Template mechanism, with bootstrap reference template parsing fixes. [#508](https://github.com/Datus-ai/Datus-agent/pull/508) [#574](https://github.com/Datus-ai/Datus-agent/pull/574) [#677](https://github.com/Datus-ai/Datus-agent/pull/677) [docs](https://docs.datus.ai/0.3/knowledge_base/reference_template/)

***Ecosystem & Adapters***

- **Datus Studio (VSCode Extension)** - Official VSCode extension that brings Datus into the IDE: Object Explorer (Catalog/Context trees), SubAgent wizard, Datus Chat panel with `@`-references, plan mode, datasource/subagent switching, SQL Result & AI Chart panel (ECharts), and workspace-scoped FileSystem tools. Connects to any Datus-agent Web Server (`datus-cli --web`) via a single Endpoint. [#713](https://github.com/Datus-ai/Datus-agent/pull/713) [#717](https://github.com/Datus-ai/Datus-agent/pull/717) [docs](https://docs.datus.ai/0.3/vscode_extension/introduction/)
- **Database Adapters: Greenplum & Migration Mixin** - `datus-db-adapters` added Greenplum, improved metadata robustness, thread-safe connector isolation, dialect-specific identifier quoting, and a `MigrationTargetMixin` for migration workflows. [datus-db-adapters#40](https://github.com/Datus-ai/datus-db-adapters/pull/40) [#43](https://github.com/Datus-ai/datus-db-adapters/pull/43) [#45](https://github.com/Datus-ai/datus-db-adapters/pull/45) [#46](https://github.com/Datus-ai/datus-db-adapters/pull/46) [#47](https://github.com/Datus-ai/datus-db-adapters/pull/47) [#48](https://github.com/Datus-ai/datus-db-adapters/pull/48) [docs](https://docs.datus.ai/0.3/adapters/db_adapters/)
- **BI Adapters: Superset & Grafana** - New `datus-bi-core` with Superset and Grafana adapters, list API, chart data retrieval, dashboard/chart write validation, paginated envelope, datasource metadata fixes, and dashboard layout improvements. [datus-bi-adapters#1](https://github.com/Datus-ai/datus-bi-adapters/pull/1) [#2](https://github.com/Datus-ai/datus-bi-adapters/pull/2) [#3](https://github.com/Datus-ai/datus-bi-adapters/pull/3) [#7](https://github.com/Datus-ai/datus-bi-adapters/pull/7) [#8](https://github.com/Datus-ai/datus-bi-adapters/pull/8) [#9](https://github.com/Datus-ai/datus-bi-adapters/pull/9) [docs](https://docs.datus.ai/0.3/adapters/bi_adapters/)
- **Scheduler Adapters: Airflow** - New `datus-scheduler-core` and Airflow adapter with DuckDB DAG execution, multi-tenant DAG folder, job/run list result envelope, and inactive DAG deletion semantics; published as `datus-scheduler-airflow` 0.1.2. [datus-scheduler-adapters#2](https://github.com/Datus-ai/datus-scheduler-adapters/pull/2) [#3](https://github.com/Datus-ai/datus-scheduler-adapters/pull/3) [#4](https://github.com/Datus-ai/datus-scheduler-adapters/pull/4) [#8](https://github.com/Datus-ai/datus-scheduler-adapters/pull/8) [#9](https://github.com/Datus-ai/datus-scheduler-adapters/pull/9) [docs](https://docs.datus.ai/0.3/adapters/scheduler_adapters/)
- **Semantic Adapter Split** - `datus-semantic-adapter` split out `datus-semantic-core` and migrated the MetricFlow adapter, with dict config injection, adapter contract tests, datasource terminology, configurable semantic model paths, and stricter MetricFlow validation. [datus-semantic-adapter#6](https://github.com/Datus-ai/datus-semantic-adapter/pull/6) [#7](https://github.com/Datus-ai/datus-semantic-adapter/pull/7) [#9](https://github.com/Datus-ai/datus-semantic-adapter/pull/9) [#10](https://github.com/Datus-ai/datus-semantic-adapter/pull/10) [docs](https://docs.datus.ai/0.3/adapters/semantic_adapters/)

**Enhancements**

- **Streaming & Session Stability** - Fixed and enhanced web/chat/gateway streaming, compact/resume, group chat thread handling, Feishu permissions, Slack replies, API node creation, session persistence, and timestamp formats. [#531](https://github.com/Datus-ai/Datus-agent/pull/531) [#548](https://github.com/Datus-ai/Datus-agent/pull/548) [#567](https://github.com/Datus-ai/Datus-agent/pull/567) [#568](https://github.com/Datus-ai/Datus-agent/pull/568) [#638](https://github.com/Datus-ai/Datus-agent/pull/638) [#674](https://github.com/Datus-ai/Datus-agent/pull/674) [#680](https://github.com/Datus-ai/Datus-agent/pull/680) [#689](https://github.com/Datus-ai/Datus-agent/pull/689) [#700](https://github.com/Datus-ai/Datus-agent/pull/700) [docs](https://docs.datus.ai/0.3/API/chat/)
- **Generation Stability** - Improved semantic, metric, reference-template, dashboard, SQL prompt, and query-metric generation. [#596](https://github.com/Datus-ai/Datus-agent/pull/596) [#604](https://github.com/Datus-ai/Datus-agent/pull/604) [#690](https://github.com/Datus-ai/Datus-agent/pull/690) [#691](https://github.com/Datus-ai/Datus-agent/pull/691) [#692](https://github.com/Datus-ai/Datus-agent/pull/692) [#697](https://github.com/Datus-ai/Datus-agent/pull/697) [docs](https://docs.datus.ai/0.3/subagent/gen_semantic_model/)
- **Filesystem & Data Isolation** - Strengthened via `filesystem_strict`, project-root zone policy, safe search, credential redaction, and strict FuncTool result handling. [#588](https://github.com/Datus-ai/Datus-agent/pull/588) [#597](https://github.com/Datus-ai/Datus-agent/pull/597) [#603](https://github.com/Datus-ai/Datus-agent/pull/603) [#681](https://github.com/Datus-ai/Datus-agent/pull/681) [#694](https://github.com/Datus-ai/Datus-agent/pull/694) [docs](https://docs.datus.ai/0.3/configuration/agent/)
- **Storage Refactor** - Unified `datus_db`, datasource isolation, singleton registry, pluggable RDB/vector backends, and PostgreSQL support via `datus-storage-postgresql`. [#493](https://github.com/Datus-ai/Datus-agent/pull/493) [#499](https://github.com/Datus-ai/Datus-agent/pull/499) [docs](https://docs.datus.ai/0.3/configuration/storage/)
- **CI Restructure** - Split PR acceptance and nightly pipelines, added docker-backed adapter integration tests and a test-quality audit workflow, and resolved multiple nightly/unit/integration regressions. [#589](https://github.com/Datus-ai/Datus-agent/pull/589) [#600](https://github.com/Datus-ai/Datus-agent/pull/600) [#601](https://github.com/Datus-ai/Datus-agent/pull/601) [#634](https://github.com/Datus-ai/Datus-agent/pull/634)

**Documentation**

- **REST API, IM Gateway & CLI Docs** - New docs for REST API deployment / chat / KB / models, Slack & Feishu IM gateways, and `/model` / `/language` / `/effort` / `/init` / `/bootstrap` / service / `--datasource` flows. [docs](https://docs.datus.ai/0.3/API/deployment/)
- **Configuration Docs** - Added datasources, semantic layer, BI platforms, schedulers, and PostgreSQL-backed storage configuration docs. [docs](https://docs.datus.ai/0.3/configuration/datasources/)
- **Subagent Docs** - Dashboard generation, table generation, scheduler workflow, data pipeline, metrics, semantic model, and SQL summary subagent docs. [docs](https://docs.datus.ai/0.3/subagent/builtin_subagents/)
- **Adapter, Memory & Reference Template Docs** - Refreshed adapter, memory, reference template, quickstart, benchmark, and docs-deployment documentation. [#530](https://github.com/Datus-ai/Datus-agent/pull/530) [#536](https://github.com/Datus-ai/Datus-agent/pull/536) [#549](https://github.com/Datus-ai/Datus-agent/pull/549) [#556](https://github.com/Datus-ai/Datus-agent/pull/556) [#611](https://github.com/Datus-ai/Datus-agent/pull/611) [#622](https://github.com/Datus-ai/Datus-agent/pull/622) [#667](https://github.com/Datus-ai/Datus-agent/pull/667) [docs](https://docs.datus.ai/0.3/adapters/db_adapters/)

## 0.2

### 0.2.6

**New Features**

- **Ask User Tool** - Introduced an interactive `ask_user` tool with inline free-text support and batch question capabilities, integrated into GenSQL and GenReport nodes for human-in-the-loop workflows. [#457](https://github.com/Datus-ai/Datus-agent/pull/457) [#460](https://github.com/Datus-ai/Datus-agent/pull/460) [#481](https://github.com/Datus-ai/Datus-agent/pull/481)
- **Skill Marketplace CLI** - Built-in marketplace for discovering, installing, and managing community skills directly from the CLI. [#416](https://github.com/Datus-ai/Datus-agent/pull/416) [docs](skills/introduction.md)
- **General Chat Agent** - A general-purpose chat agent for flexible conversational workflows beyond SQL generation. [#452](https://github.com/Datus-ai/Datus-agent/pull/452)
- **Explore Task Tool** - New exploration tool for navigating and managing tasks within the agent. [#455](https://github.com/Datus-ai/Datus-agent/pull/455)
- **Storage Adapter** - Pluggable storage adapter layer for flexible backend integration. [#446](https://github.com/Datus-ai/Datus-agent/pull/446)
- **4 New Database Adapters** - Added ClickHouse, Hive, Spark, and Trino adapters in the [datus-db-adapters](https://github.com/Datus-ai/datus-db-adapters) repository, all installable as independent packages via `pip install datus-<database>`. [docs](adapters/db_adapters.md)

**Enhancements**

- **Session Resume/Rewind** - Added `/resume`, `/rewind`, and `.interrupt` commands with interactive arrow-key selector for navigating conversation history. [#438](https://github.com/Datus-ai/Datus-agent/pull/438) [#470](https://github.com/Datus-ai/Datus-agent/pull/470) [docs](cli/chat_command.md)
- **Scoped Context Filter** - Filter-based scoped context for more precise knowledge retrieval during SQL generation. [#441](https://github.com/Datus-ai/Datus-agent/pull/441)
- **Direct Subagent Web Access** - New `--subagent` CLI parameter for launching subagents directly via the web interface. [#447](https://github.com/Datus-ai/Datus-agent/pull/447)
- **CLI Interaction UX** - Improved multiline input support and ellipsis truncation for better readability. [#468](https://github.com/Datus-ai/Datus-agent/pull/468)
- **Simplified Subagent Guidance** - Streamlined subagent usage instructions for clearer onboarding workflows. [#469](https://github.com/Datus-ai/Datus-agent/pull/469)
- **Hardened Function Tools** - Enforced read-only SQL execution, deduplicated tool registration, and improved docstrings. [#474](https://github.com/Datus-ai/Datus-agent/pull/474)
- **Current Date Injection** - Injected `current_date` directly into system prompts, removing the separate `get_current_date` tool. [#473](https://github.com/Datus-ai/Datus-agent/pull/473)
- **Data Compression** - Added response compression for `query_metrics` and fixed `DataCompressor` model_name handling to reduce token consumption. [#435](https://github.com/Datus-ai/Datus-agent/pull/435) [#472](https://github.com/Datus-ai/Datus-agent/pull/472)

**Bug Fixes**

- **Kimi-K2.5 & Qwen3-Coder-Plus Init** - Fixed temperature/top_p support for these models during interactive initialization. [#483](https://github.com/Datus-ai/Datus-agent/pull/483)
- **Generation Hooks Condition** - Fixed `generation_hooks` to use correct `where` expression condition. [#482](https://github.com/Datus-ai/Datus-agent/pull/482)
- **Ctrl+O Toggle** - Fixed missing response display for previous turns when toggling with Ctrl+O. [#477](https://github.com/Datus-ai/Datus-agent/pull/477)
- **Missing Tabulate Dependency** - Added missing `tabulate` dependency to pyproject.toml and requirements.txt. [#476](https://github.com/Datus-ai/Datus-agent/pull/476)
- **Skill Scan Paths** - Removed `~/.claude/skills` from default scan paths and improved config passing for ChatAgenticNode. [#475](https://github.com/Datus-ai/Datus-agent/pull/475)

**Documentation**

- Added Hive, Spark, ClickHouse, Trino database adapter docs. [#464](https://github.com/Datus-ai/Datus-agent/pull/464) [docs](adapters/db_adapters.md)
- Added resume/rewind command documentation. [#465](https://github.com/Datus-ai/Datus-agent/pull/465)

### 0.2.5

**New Features**

- **OpenAI Agent SDK 0.7.0 Upgrade with Kimi-2.5 & Gemini-3 Support** - Rebuilt the model layer with `litellm_adapter` and `sdk_patches`, enabling seamless integration with the latest Kimi-2.5 and Gemini-3 series models.
- **AgentSkills Support** - Introduced a complete Skill system with skill configuration, registration, management, and permission control, supporting both bash and function-based skill tools. [docs](skills/introduction.md)
- **Tools as MCP Server** - Expose Datus database tools and context search as an MCP server, enabling integration with Claude Desktop, Claude Code, and other MCP-compatible clients. [docs](integration/mcp.md)

**Enhancements**

- **Semantic Tools Optimization** - Optimized semantic tools and context search for faster, more relevant results in the CLI.
- **Generation Prompt String Validation** - Strengthened string validation across multiple prompt templates for more reliable generation output.
- **Action-Based User Interaction Model** - Redesigned the CLI interaction layer to use a unified action-based model for execution, generation, and planning.
- **Reference SQL Parallelization & Date Support** - Parallelized reference SQL initialization for faster bootstrap, and enhanced date expression parsing. [docs](knowledge_base/reference_sql.md)
- **Bootstrap Markdown Summary** - Displays a formatted Markdown summary after bootstrap completion for quick review of generated results. [docs](getting_started/dashboard_copilot.md)
- **Subject Entry Deletion** - Added the ability to delete semantic models, metrics, and SQL summaries directly from the `/subject` screen. [docs](cli/context_command.md#subject)

**Bug Fixes**

- **Subject Node Race Condition** - Fixed a race condition when creating multiple subject nodes in parallel, improving concurrency safety.
- **Multi-Round Benchmark Evaluation** - Resolved issues in agent state, workflow runner, and configuration handling during multi-round evaluations. [docs](benchmark/benchmark_manual.md)
- **Attribution Analysis** - Simplified attribution analysis logic for clearer and more reliable results.

### 0.2.4

**Dashboard Copilot (Auto-generation)**

- Dashboard to Sub-Agent: Automatically generate sub-agents from BI dashboard configurations [#339](https://github.com/Datus-ai/Datus-agent/pull/339)
- Automatic semantic model generation during BI dashboard bootstrap [#368](https://github.com/Datus-ai/Datus-agent/pull/368)
- Generate metrics definitions directly from Dashboard components [#363](https://github.com/Datus-ai/Datus-agent/pull/363)

**Better Semantic Layer Integration**

- Semantic Adapter: Pluggable adapter for external metric layer integration [#355](https://github.com/Datus-ai/Datus-agent/pull/355)
- External Knowledge Storage: Vector-based knowledge retrieval for enhanced SQL generation context [#359](https://github.com/Datus-ai/Datus-agent/pull/359)
- Added SQL field to metrics schema definition [#364](https://github.com/Datus-ai/Datus-agent/pull/364)

**Enhancements**

- Optimized reference SQL search with deduplication and simplified format [#348](https://github.com/Datus-ai/Datus-agent/pull/348) [#358](https://github.com/Datus-ai/Datus-agent/pull/358) [#375](https://github.com/Datus-ai/Datus-agent/pull/375)
- Enhanced ContextSearch methods and display [#347](https://github.com/Datus-ai/Datus-agent/pull/347)
- Improved Plan Mode: Chat node inherits from GenSQL agentic node [#334](https://github.com/Datus-ai/Datus-agent/pull/334)
- Catalog screen improvements: column comments and nested table row styles [#345](https://github.com/Datus-ai/Datus-agent/pull/345) [#378](https://github.com/Datus-ai/Datus-agent/pull/378)
- Tool execution feedback with context and start events [#340](https://github.com/Datus-ai/Datus-agent/pull/340) [#341](https://github.com/Datus-ai/Datus-agent/pull/341)
- Enhanced prompt version handling [#367](https://github.com/Datus-ai/Datus-agent/pull/367) [#379](https://github.com/Datus-ai/Datus-agent/pull/379)
- Clean deprecated metric metadata and YAML directory on overwrite [#362](https://github.com/Datus-ai/Datus-agent/pull/362) [#365](https://github.com/Datus-ai/Datus-agent/pull/365)

**Refactoring**

- Semantic model and metrics architecture refactor [#350](https://github.com/Datus-ai/Datus-agent/pull/350)
- Unified subject tree management [#349](https://github.com/Datus-ai/Datus-agent/pull/349)
- Pluggable DB adapter architecture [#353](https://github.com/Datus-ai/Datus-agent/pull/353)
- Namespace config refactor [#346](https://github.com/Datus-ai/Datus-agent/pull/346)

**Bug Fixes**

- Fixed empty query_context in Superset charts [#372](https://github.com/Datus-ai/Datus-agent/pull/372)
- Skip render processing for tool calls in chatbot [#360](https://github.com/Datus-ai/Datus-agent/pull/360) [#380](https://github.com/Datus-ai/Datus-agent/pull/380)
- Fixed semantic model and metrics deduplication [#369](https://github.com/Datus-ai/Datus-agent/pull/369)
- Fixed subject_path parsing in context_search [#357](https://github.com/Datus-ai/Datus-agent/pull/357)
- Improved sample row error handling [#354](https://github.com/Datus-ai/Datus-agent/pull/354)

### 0.2.3

**New Features**

- **Embedded Tutorial Dataset** - California Schools dataset now bundled with installation and integrated into `datus-agent init` workflow for hands-on learning of contextual data engineering. [#277](https://github.com/Datus-ai/Datus-agent/issues/277) [tutorial](getting_started/contextual_data_engineering.md#part-2-hands-on-tutorial-california-schools)
- **Enhanced Evaluation Framework** - New evaluation command with expanded categories: Exact Match, Same Result Count (different values), Schema/Table Usage Match, and Semantic/Metric Layer Correctness. [#264](https://github.com/Datus-ai/Datus-agent/issues/264)
- **Plugin-Based Database Connector** - Refactored database connector to plugin-based architecture for easier extensibility and custom adapter development. [#284](https://github.com/Datus-ai/Datus-agent/issues/284)

**Enhancements**

- **Simplified Installation** - Removed legacy transformers dependency from default installation for faster setup and reduced package size. [#247](https://github.com/Datus-ai/Datus-agent/issues/247)
- **Streamlined MetricFlow Configuration** - Simplified configuration as MetricFlow now natively supports Datus config format. [#243](https://github.com/Datus-ai/Datus-agent/issues/243)
- **Built-in Generation Commands** - `/gen_semantic_model`, `/gen_metrics`, and `/gen_sql_summary` subagents now work out of the box without additional setup. [#250](https://github.com/Datus-ai/Datus-agent/issues/250)
- **Agentic Node Integration** - Workflow-based evaluations now support agentic nodes for more sophisticated testing scenarios. [#262](https://github.com/Datus-ai/Datus-agent/issues/262)
- **Code Quality Improvements** - Refactored tool modules and enhanced node logic. Unified `bootstrap-kb` and `gen_semantic_model` to use the same implementation. [#245](https://github.com/Datus-ai/Datus-agent/issues/245) [#250](https://github.com/Datus-ai/Datus-agent/issues/250)
- **Optimized Embedding Storage** - Refactored embedding model storage and updated dependencies for better performance. [#247](https://github.com/Datus-ai/Datus-agent/issues/247)

**Bug Fixes**

- **Schema Metadata Handling** - Fixed empty definition field in schema_linking command to ensure proper schema metadata is passed to downstream nodes. [#327](https://github.com/Datus-ai/Datus-agent/issues/327)
- **Initialization Issues** - Resolved multiple initialization bugs and corrected configuration file validation for tutorial mode. [#304](https://github.com/Datus-ai/Datus-agent/issues/304) [#303](https://github.com/Datus-ai/Datus-agent/issues/303)
- **Environment Variable Compatibility** - Fixed environment variable handling across different platforms for improved deployment compatibility. [#294](https://github.com/Datus-ai/Datus-agent/issues/294)
- **Evaluation Summary Generation** - Fixed summary generation in benchmark evaluation for more accurate evaluation reports. [#314](https://github.com/Datus-ai/Datus-agent/issues/314)
- **FastEmbed Cache Directory** - Fixed cache directory path for fastembed to resolve caching issues on different platforms. [#251](https://github.com/Datus-ai/Datus-agent/issues/251)

### 0.2.2

skipped

### 0.2.1

**New Features**

- **Web Chatbot Upgrade** - Added feedback collection, issue reporting, stream output, and `&hide_sidebar=true` parameter for embedding. [docs](web_chatbot/introduction.md)
- **Context Generation Commands** - New `/gen_semantic_model`, `/gen_metrics`, and `/gen_sql_summary` commands in subagents for dynamic knowledge base enrichment. [#192](https://github.com/Datus-ai/Datus-agent/issues/192) [docs](subagent/builtin_subagents.md)
- **Interactive Context Editing** - Visual editing support for `/catalog` and `/subject` commands to modify semantic models, metrics, and SQL summaries. [#219](https://github.com/Datus-ai/Datus-agent/issues/219) [#199](https://github.com/Datus-ai/Datus-agent/issues/199) [#175](https://github.com/Datus-ai/Datus-agent/issues/175) [docs](cli/context_command.md#subject)
- **Scoped Knowledge Base** - Subagents now support scoped KB initialization for better context isolation and management. [#217](https://github.com/Datus-ai/Datus-agent/issues/217)

**Enhancements**

- **MetricFlow Integration** - Load configuration from `env_settings.yml`, improved project detection, and cleaner output formatting. [#214](https://github.com/Datus-ai/Datus-agent/issues/214) [#216](https://github.com/Datus-ai/Datus-agent/issues/216)
- **Flexible Model Configuration** - Support for multiple model providers and specifications in agent configuration. [#195](https://github.com/Datus-ai/Datus-agent/issues/195)
- **CLI Display Improvements** - Enhanced table width rendering for better SQL query readability. [#200](https://github.com/Datus-ai/Datus-agent/issues/200)
- **Improved Initialization** - Enhanced `datus-agent init` command with better error handling and setup flow. [#194](https://github.com/Datus-ai/Datus-agent/issues/194)

**Dependency Changes**

- `openai-agents` upgraded to 0.3.2 (requires manual update: `pip install -U openai-agents`)
- `datus-metricflow` updated to 0.1.2

### 0.2.0

**Enhanced Chat Functionality**

- Advanced multi-turn conversations for seamless interactions. [#91](https://github.com/Datus-ai/Datus-agent/issues/91)
- Agentic execution of database tools, file system operations, and automatic to-do list generation.
- Support for both automatic and manual compaction (/compact). [#125](https://github.com/Datus-ai/Datus-agent/issues/125)
- Session management with /resume and /clear commands.
- Provide dedicated context by introducing it with the `@table`, `@file`, `@metrics`, `@sql_history` commands. [#134](https://github.com/Datus-ai/Datus-agent/issues/134) [#152](https://github.com/Datus-ai/Datus-agent/issues/152)
- Token consumption tracking and estimation for better resource visibility. [#119](https://github.com/Datus-ai/Datus-agent/issues/119)
- Write-capability confirmations before executing sensitive tool actions.
- Plan Mode: An AI-assisted planning feature that generates and manages a to-do list. [#147](https://github.com/Datus-ai/Datus-agent/issues/147)

**Automatic Knowledge Base Building**

- Automatic generation of Metric YAML files in MetricFlow format from historical success stories. [#10](https://github.com/Datus-ai/Datus-agent/issues/10)
- Automatic summary and labeling SQL history files from *.sql files in workspace. [#132](https://github.com/Datus-ai/Datus-agent/issues/132)
- Improves SQL accuracy and generation speed using metrics & SQL history.

**MCP Extension**

- New /mcp commands to add, remove, list, and call MCP servers and tools. [#54](https://github.com/Datus-ai/Datus-agent/issues/54)

**Flexible Workflow Configuration**

- Fully customizable workflow definitions via agent.yml.
- Configurable nodes, models, and database connections.
- Support for sub-workflows and result selection to improve accuracy. [#88](https://github.com/Datus-ai/Datus-agent/issues/88)

**Context Exploration**

- Improve `/catalog` to display all databases, schemas, and tables across multiple databases.
- New /subject to show all metrics built with MetricFlow. [#165](https://github.com/Datus-ai/Datus-agent/issues/165)
- Context search tools integration to enhance recall of metadata and metrics. [#138](https://github.com/Datus-ai/Datus-agent/issues/138)

**User Behavior Logging**

- Automatic collection of user behavior logs.
- Transforms human–computer interaction data into trainable datasets for future improvements.

## 0.1

### 0.1.0

**Datus-cli**

- Supports connecting to SQLite, DuckDB, StarRocks, and Snowflake, and performing common command-line operations.
- Supports three types of command extensions: !run_command, @context, and /chat to enhance development efficiency.

**Datus-agent**

- Supports automatic NL2SQL generation using the React paradigm.
- Supports retrieving database metadata and building vector-based search on metadata.
- Supports deep reasoning via the MCP server.
- Supports integration with bird-dev and spider2-snow benchmarks.
- Supports saving and restoring workflows, allowing execution context and node inputs/outputs to be recorded.
- Offers flexible configuration: you can define multiple models, databases, and node execution strategies in Agent.yaml.

### 0.1.2

**Datus-cli**

- Added a fix node: use `!fix` to quickly fix the last SQL error, with a focused template for the LLM.

**Datus-agent**

- Performance improvement for bootstrap-kb with multi-threading.
- Other minor bug fixes.

### 0.1.3

**Datus-cli**

- Added datus-init to initialize the ~/.datus/ directory.
- Included a sample DuckDB database in ~/.datus/sample.

**Datus-agent**

- Added the check_result option to the output node (default: False).

### 0.1.4

**Datus-agent**

- Added the check-mcp command to confirm the MCP server configuration and availability.
- Added support for both DuckDB and SQLite MCP servers.
- Implemented automatic installation of the MCP server into the datus-mcp directory.

### 0.1.5

**Datus-agent**

- Automated semantic layer generation.
- Introduced a new internal workflow: metrics2SQL.
- Added save_llm_trace to facilitate training dataset collection.

**Datus-cli**

- Enhanced !reason and !gen_semantic_model commands for a more agentic and intuitive experience.
