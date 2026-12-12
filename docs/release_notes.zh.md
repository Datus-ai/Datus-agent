# 发布说明

## 0.4

### 0.4.7

**新功能**

- **新增 Databricks SQL、SQL Server 和 MongoDB 数据源。** Databricks 支持 SQL Warehouse 和 Unity Catalog，SQL Server 通过 ODBC Driver 18 连接，MongoDB 支持集合发现和单集合只读 SQL。三个适配器均已在 PyPI 发布 0.1.0 版（[datus-databricks](https://pypi.org/project/datus-databricks/0.1.0/)、[datus-mssql](https://pypi.org/project/datus-mssql/0.1.0/)、[datus-mongodb](https://pypi.org/project/datus-mongodb/0.1.0/)）。（[Databricks PR](https://github.com/Datus-ai/datus-db-adapters/pull/210)、[SQL Server PR](https://github.com/Datus-ai/datus-db-adapters/pull/211)、[MongoDB PR](https://github.com/Datus-ai/datus-db-adapters/pull/204)、[文档 PR](https://github.com/Datus-ai/Datus-agent/pull/1733)）文档见 [Databricks](https://docs.datus.ai/zh/dev/configuration/datasources/databricks/)、[SQL Server](https://docs.datus.ai/zh/dev/configuration/datasources/mssql/)、[MongoDB](https://docs.datus.ai/zh/dev/configuration/datasources/mongodb/)。

**增强**

- **语义建模升级到 Ossie 0.3 和 Dosi 0.2.3。** 新模型默认使用可移植的 `expression.sql`，旧版 0.2 模型仍可读取，并支持在保存时迁移。对于可展开的 `filter` 和 `compose` 派生指标，Dosi 可根据定义生成表达式，减少手写两份公式造成的不一致。（[#1666](https://github.com/Datus-ai/Datus-agent/pull/1666)、[#1765](https://github.com/Datus-ai/Datus-agent/pull/1765)）文档见 [语义建模](https://docs.datus.ai/zh/dev/subagent/semantic_modeling/)。
- **语义建模支持自然追问和逐模型交付。** 用户可以在同一会话里追问指标定义或讨论方案。有实际修改时，Agent 通过专用工具提交已验证的草稿，本轮差异只展示本轮实际修改的模型文件。（[#1724](https://github.com/Datus-ai/Datus-agent/pull/1724)、[#1732](https://github.com/Datus-ai/Datus-agent/pull/1732)、[#1763](https://github.com/Datus-ai/Datus-agent/pull/1763)）
- **多数据源查询按实际连接使用 SQL 方言和访问策略。** 切换数据源时，Agent 会选用对应的 SQL 方言技能。SQL 查询和语义查询按实际连接选择策略，Agent 也能更可靠地使用专用工具查看表结构、翻阅目录。Explorer 按条目所属数据源读取、重命名和删除主题树条目，避免误操作其他数据源中的同路径条目。（[#1713](https://github.com/Datus-ai/Datus-agent/pull/1713)、[#1720](https://github.com/Datus-ai/Datus-agent/pull/1720)、[#1717](https://github.com/Datus-ai/Datus-agent/pull/1717)、[#1725](https://github.com/Datus-ai/Datus-agent/pull/1725)、[#1776](https://github.com/Datus-ai/Datus-agent/pull/1776)、[#1781](https://github.com/Datus-ai/Datus-agent/pull/1781)、[#1783](https://github.com/Datus-ai/Datus-agent/pull/1783)）
- **跨库传输支持源查询超时，写入 DuckDB 可整批回滚。** `transfer_query_result` 对源端查询应用访问策略，失败时指出具体阶段。写入 DuckDB 使用原生事务，中途失败可回滚整次写入，避免目标表被清空或只写入部分数据。（[#1767](https://github.com/Datus-ai/Datus-agent/pull/1767)、[#1768](https://github.com/Datus-ai/Datus-agent/pull/1768)）
- **减少启动、流式推送和查询目录的开销。** CLI 减少冷启动时的加载工作，飞书和企业微信会立即发送首段文字并合并后续更新。知识库可开启精确指标索引。StarRocks 在指定数据库时优先使用 `SHOW FULL TABLES`，已随适配器 0.1.16 发布。（[CLI #1761](https://github.com/Datus-ai/Datus-agent/pull/1761)、[消息网关 #1758](https://github.com/Datus-ai/Datus-agent/pull/1758)、[指标索引 #1752](https://github.com/Datus-ai/Datus-agent/pull/1752)、[StarRocks #231](https://github.com/Datus-ai/datus-db-adapters/pull/231)、[PyPI](https://pypi.org/project/datus-starrocks/0.1.16/)）

**Bug 修复**

- **独立 API、Web 和网络 MCP 启用令牌认证，升级时需要更新配置。** `datus-api` 和 `datus --web` 需要配置 `DATUS_API_TOKEN`。独立 MCP 的 HTTP/SSE 默认监听回环地址，并要求使用 `DATUS_MCP_TOKEN` 进行 Bearer 认证。仅在启用 `--local-dev`、绑定回环地址且未配置 `DATUS_MCP_TOKEN` 时，请求才可以省略令牌。网络 MCP 的 SQL 只读。已有 `.mcp.json` 中的明文凭据需改成环境变量引用。（[#1721](https://github.com/Datus-ai/Datus-agent/pull/1721)、[#1760](https://github.com/Datus-ai/Datus-agent/pull/1760)）文档见 [API 部署](https://docs.datus.ai/zh/dev/API/deployment/)、[MCP](https://docs.datus.ai/zh/dev/integration/mcp/) 和 [MCP 扩展](https://docs.datus.ai/zh/dev/cli/mcp_extensions/)。
- **CLI 在运行中切换权限时，活跃子代理会立即跟随。** 正在等待的授权提示也会按新模式重新判断，避免切换后仍卡在旧提示上。（[#1772](https://github.com/Datus-ai/Datus-agent/pull/1772)）
- **修复 SQLite 会话连接泄漏。** 子代理结束以及会话迁移或删除时，Agent 会关闭已释放的 SQLite 连接，减少长时间运行时累积的文件句柄和内存占用。报表预览也限制了并发读取的内存占用。（[#1769](https://github.com/Datus-ai/Datus-agent/pull/1769)）

### 0.4.6

**新功能**

- **通过项目配置和插件定义子代理。** 可组合提示词、工具、Skill 和 MCP，并在 CLI 发现和调用。使用新的 `configurable` 类型时，需要显式授权业务数据和项目文件范围。([#1667](https://github.com/Datus-ai/Datus-agent/pull/1667)) 文档：[配置指南](https://docs.datus.ai/dev/subagent/configurable_subagent/)。
- **按公式和维度解释指标变化。** `attribute_metrics` 拆解各公式输入的贡献，`attribute_dimensions` 按维度分组并支持多级下钻。Dosi 引擎升级到 0.2.2。([#1642](https://github.com/Datus-ai/Datus-agent/pull/1642)、[#1665](https://github.com/Datus-ai/Datus-agent/pull/1665)) 文档：[指标问答](https://docs.datus.ai/zh/dev/subagent/ask_metrics/)。
- **数据源目录可发现视图。** 目录区分表、视图及连接器支持的物化视图，Chat 可保留所选对象的完整路径和子代理的访问范围。视图枚举失败时仍展示已有表，并标记目录结果不完整。StarRocks 0.1.14 支持区分枚举失败和确实没有视图。用户文档缺失。([Agent #1691](https://github.com/Datus-ai/Datus-agent/pull/1691)、[DB #201](https://github.com/Datus-ai/datus-db-adapters/pull/201))

**增强**

- **单条 `SELECT` 可指定超时。** 在支持的连接器上，`execute_sql` 的 `timeout` 参数按秒设置单条读取语句的时限。SQLite 和 DuckDB 的普通读取也能在默认工具时限到期时中断执行，等待连接锁超时则不会提交 SQL。适配器版本见升级说明。([Agent #1690](https://github.com/Datus-ai/Datus-agent/pull/1690)、[Agent #1694](https://github.com/Datus-ai/Datus-agent/pull/1694)、[DB #200](https://github.com/Datus-ai/datus-db-adapters/pull/200)) 文档：[超时说明](https://docs.datus.ai/dev/tools/query_exports/#wait-longer-for-a-select)。
- **SQL 结果预览可展示更多行。** `execute_sql` 的行数截断门槛从 20 提到 50。结果超过 50 行时默认取首尾各 10 行，随后仍按每次调用约 2,048 token 的预算压缩。用户文档缺失。([#1693](https://github.com/Datus-ai/Datus-agent/pull/1693))
- **单次查询导出上限为 10 万行、100 MB。** `export_query` 超过任一上限会终止整次导出，已有超限配置需要调低。([#1634](https://github.com/Datus-ai/Datus-agent/pull/1634)) 文档：[查询导出](https://docs.datus.ai/dev/tools/query_exports/)。
- **持久记忆支持更大的文件和并发写入。** `MEMORY.md` 的写入按文件串行处理，避免并发更新互相覆盖。超过 20,000 字节会提示整理，Agent 拒绝把文件写大到 25,000 字节以上。手工编辑超限时，载入的记忆按完整行截断。([#1697](https://github.com/Datus-ai/Datus-agent/pull/1697)) 文档：[持久记忆](https://docs.datus.ai/zh/dev/integration/memory/)。
- **工具被拒绝后，对话可以继续。** 被用户或策略拒绝的调用返回单次失败，同批获准调用及后续推理仍能继续。`datus --print` 增加无人值守模式的权限提示。([#1669](https://github.com/Datus-ai/Datus-agent/pull/1669)、[#1579](https://github.com/Datus-ai/Datus-agent/pull/1579)) 文档：[CLI 文档](https://docs.datus.ai/zh/dev/cli/introduction/)。
- **支持自定义 OpenAI-compatible Embedding 服务。** 可以显式配置自定义模型的向量维度，并单独决定是否向接口发送 `dimensions` 参数。([#1633](https://github.com/Datus-ai/Datus-agent/pull/1633)) 文档：[存储配置](https://docs.datus.ai/zh/dev/configuration/storage/)。

**Bug 修复**

- **长对话压缩后仍能回看消息和子代理步骤。** 升级后新建的会话会归档被压缩的历史，历史接口可恢复归档中的子代理步骤。CLI 也修复了操作记录不断嵌套、拖慢每轮收尾的问题。([#1681](https://github.com/Datus-ai/Datus-agent/pull/1681)、[#1682](https://github.com/Datus-ai/Datus-agent/pull/1682)、[#1649](https://github.com/Datus-ai/Datus-agent/pull/1649))
- **修复语义建模发布卡死、审阅误报和诊断丢失。** 并发发布避免锁死工作区，审阅新增指标时保留原有指标。模型把编译诊断误填为阻塞码时可尝试修复一次，失败仍会保留原始诊断。([#1672](https://github.com/Datus-ai/Datus-agent/pull/1672)、[#1668](https://github.com/Datus-ai/Datus-agent/pull/1668)、[#1692](https://github.com/Datus-ai/Datus-agent/pull/1692))

**升级说明**

- **检查自定义归因配置。** 将 `semantic_tools.attribution_analyze` 更新为 `semantic_tools.attribute_metrics` 和 `semantic_tools.attribute_dimensions`。旧工具名和权限规则有过渡映射。([#1642](https://github.com/Datus-ai/Datus-agent/pull/1642)) 文档：[指标问答](https://docs.datus.ai/zh/dev/subagent/ask_metrics/)。
- **检查已有导出配置。** `bulk_query.max_rows` 最大为 100,000，`bulk_query.max_bytes` 最大为 100,000,000，超过上限的配置需要调低。([#1634](https://github.com/Datus-ai/Datus-agent/pull/1634)) 文档：[查询导出](https://docs.datus.ai/dev/tools/query_exports/)。
- **单条 `SELECT` 超时需要相应的 Agent 和适配器版本。** PyPI 已有 `datus-db-core` 0.1.12、`datus-sqlalchemy` 0.1.14，以及 MySQL 0.1.12、StarRocks 0.1.14、Doris 0.1.5、PostgreSQL 0.1.13、ClickHouse／Hive／Spark 0.1.6。Agent 内置的 SQLite 和 DuckDB 使用 `datus-db-core` 0.1.12 或更高版本提供显式超时参数。([Agent #1690](https://github.com/Datus-ai/Datus-agent/pull/1690)、[DB #200](https://github.com/Datus-ai/datus-db-adapters/pull/200)) [PyPI · datus-db-core](https://pypi.org/project/datus-db-core/0.1.12/)。 文档：[超时说明](https://docs.datus.ai/dev/tools/query_exports/#wait-longer-for-a-select)。

### 0.4.5

**新功能**

- **Chat 可以直接问指标、看趋势和做归因。** 不必先切换到 AskMetrics；没有合适指标时，可以使用现有只读 SQL 能力，只有明确要求创建或修改指标时才进入建模。选择业务子 Agent 后，后续追问会延续原子会话。([Agent #1612](https://github.com/Datus-ai/Datus-agent/pull/1612)) 文档：[Chat](https://docs.datus.ai/zh/dev/cli/chat_command/)、[AskMetrics](https://docs.datus.ai/zh/dev/subagent/ask_metrics/)。
- **完整查询结果可直接导出为项目 CSV/Parquet 文件。** 新增 `export_query`，接受 SQL 文本或项目内 SQL 文件，返回文件路径、行数及完成状态，不把整份数据送入模型上下文。数据库 adapter 和策略支持时优先流式读取，否则使用完整结果缓冲模式；导出继续执行数据权限和策略检查。([Agent #1611](https://github.com/Datus-ai/Datus-agent/pull/1611)、[DB #193](https://github.com/Datus-ai/datus-db-adapters/pull/193)) 文档：[查询结果导出](https://docs.datus.ai/dev/tools/query_exports/)。

**增强**

- **数据库适配与 SQL 指导更完整。** Athena 新增随 adapter 安装的 SQL 技能；Hive/Inceptor 会按实际服务器产品提供语法和元数据指导。Adapter 仓库另提供独立 `datus-duckdb`、`datus-sqlite` 包及连接配置 schema/校验入口，便于脱离 Agent 集成；这不等于 Agent 已切换为这两个独立包。([Agent #1571](https://github.com/Datus-ai/Datus-agent/pull/1571)、[DB #184](https://github.com/Datus-ai/datus-db-adapters/pull/184)、[#185](https://github.com/Datus-ai/datus-db-adapters/pull/185)、[#187](https://github.com/Datus-ai/datus-db-adapters/pull/187)) 文档：[Hive/Inceptor](https://docs.datus.ai/zh/dev/configuration/datasources/hive/)。
- **长任务和私有模型运行更稳。** Chat 及聊天/创建 Agent API 的默认回合上限提高为 200，继续尊重显式配置；未知或私有模型缺少容量元数据时可使用回退设置。补齐推理内容回放、流式 fallback 重试和输出耗尽处理；模型误调用当前不可用的工具时，错误交回模型在同一次运行内纠正。([Agent #1581](https://github.com/Datus-ai/Datus-agent/pull/1581)、[#1626](https://github.com/Datus-ai/Datus-agent/pull/1626)、[#1589](https://github.com/Datus-ai/Datus-agent/pull/1589)、[#1616](https://github.com/Datus-ai/Datus-agent/pull/1616)、[#1567](https://github.com/Datus-ai/Datus-agent/pull/1567)、[#1577](https://github.com/Datus-ai/Datus-agent/pull/1577)) 文档：[Agent 容量配置](https://docs.datus.ai/zh/dev/configuration/agent/)、[Chat API 回合上限](https://docs.datus.ai/zh/dev/API/chat/)。
- **Skill 创作、修订和审阅统一。** `gen_skill` 支持同一套工作流，并区分格式有效与内容正确；只要求审阅时保持目标不变，加载技能后关联参考文件的读取权限也保持一致。([Agent #1589](https://github.com/Datus-ai/Datus-agent/pull/1589)) 文档：[内置子 Agent](https://docs.datus.ai/zh/dev/subagent/builtin_subagents/)。

**Bug 修复**

- **修复 PostgreSQL 元数据和 DDL 重建，以及 SQL 血缘兼容。** 保留 numeric/varchar 的精度与长度、数组和自定义类型，补回外键、跨 schema 引用及必要索引，避免改变多行默认值；数组不再进入不支持的标量聚合。Agent 同时修复 SQLGlot 30 下的血缘解析。([DB #177](https://github.com/Datus-ai/datus-db-adapters/pull/177)、[#181](https://github.com/Datus-ai/datus-db-adapters/pull/181)、[#183](https://github.com/Datus-ai/datus-db-adapters/pull/183)、[Agent #1576](https://github.com/Datus-ai/Datus-agent/pull/1576))

**升级说明**

- **替换旧报告类型。** 配置、工作流和调用中的 `gen_report` 需要改为 `gen_visual_report`，没有兼容别名，配置不会自动重写。([Agent #1570](https://github.com/Datus-ai/Datus-agent/pull/1570)) 文档：[HTML 报告](https://docs.datus.ai/zh/dev/subagent/gen_visual_report/)。
- **检查自定义工具配置和提示词。** `read_tool_result` 已移除，改用原工具的分页参数。OSI dataset/metric 的 upsert/delete 方法归属从 `filesystem_tools` 迁到 `semantic_tools`，旧选择项不会自动转换；自定义原生工具需声明 `tool_contract` 并更新能力目录。([Agent #1613](https://github.com/Datus-ai/Datus-agent/pull/1613)、[#1609](https://github.com/Datus-ai/Datus-agent/pull/1609)、[#1603](https://github.com/Datus-ai/Datus-agent/pull/1603)) 文档：[工具分页](https://docs.datus.ai/zh/dev/configuration/agent/)、[工具契约](https://docs.datus.ai/dev/tool-contracts/)。
- **已有 Chat 工具白名单需要按需补充指标工具。** 非空 `tools` 列表会替换默认工具；希望启用直接问数时，应添加需要的 `semantic_tools.<method>`。未配置或空列表使用默认工具。([Agent #1612](https://github.com/Datus-ai/Datus-agent/pull/1612)) 文档：[Chat](https://docs.datus.ai/zh/dev/cli/chat_command/)。

### 0.4.4

**新功能**

- **新增 OntologyAnalyst 本体问答子 Agent。** 基于 Apache Ossie ontology 和 mapping 理解业务概念、关系角色、合法枚举值及分组路径，支持指标聚合和明细记录查询。使用项目级 `subject/ontology/`，通过 mapping 的 `semantic_model_ref.iri` 绑定不同数据源的模型；仅有内嵌模型 mapping 的数据源也能供普通语义查询使用，建模 Agent 会明确阻止另建模型覆盖它。([Agent #1524](https://github.com/Datus-ai/Datus-agent/pull/1524)、[#1538](https://github.com/Datus-ai/Datus-agent/pull/1538)、[#1539](https://github.com/Datus-ai/Datus-agent/pull/1539)) 文档：[OntologyAnalyst](https://docs.datus.ai/zh/dev/subagent/ontology_analyst/)。
- **新增 AWS Athena 数据库 adapter。** 通过官方 boto3 SDK 查询 Athena、读取 Glue Catalog 元数据，支持 Workgroup 管理的查询结果、分页、取消、执行诊断，以及 list/CSV/pandas/Arrow 输出。([DB #154](https://github.com/Datus-ai/datus-db-adapters/pull/154)、[Agent #1554](https://github.com/Datus-ai/Datus-agent/pull/1554)) 文档：[Athena 接入指南](https://docs.datus.ai/zh/dev/configuration/datasources/athena/)；[仓库使用文档](https://github.com/Datus-ai/datus-db-adapters/blob/main/datus-athena/README.md)。
- **新增 SAP HANA 数据库接入与 Agent 工作流。** 使用官方 `hdbcli`，支持密码或 user-store 认证、默认加密和证书校验、元数据、事务及多种结果格式；Agent 使用 adapter 提供的 SQL 分析执行只读和表范围检查，并支持仅配置 schema 的初始化。进一步补齐 Dosi 常用 HANA 标量函数和精确 Decimal 结果处理。([Agent #1518](https://github.com/Datus-ai/Datus-agent/pull/1518)、[DB #156](https://github.com/Datus-ai/datus-db-adapters/pull/156)、[#164](https://github.com/Datus-ai/datus-db-adapters/pull/164)、[Agent #1554](https://github.com/Datus-ai/Datus-agent/pull/1554)) 文档：[HANA 接入指南](https://docs.datus.ai/zh/dev/configuration/datasources/hana/)；[仓库使用文档](https://github.com/Datus-ai/datus-db-adapters/blob/main/datus-hana/README.md)。
- **现有 MySQL/PostgreSQL adapter 增加 Aurora 认证与连接生命周期支持。** 保留原数据源类型，支持密码、IAM 和 Secrets Manager；新建物理连接时更新 IAM token，按 Secret 版本更新连接池，并检查 Aurora writer endpoint 的角色变化。IAM 要求验证 CA 和主机名，业务 SQL 和事务不会自动重放。([DB #155](https://github.com/Datus-ai/datus-db-adapters/pull/155)、[Agent #1554](https://github.com/Datus-ai/Datus-agent/pull/1554)) 文档：[Aurora 接入指南](https://docs.datus.ai/zh/dev/configuration/datasources/aurora/)；[仓库使用文档](https://github.com/Datus-ai/datus-db-adapters/blob/main/docs/aurora.md)。

**增强**

- **大目录 `/init` 与长工具结果可在同一会话中持续处理。** 初始化使用普通 Agentic 循环，按需分页读取完整归档结果，并在回合内压缩上下文；容量检查纳入完整消息、工具 schema、输出预留和安全余量。私有模型可选配容量与 tokenizer，缺省配置仍可启动。数据库侧按指定表读取 DDL 时直接限制元数据查询，减少反复扫描整个 catalog；初始化继续只读取元数据，未确认业务解释单独记录。([Agent #1540](https://github.com/Datus-ai/Datus-agent/pull/1540)、[#1546](https://github.com/Datus-ai/Datus-agent/pull/1546)、[#1548](https://github.com/Datus-ai/Datus-agent/pull/1548)、[DB #176](https://github.com/Datus-ai/datus-db-adapters/pull/176)) 文档：[Init](https://docs.datus.ai/zh/dev/skills/init/)、[容量配置](https://docs.datus.ai/zh/dev/configuration/agent/)。
- **语义建模围绕原始业务材料和真实结果验证展开。** 通过现有文件工具读取 SQL、文档和引擎参考，使用显式只读参考 SQL 比较指标的完整分组和值，拒绝过期或错误模型的验证证据；接受结构化 dataset/metric 参数并检测重复 YAML key。数据库技能保留查询必需指导，将建表、写入、装载和过程等详细说明拆为按需参考，减少常驻上下文。([Agent #1517](https://github.com/Datus-ai/Datus-agent/pull/1517)、[DB #153](https://github.com/Datus-ai/datus-db-adapters/pull/153)) 文档：[Semantic Modeling](https://docs.datus.ai/zh/dev/subagent/semantic_modeling/)、[Skills](https://docs.datus.ai/zh/dev/skills/introduction/)。
- **AskMetrics 获得更完整的指标解释和更精简的查询结果。** 新增 `get_dataset`，展示表达式、固定粒度值、关系、窗口、参数、必选分组和时间要求；预览 API 返回必选维度及原因。执行结果以文本头与 CSV 行展示，保留 warnings、完整缓存和分页读取，编译 SQL 通过 dry run 获取。内置 Dosi 升级同时带来跨事实表 LOD、组合指标等支持，并修复 filtered count、整数除法、Decimal 和部分时间桶窗口的计算问题。([Agent #1515](https://github.com/Datus-ai/Datus-agent/pull/1515)、[#1533](https://github.com/Datus-ai/Datus-agent/pull/1533)、[#1534](https://github.com/Datus-ai/Datus-agent/pull/1534)) 文档：[Metrics](https://docs.datus.ai/zh/dev/knowledge_base/metrics/)、[AskMetrics](https://docs.datus.ai/zh/dev/subagent/ask_metrics/)。
- **完善 Hive/Inceptor 认证、元数据和结果协议。** 支持 Kerberos service name 与 GSSAPI 安装，正确区分表和视图、读取列注释；`server_type: inceptor` 启用独立结果解码，处理 VARCHAR2、TIME、JSON、GEO、interval 和 CURSOR 类型。共享 SQLAlchemy 执行层保留 JSON 中的冒号、百分号等 SQL 字面量。Agent 可按 profile 路由原生 Dosi HiveServer2 指标执行，并转发超时和可用的取消令牌；该路径需要具备对应能力的原生引擎构建。([Agent #1519](https://github.com/Datus-ai/Datus-agent/pull/1519)、[#1527](https://github.com/Datus-ai/Datus-agent/pull/1527)、[#1531](https://github.com/Datus-ai/Datus-agent/pull/1531)、[DB #158](https://github.com/Datus-ai/datus-db-adapters/pull/158)、[#163](https://github.com/Datus-ai/datus-db-adapters/pull/163)、[#167](https://github.com/Datus-ai/datus-db-adapters/pull/167)) 文档：[Hive/Inceptor](https://docs.datus.ai/zh/dev/configuration/datasources/hive/)。
- **完善 ClickHouse、Trino 和 PostgreSQL TLS 配置。** ClickHouse 显式选择 HTTPS 并支持证书验证与 PEM CA；Trino 支持私有 CA，校验协议与验证开关的组合。Agent 配置路径保留 TLS 设置，PostgreSQL 文档补齐证书、IAM/Secrets Manager 和 `verify-full` 配置。([Agent #1521](https://github.com/Datus-ai/Datus-agent/pull/1521)、[#1522](https://github.com/Datus-ai/Datus-agent/pull/1522)、[DB #160](https://github.com/Datus-ai/datus-db-adapters/pull/160)、[#161](https://github.com/Datus-ai/datus-db-adapters/pull/161)) 文档：[ClickHouse](https://docs.datus.ai/zh/dev/configuration/datasources/clickhouse/)、[Trino](https://docs.datus.ai/zh/dev/configuration/datasources/trino/)、[PostgreSQL](https://docs.datus.ai/zh/dev/configuration/datasources/postgresql/)。
- **Snowflake 支持从 AWS Secrets Manager 获取并轮换凭据。** 支持密码和密钥对、JSON 字段映射或原始 SecretString，以及最长 300 秒的凭据缓存；新物理登录获取当前凭据，缓存到期不打断已有会话和事务。修正包版本与 core 依赖下限，同时限制 Snowflake SDK `<5`、PyArrow `<26`，避免不兼容组合导致导入失败。此 Secret 能力属于 Python 数据库 adapter；本次 Agent 改动不等于原生 Dosi Snowflake 也支持同一凭据配置。([Agent #1525](https://github.com/Datus-ai/Datus-agent/pull/1525)、[DB #162](https://github.com/Datus-ai/datus-db-adapters/pull/162)、[#178](https://github.com/Datus-ai/datus-db-adapters/pull/178)、[#151](https://github.com/Datus-ai/datus-db-adapters/pull/151)) 文档：[Snowflake](https://docs.datus.ai/zh/dev/configuration/datasources/snowflake/)。
- **修复 Redshift IAM 用户名传递并补齐本地接入说明。** 将配置的用户名传为驱动要求的 `db_user`，说明 IAM 的 TLS 要求、通过 SSM 保留原主机名的连接方法，以及驱动 SSL 告警的独立边界。([Agent #1520](https://github.com/Datus-ai/Datus-agent/pull/1520)、[DB #157](https://github.com/Datus-ai/datus-db-adapters/pull/157)) 文档：[Redshift](https://docs.datus.ai/zh/dev/configuration/datasources/redshift/)。
- **Dosi profile 和错误诊断保留原始信息。** 共享配置转换保留布尔、整数及嵌套 AWS 选项的原生类型，并向 Agent 提供 adapter 的 namespace 指引；指标和归因工具保留引擎可选的 `execution_info`，包括查询 ID、终态、扫描统计和取消诊断。该透传兼容不提供诊断的后端；具体 Athena/Aurora 原生执行能力仍取决于实际安装的 Dosi 构建，不能由配置透传推断。([Agent #1523](https://github.com/Datus-ai/Datus-agent/pull/1523)、[#1526](https://github.com/Datus-ai/Datus-agent/pull/1526)、[#1528](https://github.com/Datus-ai/Datus-agent/pull/1528))
- **MaxCompute 分区采样更有界。** 在有限分区列表中优先选择已有数据的最新分区，避免禁用全表扫描时的无分区查询；仅使用分区列表已返回的大小信息，避免 PyODPS 懒加载触发大量额外元数据请求。新增 `ignore_table_patterns`，在获取 DDL 前排除匹配对象。([DB #146](https://github.com/Datus-ai/datus-db-adapters/pull/146)、[#159](https://github.com/Datus-ai/datus-db-adapters/pull/159))

**Bug 修复**

- **限制数据库调用等待并及时展示 SQL 错误。** 多个数据库 adapter 将超时传到真实驱动、网络读写或服务端执行边界，并在超时后失效连接；补齐 Doris 服务端取消的超时分类。Agent 不再等待并行兄弟工具全部结束才展示已完成 SQL 的错误，且权限批准后的 `execute_sql` 等待上限固定为 300 秒。该 Agent 上限约束工具/UI 等待，同步驱动或远端 SQL 可能仍在执行，不能据此判断可安全重试。([Agent #1541](https://github.com/Datus-ai/Datus-agent/pull/1541)、[DB #166](https://github.com/Datus-ai/datus-db-adapters/pull/166)、[#170](https://github.com/Datus-ai/datus-db-adapters/pull/170)) 文档：[仓库超时说明](https://github.com/Datus-ai/datus-db-adapters/blob/main/docs/adapter-timeouts.md)（同组 #170 修改，对应在线页面尚未发布）；Agent 300 秒上限的用户文档缺失。
- **MCP 同步工具不再阻塞整个事件循环。** 将同步工具和转换工作移至有界执行器，保留请求上下文；慢查询期间健康检查和其他请求可继续响应。排队过载立即拒绝，调用方取消后仍保留真实任务占用的容量，连接清理等待使用者完成。默认 8 个 worker、16 个排队任务，可配置。([Agent #1530](https://github.com/Datus-ai/Datus-agent/pull/1530)) 文档：[MCP](https://docs.datus.ai/zh/dev/integration/mcp/)。

### 0.4.3

**新功能**

- **SQL 血缘分析** - `/init` 可静态分析 SQL、Python DAG 内嵌 SQL 的依赖和连接关系，结合项目文档及数据库表结构核对，生成 `AGENTS.md` 项目地图和分领域知识文件。[#1471](https://github.com/Datus-ai/Datus-agent/pull/1471) [Init 文档](https://docs.datus.ai/zh/0.4/skills/init/)

**增强**

- **语义能力改为直接内置 Dosi** - Agent 固定依赖 `dosi-engine==0.1.13`，统一承接指标发现、查询、归因、校验和 Explorer 编辑；移除外部语义 adapter 选择及旧 `gen_metrics` / `gen_semantic_model` 流程。[#1475](https://github.com/Datus-ai/Datus-agent/pull/1475) [#1503](https://github.com/Datus-ai/Datus-agent/pull/1503) [Dosi Semantic Engine 文档](https://docs.datus.ai/zh/0.4/semantic/dosi_engine/)
- **`/init` 只读表结构，只写有出处的内容** - `/init` 现在只读取表结构元数据（表清单、列信息、建表语句），不再查询表数据。需要推断才能得出的结论列在回复末尾作为待确认问题，你确认后才写入。内置技能也从固定步骤改为简短的目标导向说明。[#1504](https://github.com/Datus-ai/Datus-agent/pull/1504) [Init 文档](https://docs.datus.ai/zh/0.4/skills/init/)
- **指标查询的过滤、参数发现和分页更完整** - `context_filter` 控制聚合前、窗口计算前的总体范围；`get_metric` 返回参数类型、默认值和取值域；结果分页同时考虑行数和内容大小，减少宽行造成的超大响应。[#1481](https://github.com/Datus-ai/Datus-agent/pull/1481) [#1488](https://github.com/Datus-ai/Datus-agent/pull/1488) [#1478](https://github.com/Datus-ai/Datus-agent/pull/1478) [Metrics 文档](https://docs.datus.ai/zh/0.4/knowledge_base/metrics/)
- **MCP 工具覆盖扩大，并补齐策略约束** - 新增语义查询、文档检索、日期解析、文件只读和数据库迁移辅助工具；MCP 调用执行策略转换，文件访问强制严格模式。移除重复的 `context_search_tools.get_metrics`，统一使用 `semantic_tools.get_metric`。[#1470](https://github.com/Datus-ai/Datus-agent/pull/1470) [#1479](https://github.com/Datus-ai/Datus-agent/pull/1479) [MCP Integration 文档](https://docs.datus.ai/zh/0.4/integration/mcp/)；新增工具注册的专门说明缺失。
- **独立 Web 页面升级到 2.0.x，并修复项目打包** - Chatbot 和 Artifact Renderer 使用 `~2.0.0`，补齐 React 加载；修复 Artifact 文件接口变化导致的打包失败，同时调整 nightly 页面验证和失败分类。[#1495](https://github.com/Datus-ai/Datus-agent/pull/1495)

**Bug 修复**

- **Subject Tree 与语义 YAML 保持一致** - 支持删除包含指标的目录，新增 reconcile 接口处理文件编辑、移动和删除后的索引同步，清理失效指标及本次操作产生的空目录。[#1464](https://github.com/Datus-ai/Datus-agent/pull/1464)
- **修复会话历史、交互恢复和用户隔离** - 会话历史可恢复已完成的 `ask_user` 问答记录、子 Agent 执行步骤及保存的工具耗时；子会话按用户和主会话隔离；空 `session_id` 正确创建新会话；过期交互返回明确错误。[#1462](https://github.com/Datus-ai/Datus-agent/pull/1462) [#1472](https://github.com/Datus-ai/Datus-agent/pull/1472) [#1473](https://github.com/Datus-ai/Datus-agent/pull/1473) [#1476](https://github.com/Datus-ai/Datus-agent/pull/1476) [#1499](https://github.com/Datus-ai/Datus-agent/pull/1499)
- **数据库方言技能与实际连接绑定** - 仅对绑定数据库工具的节点自动注入对应方言技能；切换方言或增删数据库工具时刷新系统提示词快照，避免复用旧连接的提示内容。[#1496](https://github.com/Datus-ai/Datus-agent/pull/1496)

**升级说明**

- **调整旧语义配置和调用** - `agent.services.semantic_layer`、项目级 `semantic` 配置会被忽略并告警；建模统一使用 `semantic_modeling`，自定义工具配置中的 `context_search_tools.get_metrics` 需要替换为 `semantic_tools.get_metric`。[#1475](https://github.com/Datus-ai/Datus-agent/pull/1475) [#1479](https://github.com/Datus-ai/Datus-agent/pull/1479) [Dosi 文档](https://docs.datus.ai/zh/0.4/semantic/dosi_engine/) [MCP 文档](https://docs.datus.ai/zh/0.4/integration/mcp/)
- **同步依赖锁定** - PyArrow 提升至 `>=23.0.1`，FastEmbed 升至 `0.8.1`，锁文件中的 Pillow 升至 `12.3.0`，python-dotenv 升至 `1.2.2`；pandas 按 Python 版本分支约束。SQLAlchemy adapter 同步移除了旧 PyArrow 上限，已发布 `0.1.9`。[#1465](https://github.com/Datus-ai/Datus-agent/pull/1465) [#1474](https://github.com/Datus-ai/Datus-agent/pull/1474) [datus-db-adapters#147](https://github.com/Datus-ai/datus-db-adapters/pull/147)
- **注意旧会话兼容边界** - 旧共享目录中的子会话不会自动迁移，跨升级恢复可能显示找不到会话；以前未保存的真实工具耗时也无法补回。[#1476](https://github.com/Datus-ai/Datus-agent/pull/1476) [#1499](https://github.com/Datus-ai/Datus-agent/pull/1499)
- **运行 Spider2 benchmark 时调整数据位置** - 移除 Git submodule，数据改为单独准备到 `{agent.home}/benchmark/spider2/`。[#1477](https://github.com/Datus-ai/Datus-agent/pull/1477) [Benchmark Manual 文档](https://docs.datus.ai/zh/0.4/benchmark/benchmark_manual/)

### 0.4.2

**新功能**

- **读取本地图片并进行多模态对话** - 新增 `filesystem_tools.read_image`，可将本地 PNG、JPEG 和 WebP 图片交给当前选用的多模态模型。会话恢复和上下文压缩会保留图片内容或元数据，CLI 输出及追踪记录不会暴露图片字节。工具遵循现有文件权限，自动校正方向并限制图片尺寸。[#1412](https://github.com/Datus-ai/Datus-agent/pull/1412) [图片读取文档](https://docs.datus.ai/zh/0.4/configuration/image_tool/)

**增强**

- **指标查询的计算范围过滤** - `query_metrics` 新增 `context_filter`，始终在聚合前生效，窗口指标只在它保留的行里排名、计数和加权；`where` 则保留全体人群的名次，并在引用已选指标时改为过滤结果行（相当于 `HAVING`）。规划器拒绝未选指标时会附带可直接重试的参数。Explorer 的指标预览接口支持 `context_filter`，并把两个过滤条件一并交给指标行级策略。[指标与维度](https://docs.datus.ai/0.4/knowledge_base/metrics/)
- **Dosi/OSI 指标归因与维度发现** - OSI 的 `Date`、`Time`、`DateTime` 和 `DateTimeTz` 类型现在会自动映射为时间维度，编辑时也能保留类型。AskMetrics 可调用 Dosi 原生 `term_wise`、`mix_shift` 和 `factor_shapley` 归因。指标维度 API 增加分组推荐及其来源，同时保留全部可查询维度；`list_metrics(path=...)` 与 Subject Tree 使用一致的 Knowledge Base 路径，Dosi 的非阻断性校验警告也不再让成功写入显示为失败。[#1421](https://github.com/Datus-ai/Datus-agent/pull/1421) [#1436](https://github.com/Datus-ai/Datus-agent/pull/1436) [#1443](https://github.com/Datus-ai/Datus-agent/pull/1443) [#1447](https://github.com/Datus-ai/Datus-agent/pull/1447) [datus-semantic-adapter#100](https://github.com/Datus-ai/datus-semantic-adapter/pull/100) [#101](https://github.com/Datus-ai/datus-semantic-adapter/pull/101) [#104](https://github.com/Datus-ai/datus-semantic-adapter/pull/104) [#106](https://github.com/Datus-ai/datus-semantic-adapter/pull/106) [#107](https://github.com/Datus-ai/datus-semantic-adapter/pull/107) [指标与维度文档](https://docs.datus.ai/zh/0.4/knowledge_base/metrics/) [Dosi 语义适配器文档](https://docs.datus.ai/zh/0.4/adapters/dosi_semantic_adapter/)
- **统一模型调用追踪与缓存用量统计** - CLI、API、Agent 和 Gateway 使用一致的日志配置。追踪记录保留模型服务商请求关联 ID、完整工具定义与选择设置、归一化消息和调用结果。API/SSE 事件、会话、基准测试及追踪记录现在统一统计 prompt cache-write token，便于排查调用链并核算缓存写入成本。[#1408](https://github.com/Datus-ai/Datus-agent/pull/1408) [#1418](https://github.com/Datus-ai/Datus-agent/pull/1418) [Agent 配置文档](https://docs.datus.ai/zh/0.4/configuration/agent/) [可观测性文档](https://docs.datus.ai/zh/0.4/develop/observability/)
- **21 种数据库的数据源配置指南** - 文档导航新增 Datasources 分类，分别介绍 BigQuery、ClickHouse、ClickZetta、Doris、DuckDB、DWS、GaussDB、Greenplum、Hive、Hologres、MaxCompute、MySQL、Oracle、PostgreSQL、Redshift、Snowflake、Spark、SQLite、StarRocks、TiDB 和 Trino 的配置字段、默认值、别名、认证方式、命名空间及 TLS 行为。[#1448](https://github.com/Datus-ai/Datus-agent/pull/1448) [数据源配置文档](https://docs.datus.ai/zh/0.4/configuration/datasources/) [数据库适配器文档](https://docs.datus.ai/zh/0.4/adapters/db_adapters/)
- **更高效的指标发现与查询** - 指标目录改用精简摘要，降低大型指标集合的上下文占用。新增 `get_metric` 工具，一次返回指标可查询维度、分组推荐、时间粒度，以及语义适配器提供的派生关系、表达式或窗口要求。`query_metrics` 仅在 `dry_run` 时返回编译后的 SQL；结果预览容量增大，压缩时优先保留请求的指标和维度，并保持列元数据与预览数据一致。CLI 也会显示发现详情、结果大小、压缩状态和校验警告；派生表达式与必需维度仅在语义适配器提供时返回。[#1444](https://github.com/Datus-ai/Datus-agent/pull/1444) [指标与维度文档](https://docs.datus.ai/zh/0.4/knowledge_base/metrics/) [AskMetrics 文档](https://docs.datus.ai/zh/0.4/subagent/ask_metrics/)

**Bug 修复**

- **模型流式输出与推理模式** - LiteLLM 流式响应不再为每个分块重复导出完整模型调用 span，避免追踪处理占满事件循环并拖住后端实例。`OpenAIModel` 不再默认关闭已配置的 Kimi thinking 模式，并兼容当前 Kimi、DeepSeek 的参数与输出预算行为。[#1419](https://github.com/Datus-ai/Datus-agent/pull/1419) [#1435](https://github.com/Datus-ai/Datus-agent/pull/1435)
- **并发文件编辑** - 针对同一路径的 `edit_file` 调用会串行执行并检查文件版本，避免多个调用同时读取旧内容、互相覆盖却都报告成功。[#1429](https://github.com/Datus-ai/Datus-agent/pull/1429)
- **托管会话与自定义节点配置** - 基础 Agent 节点现在按 `node_config.system_prompt` 选择模板；请求级数据源未绑定时不再中断整个对话轮次；上下文压缩归档会使用显式配置的 `session_dir`，支持项目快照只读、会话目录单独挂载为可写的部署方式。[#1437](https://github.com/Datus-ai/Datus-agent/pull/1437) [#1438](https://github.com/Datus-ai/Datus-agent/pull/1438) [#1439](https://github.com/Datus-ai/Datus-agent/pull/1439)

**升级说明**

- **Dosi 0.1.12 下 `where` 的语义变化** - 含窗口指标的查询里，`where` 对分组字段的条件现在过滤的是结果行而不是参与排名的行，保留的行仍带着全体人群算出的名次和分区计数。要得到之前的数字，把条件改传 `context_filter`。用来限定租户人群的行级指标策略同样必须写进 `context_filter`。[指标与维度](https://docs.datus.ai/0.4/knowledge_base/metrics/)
- **升级 Dosi 语义依赖** - 使用原生归因与维度推荐需安装 `datus-semantic-core>=0.2.6` 和 `datus-semantic-dosi>=0.1.14`；`datus-semantic-dosi 0.1.14` 固定依赖 `dosi-engine 0.1.11`。[#1421](https://github.com/Datus-ai/Datus-agent/pull/1421) [#1443](https://github.com/Datus-ai/Datus-agent/pull/1443) [datus-semantic-adapter#101](https://github.com/Datus-ai/datus-semantic-adapter/pull/101) [#107](https://github.com/Datus-ai/datus-semantic-adapter/pull/107) [Dosi 语义适配器文档](https://docs.datus.ai/zh/0.4/adapters/dosi_semantic_adapter/)
- **同步模型 SDK 依赖** - 自行维护依赖锁文件或模型兼容性补丁的部署应更新为 `openai>=2.45,<3`、`openai-agents[litellm]==0.18.1`、`litellm==1.100.1` 和 `httpx==0.28.1`；图片读取还需要 `Pillow>=10.4`。[#1412](https://github.com/Datus-ai/Datus-agent/pull/1412) [#1418](https://github.com/Datus-ai/Datus-agent/pull/1418) [图片读取文档](https://docs.datus.ai/zh/0.4/configuration/image_tool/)

### 0.4.1

**新功能**

- **接入 TiDB、BigQuery、MaxCompute 和 GaussDB(DWS)** - 扩展数据库支持，数据源安装界面新增 `datus-bigquery`、`datus-maxcompute` 和 `datus-dws`。配置文档补充认证与命名空间说明，包括 BigQuery 的 JSON 对象凭据和 DWS 的 TLS 配置。每轮对话都会注入当前适配器提供的 SQL 兼容性信息，DWS 兼容模式也会随数据源切换更新。[#1377](https://github.com/Datus-ai/Datus-agent/pull/1377) [#1380](https://github.com/Datus-ai/Datus-agent/pull/1380) [#1383](https://github.com/Datus-ai/Datus-agent/pull/1383) [#1385](https://github.com/Datus-ai/Datus-agent/pull/1385) [#1389](https://github.com/Datus-ai/Datus-agent/pull/1389) [数据库适配器文档](https://docs.datus.ai/zh/0.4/adapters/db_adapters/)

**增强**

- **Dosi 建模与参数化指标** - 语义建模现在读取引擎提供的建模规范，`query_metrics` 支持标量和列表参数。发布时复用已校验的编译结果，只同步本次变更的指标，保留未修改的目录条目，并支持删除失败时回滚。[#1392](https://github.com/Datus-ai/Datus-agent/pull/1392) [#1393](https://github.com/Datus-ai/Datus-agent/pull/1393)
- **根据 DDL 声明语义模型的键** - 新增键声明只依据源表 DDL，保留复合键的完整列集合及顺序，不再反复扫描整表检查空值和重复值来推断键。缺少可用键时，仍会生成可独立使用的模型和指标，并说明省略的关系或依赖指标。精简后的源表检查结果仍保留原始 DDL，已有会话也会刷新缓存中的建模指令。此流程替代了此前的键扫描校验路径及其标识符引用处理。[#1404](https://github.com/Datus-ai/Datus-agent/pull/1404) [#1397](https://github.com/Datus-ai/Datus-agent/pull/1397)
- **Flink、Kubernetes 与 EKS 插件指南** - 新增中英文使用文档，介绍三个插件的安装，以及从 EKS、Kubernetes 到 Flink Operator 的操作流程。[#1359](https://github.com/Datus-ai/Datus-agent/pull/1359)

**Bug 修复**

- **模型 SDK 与推理记录回放** - `openai-agents` 升级至 0.13.4。DeepSeek 和 Kimi 对话按轮次回放各自的推理内容，避免把一轮的推理复制到其他轮次；Kimi 默认模型改为 `kimi-k3`。[#1400](https://github.com/Datus-ai/Datus-agent/pull/1400)
- **上下文压缩结果正确用于模型请求** - 自动压缩会在首次及后续模型调用前检查完整输入，后续请求使用压缩后的上下文。会话历史以原子操作保存，同时保留当前用户请求、运行中追加的消息、用量记录和轮次编号。重写历史后，旧的上下文占用数据立即失效，由下一次模型响应重新测量，避免 CLI 百分比停留在旧值或依据旧数据反复压缩。[#1394](https://github.com/Datus-ai/Datus-agent/pull/1394) [#1406](https://github.com/Datus-ai/Datus-agent/pull/1406)
- **会话标题与计划模式持久化** - 会话压缩后仍保留原始标题，后续消息不会意外改名；复制或回退会话也会保留标题，执行 `/clear` 后则由下一条用户消息重新命名。计划模式设置与实测上下文用量统一存入会话数据库，删除会话时也会清理旧状态文件。复制和回退只继承标题，不沿用源会话的计划模式或上下文用量状态。[#1407](https://github.com/Datus-ai/Datus-agent/pull/1407)
- **Claude 与 Codex 运行中追加消息** - 在原生 Claude 和 Codex 流式执行过程中输入的消息，现在会进入下一次模型调用，不再一直排队到整次运行结束。[#1390](https://github.com/Datus-ai/Datus-agent/pull/1390)
- **CLI 启动不再被适配器安装拖住** - 修复缺少数据库适配器时连接超时失效、并发重复安装的问题。启动时展示安装状态和可操作的错误提示，上下文加载失败也会按实际原因分类。[#1369](https://github.com/Datus-ai/Datus-agent/pull/1369)

**升级说明**

- **移除旧工作流与节点** - 使用 `reflection`、`dynamic`、`metric_to_sql` 工作流，或 `reasoning`、`reflect`、`search_metrics`、`date_parser`、`doc_search` 节点的配置及检查点，需要迁移到 `fixed` / `gen_sql_agentic` 和对应函数工具。日期解析语言配置改为 `agent.date_parsing.language`。[#1381](https://github.com/Datus-ai/Datus-agent/pull/1381)
- **语义建模依赖与工具调整** - 请使用提供建模规范和已编译校验结果的 Dosi 适配器版本；CI 依赖现要求 `datus-semantic-dosi>=0.1.9`，锁文件中的适配器与引擎均为 0.1.9。`validate_semantic_key_candidates` 工具，以及旧的 `osi-semantic-authoring`、`semantic-sql-history-profiler` 技能已移除；自定义工具或技能列表应调整为当前 `semantic_modeling` 流程。[#1393](https://github.com/Datus-ai/Datus-agent/pull/1393) [#1404](https://github.com/Datus-ai/Datus-agent/pull/1404)

### 0.4.0

**新功能**

- **统一 Dosi 语义建模** - Dosi 现在是默认的原生语义 adapter，新增、修改、删除、校验和 Knowledge Base 同步统一收敛到 `semantic_modeling`；支持按文件定位、多模型路由、安全删除和失败回滚。MetricFlow 与旧 OSI 项目保留查询能力，但不再作为新的 authoring 路径。[#1237](https://github.com/Datus-ai/Datus-agent/pull/1237) [#1249](https://github.com/Datus-ai/Datus-agent/pull/1249) [#1251](https://github.com/Datus-ai/Datus-agent/pull/1251) [#1282](https://github.com/Datus-ai/Datus-agent/pull/1282) [#1287](https://github.com/Datus-ai/Datus-agent/pull/1287) [#1289](https://github.com/Datus-ai/Datus-agent/pull/1289) [datus-semantic-adapter#69](https://github.com/Datus-ai/datus-semantic-adapter/pull/69) [#76](https://github.com/Datus-ai/datus-semantic-adapter/pull/76) [Dosi adapter 文档](https://docs.datus.ai/zh/0.4/adapters/dosi_semantic_adapter/) [语义建模文档](https://docs.datus.ai/zh/0.4/subagent/semantic_modeling/)
- **Dosi 成为独立指标引擎** - DATUS extension 1.4 新增同比/环比、滚动、累计、排名、LEAD、统计窗口以及过滤型和组合型派生指标，同时提供原生 MCP HTTP/stdio 服务。[osi-engine#29](https://github.com/Datus-ai/osi-engine/pull/29) [#31](https://github.com/Datus-ai/osi-engine/pull/31) [#34](https://github.com/Datus-ai/osi-engine/pull/34) [#35](https://github.com/Datus-ai/osi-engine/pull/35) [#44](https://github.com/Datus-ai/osi-engine/pull/44) [#45](https://github.com/Datus-ai/osi-engine/pull/45) [#46](https://github.com/Datus-ai/osi-engine/pull/46) [datus-semantic-adapter#75](https://github.com/Datus-ai/datus-semantic-adapter/pull/75) [#82](https://github.com/Datus-ai/datus-semantic-adapter/pull/82) [Datus Extensions](https://dosi.datus.ai/zh/datus-extensions/) [窗口指标](https://dosi.datus.ai/zh/window-extension/) [MCP 文档](https://dosi.datus.ai/zh/mcp/)
- **Oracle 端到端支持** - 包含 DB adapter、Oracle 19c 兼容的 dialect operations、SQL skill、Dosi SQL lowering 和 ODPI-C executor，以及 Agent 安装和执行链路。[#1272](https://github.com/Datus-ai/Datus-agent/pull/1272) [datus-db-adapters#84](https://github.com/Datus-ai/datus-db-adapters/pull/84) [osi-engine#52](https://github.com/Datus-ai/osi-engine/pull/52) [datus-semantic-adapter#83](https://github.com/Datus-ai/datus-semantic-adapter/pull/83) [DB adapter 文档](https://docs.datus.ai/zh/0.4/adapters/db_adapters/) [Dosi connector 文档](https://dosi.datus.ai/zh/connectors/)
- **GaussDB/openGauss 端到端支持** - 支持官方驱动和纯 Python pg8000、SHA-256 认证、PG/A/B 兼容模式、完整 TLS `sslmode` 和 CA 校验，以及 Dosi 原生执行。[#1279](https://github.com/Datus-ai/Datus-agent/pull/1279) [#1295](https://github.com/Datus-ai/Datus-agent/pull/1295) [datus-db-adapters#96](https://github.com/Datus-ai/datus-db-adapters/pull/96) [#100](https://github.com/Datus-ai/datus-db-adapters/pull/100) [#102](https://github.com/Datus-ai/datus-db-adapters/pull/102) [osi-engine#50](https://github.com/Datus-ai/osi-engine/pull/50) [#57](https://github.com/Datus-ai/osi-engine/pull/57) [#58](https://github.com/Datus-ai/osi-engine/pull/58) [数据源文档](https://docs.datus.ai/zh/0.4/configuration/datasources/) [Dosi connector 文档](https://dosi.datus.ai/zh/connectors/)
- **项目打包交付** - 新增 `datus package`，可将项目配置、语义模型、skills、模板和报告导出为不含凭据的自包含 ZIP；文件工具同时取消扩展名白名单，可操作 Dockerfile、Terraform、notebook 等项目文件。[#1262](https://github.com/Datus-ai/Datus-agent/pull/1262) [#1260](https://github.com/Datus-ai/Datus-agent/pull/1260) [文档](https://docs.datus.ai/zh/0.4/cli/package_command/)

**Bug 修复**

- **语义建模和查询正确性** - 统一半开时间区间，并修复 SQL preflight、多维 attribution 部分失败处理、预览校验错误透传、SQLite bridge、Dosi dry-run SQL 格式及 Oracle service name 映射。[#1238](https://github.com/Datus-ai/Datus-agent/pull/1238) [#1242](https://github.com/Datus-ai/Datus-agent/pull/1242) [#1253](https://github.com/Datus-ai/Datus-agent/pull/1253) [#1292](https://github.com/Datus-ai/Datus-agent/pull/1292) [datus-semantic-adapter#74](https://github.com/Datus-ai/datus-semantic-adapter/pull/74) [#79](https://github.com/Datus-ai/datus-semantic-adapter/pull/79) [#80](https://github.com/Datus-ai/datus-semantic-adapter/pull/80) [#83](https://github.com/Datus-ai/datus-semantic-adapter/pull/83)
- **运行控制和会话可靠性** - 子 Agent 现在会正确继承请求级权限 profile，等待 `ask_user` 时取消可真正终止任务；同时修复 `/chat/history` 500、并行工具调用重复文本，以及返回失败却被追踪为成功的问题。[#1248](https://github.com/Datus-ai/Datus-agent/pull/1248) [#1268](https://github.com/Datus-ai/Datus-agent/pull/1268) [#1273](https://github.com/Datus-ai/Datus-agent/pull/1273) [#1280](https://github.com/Datus-ai/Datus-agent/pull/1280) [#1284](https://github.com/Datus-ai/Datus-agent/pull/1284)
- **数据库兼容性** - StarRocks 在 `information_schema` 超时后回退到 `SHOW` 获取表和列；GaussDB 修复 macOS 连接并拒绝误加载 PostgreSQL libpq；Dosi 修复 DOUBLE 被错误返回为字符串。[datus-db-adapters#93](https://github.com/Datus-ai/datus-db-adapters/pull/93) [#98](https://github.com/Datus-ai/datus-db-adapters/pull/98) [#101](https://github.com/Datus-ai/datus-db-adapters/pull/101) [osi-engine#42](https://github.com/Datus-ai/osi-engine/pull/42)

**升级说明**

- **Dosi-only 语义创作** - 新的语义 authoring 只支持 Dosi；旧 `gen_semantic_model` 和 `gen_metrics` 入口仍保留兼容调用，但最终统一进入 `semantic_modeling`。[#1287](https://github.com/Datus-ai/Datus-agent/pull/1287) [#1289](https://github.com/Datus-ai/Datus-agent/pull/1289)
- **Dosi 版本要求** - Datus Agent 0.4.0 应搭配 `datus-semantic-dosi 0.1.7` 和 `dosi-engine 0.1.7`。已发布 wheel 支持 Linux x86_64、Linux aarch64 和 macOS arm64；其他平台需要从源码安装或提供兼容 wheel。[datus-semantic-adapter#82](https://github.com/Datus-ai/datus-semantic-adapter/pull/82) [osi-engine#64](https://github.com/Datus-ai/osi-engine/pull/64) [Dosi 安装文档](https://dosi.datus.ai/zh/install/)

## 0.3

### 0.3.9

**新功能**

- **Datus Plugin 体系** - 第三方能力现可通过 Plugin 扩展 Datus，无需修改 Datus Agent 本身。Plugin 可提供 `datus <plugin>` CLI 命令、内置 Skill 和额外的提示词上下文；支持安装、升级、启停、离线打包与导出，并可按项目激活和选择 profile。0.3.9 进一步完善了声明式 `datus-plugin.yml` 契约、外部目录挂载与托管式多租户部署支持。[#1125](https://github.com/Datus-ai/Datus-agent/pull/1125) [#1151](https://github.com/Datus-ai/Datus-agent/pull/1151) [#1153](https://github.com/Datus-ai/Datus-agent/pull/1153) [#1155](https://github.com/Datus-ai/Datus-agent/pull/1155) [#1159](https://github.com/Datus-ai/Datus-agent/pull/1159) [#1192](https://github.com/Datus-ai/Datus-agent/pull/1192) [Plugin 文档](https://docs.datus.ai/zh/0.3/plugin/introduction/) [Plugin 开发文档](https://docs.datus.ai/zh/0.3/plugin/development/)
- **三种输入模式与工具快捷执行** - 在 CLI 中按 `Tab` 可在对话、SQL 和 Bash 模式之间循环切换。对话模式下，使用 `!<tool>` 可直接运行 Agent 工具，使用 `!<plugin>` 可运行已安装 Plugin 的 CLI，并支持命令与参数自动补全。所有操作均遵循现有权限检查，执行结果会自动加入对话上下文，便于 Agent 继续分析。[#1157](https://github.com/Datus-ai/Datus-agent/pull/1157) [#1186](https://github.com/Datus-ai/Datus-agent/pull/1186) [文档](https://docs.datus.ai/zh/0.3/cli/execution_command/)
- **操作系统级 Bash 沙箱** - Bash 命令可在 macOS `sandbox-exec` 或 Linux `bubblewrap` 提供的操作系统级沙箱中运行，并将写入范围限制在工作区、会话数据目录和临时目录。可通过 `/sandbox` 或 `agent.bash.sandbox` 开启；严格模式可进一步限制可访问目录并收紧子进程环境变量，设置 `deny_network: true` 后还可禁止网络访问。沙箱默认关闭；启用后如当前平台缺少可用机制，Bash 命令将被拒绝。[#1181](https://github.com/Datus-ai/Datus-agent/pull/1181) [文档](https://docs.datus.ai/zh/0.3/cli/reference/)

**增强**

- **`execute_sql` 细粒度权限** - SQL 语句按只读、写入、破坏性操作和未知类型分别授权。`auto` 模式现可直接执行 `INSERT` 和 `CREATE`，`UPDATE`、`DELETE`、`DROP` 和 `TRUNCATE` 仍需确认。授权范围严格限定到具体语句类型，也可在 `agent.yml` 中自定义规则，或在确认弹窗中将语句加入项目级允许列表。[#1173](https://github.com/Datus-ai/Datus-agent/pull/1173)
- **Subject Tree 指标由 Semantic Adapter 统一读写** - Subject Tree API 现直接通过项目当前的 Semantic Adapter 读写指标。OSI 指标的 `expression.dialects`、`ai_context` 和 `custom_extensions` 等原生字段可完整保留，新建、编辑或删除指标也不再误写为 MetricFlow 格式。[#1185](https://github.com/Datus-ai/Datus-agent/pull/1185) [datus-semantic-adapter#56](https://github.com/Datus-ai/datus-semantic-adapter/pull/56)
- **TUI 全界面选中与复制** - 状态栏、Todo 侧边栏、队列预览、输入框、搜索结果、权限弹窗和内嵌向导等所有可见区域均可选中复制。复制内容会自动排除面板边框和补白。[#1150](https://github.com/Datus-ai/Datus-agent/pull/1150)
- **同一项目支持多个 OSI 语义模型** - 语义模型的生成、校验、发布、检索、清理和指标生成现均按模型名隔离。系统会根据显式名称、业务域和核心事实表稳定选择目标模型，避免同一数据库中的无关模型被误选或覆盖。[#1168](https://github.com/Datus-ai/Datus-agent/pull/1168) [#1169](https://github.com/Datus-ai/Datus-agent/pull/1169) [#1189](https://github.com/Datus-ai/Datus-agent/pull/1189) [datus-semantic-adapter#53](https://github.com/Datus-ai/datus-semantic-adapter/pull/53) [#55](https://github.com/Datus-ai/datus-semantic-adapter/pull/55)
- **权限模式快捷键** - 按 `Ctrl+P` 可在 `normal` → `auto` → `dangerous` 之间循环切换权限模式，并且在 Agent 流式输出期间仍可使用。[#1187](https://github.com/Datus-ai/Datus-agent/pull/1187) [文档](https://docs.datus.ai/zh/0.3/cli/chat_command/)
- **`/init` 与 `/build-kb` 减少 Todo 噪声** - 精简了知识库构建过程中的中间 Todo，减少重复任务，使进度信息更聚焦。[#1156](https://github.com/Datus-ai/Datus-agent/pull/1156)

**Bug 修复**

- **`Escape` 即时中断** - 按 `Escape` 现会立即取消正在运行的轮次，无需等待当前模型调用返回。中断前已产生的部分响应会保留在会话历史中；尚未产生响应的轮次则会恢复为可编辑输入。[#1194](https://github.com/Datus-ai/Datus-agent/pull/1194)
- **DuckDB 版本与内存库 Catalog 修复** - DuckDB 依赖统一固定为 1.5.2，以保持扩展和 Iceberg 行为一致。`GET /api/v1/catalog/list` 现可正确返回内存 DuckDB 数据源及其已挂载的 Iceberg REST Catalog。[#1184](https://github.com/Datus-ai/Datus-agent/pull/1184) [#1191](https://github.com/Datus-ai/Datus-agent/pull/1191)

**升级说明**

- **`!<sql>` 快捷方式已替换** - `!` 前缀不再执行 SQL。请按 `Tab` 切换到 `sql>` 模式；`!` 现用于运行 Agent 工具或 Plugin CLI，并优先匹配工具。[#1157](https://github.com/Datus-ai/Datus-agent/pull/1157) [#1186](https://github.com/Datus-ai/Datus-agent/pull/1186) [文档](https://docs.datus.ai/zh/0.3/cli/execution_command/)
- **Semantic Adapter 版本要求** - Datus Agent 0.3.9 要求 `datus-semantic-core>=0.2.2`。单独安装 Adapter 时，应使用 `datus-semantic-metricflow>=0.2.11`；使用 OSI 语义模型时，应使用 `datus-semantic-osi>=0.1.4`，以获得匹配的多模型和指标读写支持。[#1185](https://github.com/Datus-ai/Datus-agent/pull/1185) [datus-semantic-adapter#53](https://github.com/Datus-ai/datus-semantic-adapter/pull/53) [#56](https://github.com/Datus-ai/datus-semantic-adapter/pull/56)

### 0.3.8

**新功能**

- **[Experimental] 可选的 Metadata 全文检索** - 设置 `kb.search.mode: fts` 后，可使用 LanceDB 0.34 原生 FTS 和中文 n-gram 索引检索 metadata。默认仍使用 vector 模式；FTS 会严格检查索引兼容性，并支持增量更新。[#1112](https://github.com/Datus-ai/Datus-agent/pull/1112) [#1141](https://github.com/Datus-ai/Datus-agent/pull/1141) [文档](https://docs.datus.ai/zh/0.3/knowledge_base/metadata_fts/)
- **Semantic SQL History Profiler** - `gen_semantic_model` 可利用历史 SQL 和 success-story SQL 收集列使用、数据分布、日期跨度、join 覆盖率和常用筛选条件等证据，辅助 MetricFlow 与 OSI 语义模型生成。明确提出 profiling 请求时会启用这条深度分析路径，也可显式关闭。[#1082](https://github.com/Datus-ai/Datus-agent/pull/1082) [#1108](https://github.com/Datus-ai/Datus-agent/pull/1108) [文档](https://docs.datus.ai/zh/0.3/subagent/gen_semantic_model/)
- **项目级、符合 OSI 规范的 Semantic Layer** - 语义模型生成、指标生成、AskMetrics、查询和 BI bootstrap 统一使用项目当前启用的 semantic adapter。OSI 语义模型会按 datasource 的真实 SQL dialect 生成，可一次性将完整 OSI 文档同步到 Knowledge Base，并按结构判断字段角色：只有包含 `dimension` block 的字段才是可查询维度，主键和唯一键只从 `describe_table` 提供的数据库约束转录。指标生成与语义模型写入相互隔离，避免改写模型结构或并发覆盖。未显式配置 adapter 的项目仍默认使用 MetricFlow。[#1107](https://github.com/Datus-ai/Datus-agent/pull/1107) [#1120](https://github.com/Datus-ai/Datus-agent/pull/1120) [#1128](https://github.com/Datus-ai/Datus-agent/pull/1128) [#1131](https://github.com/Datus-ai/Datus-agent/pull/1131) [#1148](https://github.com/Datus-ai/Datus-agent/pull/1148) [#1160](https://github.com/Datus-ai/Datus-agent/pull/1160) [#1161](https://github.com/Datus-ai/Datus-agent/pull/1161) [datus-semantic-adapter#41](https://github.com/Datus-ai/datus-semantic-adapter/pull/41) [#42](https://github.com/Datus-ai/datus-semantic-adapter/pull/42) [#43](https://github.com/Datus-ai/datus-semantic-adapter/pull/43) [#50](https://github.com/Datus-ai/datus-semantic-adapter/pull/50) [Semantic Layer 文档](https://docs.datus.ai/zh/0.3/configuration/semantic_layer/) [OSI adapter 文档](https://docs.datus.ai/zh/0.3/adapters/osi_semantic_adapter/)

**增强**

- **高级时间指标作为独立指标** - 指标生成现在会将 cumulative、rolling-window 和 fixed period-over-period 变体生成为独立指标，不再因为已有基础指标而跳过。Semantic adapter 会补充必需的 `metric_time` 分组并返回结构化校验建议，生成的 OSI 指标也会获得与 MetricFlow 一致的业务域 `subject_path`。[#1104](https://github.com/Datus-ai/Datus-agent/pull/1104) [#1111](https://github.com/Datus-ai/Datus-agent/pull/1111) [#1113](https://github.com/Datus-ai/Datus-agent/pull/1113) [#1124](https://github.com/Datus-ai/Datus-agent/pull/1124) [datus-semantic-adapter#38](https://github.com/Datus-ai/datus-semantic-adapter/pull/38) [#39](https://github.com/Datus-ai/datus-semantic-adapter/pull/39) [#40](https://github.com/Datus-ai/datus-semantic-adapter/pull/40)
- **更安全、可观察的 Bash 工具** - `execute_command` 统一更名为 `bash`，支持真实 shell pipeline、命令级 allow/deny/ask 规则、项目 allowlist、单次调用 timeout 和进程组清理。长输出会归档并提供可恢复预览，命令运行时持续显示耗时，读取 stdin 的命令也不再挂住 TUI。[#1092](https://github.com/Datus-ai/Datus-agent/pull/1092) [#1094](https://github.com/Datus-ai/Datus-agent/pull/1094) [#1103](https://github.com/Datus-ai/Datus-agent/pull/1103)
- **Semantic Artifact 刷新保持一致** - MetricFlow 与 OSI YAML 可从已保存的 table semantic profile 更新 `Observed profile` 描述。Semantic model、table profile、vector rows 和 metrics 会在当前 artifact 范围内同步，metric sync 改为只做 upsert，避免覆盖同一 datasource 下的无关指标。[#1090](https://github.com/Datus-ai/Datus-agent/pull/1090) [Knowledge Base API 文档](https://docs.datus.ai/zh/0.3/API/knowledge_base/) [Semantic Model 文档](https://docs.datus.ai/zh/0.3/knowledge_base/semantic_model/)
- `ssl_verify` **支持 Inline PEM** - 模型配置可直接保存 CA certificate 内容，不再依赖运行容器中的证书文件。Native httpx 路径使用内存 `SSLContext`，LiteLLM 路径使用自动清理、按内容去重的临时 CA bundle。[#1102](https://github.com/Datus-ai/Datus-agent/pull/1102) [文档](https://docs.datus.ai/zh/0.3/configuration/agent/)
- **Web 文件工具改为服务端执行** - Web 会话在 `auto` 和 `dangerous` profile 下会由服务端执行 `write_file`、`edit_file` 和 `delete_file`，避免浏览器隐藏、断连或关闭时等待代理结果而超时。SSE 工具事件新增明确的 `proxied` 状态，VS Code 仍保持客户端代理执行。[#1123](https://github.com/Datus-ai/Datus-agent/pull/1123)
- **中英文文档独立构建与搜索** - 英文和中文文档改为两个独立 MkDocs 站点，分别生成搜索索引、版本元数据和 canonical URL。中文页面迁移到 `/zh/<version>/`，避免搜索结果混入另一种语言。[#1152](https://github.com/Datus-ai/Datus-agent/pull/1152) [#1154](https://github.com/Datus-ai/Datus-agent/pull/1154) [文档](https://docs.datus.ai/zh/0.3/develop/)

**Bug 修复**

- **按 Database 隔离 Semantic Storage** - Semantic model 使用完整的 catalog/database/schema/table 标识，同名表不会再互相覆盖；旧的 simple-id 数据会在后续同步时安全清理。`datus-agent run --task_db_name` 也会保留调用方指定的真实 database。[#1115](https://github.com/Datus-ai/Datus-agent/pull/1115) [#1127](https://github.com/Datus-ai/Datus-agent/pull/1127)
- **Agent 与 Gateway 失败可恢复** - LLM stream failure 会返回稳定错误码和可读消息，缺少必填参数的工具调用会返回可重试结果而不是终止整个 turn，自定义 `gen_sql` prompt 缺失时会回退到最新内置模板。Slack 和 Feishu 缺少凭证时会跳过启动，Slack 凭证无效时会快速失败，不再无限重连。[#1116](https://github.com/Datus-ai/Datus-agent/pull/1116) [#1117](https://github.com/Datus-ai/Datus-agent/pull/1117) [#1122](https://github.com/Datus-ai/Datus-agent/pull/1122) [#1134](https://github.com/Datus-ai/Datus-agent/pull/1134) [#1135](https://github.com/Datus-ai/Datus-agent/pull/1135) [#1137](https://github.com/Datus-ai/Datus-agent/pull/1137)
- **运行时依赖兼容性恢复** - 将 `openai` 限制在 2.45.0 以下，避免 `openai-agents==0.7.0` 因 Usage schema 不兼容而在每次模型调用前崩溃；同时将 pandas 固定为 2.1.4，以兼容 Snowflake adapter 并保留 LanceDB 0.34。[#1130](https://github.com/Datus-ai/Datus-agent/pull/1130) [#1136](https://github.com/Datus-ai/Datus-agent/pull/1136)

**升级说明**

- **Bash 工具更名** - 自定义 subagent tool whitelist、MCP/tool 调用或 permission rule 如果仍引用 `execute_command`，需要迁移到 `bash`；对应权限标识为 `bash_tools.bash`。[#1092](https://github.com/Datus-ai/Datus-agent/pull/1092) [#1094](https://github.com/Datus-ai/Datus-agent/pull/1094)
- **项目级 Semantic Adapter 选择** - 使用 OSI 或自定义 semantic format 的项目应将 adapter 选择迁移到项目级 semantic 配置。旧的 node-level semantic-format override 不再决定生成路径；未配置的项目仍默认使用 MetricFlow。[#1107](https://github.com/Datus-ai/Datus-agent/pull/1107) [#1120](https://github.com/Datus-ai/Datus-agent/pull/1120)
- **Semantic Adapter 版本** - Datus-agent 0.3.8 要求 `datus-semantic-core>=0.2.1`。单独安装 MetricFlow adapter 的部署应使用 `datus-semantic-metricflow>=0.2.9`；使用 OSI 语义模型生成时，应使用 `datus-semantic-osi>=0.1.2`，以获得匹配的字段角色和约束处理。[datus-semantic-adapter#50](https://github.com/Datus-ai/datus-semantic-adapter/pull/50)
- **FTS 索引初始化** - 设置 `kb.search.mode: fts` 后，需要执行一次 overwrite metadata bootstrap 来创建 FTS 索引。已有 vector 数据不会自动迁移，FTS 无结果时也不会回退到 vector 检索。[#1112](https://github.com/Datus-ai/Datus-agent/pull/1112)
- **Web 文件权限** - Web 的 `auto` profile 对 workspace 外路径执行写入时，现在需要服务端权限确认；`dangerous` profile 行为不变。[#1123](https://github.com/Datus-ai/Datus-agent/pull/1123)
- **中文文档 URL** - 中文文档从 `/<version>/zh/...` 迁移到 `/zh/<version>/...`；外部书签和硬编码链接需要同步更新。[#1152](https://github.com/Datus-ai/Datus-agent/pull/1152) [#1154](https://github.com/Datus-ai/Datus-agent/pull/1154)

### 0.3.7

**新功能**

- **统一的 Web 搜索与抓取工具** - 新增 `web_tool.web_search` / `web_tool.web_fetch` 工具，agent 可联网搜索并抓取网页正文。后端按当前模型 provider 自动选择（Claude 原生 `web_search`/`web_fetch`、OpenAI hosted search、本地 Tavily），并统一归一化为同一套结果结构，无论用哪个模型，CLI/TUI 展示与 API、`datus -p` 的事件载荷都保持一致。例如 Claude 和 GPT 模型都会优先调用自己的搜索工具，没有内置搜索工具的模型降级到本地 Tavily 配置，如果仍然没有配置则没有搜索能力。[#1050](https://github.com/Datus-ai/Datus-agent/pull/1050) [#1068](https://github.com/Datus-ai/Datus-agent/pull/1068) [#1070](https://github.com/Datus-ai/Datus-agent/pull/1070) [#1081](https://github.com/Datus-ai/Datus-agent/pull/1081) [文档](https://docs.datus.ai/zh/0.3/configuration/web_tool/)

**增强**

- **统一的 `execute_sql` 数据库工具** - 原先分散的 `read_query` / `execute_ddl` / `execute_write` 合并为单个 `execute_sql`，按语句类型自动判定并授权：只读查询（SELECT/SHOW/EXPLAIN）自动放行，写入与 DDL 走权限确认（在 permission mode 为 dangerous 时才会自动执行）。同时解除了对 DDL 语句类型的预先限制，确认后即可执行 `CREATE DATABASE` / `TRUNCATE` / `MERGE` 等语句。[#1062](https://github.com/Datus-ai/Datus-agent/pull/1062)
- **`list_tables` 返回限定名** - 列表项由裸 `table_name` 改为 `qualified_name`（`[db.][schema.]table`），只补全调用方未指定的命名空间层级，便于在跨 db/schema 场景中构造合法的后续查询引用。[#1078](https://github.com/Datus-ai/Datus-agent/pull/1078)
- **完善 OSI 指标生成与 AskMetrics 语义指标链路** - 将 OSI 语义模型收敛为业务域级别，新增 describe_table 时的表级 semantic profile 同步/展示，并增强 ask_metrics 查询时的指标发现、跨表 join 控制及累计/滚动指标查询能力。[#1061](https://github.com/Datus-ai/Datus-agent/pull/1061) [#1055](https://github.com/Datus-ai/Datus-agent/pull/1055) [文档](https://docs.datus.ai/zh/0.3/adapters/osi_semantic_adapter/)
- **build-kb / init 扫描全部文本文件** - `/build-kb` 与 `/init` 不再按固定后缀白名单扫描，改为按内容识别文本文件，无扩展名或少见后缀的文本也能纳入，二进制与超大文件（>~1MB）自动跳过。[#1059](https://github.com/Datus-ai/Datus-agent/pull/1059)
- **权限确认弹窗可读化** - 权限确认时的工具参数改为按 markdown 分块渲染（SQL 用代码块高亮、嵌套结构用 JSON 块），能更清晰的看到需要确认的内容。[#1069](https://github.com/Datus-ai/Datus-agent/pull/1069)

**Bug 修复**

- **工具失败展示与 write_file 扩展名** - 修复 Claude 原生 / Codex 后端下工具执行失败仍显示绿色 ✓ 的问题（现正确显示 ✗）；同时解除 `write_file` 的扩展名白名单限制，可写出 `.sh` / `.tf` 等文件。[#1077](https://github.com/Datus-ai/Datus-agent/pull/1077)
- **catalog/list 按 datasource 配置的 database 限定** - `GET /api/v1/catalog/list` 不再列出服务器实例上的全部 database，只返回 datasource 实际绑定的 database。[#1064](https://github.com/Datus-ai/Datus-agent/pull/1064)
- **语义适配器运行时 DB 上下文** - 选中的 catalog/database/schema 会作为运行时 DB 上下文贯穿 API 与 agent，语义适配器配置与 SemanticTools 会随上下文切换自动重建。[#1066](https://github.com/Datus-ai/Datus-agent/pull/1066)
- **CLI 抑制 LiteLLM 控制台日志** - LiteLLM 的 INFO 日志改写入 Datus 日志文件，不再泄漏到 TUI 界面。[#1071](https://github.com/Datus-ai/Datus-agent/pull/1071)

**升级说明**

- **数据库 SQL 工具合并** - `read_query` / `execute_ddl` / `execute_write` 不再作为独立的 agent/MCP 工具暴露，统一为单个 `execute_sql`；自定义 subagent 工具白名单或脚本若引用了旧工具名，需迁移到 `execute_sql`。[#1062](https://github.com/Datus-ai/Datus-agent/pull/1062)

### 0.3.6

**增强**

- **可限定范围的 `/init` 与 `/build-kb`** - `/init` 现在支持传入可选 scope 文本，`/build-kb` 支持跳过确认步骤，便于在明确范围或自动化场景中更直接地构建知识库。[#1033](https://github.com/Datus-ai/Datus-agent/pull/1033) [init 文档](https://docs.datus.ai/zh/0.3/cli/init_command/) [build-kb 文档](https://docs.datus.ai/zh/0.3/cli/build_kb_command/)
- **模型级 SSL 校验配置** - 模型 provider 可通过 `ssl_verify` 配置 `true`、`false` 或 CA bundle 路径，以连接私有 CA 或自签名证书的 LLM endpoint；模型级配置优先级高于 `SSL_VERIFY` 和 `SSL_CERT_FILE` 环境变量。[#1043](https://github.com/Datus-ai/Datus-agent/pull/1043) [文档](https://docs.datus.ai/zh/0.3/configuration/agent/)
- **API 运行时堆栈诊断** - API server 支持通过 `SIGUSR1` 将 live async task stack dump 到日志中，便于在不停止进程的情况下排查生产环境卡住问题。[#1037](https://github.com/Datus-ai/Datus-agent/pull/1037)

**Bug 修复**

- **Session 与 Catalog API 响应更稳定** - session 和 catalog endpoint 中较慢的同步文件系统或 datasource 调用会移出 event loop 并设置有界超时，避免单个慢请求拖住整个 API 进程。[#1036](https://github.com/Datus-ai/Datus-agent/pull/1036)
- **Datasource Override 保留 Database 上下文** - 修复 datasource 名称被当作物理 database 名称使用的问题；Chat 请求现在会把 datasource override 与 database context 分开传递，connection、gateway、subagent 和 validation 路径都会保留这两个概念的区别。[#1048](https://github.com/Datus-ai/Datus-agent/pull/1048)
- **Release 与测试稳定性** - Prepare Release workflow 现在会在 locked sync 前重新生成 `uv.lock`；BIRD SQLite fixtures 会隔离到临时目录，避免测试之间互相污染。[#1039](https://github.com/Datus-ai/Datus-agent/pull/1039) [#1047](https://github.com/Datus-ai/Datus-agent/pull/1047)

**升级说明**

- **Skill 执行方式** - Skill 现在通过 `load_skill` 执行；旧的 `skill_execute_command` 路径和 skill config 中的 `allowed_commands` 字段已移除。[#1033](https://github.com/Datus-ai/Datus-agent/pull/1033)
- **数据库 Schema 工具** - `get_table_ddl` 不再作为面向 agent/MCP 的工具暴露。用户侧 schema 和样例数据检查请使用 `describe_table` 和 `read_query`。[#1031](https://github.com/Datus-ai/Datus-agent/pull/1031)

### 0.3.5

**新功能**

- **Strict OSI 语义创作路径** - `gen_semantic_model` / `gen_metrics` 现可按 OSI adapter 自动进入严格 OSI authoring 模式，生成 OSI core YAML，通过 adapter 校验、dry-run 后发布，并把可查询指标同步回 Knowledge Base，避免 MetricFlow-only 字段泄漏到源语义模型中。[#1007](https://github.com/Datus-ai/Datus-agent/pull/1007) [文档](https://docs.datus.ai/zh/0.3/adapters/osi_semantic_adapter/)
- **Metric Preview API** - 新增已保存指标的维度发现与 SQL 预览接口，SaaS metric editor 可在 UI 中列出可查询维度、dry-run 编译指标 SQL，并用结构化 preflight 错误提示不兼容维度组合。[#992](https://github.com/Datus-ai/Datus-agent/pull/992)
- **轻量化 `/init` + 全新 `/build-kb`** - `/init` 现在只做快速项目扫描、`AGENTS.md` 清单和文件类 knowledge/memory 写入；重型向量知识库构建迁移到新的 `/build-kb` 命令，支持按文件、表、datasource 或业务域限定范围，并通过内置 `storage-classify` skill 路由 semantic models、metrics、reference SQL、knowledge、memory、skills 和 `AGENTS.md`。[#997](https://github.com/Datus-ai/Datus-agent/pull/997) [#1022](https://github.com/Datus-ai/Datus-agent/pull/1022) [文档](https://docs.datus.ai/zh/0.3/cli/build_kb_command/)

**增强**

- **系统 Prompt 前缀缓存** - AgenticNode 在 session 首次 LLM 调用时快照系统 prompt，后续轮次复用同一前缀以稳定命中 Anthropic ephemeral cache / OpenAI prompt cache；当前 datasource 等运行时信息改走 user turn 的 `<system_reminder>` 注入，切换模型时自动重建快照。[#996](https://github.com/Datus-ai/Datus-agent/pull/996)
- **AskMetrics 查询流升级** - `ask_metrics` 支持可选的最终结果选择、完整 `query_metrics` 结果缓存和压缩预览展示，并能在同环比问题中自动扩展当前值、上一周期值和差值指标，提升 benchmark 与复杂指标问答的稳定性。[#1005](https://github.com/Datus-ai/Datus-agent/pull/1005) [文档](https://docs.datus.ai/zh/0.3/subagent/ask_metrics/)
- **同环比指标生成与查询** - `gen_metrics` 可从 LAG SQL 自动生成 `offset_window` 派生指标，`ask_metrics` 会按 offset metadata 匹配正确时间粒度维度，减少因粒度不匹配导致的首期数据缺失。[#989](https://github.com/Datus-ai/Datus-agent/pull/989)
- **非交互式 Plan Mode** - `datus -p` 新增 `--plan-mode`，print mode 与 benchmark 场景中计划生成后可自动确认执行，不再因等待人工确认而卡住。[#993](https://github.com/Datus-ai/Datus-agent/pull/993)

**Bug 修复**

- **并发权限弹窗不再互相阻塞** - 权限 prompt 锁从 event loop 作用域改为 broker 作用域，独立会话和 sub-agent 在同一 API worker 上不会再互相卡住，同时保留单次运行内一次只展示一个权限弹窗的行为。[#1035](https://github.com/Datus-ai/Datus-agent/pull/1035)
- **交互式 API 会话保持在线** - 当 `AgentConfig` fingerprint 变化但旧 `DatusService` 仍有活跃任务时，缓存不再提前替换实例，避免用户回复 `/chat/user_interaction` 时命中新的空 task manager 并返回 `SESSION_NOT_FOUND`。[#1032](https://github.com/Datus-ai/Datus-agent/pull/1032)
- **Claude 原生 SDK 路径完整执行 Hook 生命周期** - Claude 订阅 OAuth token 路径现在与 OpenAI Agents SDK Runner 路径一致，会完整触发 permission、compact、generation 等 hook，不再绕过权限策略或生命周期回调。[#980](https://github.com/Datus-ai/Datus-agent/pull/980)
- **指标 queryability 与预览更稳** - 修复 metric preview 返回 datasource id 而不是物理 database、queryability publish gate 不接受 canonical `metric_time` evidence、period-offset metric discovery 不稳定，以及 offset-derived metric bootstrap 依赖 authoring format 的问题。[#1019](https://github.com/Datus-ai/Datus-agent/pull/1019) [#1018](https://github.com/Datus-ai/Datus-agent/pull/1018) [#1017](https://github.com/Datus-ai/Datus-agent/pull/1017) [#1011](https://github.com/Datus-ai/Datus-agent/pull/1011)
- **Anthropic SDK 认证头冲突** - 修复环境变量凭证回退时 Anthropic SDK 发送双重 `Authorization` header 的问题。[#991](https://github.com/Datus-ai/Datus-agent/pull/991)
- **Python 3.12 CLI 帮助显示恢复可读** - 将 `DBType`、`LLMProvider`、`EmbeddingProvider`、`SQLType` 迁移为 `StrEnum`，避免 argparse 在 Python 3.12 下把枚举候选值显示成原始类名。[#1001](https://github.com/Datus-ai/Datus-agent/pull/1001)
- **非 DB 节点也能拿到当前日期** - 日期注入从 datasource catalog 注入中拆出，`gen_visual_report`、`skill_creator` 等没有数据库工具的节点也能在 system prompt 中获得当前日期上下文。[#1026](https://github.com/Datus-ai/Datus-agent/pull/1026)
- **旧版 JSON 数组用户消息可正确解析** - `extract_user_input()` 现在能识别旧版本保存的 JSON 数组消息内容，Web 侧边栏不再直接显示原始 JSON 字符串。[#888](https://github.com/Datus-ai/Datus-agent/pull/888)
- **API 关闭时不再丢弃后台任务** - 新增统一 background task 注册与 drain 机制，FastAPI lifespan shutdown 前会等待 fire-and-forget 任务完成并记录异常，同时补齐 `DatusServiceCache.shutdown()` 调用。[#1003](https://github.com/Datus-ai/Datus-agent/pull/1003)
- **CLI 退出不再触发 RuntimeWarning** - 修复 prompt_toolkit teardown 期间 `run_in_terminal_sync()` 创建的 coroutine 被 loop close 丢弃导致的 `RuntimeWarning: coroutine was never awaited`。[#952](https://github.com/Datus-ai/Datus-agent/pull/952)
- **DBManager 连接状态更健壮** - `DBManager` 现在能容忍被置空的 `_conn_dict` 条目，并在 `list_databases` 失败时记录 traceback，减少长会话或异常恢复中的连接状态崩溃。[#994](https://github.com/Datus-ai/Datus-agent/pull/994)

### 0.3.4

**新功能**

- **AskMetrics 子代理** - 面向 KPI、趋势、group-by 和 attribution 问题的专属 metric QA agent，会优先使用 metric 专用工具与提示词而非裸 SQL，并支持自定义路由、模板和工具。[#954](https://github.com/Datus-ai/Datus-agent/pull/954) [文档](https://docs.datus.ai/zh/0.3/subagent/ask_metrics/)
- **OpenRouter Provider** - 用一个 `OPENROUTER_API_KEY` 即可访问完整的 vendor/model 目录；`/model` 选择器新增搜索过滤，并隐藏 Anthropic Claude 的非 canonical `-fast` 别名。[#973](https://github.com/Datus-ai/Datus-agent/pull/973) [#936](https://github.com/Datus-ai/Datus-agent/pull/936) [文档](https://docs.datus.ai/zh/0.3/cli/model_command/)
- **自更新命令** - `datus upgrade` / `datus update` 可在 CLI 中检查并安装 `datus-*` 包的新版本；交互式会话启动时会提示可用新版本，`--check` 则只查看不安装。[#949](https://github.com/Datus-ai/Datus-agent/pull/949)
- **Print 模式 Orchestrator 工具** - `--orchestrator-tools` 让外部 orchestrator 通过代理工具请求 issue 评论、状态更新、人工输入、blocked 标记和 mission 完成，且每个工具的 strict JSON schema 都被完整保留。[#950](https://github.com/Datus-ai/Datus-agent/pull/950)

**增强**

- **默认可查询的指标** - 指标生成现在会提取一份 queryability contract，并用 `query_metrics(dry_run=True)` 校验，因此不再产出结构合法、却无法按原始粒度查询的指标。[#943](https://github.com/Datus-ai/Datus-agent/pull/943) [#962](https://github.com/Datus-ai/Datus-agent/pull/962)
- **隔离的 Agent Memory** - 每个 agent 拥有一份独立的 2000 字节 `MEMORY.md`，仅能通过 `add_memory` / `edit_memory` 写入；sub-agent 只以只读方式继承。[#975](https://github.com/Datus-ai/Datus-agent/pull/975) [文档](https://docs.datus.ai/zh/0.3/integration/memory/)
- **内置知识抽取** - 外部知识生成从旧的 `ext_knowledge` 向量子系统切换为内置的 `extract-knowledge` skill，精简了遗留存储与工具面，同时保留 knowledge-base API。[#932](https://github.com/Datus-ai/Datus-agent/pull/932)
- **更强的 Snowflake 支持** - Snowflake 现支持 inline PEM 私钥、拒绝不支持的 catalog 参数，并在 DB 与 MetricFlow adapter 中规范化 time-grain 查询；文档也明确 password 与私钥二选一、warehouse 必填，且通常不应设置 catalog。[#937](https://github.com/Datus-ai/Datus-agent/pull/937) [datus-db-adapters#70](https://github.com/Datus-ai/datus-db-adapters/pull/70) [datus-db-adapters#72](https://github.com/Datus-ai/datus-db-adapters/pull/72) [datus-semantic-adapter#27](https://github.com/Datus-ai/datus-semantic-adapter/pull/27) [datus-semantic-adapter#28](https://github.com/Datus-ai/datus-semantic-adapter/pull/28) [datus-semantic-adapter#29](https://github.com/Datus-ai/datus-semantic-adapter/pull/29) [文档](https://docs.datus.ai/zh/0.3/configuration/datasources/)
- **统一的 `gen_sql` 命名** - SQL 生成节点、工作流、配置、CLI 命令（`/gen_sql`）、prompt 模板和 sub-agent 名称统一为同一套 `gen_sql` 命名；使用旧 `generate_sql` / `sql_system` 配置的项目需要迁移。[#935](https://github.com/Datus-ai/Datus-agent/pull/935) [文档](https://docs.datus.ai/zh/0.3/configuration/nodes/)
- **可配置的指标批量大小** - `bootstrap-kb --components metrics` 新增 `--metrics-batch-size`；需要逐条 success-story provenance 时设为 `1`，否则保留默认值 `5` 以维持原有吞吐。[#976](https://github.com/Datus-ai/Datus-agent/pull/976)

**Bug 修复**

- **按 Datasource 隔离的指标 Bootstrap** - 多 datasource 项目中指标 bootstrap 现按 datasource 做行级隔离，`overwrite` 不再删除其他 datasource 的 KB 数据，同时加固了 MetricFlow YAML merge、批次刷新、最终指标去重和 CLI 长输出截断。[#974](https://github.com/Datus-ai/Datus-agent/pull/974) [文档](https://docs.datus.ai/zh/0.3/qa/metric-bootstrap-generation-qa/)
- **更稳健的语义指标查询与校验** - Snowflake 表坐标现能正确进入 semantic model 生成提示，多指标维度兼容性有 preflight 与拆分建议，临时 YAML 校验不再扫描无关父目录，非字符串/可空 PyArrow 结果也能安全展示。[#941](https://github.com/Datus-ai/Datus-agent/pull/941) [#946](https://github.com/Datus-ai/Datus-agent/pull/946)
- **跨 Datasource 的 Subject 节点迁移** - 升级旧版 SQLite 存储时会迁移陈旧的 `subject_nodes` UNIQUE 约束，使同名 subject 节点可在不同 datasource 间共存，同时保持同一 datasource 内的去重。[#964](https://github.com/Datus-ai/Datus-agent/pull/964)
- **一个 Datasource 路由到多个 Database** - 单个 datasource 现可路由到多个 database——文件 glob datasource、benchmark 任务、`/database` 切换、DB 工具和节点执行都按 `(datasource, database)` 选择连接，benchmark SQL 任务也可显式指定 datasource。[#961](https://github.com/Datus-ai/Datus-agent/pull/961) [#934](https://github.com/Datus-ai/Datus-agent/pull/934) [datus-db-adapters#71](https://github.com/Datus-ai/datus-db-adapters/pull/71)

### 0.3.3

**新功能**

- **会话自动压缩** - 长对话现在可以自动整理上下文，减少因上下文占满而中断的情况。对话变长时，较早的工具调用记录会归档到磁盘，当前任务仍保留在上下文中；接近上限（约 90%）时，会生成会话摘要并继续运行。`/compact` 也新增了进度提示和摘要面板，完整历史会持久化保存，方便恢复和回溯。[#871](https://github.com/Datus-ai/Datus-agent/pull/871) [#919](https://github.com/Datus-ai/Datus-agent/pull/919) [#933](https://github.com/Datus-ai/Datus-agent/pull/933) [文档](https://docs.datus.ai/zh/0.3/configuration/compact/)
- **实时 Token 用量** - 模型响应时会实时显示本次新增与累计 token 数；状态栏同步展示当前上下文占用和总容量。用量历史会随会话保存，恢复会话或审计成本时都能查看。[#920](https://github.com/Datus-ai/Datus-agent/pull/920)

**增强**

- **Snowflake 密钥对认证** - Snowflake 启用 MFA 后，可改用 RSA 密钥对认证，不必依赖密码连接。配置 `private_key_file`、可选的 `private_key_file_pwd` 和 `role` 后，同一套认证信息会用于 SQL 执行，以及 MetricFlow 指标生成、校验和查询；日志中的凭据会自动脱敏。[#926](https://github.com/Datus-ai/Datus-agent/pull/926) [datus-db-adapters#66](https://github.com/Datus-ai/datus-db-adapters/pull/66) [datus-db-adapters#67](https://github.com/Datus-ai/datus-db-adapters/pull/67) [datus-semantic-adapter#25](https://github.com/Datus-ai/datus-semantic-adapter/pull/25) [文档](https://docs.datus.ai/zh/0.3/configuration/datasources/)
- **离线 Embedding 降级** - 离线、内网或无法访问 Hugging Face 时，Datus 不再卡在 embedding 模型下载上。上下文搜索和 `@` 引用补全会临时降级，并提示模型名、缓存路径、相关环境变量和修复方法；数据库工具和普通聊天仍可继续使用。文档也补充了预先缓存模型、或改用 OpenAI 兼容 embedding 服务的离线部署方案。[#870](https://github.com/Datus-ai/Datus-agent/pull/870)
- **Codex 缓存策略优化** - 使用 ChatGPT 订阅版 Codex 后端时，多步运行现在可以像官方客户端一样复用 prompt 缓存，降低等待时间和 token 成本。[#918](https://github.com/Datus-ai/Datus-agent/pull/918)
- **`datus -p` 与 `--resume` 支持多轮对话** - Print 模式现在也能恢复并继续指定会话。通过 `datus -p '...' --resume <session_id>` 即可在命令行中接续对话；REPL 与 API chat 也支持用 `--resume` 恢复既有会话。[#914](https://github.com/Datus-ai/Datus-agent/pull/914)

**Bug 修复**

- **自定义 Ask 子代理遵守工具白名单** - `ask_report` / `ask_dashboard` 现在只会看到子代理 `tools` 白名单中允许的工具。未授权的数据库、bash、skill 工具不再暴露给模型，prompt 也不再混入完整聊天工具目录，减少越权调用和上下文污染风险。[#877](https://github.com/Datus-ai/Datus-agent/pull/877) [#878](https://github.com/Datus-ai/Datus-agent/pull/878) [#881](https://github.com/Datus-ai/Datus-agent/pull/881)

### 0.3.2

**新功能**

- **Agent 可观测性（可配置追踪）** - 在 `agent.observability.tracing` 中开启后，运行追踪即可导出到 Langfuse、LangSmith、Datadog、Braintrust 或通用 OTLP collector。可按需采集运行内容并对敏感信息脱敏，同时生成稳定的追踪引用、在运行期对追踪分组，把 benchmark、bootstrap、CLI、chat 等运行归到同一条链路下，便于关联与排查。[#833](https://github.com/Datus-ai/Datus-agent/pull/833) [#864](https://github.com/Datus-ai/Datus-agent/pull/864) [文档](https://docs.datus.ai/zh/0.3/develop/observability/)
- **Visual Artifact 升级：支持 Dashboard** - 新增 `gen_visual_dashboard`，可在 Chat 里像 `gen_visual_report` 一样直接生成 dashboard 风格的 HTML 看板（多图表卡片布局），并可由 **本地 `datus --web` 直接预览**——切换筛选器即按当前条件重跑 SQL、实时刷新，无需 SaaS 后端。报告与看板的生成质量也明显提升：版面更整齐、图表渲染更稳定（多图表并发查询不再触发 DuckDB 竞态）、图表组件统一使用运行时 ChartCard、数据查询更准确，能应对更复杂的报告并支持多轮修改。生成完成后，HTML 的绝对路径会输出到 CLI 消息流中，关闭浏览器标签后仍可凭路径再次打开。[#829](https://github.com/Datus-ai/Datus-agent/pull/829) [#835](https://github.com/Datus-ai/Datus-agent/pull/835) [#842](https://github.com/Datus-ai/Datus-agent/pull/842) [#847](https://github.com/Datus-ai/Datus-agent/pull/847) [#848](https://github.com/Datus-ai/Datus-agent/pull/848) [#849](https://github.com/Datus-ai/Datus-agent/pull/849) [#853](https://github.com/Datus-ai/Datus-agent/pull/853) [#855](https://github.com/Datus-ai/Datus-agent/pull/855) [#863](https://github.com/Datus-ai/Datus-agent/pull/863) [#866](https://github.com/Datus-ai/Datus-agent/pull/866) [#867](https://github.com/Datus-ai/Datus-agent/pull/867) [#869](https://github.com/Datus-ai/Datus-agent/pull/869) [#894](https://github.com/Datus-ai/Datus-agent/pull/894) [#895](https://github.com/Datus-ai/Datus-agent/pull/895) [#901](https://github.com/Datus-ai/Datus-agent/pull/901) [#905](https://github.com/Datus-ai/Datus-agent/pull/905) [#907](https://github.com/Datus-ai/Datus-agent/pull/907) [文档](https://docs.datus.ai/zh/0.3/subagent/gen_visual_dashboard/)
- **运行中追加指令** - agent 还在流式输出时，你可以在 CLI / TUI 继续输入、或通过 API 发送新的指令；它会在模型的下一步被读到并写入会话记录，界面上也会实时显示这条插入——不用打断当前运行。[#824](https://github.com/Datus-ai/Datus-agent/pull/824)

**增强**

- **语义 SQL 指标提取** - 从历史 SQL 提取指标时，能区分新建指标、基于已有指标计算的指标、以及对已有指标的直接引用，从而避免重复创建，并保留时间粒度、筛选条件、字面量等信息。支持的指标类型包括计数、去重计数、求和、平均、最大 / 最小、条件统计、比率、表达式、累计和派生；遇到跨表、非等值关联、合并等多表场景时，会先把数据组合成一个数据源，再在其上定义指标。已在真实数仓（StarRocks）端到端验证：生成指标的取数结果与原始 SQL 完全一致。[#811](https://github.com/Datus-ai/Datus-agent/pull/811)
- **CLI 聊天显示更顺滑** - 修复使用 Claude 原生接口时终端里最后一段文字重复刷新的问题（并修复会话恢复时的相关解析）；同时统一了聊天记录的显示，历史消息、恢复 / 回退、运行中插话都呈现一致，用户消息以带边框面板更清晰区分。[#837](https://github.com/Datus-ai/Datus-agent/pull/837) [#852](https://github.com/Datus-ai/Datus-agent/pull/852)

**Bug 修复**

- **语义模型可分阶段校验** - 在还没生成指标时就能单独校验语义模型；此时预期内的「暂无指标」不再中断流程，真正的模型错误仍会被拦下。[#827](https://github.com/Datus-ai/Datus-agent/pull/827) [#850](https://github.com/Datus-ai/Datus-agent/pull/850)
- **Bootstrap 正确识别生成结果** - bootstrap 流程能正确识别各步骤的生成结果（包括失败），不再漏掉成功结果，也不再悄悄吞掉失败。[#831](https://github.com/Datus-ai/Datus-agent/pull/831)
- **参考 SQL 摘要路径解析** - 生成参考 SQL 摘要时，文件路径在各种写法下都能正确解析；越界路径会被安全跳过，而不再报错中断。[#840](https://github.com/Datus-ai/Datus-agent/pull/840)
- **Print 模式不再被权限弹窗挂住** - `datus -p`（非交互的脚本 / CI 模式）现在走 workflow 执行模式，与 `/bootstrap` 等非交互流程一致；原本会挂起等待人工答复的权限 ASK/EXTERNAL 弹窗现在直接短路返回，跑批不会再卡住。[#891](https://github.com/Datus-ai/Datus-agent/pull/891)

### 0.3.1

**新功能**

- **HTML 报告生成** - 新增 `gen_visual_report` subagent，把一个问题、一个指标引用或一条 SQL 直接变成自包含的 HTML 报告（KPI 卡片、图表、表格、叙事段落齐全），并支持按章节单独修改，可针对单个图表微调而无需重写整篇报告。[#783](https://github.com/Datus-ai/Datus-agent/pull/783) [#821](https://github.com/Datus-ai/Datus-agent/pull/821) [文档](https://docs.datus.ai/zh/0.3/subagent/gen_visual_report/)
- **Plan Mode 持久化** - Plan Mode 现在会把 `plan.md` 落盘并在会话恢复时一并恢复，CLI 中途关闭也不会丢失正在制定的计划。[#772](https://github.com/Datus-ai/Datus-agent/pull/772) [文档](https://docs.datus.ai/zh/0.3/cli/plan_mode/)
- **CLI / TUI 体验升级** - 新增实时 todo sidebar 直观跟踪任务进度，配合内联命令向导、滚动回查搜索、鼠标拖选复制和可拖拽 scrollbar，使终端交互更接近原生体验。[#772](https://github.com/Datus-ai/Datus-agent/pull/772)

**增强**

- **`/permission` 命令** - 将 `/profile` 更名为 `/permission`，支持 `normal` / `auto` / `dangerous` 三档模式，适配不同的开发场景。[#769](https://github.com/Datus-ai/Datus-agent/pull/769) [文档](https://docs.datus.ai/zh/0.3/cli/reference/)
- **自定义 Subagent 管理** - 自定义 subagent 支持通过 API 或 TUI 删除；不同 agent 类型的可用工具改由后端统一返回，SaaS 与 standalone UI 创建和编辑 subagent 的行为保持一致。[#807](https://github.com/Datus-ai/Datus-agent/pull/807) [#812](https://github.com/Datus-ai/Datus-agent/pull/812) [文档](https://docs.datus.ai/zh/0.3/subagent/customized_subagent/)
- **按次指定权限模式** - Chat 请求支持按次指定 `normal` / `auto` / `dangerous` 权限模式，多租户 SaaS 部署中不会再互相污染共享默认配置。[#822](https://github.com/Datus-ai/Datus-agent/pull/822) [文档](https://docs.datus.ai/zh/0.3/integration/skills/)

**Bug 修复**

- **Claude / Anthropic 参数冲突** - 修复 Claude / Anthropic 路由下同时传递 `temperature` 与 `top_p` 时请求失败的问题。[#817](https://github.com/Datus-ai/Datus-agent/pull/817)
- **缺少 Subject Path 时的 Metric ID 冲突** - 修复 metric id 未包含 `subject_path` 时，不同 subject 树下同名 metric 出现冲突的问题。[#819](https://github.com/Datus-ai/Datus-agent/pull/819)

### 0.3.0

**新功能**

***Datus API***

- **FastAPI REST API** - 基于 FastAPI 的 REST API，包含 service/model 分层、CLI 入口、流式 Chat、任务追踪、SQL 执行停止、多选 `ask_user`、success story 持久化、知识库 bootstrap API，以及 API 请求侧的 proxy source / interactive mode 控制。[#520](https://github.com/Datus-ai/Datus-agent/pull/520) [#538](https://github.com/Datus-ai/Datus-agent/pull/538) [#539](https://github.com/Datus-ai/Datus-agent/pull/539) [#551](https://github.com/Datus-ai/Datus-agent/pull/551) [#553](https://github.com/Datus-ai/Datus-agent/pull/553) [#555](https://github.com/Datus-ai/Datus-agent/pull/555) [#606](https://github.com/Datus-ai/Datus-agent/pull/606) [#610](https://github.com/Datus-ai/Datus-agent/pull/610) [文档](https://docs.datus.ai/zh/0.3/API/introduction/)
- **模型发现 API** - 模型发现、单请求模型覆盖、current model 元数据和 ISO-8601 UTC 时间戳格式。[#643](https://github.com/Datus-ai/Datus-agent/pull/643) [#649](https://github.com/Datus-ai/Datus-agent/pull/649) [#700](https://github.com/Datus-ai/Datus-agent/pull/700) [文档](https://docs.datus.ai/zh/0.3/API/models/)
- **图表推荐与可视化 API** - 支持 Datus Chat 与外部应用生成 dashboard-ready 的可视化结果。[#545](https://github.com/Datus-ai/Datus-agent/pull/545) [文档](https://docs.datus.ai/zh/0.3/getting_started/dashboard_copilot/)

***Datus Chat 与 IM 网关***

- **Datus Chat（FastAPI 替换 Streamlit）** - 用 FastAPI + `@datus/web-chatbot` 替换旧的 Streamlit chatbot，并新增 Datus Chat 模块。[#543](https://github.com/Datus-ai/Datus-agent/pull/543) [#554](https://github.com/Datus-ai/Datus-agent/pull/554) [文档](https://docs.datus.ai/zh/0.3/web_chatbot/introduction/)
- **Slack 与 Feishu/Lark 网关** - 新增 IM 网关，支持 channel 配置、daemon mode、流式回复、feedback action，并将 `datus-claw` 统一改名为 `datus-gateway`。[#559](https://github.com/Datus-ai/Datus-agent/pull/559) [#562](https://github.com/Datus-ai/Datus-agent/pull/562) [#565](https://github.com/Datus-ai/Datus-agent/pull/565) [#616](https://github.com/Datus-ai/Datus-agent/pull/616) [#623](https://github.com/Datus-ai/Datus-agent/pull/623) [#593](https://github.com/Datus-ai/Datus-agent/pull/593) [文档](https://docs.datus.ai/zh/0.3/gateway/introduction/)

***项目与工作区配置***

- **项目感知的 Configure/Init 流程** - 将 setup 拆为项目感知的 configure/init 流程，新增项目级 `.datus/config.yml`、项目级 memory、自动 datasource/service setup，以及重建后的 `.datus` 目录结构。[#542](https://github.com/Datus-ai/Datus-agent/pull/542) [#578](https://github.com/Datus-ai/Datus-agent/pull/578) [#592](https://github.com/Datus-ai/Datus-agent/pull/592) [#608](https://github.com/Datus-ai/Datus-agent/pull/608) [文档](https://docs.datus.ai/zh/0.3/cli/init_command/)
- **统一运行时服务配置** - 围绕 `services.datasources`、`services.bi_platforms`、semantic layer、scheduler 建模；CLI 统一使用 `--datasource`。[#614](https://github.com/Datus-ai/Datus-agent/pull/614) [#633](https://github.com/Datus-ai/Datus-agent/pull/633) [#636](https://github.com/Datus-ai/Datus-agent/pull/636) [#642](https://github.com/Datus-ai/Datus-agent/pull/642) [文档](https://docs.datus.ai/zh/0.3/configuration/datasources/)
- **一行安装脚本** - 新增 Linux/macOS `curl | sh` 一行安装脚本，并更新 quickstart 与 service 文档。[#613](https://github.com/Datus-ai/Datus-agent/pull/613) [#611](https://github.com/Datus-ai/Datus-agent/pull/611) [#667](https://github.com/Datus-ai/Datus-agent/pull/667) [文档](https://docs.datus.ai/zh/0.3/getting_started/Quickstart/)

***CLI 体验***

- **统一 `/` 命令前缀** - 将交互命令统一到 `/` 前缀，新增 `/model`、`/skill`、`/mcp`、`/agent`、`/subagent`、交互式输入和流式 `/bootstrap` TUI。[#621](https://github.com/Datus-ai/Datus-agent/pull/621) [#635](https://github.com/Datus-ai/Datus-agent/pull/635) [#650](https://github.com/Datus-ai/Datus-agent/pull/650) [#655](https://github.com/Datus-ai/Datus-agent/pull/655) [#656](https://github.com/Datus-ai/Datus-agent/pull/656) [#659](https://github.com/Datus-ai/Datus-agent/pull/659) [#683](https://github.com/Datus-ai/Datus-agent/pull/683) [文档](https://docs.datus.ai/zh/0.3/cli/reference/)
- **`/language` 与 `/effort` 命令** - 用 `/language` 固定响应语言，`/effort` 控制 reasoning 强度，以及 `/<service>.<method>` 只读服务调用分发。[#641](https://github.com/Datus-ai/Datus-agent/pull/641) [#653](https://github.com/Datus-ai/Datus-agent/pull/653) [#631](https://github.com/Datus-ai/Datus-agent/pull/631) [文档](https://docs.datus.ai/zh/0.3/cli/language_command/)
- **CLI Print Mode 与体验优化** - CLI print mode、proxy tools、重做底部状态栏、固定 streaming/tool 状态行、改进 markdown streaming，并恢复 `@` reference 自动补全。[#489](https://github.com/Datus-ai/Datus-agent/pull/489) [#501](https://github.com/Datus-ai/Datus-agent/pull/501) [#583](https://github.com/Datus-ai/Datus-agent/pull/583) [#586](https://github.com/Datus-ai/Datus-agent/pull/586) [#654](https://github.com/Datus-ai/Datus-agent/pull/654) [#664](https://github.com/Datus-ai/Datus-agent/pull/664) [#661](https://github.com/Datus-ai/Datus-agent/pull/661) [#662](https://github.com/Datus-ai/Datus-agent/pull/662) [文档](https://docs.datus.ai/zh/0.3/cli/introduction/)
- **新增模型与订阅计划** - Codex OAuth、Claude Subscription、Coding Plan、OpenRouter、MiniMax、GLM、BigModel、Z.AI 等模型/计划支持，并重建 provider-based 模型配置和 provider catalog。[#487](https://github.com/Datus-ai/Datus-agent/pull/487) [#635](https://github.com/Datus-ai/Datus-agent/pull/635) [#687](https://github.com/Datus-ai/Datus-agent/pull/687) [#693](https://github.com/Datus-ai/Datus-agent/pull/693) [文档](https://docs.datus.ai/zh/0.3/cli/model_command/)
- **权限 Profile** - 新增 `normal` / `auto` / `dangerous` 权限 profile，支持 subagent-aware permission hooks，并放宽正常模式下的安全发现类工具。[#646](https://github.com/Datus-ai/Datus-agent/pull/646) [#652](https://github.com/Datus-ai/Datus-agent/pull/652) [文档](https://docs.datus.ai/zh/0.3/integration/skills/)

***数据工程 Subagent 与 Skills***

- **数据工程 Agents 与 Skills** - 新增跨库迁移、ETL/job 生成、scheduler workflow、表生成、dashboard 生成、BI/scheduler 编排等内置 agent 与技能。[#494](https://github.com/Datus-ai/Datus-agent/pull/494) [#525](https://github.com/Datus-ai/Datus-agent/pull/525) [#564](https://github.com/Datus-ai/Datus-agent/pull/564) [#575](https://github.com/Datus-ai/Datus-agent/pull/575) [#580](https://github.com/Datus-ai/Datus-agent/pull/580) [#639](https://github.com/Datus-ai/Datus-agent/pull/639) [文档](https://docs.datus.ai/zh/0.3/subagent/builtin_subagents/)
- **交付物 Validation Hook** - 表交付物 validation hook、共享 deliverable node、validation skills，以及 semantic/metric generation 的 publish gate。[#657](https://github.com/Datus-ai/Datus-agent/pull/657) [#663](https://github.com/Datus-ai/Datus-agent/pull/663) [#665](https://github.com/Datus-ai/Datus-agent/pull/665) [文档](https://docs.datus.ai/zh/0.3/integration/validation/)
- **自然语言指标与 Skill Creator** - 新增自然语言指标创建、wheel 内置 skills 打包、skill frontmatter scope，以及用于交互式 skill 创作的 `skill-creator` subagent。[#504](https://github.com/Datus-ai/Datus-agent/pull/504) [#526](https://github.com/Datus-ai/Datus-agent/pull/526) [#627](https://github.com/Datus-ai/Datus-agent/pull/627) [#645](https://github.com/Datus-ai/Datus-agent/pull/645) [#676](https://github.com/Datus-ai/Datus-agent/pull/676) [文档](https://docs.datus.ai/zh/0.3/subagent/customized_subagent/)

***记忆与 Reference Template***

- **Auto Memory** - 基于 `MEMORY.md` 的 Auto Memory、emergent topic tree、空 memory prompt、project/session isolation。[#498](https://github.com/Datus-ai/Datus-agent/pull/498) [#620](https://github.com/Datus-ai/Datus-agent/pull/620) [#595](https://github.com/Datus-ai/Datus-agent/pull/595) [#523](https://github.com/Datus-ai/Datus-agent/pull/523) [#594](https://github.com/Datus-ai/Datus-agent/pull/594) [文档](https://docs.datus.ai/zh/0.3/integration/memory/)
- **Reference Template** - 新增 Reference Template 机制，并修复 bootstrap 中 reference template 解析问题。[#508](https://github.com/Datus-ai/Datus-agent/pull/508) [#574](https://github.com/Datus-ai/Datus-agent/pull/574) [#677](https://github.com/Datus-ai/Datus-agent/pull/677) [文档](https://docs.datus.ai/zh/0.3/knowledge_base/reference_template/)

***生态与适配器***

- **Datus Studio（VSCode 插件）** - 官方 VSCode 插件，把 Datus 能力带进 IDE：Object Explorer（Catalog/Context 树）、SubAgent 创建向导、带 `@` 引用和 Plan 模式的 Datus Chat 面板、可切换 datasource/subagent、SQL Result & AI Chart 面板（ECharts），以及绑定 workspace 的 FileSystem 工具。通过单一 Endpoint 连接任意 Datus-agent Web Server（`datus-cli --web`）。[#713](https://github.com/Datus-ai/Datus-agent/pull/713) [#717](https://github.com/Datus-ai/Datus-agent/pull/717) [文档](https://docs.datus.ai/zh/0.3/vscode_extension/introduction/)
- **数据库适配器：Greenplum 与 Migration Mixin** - `datus-db-adapters` 新增 Greenplum，提升 metadata robustness、thread-safe connector isolation、dialect-specific identifier quoting，并新增 migration workflow 所需的 `MigrationTargetMixin`。[datus-db-adapters#40](https://github.com/Datus-ai/datus-db-adapters/pull/40) [#43](https://github.com/Datus-ai/datus-db-adapters/pull/43) [#45](https://github.com/Datus-ai/datus-db-adapters/pull/45) [#46](https://github.com/Datus-ai/datus-db-adapters/pull/46) [#47](https://github.com/Datus-ai/datus-db-adapters/pull/47) [#48](https://github.com/Datus-ai/datus-db-adapters/pull/48) [文档](https://docs.datus.ai/zh/0.3/adapters/db_adapters/)
- **BI 适配器：Superset 与 Grafana** - `datus-bi-adapters` 新增 `datus-bi-core`、Superset 和 Grafana adapters，支持 list API、chart data retrieval、dashboard/chart 写入校验、分页 envelope、datasource metadata 修复和 dashboard layout 改进。[datus-bi-adapters#1](https://github.com/Datus-ai/datus-bi-adapters/pull/1) [#2](https://github.com/Datus-ai/datus-bi-adapters/pull/2) [#3](https://github.com/Datus-ai/datus-bi-adapters/pull/3) [#7](https://github.com/Datus-ai/datus-bi-adapters/pull/7) [#8](https://github.com/Datus-ai/datus-bi-adapters/pull/8) [#9](https://github.com/Datus-ai/datus-bi-adapters/pull/9) [文档](https://docs.datus.ai/zh/0.3/adapters/bi_adapters/)
- **Scheduler 适配器：Airflow** - `datus-scheduler-adapters` 新增 `datus-scheduler-core` 与 Airflow adapter，支持 DuckDB DAG 执行、多租户 DAG folder、job/run list result envelope、inactive DAG 删除语义，并发布到 `datus-scheduler-airflow` 0.1.2。[datus-scheduler-adapters#2](https://github.com/Datus-ai/datus-scheduler-adapters/pull/2) [#3](https://github.com/Datus-ai/datus-scheduler-adapters/pull/3) [#4](https://github.com/Datus-ai/datus-scheduler-adapters/pull/4) [#8](https://github.com/Datus-ai/datus-scheduler-adapters/pull/8) [#9](https://github.com/Datus-ai/datus-scheduler-adapters/pull/9) [文档](https://docs.datus.ai/zh/0.3/adapters/scheduler_adapters/)
- **语义层适配器拆分** - `datus-semantic-adapter` 拆分出 `datus-semantic-core`，迁移 MetricFlow adapter，支持 dict config injection、语义 adapter contract tests、datasource 术语、可配置 semantic model 路径和更严格的 MetricFlow validation。[datus-semantic-adapter#6](https://github.com/Datus-ai/datus-semantic-adapter/pull/6) [#7](https://github.com/Datus-ai/datus-semantic-adapter/pull/7) [#9](https://github.com/Datus-ai/datus-semantic-adapter/pull/9) [#10](https://github.com/Datus-ai/datus-semantic-adapter/pull/10) [文档](https://docs.datus.ai/zh/0.3/adapters/semantic_adapters/)

**增强**

- **流式与会话稳定性** - 修复并增强 web/chat/gateway streaming、compact/resume、群聊 thread 处理、Feishu 权限、Slack 回复、API node 创建、session persistence 和时间戳格式。[#531](https://github.com/Datus-ai/Datus-agent/pull/531) [#548](https://github.com/Datus-ai/Datus-agent/pull/548) [#567](https://github.com/Datus-ai/Datus-agent/pull/567) [#568](https://github.com/Datus-ai/Datus-agent/pull/568) [#638](https://github.com/Datus-ai/Datus-agent/pull/638) [#674](https://github.com/Datus-ai/Datus-agent/pull/674) [#680](https://github.com/Datus-ai/Datus-agent/pull/680) [#689](https://github.com/Datus-ai/Datus-agent/pull/689) [#700](https://github.com/Datus-ai/Datus-agent/pull/700) [文档](https://docs.datus.ai/zh/0.3/API/chat/)
- **生成稳定性** - 提升 semantic、metric、reference-template、dashboard、SQL prompt、query-metric 生成稳定性。[#596](https://github.com/Datus-ai/Datus-agent/pull/596) [#604](https://github.com/Datus-ai/Datus-agent/pull/604) [#690](https://github.com/Datus-ai/Datus-agent/pull/690) [#691](https://github.com/Datus-ai/Datus-agent/pull/691) [#692](https://github.com/Datus-ai/Datus-agent/pull/692) [#697](https://github.com/Datus-ai/Datus-agent/pull/697) [文档](https://docs.datus.ai/zh/0.3/subagent/gen_semantic_model/)
- **文件系统与数据隔离** - 通过 `filesystem_strict`、project-root zone policy、安全 search、credential redaction、严格 FuncTool result handling 增强文件系统与数据隔离。[#588](https://github.com/Datus-ai/Datus-agent/pull/588) [#597](https://github.com/Datus-ai/Datus-agent/pull/597) [#603](https://github.com/Datus-ai/Datus-agent/pull/603) [#681](https://github.com/Datus-ai/Datus-agent/pull/681) [#694](https://github.com/Datus-ai/Datus-agent/pull/694) [文档](https://docs.datus.ai/zh/0.3/configuration/agent/)
- **Storage 重构** - 统一 `datus_db`、datasource 隔离、singleton registry、可插拔 RDB/vector backend，并支持通过 `datus-storage-postgresql` 使用 PostgreSQL 后端。[#493](https://github.com/Datus-ai/Datus-agent/pull/493) [#499](https://github.com/Datus-ai/Datus-agent/pull/499) [文档](https://docs.datus.ai/zh/0.3/configuration/storage/)
- **CI 流程重构** - 拆分 PR acceptance/nightly 流程，新增 docker-backed adapter integration tests 与 test-quality audit workflow，并修复多项 nightly、unit、integration regressions。[#589](https://github.com/Datus-ai/Datus-agent/pull/589) [#600](https://github.com/Datus-ai/Datus-agent/pull/600) [#601](https://github.com/Datus-ai/Datus-agent/pull/601) [#634](https://github.com/Datus-ai/Datus-agent/pull/634)

**文档补全**

- **REST API、IM 网关与 CLI 文档** - 新增 REST API deployment / chat / KB / models 文档，Slack 与 Feishu IM gateway 文档，以及 `/model`、`/language`、`/effort`、`/init`、`/bootstrap`、service command、`--datasource` 流程文档。[文档](https://docs.datus.ai/zh/0.3/API/deployment/)
- **配置文档** - 新增 datasources、semantic layer、BI platforms、schedulers、PostgreSQL-backed storage 配置文档。[文档](https://docs.datus.ai/zh/0.3/configuration/datasources/)
- **Subagent 文档** - 新增 dashboard generation、table generation、scheduler workflow、data pipeline、metrics、semantic model、SQL summary 等 subagent 文档。[文档](https://docs.datus.ai/zh/0.3/subagent/builtin_subagents/)
- **Adapter、Memory 与 Reference Template 文档** - 刷新 adapter、memory、reference template、quickstart、benchmark 与 docs deployment 文档。[#530](https://github.com/Datus-ai/Datus-agent/pull/530) [#536](https://github.com/Datus-ai/Datus-agent/pull/536) [#549](https://github.com/Datus-ai/Datus-agent/pull/549) [#556](https://github.com/Datus-ai/Datus-agent/pull/556) [#611](https://github.com/Datus-ai/Datus-agent/pull/611) [#622](https://github.com/Datus-ai/Datus-agent/pull/622) [#667](https://github.com/Datus-ai/Datus-agent/pull/667) [文档](https://docs.datus.ai/zh/0.3/adapters/db_adapters/)

## 0.2

### 0.2.6

**新功能**

- **Ask User Tool** - 引入交互式 `ask_user` 工具，支持内联自由文本输入和批量提问能力，已集成进 GenSQL 与 GenReport node，支持 human-in-the-loop workflow。[#457](https://github.com/Datus-ai/Datus-agent/pull/457) [#460](https://github.com/Datus-ai/Datus-agent/pull/460) [#481](https://github.com/Datus-ai/Datus-agent/pull/481)
- **Skill Marketplace CLI** - 内置 marketplace，可直接从 CLI 发现、安装、管理社区 skills。[#416](https://github.com/Datus-ai/Datus-agent/pull/416) [文档](skills/introduction.md)
- **General Chat Agent** - 通用聊天 agent，支持 SQL 生成以外的灵活会话场景。[#452](https://github.com/Datus-ai/Datus-agent/pull/452)
- **Explore Task Tool** - 新增 exploration 工具,用于在 agent 内导航与管理任务。[#455](https://github.com/Datus-ai/Datus-agent/pull/455)
- **Storage Adapter** - 可插拔 storage adapter 层，便于灵活接入后端。[#446](https://github.com/Datus-ai/Datus-agent/pull/446)
- **4 个新数据库适配器** - 在 [datus-db-adapters](https://github.com/Datus-ai/datus-db-adapters) 仓库新增 ClickHouse、Hive、Spark、Trino 适配器，均可通过 `pip install datus-<database>` 独立安装。[文档](adapters/db_adapters.md)

**增强**

- **Session Resume/Rewind** - 新增 `/resume`、`/rewind`、`.interrupt` 命令，配合交互式方向键选择器浏览会话历史。[#438](https://github.com/Datus-ai/Datus-agent/pull/438) [#470](https://github.com/Datus-ai/Datus-agent/pull/470) [文档](cli/chat_command.md)
- **Scoped Context Filter** - 基于 filter 的作用域上下文,SQL 生成时知识检索更精准。[#441](https://github.com/Datus-ai/Datus-agent/pull/441)
- **Subagent 直连 Web** - 新增 `--subagent` CLI 参数，直接通过 web 界面启动 subagent。[#447](https://github.com/Datus-ai/Datus-agent/pull/447)
- **CLI 交互体验** - 增强多行输入支持与省略号截断,可读性更好。[#468](https://github.com/Datus-ai/Datus-agent/pull/468)
- **Subagent 指引简化** - 精简 subagent 使用说明,上手流程更清晰。[#469](https://github.com/Datus-ai/Datus-agent/pull/469)
- **Function Tool 加固** - 强制 read-only SQL 执行,去重 tool 注册,改进 docstring。[#474](https://github.com/Datus-ai/Datus-agent/pull/474)
- **当前日期注入** - 直接把 `current_date` 注入 system prompt,移除独立的 `get_current_date` 工具。[#473](https://github.com/Datus-ai/Datus-agent/pull/473)
- **数据压缩** - 为 `query_metrics` 增加响应压缩,并修复 `DataCompressor` 的 model_name 处理,降低 token 消耗。[#435](https://github.com/Datus-ai/Datus-agent/pull/435) [#472](https://github.com/Datus-ai/Datus-agent/pull/472)

**Bug 修复**

- **Kimi-K2.5 与 Qwen3-Coder-Plus 初始化** - 修复交互式初始化时这些模型的 temperature/top_p 支持。[#483](https://github.com/Datus-ai/Datus-agent/pull/483)
- **Generation Hooks 条件** - 修复 `generation_hooks` 使用正确的 `where` 表达式。[#482](https://github.com/Datus-ai/Datus-agent/pull/482)
- **Ctrl+O 切换** - 修复 Ctrl+O 切换时早先回合响应未显示的问题。[#477](https://github.com/Datus-ai/Datus-agent/pull/477)
- **缺失 tabulate 依赖** - 在 pyproject.toml 与 requirements.txt 补上 `tabulate` 依赖。[#476](https://github.com/Datus-ai/Datus-agent/pull/476)
- **Skill 扫描路径** - 从默认扫描路径中移除 `~/.claude/skills`,并改进 ChatAgenticNode 的配置传递。[#475](https://github.com/Datus-ai/Datus-agent/pull/475)

**文档**

- 新增 Hive、Spark、ClickHouse、Trino 数据库适配器文档。[#464](https://github.com/Datus-ai/Datus-agent/pull/464) [文档](adapters/db_adapters.md)
- 新增 resume/rewind 命令文档。[#465](https://github.com/Datus-ai/Datus-agent/pull/465)

### 0.2.5

**新功能**

- **OpenAI Agent SDK 0.7.0 升级，支持 Kimi-2.5 与 Gemini-3** - 用 `litellm_adapter` 和 `sdk_patches` 重建模型层，无缝接入最新的 Kimi-2.5 与 Gemini-3 系列模型。
- **AgentSkills 支持** - 引入完整的 Skill 系统，包含 skill 配置、注册、管理与权限控制，同时支持 bash 与 function 形态的 skill 工具。[文档](skills/introduction.md)
- **Tools as MCP Server** - 将 Datus 的数据库工具与 context search 暴露为 MCP server，可对接 Claude Desktop、Claude Code 等 MCP 兼容客户端。[文档](integration/mcp.md)

**增强**

- **语义工具优化** - 优化语义工具与 context search，在 CLI 中获得更快、更相关的结果。
- **生成 Prompt 字符串校验** - 加强多个 prompt template 的字符串校验，提升生成结果可靠性。
- **基于 Action 的用户交互模型** - 重做 CLI 交互层，统一以 action-based 模型驱动 execution、generation 与 planning。
- **Reference SQL 并行化与日期支持** - 并行化 reference SQL 初始化加速 bootstrap，并增强日期表达式解析。[文档](knowledge_base/reference_sql.md)
- **Bootstrap Markdown 摘要** - bootstrap 完成后展示格式化的 Markdown 摘要，便于快速浏览生成结果。[文档](getting_started/dashboard_copilot.md)
- **Subject 条目删除** - 可直接在 `@subject` 界面删除 semantic models、metrics 与 SQL summaries。[文档](cli/context_command.md#subject)

**Bug 修复**

- **Subject Node 竞争条件** - 修复并行创建多个 subject node 时的竞争条件,提升并发安全性。
- **多轮 Benchmark 评估** - 修复多轮评估中 agent state、workflow runner、配置处理相关的问题。[文档](benchmark/benchmark_manual.md)
- **归因分析** - 简化归因分析逻辑，结果更清晰、可靠。

### 0.2.4

**Dashboard Copilot（自动生成）**

- Dashboard 转 Sub-Agent：从 BI dashboard 配置自动生成 sub-agent [#339](https://github.com/Datus-ai/Datus-agent/pull/339)
- BI dashboard bootstrap 时自动生成 semantic model [#368](https://github.com/Datus-ai/Datus-agent/pull/368)
- 直接从 Dashboard 组件生成 metrics 定义 [#363](https://github.com/Datus-ai/Datus-agent/pull/363)

**更好的语义层集成**

- Semantic Adapter：可插拔的外部 metric layer 适配器 [#355](https://github.com/Datus-ai/Datus-agent/pull/355)
- External Knowledge Storage：基于向量的知识检索增强 SQL 生成上下文 [#359](https://github.com/Datus-ai/Datus-agent/pull/359)
- 在 metrics schema 中新增 SQL 字段 [#364](https://github.com/Datus-ai/Datus-agent/pull/364)

**增强**

- 优化 reference SQL 搜索：去重并简化格式 [#348](https://github.com/Datus-ai/Datus-agent/pull/348) [#358](https://github.com/Datus-ai/Datus-agent/pull/358) [#375](https://github.com/Datus-ai/Datus-agent/pull/375)
- 增强 ContextSearch 方法与展示 [#347](https://github.com/Datus-ai/Datus-agent/pull/347)
- 改进 Plan Mode：Chat node 继承自 GenSQL agentic node [#334](https://github.com/Datus-ai/Datus-agent/pull/334)
- Catalog 界面改进：列注释与嵌套表行样式 [#345](https://github.com/Datus-ai/Datus-agent/pull/345) [#378](https://github.com/Datus-ai/Datus-agent/pull/378)
- 工具执行反馈：context 与 start 事件 [#340](https://github.com/Datus-ai/Datus-agent/pull/340) [#341](https://github.com/Datus-ai/Datus-agent/pull/341)
- 改进 prompt version 处理 [#367](https://github.com/Datus-ai/Datus-agent/pull/367) [#379](https://github.com/Datus-ai/Datus-agent/pull/379)
- 覆盖写入时清理废弃的 metric metadata 与 YAML 目录 [#362](https://github.com/Datus-ai/Datus-agent/pull/362) [#365](https://github.com/Datus-ai/Datus-agent/pull/365)

**重构**

- 语义模型与 metrics 架构重构 [#350](https://github.com/Datus-ai/Datus-agent/pull/350)
- 统一 subject tree 管理 [#349](https://github.com/Datus-ai/Datus-agent/pull/349)
- 可插拔的 DB 适配器架构 [#353](https://github.com/Datus-ai/Datus-agent/pull/353)
- Namespace 配置重构 [#346](https://github.com/Datus-ai/Datus-agent/pull/346)

**Bug 修复**

- 修复 Superset chart 中 query_context 为空的问题 [#372](https://github.com/Datus-ai/Datus-agent/pull/372)
- chatbot 中 tool call 跳过 render 处理 [#360](https://github.com/Datus-ai/Datus-agent/pull/360) [#380](https://github.com/Datus-ai/Datus-agent/pull/380)
- 修复 semantic model 与 metrics 去重问题 [#369](https://github.com/Datus-ai/Datus-agent/pull/369)
- 修复 context_search 中 subject_path 解析 [#357](https://github.com/Datus-ai/Datus-agent/pull/357)
- 改进 sample row 错误处理 [#354](https://github.com/Datus-ai/Datus-agent/pull/354)

### 0.2.3

**新功能**

- **内置教程数据集** - California Schools 数据集随安装包打包，并集成进 `datus-agent init` 流程，方便上手学习上下文数据工程。[#277](https://github.com/Datus-ai/Datus-agent/issues/277) [教程](getting_started/contextual_data_engineering.md)
- **增强的评测框架** - 新的 evaluation 命令，新增 Exact Match、Same Result Count（值不同）、Schema/Table Usage Match、Semantic/Metric Layer Correctness 等评测类别。[#264](https://github.com/Datus-ai/Datus-agent/issues/264)
- **基于插件的数据库连接器** - 数据库连接器重构为插件化架构，便于扩展与自定义适配器开发。[#284](https://github.com/Datus-ai/Datus-agent/issues/284)

**增强**

- **简化安装** - 默认安装中移除老的 transformers 依赖，加快安装、减小包体积。[#247](https://github.com/Datus-ai/Datus-agent/issues/247)
- **MetricFlow 配置简化** - MetricFlow 已原生支持 Datus 配置格式，简化配置。[#243](https://github.com/Datus-ai/Datus-agent/issues/243)
- **内置生成命令** - `/gen_semantic_model`、`/gen_metrics`、`/gen_sql_summary` subagent 开箱即用，无需额外配置。[#250](https://github.com/Datus-ai/Datus-agent/issues/250)
- **Agentic Node 集成** - 基于 workflow 的评测支持 agentic node,支持更复杂的测试场景。[#262](https://github.com/Datus-ai/Datus-agent/issues/262)
- **代码质量改进** - 重构 tool 模块、增强 node 逻辑，统一 `bootstrap-kb` 与 `gen_semantic_model` 使用同一实现。[#245](https://github.com/Datus-ai/Datus-agent/issues/245) [#250](https://github.com/Datus-ai/Datus-agent/issues/250)
- **Embedding 存储优化** - 重构 embedding model 存储并更新依赖，性能更好。[#247](https://github.com/Datus-ai/Datus-agent/issues/247)

**Bug 修复**

- **Schema 元数据处理** - 修复 schema_linking 命令中 definition 字段为空的问题,确保 schema 元数据正确传递给下游 node。[#327](https://github.com/Datus-ai/Datus-agent/issues/327)
- **初始化问题** - 修复多个初始化 bug,并修正 tutorial 模式下的配置文件校验。[#304](https://github.com/Datus-ai/Datus-agent/issues/304) [#303](https://github.com/Datus-ai/Datus-agent/issues/303)
- **环境变量兼容性** - 修复跨平台的环境变量处理，提升部署兼容性。[#294](https://github.com/Datus-ai/Datus-agent/issues/294)
- **评测摘要生成** - 修复 benchmark 评测中摘要生成的问题,评测报告更准确。[#314](https://github.com/Datus-ai/Datus-agent/issues/314)
- **FastEmbed 缓存目录** - 修复 fastembed 在不同平台上的缓存目录路径。[#251](https://github.com/Datus-ai/Datus-agent/issues/251)

### 0.2.2
跳过

### 0.2.1

**新功能**

- **Web Chatbot 升级** - 新增反馈收集、问题上报、流式输出，以及 `&hide_sidebar=true` 嵌入参数。[文档](web_chatbot/introduction.md)
- **上下文生成命令** - subagent 中新增 `/gen_semantic_model`、`/gen_metrics`、`/gen_sql_summary` 命令，用于动态丰富知识库。[#192](https://github.com/Datus-ai/Datus-agent/issues/192) [文档](subagent/builtin_subagents.md)
- **交互式上下文编辑** - `@catalog`、`@subject` 命令支持可视化编辑 semantic models、metrics 与 SQL summaries。[#219](https://github.com/Datus-ai/Datus-agent/issues/219) [#199](https://github.com/Datus-ai/Datus-agent/issues/199) [#175](https://github.com/Datus-ai/Datus-agent/issues/175) [文档](cli/context_command.md#subject)
- **作用域知识库** - subagent 支持作用域 KB 初始化，提升上下文隔离与管理能力。[#217](https://github.com/Datus-ai/Datus-agent/issues/217)

**增强**

- **MetricFlow 集成** - 从 `env_settings.yml` 加载配置，改进项目检测，输出格式更整洁。[#214](https://github.com/Datus-ai/Datus-agent/issues/214) [#216](https://github.com/Datus-ai/Datus-agent/issues/216)
- **灵活的模型配置** - 在 agent 配置中支持多个模型 provider 与 specification。[#195](https://github.com/Datus-ai/Datus-agent/issues/195)
- **CLI 展示改进** - 优化表格宽度渲染，SQL 查询可读性更好。[#200](https://github.com/Datus-ai/Datus-agent/issues/200)
- **改进的初始化流程** - 增强 `datus-agent init` 的错误处理与初始化流程。[#194](https://github.com/Datus-ai/Datus-agent/issues/194)

**依赖变更**

- `openai-agents` 升级到 0.3.2（需手动更新：`pip install -U openai-agents`）
- `datus-metricflow` 更新到 0.1.2

### 0.2.0

**增强的 Chat 功能**

- 高级多轮对话，体验更流畅。[#91](https://github.com/Datus-ai/Datus-agent/issues/91)
- agentic 执行数据库工具、文件系统操作，并自动生成 to-do list。
- 支持自动与手动 compaction（.compact）。[#125](https://github.com/Datus-ai/Datus-agent/issues/125)
- 会话管理，支持 .resume 与 .clear 命令。
- 通过 @ Table、@ file、@ metrics、@sql_history 命令注入专门的上下文。[#134](https://github.com/Datus-ai/Datus-agent/issues/134) [#152](https://github.com/Datus-ai/Datus-agent/issues/152)
- Token 消耗跟踪与预估，资源使用更可见。[#119](https://github.com/Datus-ai/Datus-agent/issues/119)
- 执行敏感 tool action 前进行写操作确认。
- Plan Mode：AI 辅助规划，生成并管理 to-do list。[#147](https://github.com/Datus-ai/Datus-agent/issues/147)

**自动构建知识库**

- 从历史 success story 自动生成 MetricFlow 格式的 Metric YAML 文件。[#10](https://github.com/Datus-ai/Datus-agent/issues/10)
- 自动从 workspace 的 *.sql 文件总结、标注 SQL history 文件。[#132](https://github.com/Datus-ai/Datus-agent/issues/132)
- 使用 metrics 与 SQL history 提升 SQL 准确率与生成速度。

**MCP 扩展**

- 新增 .mcp 命令，可添加、删除、列出与调用 MCP server 与 tool。[#54](https://github.com/Datus-ai/Datus-agent/issues/54)

**灵活的 Workflow 配置**

- 通过 agent.yml 完整自定义 workflow 定义。
- 可配置的 node、模型与数据库连接。
- 支持 sub-workflow 与结果选择，提升准确率。[#88](https://github.com/Datus-ai/Datus-agent/issues/88)

**上下文探索**

- 改进 @catalogs，展示多个数据库下的所有 database、schema、table。
- 新增 @subject,展示用 MetricFlow 构建的所有 metrics。[#165](https://github.com/Datus-ai/Datus-agent/issues/165)
- 集成 context search 工具，提升元数据与 metrics 的召回。[#138](https://github.com/Datus-ai/Datus-agent/issues/138)

**用户行为日志**

- 自动采集用户行为日志。
- 把人机交互数据转化为可训练的数据集，用于后续改进。


## 0.1

### 0.1.0

**Datus-cli**

- 支持连接 SQLite、DuckDB、StarRocks 与 Snowflake，并执行常见的命令行操作。
- 支持三类命令扩展：!run_command、@context 与 /chat，提升开发效率。

**Datus-agent**

- 支持基于 React 范式的自动 NL2SQL 生成。
- 支持检索数据库元数据并基于元数据构建向量检索。
- 支持通过 MCP server 进行深度推理。
- 支持接入 bird-dev 与 spider2-snow benchmark。
- 支持保存与恢复 workflow，可记录执行上下文与 node 输入输出。
- 提供灵活配置：可在 Agent.yaml 中定义多个模型、数据库与 node 执行策略。

### 0.1.2

**Datus-cli**

- 新增 fix node，使用 !fix 快速修复上一条出错的 SQL，模板让 LLM 专注此任务。

**Datus-agent**

- 多线程优化 bootstrap-kb 性能。
- 其他细节 bug 修复。

### 0.1.3

**Datus-cli**

- 新增 datus-init 初始化 ~/.datus/ 目录。
- 在 ~/.datus/sample 中提供 DuckDB 示例数据库。

**Datus-agent**

- 在 output node 中新增 check_result 选项（默认 False）。

### 0.1.4

**Datus-agent**

- 新增 check-mcp 命令，用于确认 MCP server 的配置与可用性。
- 支持 DuckDB 与 SQLite MCP server。
- 实现 MCP server 自动安装到 datus-mcp 目录。

### 0.1.5

**Datus-agent**

- 自动化语义层生成。
- 新增内部 workflow：metrics2SQL。
- 新增 save_llm_trace,便于收集训练数据集。

**Datus-cli**

- 增强 !reason 与 !gen_semantic_model 命令，体验更 agentic、更直观。
