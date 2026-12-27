# 语义建模

!!! info "Dosi 语义层"
    这里生成的模型遵循 [Dosi](https://dosi.datus.ai/) 语义契约。模型格式详见[语义契约](https://dosi.datus.ai/semantics/)与 [LOD 电商建模教程](https://dosi.datus.ai/tutorials/lod-commerce/)。

`semantic_modeling` 把数据库的物理结构和业务定义整理成可复用的语义层。建模以后，表之间如何关联、收入如何计算、时间字段如何使用等规则只需定义一次，Datus 就能据此生成一致的 SQL、回答指标问题，并把模型索引到 Knowledge Base 中。

该 subagent 是 Dosi 的语义创作工作流。它可以根据数据库元数据创建一个业务域模型、更新已有模型、把可复用的 SQL 逻辑沉淀为 dataset 和 metric，并在结果对其他 agent 可见之前完成校验。

## 语义建模在定义什么

一个语义模型会把以下四类信息连接起来：

- **Dataset**：把订单、客户等业务实体映射到物理表或可复用查询。
- **Field**：为列定义稳定的名称、表达式、说明和时间维度信息。
- **Relationship**：定义允许的关联方式。`from` 是多的一侧，`to` 是一的一侧。
- **Metric**：为收入、订单数等业务度量定义可复用的聚合表达式和业务语境。

YAML 文件是唯一事实来源。Knowledge Base 中的记录是从 YAML 派生出的可搜索索引，不是另一份需要单独维护的模型。

## 来源证据和业务结果校验

生成范围由用户描述和指定文档决定。SQL 提供计算证据和依赖；只有明确要求时才扩展覆盖其他旧计算。请求口径与 SQL 冲突时，交互式运行会询问用户；非交互式运行对冲突定义采用 SQL，并说明选择。

在 `SemanticNodeInput.user_message` 中提供相关表名、SQL 文本或文件路径。一份文件可以包含多条以分号分隔的语句和注释。Agent 使用 `read_file` 阅读相关文档和 SQL，通过 `list_tables` 或 `search_table` 查找表，通过 `describe_table` 确认字段。批量初始化会把每个问题及其完整 SQL 放进消息。没有 SQL 时，也可以根据需求定义和真实 schema 建模。

Agent 沿原 SQL 把每个请求输出的计算追溯到源表。需要核实数据时使用只读查询。缺失的定义或无法表达的计算会明确说明。

怎样写模型由已安装的 Dosi 引擎说明，即它自带的 `dosi-modeling` skill。Datus 把这个 skill 提供给建模 agent，只补充自己的规则：编辑哪个文件、计划审阅、指标标识和发布。

### 校验与对数

| 工具 | 用途 |
|------|------|
| `validate` | 检查模型结构、引用和编译，不执行业务查询。 |
| `query_metrics` | 执行指标查询并返回结果行。 |
| `compile_metrics` | 只返回指标查询的 SQL，用来在数据库里直接比较。 |
| `execute_sql` | 执行只读的参考查询，权限与其他场景相同。 |
| `materialize_verify` | 比较落表结果和定义它的 dataset。 |

有参考 SQL、落表结果或现成数字时，agent 会拿新建或修改过的指标去对数，并在交付说明里写明：哪些指标对过、和什么对、对的是哪段时间、结果如何，还有哪些差异，以及哪些没有对过。Datus 不核查这些说明。模型通过校验、查询能够执行，都不说明数字是对的。

## 可用范围和支持的数据库

语义创作由内置 Dosi 引擎提供。直接支持的数据库范围取 `osi-engine` 已实现 SQL 方言与 `datus-db-adapters` 可安装数据库产品的交集：

| 数据库适配器 | Dosi SQL 方言 |
| --- | --- |
| StarRocks | `starrocks` |
| Snowflake | `snowflake` |
| PostgreSQL | `postgres` |
| Greenplum | `postgres` |
| MySQL | `mysql` |
| Doris | `doris` |
| ClickHouse | `clickhouse` |
| Trino | `trino` |
| Redshift | `redshift` |
| Hologres | `hologres` |
| GaussDB | `gaussdb` |
| Oracle | `oracle` |

这里共有 12 个数据库产品、11 种 engine 方言，因为 Greenplum 复用 PostgreSQL renderer。DuckDB 和 SQLite 还可以通过 Datus 内置 datasource 路径使用，但它们不属于外部 `datus-db-adapters` 的交集。只有 engine 方言或只有数据库 adapter，都不代表已经具备端到端的语义建模支持。

## 快速上手：使用内置 DuckDB 示例

Datus 安装包中包含 `duckdb-demo.duckdb`。首次启动 `datus` 且全局配置尚不存在时，Datus 会将它复制到 Datus home 的 `sample/` 目录。Datus home 默认为当前操作系统用户的 `~/.datus`，因此数据库通常位于 `~/.datus/sample/duckdb-demo.duckdb`；如果自定义了 Datus home，请使用对应目录下的 `sample/duckdb-demo.duckdb`。正常情况下无需另行下载数据，但仍需将该文件注册为 datasource；如果文件尚不存在，先启动一次 `datus` 完成初始化。

```yaml
agent:
  services:
    datasources:
      duckdb_demo:
        type: duckdb
        uri: ~/.datus/sample/duckdb-demo.duckdb
        default: true
```

Dosi 是内置语义引擎。启动 Datus：

```bash
datus --datasource duckdb_demo
```

然后直接用自然语言描述需要的业务模型。主 agent 会识别语义创作需求，并自动委派给 `semantic_modeling`：

```text
为 bank_failures 建模。添加银行、州、倒闭日期和资产字段，将倒闭日期设为主要时间维度，并定义倒闭银行数量 bank_failure_count 和倒闭银行资产总额 failed_assets_million 两个指标。校验模型并实际查询这两个指标。
```

在一次使用 DeepSeek 的手动 REPL 运行中，`semantic_modeling` 检查了包含 545 行、7 个物理字段的源表，选择请求中的 4 个业务字段建模，并生成 `subject/semantic_models/duckdb_demo/bank_failures.yml`。模型没有声明主键或唯一键，完整校验通过且没有 issue。

`semantic_modeling` 成功返回 `generated` 后，目标 YAML 已完成校验，指标也已同步到 Knowledge Base；保持在 `duckdb_demo` datasource 即可立即查询，无需另行发布、导入或重启 Datus。在主 chat 中直接提问：

```text
按年份查询倒闭银行数量和倒闭银行资产总额。
```

主 agent 会把这种指标查询自动委派给 `ask_metrics`。如果之前通过 `/agent semantic_modeling` 将语义建模设为当前 agent，先使用 `/agent chat` 返回主 chat；也可以在问题末尾添加 `@Agent ask_metrics` 单次指定。完整用法见 [AskMetrics](ask_metrics.md)。

实际执行结果包含 14 个年份；以下为部分结果：

| 年份 | `bank_failure_count` | `failed_assets_million` |
| --- | ---: | ---: |
| 2008 | 26 | 768,576.8 |
| 2009 | 140 | 169,507.4 |
| 2010 | 157 | 95,975.0 |
| 2023 | 6 | 572,650.0 |
| 2024 | 2 | 6,107.8 |

不带维度查询时，两个指标分别为 `545` 和约 `1,695,997.0`。连接字段见[数据源配置](../configuration/datasources.zh.md)，模型发现规则见 [Dosi 语义引擎](../semantic/dosi_engine.zh.md)。

## 使用 subagent

在 Datus REPL 中，通常直接描述期望得到的业务模型即可。主 agent 会把创建或更新语义 dataset 和 metric 的请求委派给 `semantic_modeling`。表名、目标模型、指标和原始 SQL 都可以按需要写进请求。

```text
更新 sales.yml，基于 orders.order_date 添加收入月环比指标，并实际执行指标查询；有相关原 SQL 或落表结果时，再比较结果。
```

```text
把下面 SQL 沉淀为可复用的收入指标，并保留其中的过滤条件：SELECT ...
```

如果要把单次请求明确交给该 subagent，可以增加 agent 引用：

```text
更新 sales.yml 并校验新增指标。@Agent semantic_modeling
```

如果要连续和该 subagent 对话，先将它设为当前 agent，再输入普通消息；使用 `/agent chat` 返回主 agent：

```text
/agent semantic_modeling
```

旧的 `/<subagent> <message>` 形式已经不再支持，因此 `/semantic_modeling ...` 会被识别为未知命令。通过 API 调用时，使用 `subagent_id: semantic_modeling` 选择它。

一次运行会执行以下流程：

1. 查看已有模型，通过明确的文件名、唯一事实表或业务域选择一个目标。
2. 在写入前读取真实 datasource 的 schema 和 relationship 证据。
3. 按依赖顺序创建或更新 dataset、field、relationship 和 metric。
4. 校验完整目标文件，查询请求的输出；有参考结果时进行数值对照。
5. 将通过校验的 YAML 完整同步到 Knowledge Base。

每次只编辑一个语义模型。如果现有模型都不合适，则按业务域创建新模型，而不是每张物理表一个文件。用户提供的 SQL 说明要保留的计算口径，不规定 dataset 的形状。

最终结果会报告 `generated`、`skipped` 或 `blocked`。blocked 表示目标模型缺失、不明确或无效。计算证据不足会在对应输出中说明，本身不会阻止其他独立建模工作。

`write_semantic_model_plan_file` 默认可用于保存供审阅的计划图，不修改模型；普通建模不需要计划文件。启用计划工作流时按其指引使用该工具，权限规则仍然适用。工具说明给出了完整计划对象格式，该格式与 OSI 模型对象不同。

## 生成文件的位置和组织方式

新文件写入当前项目和 datasource 对应的目录：

```text
subject/semantic_models/<datasource>/<semantic_model>.yml
```

每个创作文件在文档根部定义一个模型。建议按业务域组织相关的事实表和维表，例如 `sales.yml` 或 `marketing.yml`。

## YAML 规范

Dosi 生成 OSI Core `0.3.0.dev0` YAML。core schema 不允许未知字段，因此 Datus 特有行为必须写在 `nonportable_extensions` 中，不能随意增加 YAML key。

dataset 和 metric 写入工具的 `datasets_json`、`metrics_json` 接收完整对象，写法和文件里一样，工具原样写入。写入前由引擎检查整个模型；不通过时返回引擎给出的问题和改法，文件保持不变。

通过 semantic modeling 编写的指标，其 DATUS extension 的 JSON `data` 中保存由宿主管理的稳定 `uid`。Semantic modeling 为新指标生成 24 位 CUID2，并在最终校验前补齐目标模型中缺失的标识。更新或重命名同一指标时保留原 `uid`；创建不同指标时省略该字段，由宿主生成。Knowledge Base 的现有 `uid` 字段保存同一个值，来源是 extension，而不是 `locked_metadata`。

主要字段如下：

| 对象 | 必需或重要字段 | 含义 |
| --- | --- | --- |
| 根对象 | `version`、`name`、`datasets` | Ossie 版本和模型定义 |
| Semantic model | `name`、`datasets`；可选 `description`、`ai_context`、`relationships`、`metrics`、`nonportable_extensions` | 一个业务域 |
| Dataset | `name`、`source`；可选 `primary_key`、`unique_keys`、`fields`、说明和 extension | 物理表或可复用查询 |
| Field | `name`、`expression`；可选 `dimension`、`label`、说明和 extension | 来源列或表达式，维度策略决定能否参与分组 |
| Relationship | `name`、`from`、`to`、`from_columns`、`to_columns` | 等值关联；两组列按位置配对 |
| Metric | `name`、`expression`；可选说明、`ai_context` 和 extension | 可复用的聚合度量 |
| Expression | `sql`，或包含 `dialect` 和 `expression` 的 `nonportable_dialects` | Ossie SQL，在各种数据库上写法一样；方言条目只用于 Ossie SQL 写不出的写法 |

表达式写在 `expression.sql` 中。只有 Ossie SQL 写不出的写法，才放进 `nonportable_dialects` 条目，并标上当前 datasource 的方言，例如 `DUCKDB`、`POSTGRESQL`、`SNOWFLAKE`、`STARROCKS`、`DORIS`、`MYSQL`、`CLICKHOUSE`、`TRINO`、`REDSHIFT`、`HOLOGRES`、`GAUSSDB` 或 `ORACLE`；这样的表达式不再写 `sql`。Dosi 会把方言条目原样发给数据库，所以指标的条目只能是单个聚合调用。

### 完整示例

下面是示例数据的模型，已通过 Dosi 原生校验：

```yaml
version: 0.3.0.dev0
name: bank_failures
datasets:
  - name: bank_failures
    source: main.bank_failures
    description: 银行倒闭事件事实表，每一行记录一家倒闭银行及其倒闭日期与倒闭时资产。
    ai_context: 每一行代表一家银行的倒闭事件；用于按时间（date）、州（state）等维度分析银行倒闭数量与倒闭资产规模。
    fields:
      - name: bank
        expression:
          sql: Bank
        description: 倒闭银行名称
      - name: state
        expression:
          sql: State
        description: 银行所在州（美国州代码）
      - name: date
        expression:
          sql: Date
        dimension:
          is_time: true
        description: 银行倒闭日期
        nonportable_extensions:
          - vendor_name: DATUS
            data: {"v":"1.17","time_granularity":"day"}
      - name: assets_million
        expression:
          sql: '"Assets ($mil.)"'
        label: Assets ($mil.)
        description: 倒闭时资产总额（百万美元）
    nonportable_extensions:
      - vendor_name: DATUS
        data: {"v":"1.17","time_dimension":"date"}

relationships: []
metrics:
  - name: bank_failure_count
    expression:
      sql: COUNT(*)
    description: 倒闭银行数量，即银行倒闭事件的记录数。
    ai_context:
      instructions: 按 date 作为业务时间，统计倒闭事件条数；可按 state 或时间粒度分组。
    nonportable_extensions:
      - vendor_name: DATUS
        data: {"v":"1.17","subject_path":["banking","bank_failures","count"],"unit":"banks"}

  - name: failed_assets_million
    expression:
      sql: SUM(bank_failures.assets_million)
    description: 倒闭银行资产总额（单位：百万美元）。
    ai_context:
      instructions: 按 date 作为业务时间，对倒闭时资产求和；单位是百万美元。
    nonportable_extensions:
      - vendor_name: DATUS
        data: {"v":"1.17","subject_path":["banking","bank_failures","assets"],"unit":"USD million"}
```

它只为提示词要求的 4 个字段建模，也没有声明 key。DuckDB 可以不加引号解析 `Bank`、`State` 和 `Date` 这些简单标识符；`Assets ($mil.)` 含空格和符号，因此使用双引号表达式。

## DATUS custom extension 简介

`nonportable_extensions` 是 OSI 规范为厂商行为预留的位置。DATUS entry 可以在保持文档符合 OSI 的同时，写入 Dosi 在 core 格式之外还会读取的内容。不理解 DATUS 的 consumer 可以忽略该 entry，仍然读取 core model。

- 一个 OSI 对象最多放一个 DATUS entry，其中的 `data` 是对象，不是 JSON 编码的字符串。
- `v` 是扩展的版本，由 `semantic_modeling` 写入，自动化流程不要自行固定。
- `subject_path`、`unit`、`format`、`uid` 和 `owner` 用于组织和展示模型，不影响任何数字。

每个 key 的含义见 [Dosi 语义契约](https://dosi.datus.ai/semantics/)。更多说明见 [Dosi 语义引擎](../semantic/dosi_engine.zh.md)、[语义模型](../knowledge_base/semantic_model.md)和[指标](../knowledge_base/metrics.md)。

## 校验和兼容性

手工修改后应始终校验整个文件。`semantic_modeling` 会执行最终校验，并按上述流程为请求的输出对数。

旧的引擎选择配置会被忽略并输出警告。已有 OSI YAML 可以原地修复和校验；旧语义层 YAML 需要先转换为 OSI。

对于 `bootstrap-kb`，历史 component 名称作为兼容别名保留：

- `--components semantic_model` 以 datasets-only 范围运行，可以更新模型元数据、dataset、field 和 relationship，但保护已有 metric。
- `--components metrics` 和 `--components semantic_modeling` 运行完整工作流。
- 同时指定这些 component 时只运行一次；只要包含 `metrics` 或 `semantic_modeling` 就以完整范围为准。

现有 YAML import 和 `refresh-profile` 仍是非 LLM 操作，不会重新启用任何已退役的 subagent。
