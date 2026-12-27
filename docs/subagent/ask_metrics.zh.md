# AskMetrics 指南

!!! info "Dosi 语义层"
    AskMetrics 的每次查询都经由 Datus 的语义层 [Dosi](https://dosi.datus.ai/) 执行。详见 Dosi 文档中的[指标归因](https://dosi.datus.ai/attribution/)与[指标血缘](https://dosi.datus.ai/lineage/)。

## 概览

`ask_metrics` 是内置的指标问答 subagent，可封装特定业务上下文和工具范围，供限定用户使用。它基于已有语义指标回答问题，实际查询由 Dosi 编译并执行。主 chat 也能直接查询指标和进行归因；需要其特定上下文或明确选择该 agent 时使用 AskMetrics。

适合使用 AskMetrics 的问题包括：

- KPI 数值，例如“上个月收入是多少？”
- 指标趋势，例如“发货数量按月如何变化？”
- 按维度分组的指标结果，例如“Q1 各地区收入”
- 指标归因，例如“哪个客户分群导致收入下降？”

AskMetrics 的能力边界刻意保持较窄。如果没有现有指标能够回答问题，它会直接说明原因，不会退回到原始 SQL 查询。

## 前置条件

AskMetrics 需要当前 datasource 上存在可执行的语义指标。Dosi 已内置。模型发现规则见 [Dosi 语义引擎](../semantic/dosi_engine.zh.md)。

指标可以来自已有 OSI 模型，也可以由 [`semantic_modeling`](semantic_modeling.zh.md) subagent 生成。`semantic_modeling` 成功返回 `generated` 后，会校验目标 YAML 并将指标同步到 Knowledge Base；保持在同一个 datasource 即可立即使用，无需手工发布、导入或重启 Datus。

主题树不是必需的，但建议使用，因为 AskMetrics 会先把主题树作为指标路由目录，再决定是否搜索指标。

## 快速开始：查询刚生成的指标

沿用[语义建模](semantic_modeling.zh.md)中的 DuckDB 示例，使用同一个 datasource 启动 Datus：

```bash
datus --datasource duckdb_demo
```

完成 `bank_failures` 建模后，在主 chat 中直接提问即可，主 agent 可以直接查询指标：

```text
按年份查询倒闭银行数量和倒闭银行资产总额。
```

AskMetrics 会根据业务描述从主题树和指标定义中匹配刚生成的 `bank_failure_count` 和 `failed_assets_million`，用户无需在问题中写出指标名。这次查询按 `date` 的年份粒度执行；真实测试返回了 14 个年份分组，例如 2008 年分别为 `26` 和 `768576.8`，2024 年分别为 `2` 和 `6107.8`。

如果之前使用 `/agent semantic_modeling` 将语义建模设为当前 agent，先返回主 chat：

```text
/agent chat
```

要为单次问题明确指定 AskMetrics，可以使用 agent reference：

```text
按年份查询倒闭银行数量和倒闭银行资产总额。@Agent ask_metrics
```

需要连续询问多个指标问题时，可以先选择 AskMetrics，再正常提问：

```text
/agent ask_metrics
```

旧的 `/ask_metrics <问题>` 形式不再支持。Web/API 调用方可以使用 `subagent_id: "ask_metrics"` 直接路由。

AskMetrics 只作用于当前 datasource。如果用户询问其他 datasource，请先切换 datasource 再提问。

## 工作方式

AskMetrics 遵循 metric-first 工作流：

```mermaid
graph LR
    A[用户指标问题] --> B[匹配主题树]
    B --> C{直接命中指标?}
    C -->|是| D[使用指标名和路径]
    C -->|否| E[搜索指标]
    D --> F[查看指标定义]
    E --> F
    F --> G[查询指标]
    G --> H{是否为归因问题?}
    H -->|是| I[运行归因分析]
    H -->|否| J[返回 Markdown 答案]
    I --> J
```

关键行为：

- 优先使用主题树中的直接指标匹配，而不是搜索。
- 只有在主题树缺失、不完整或存在歧义时才使用 `search_metrics`。
- 查找、查询指标和读结果都按 `dosi-query` 来做。这是随 Dosi 提供的 skill，内容始终在 agent 的指令里。
- `query_metrics` 是查询指标值的主要工具。用现有指标就能算、但本身不是指标的计算（比如两个指标的比值），可以直接写在查询里；答案会说明这个计算是本次查询自己写的。这种计算只能由指标组成，直接聚合数据集字段的查询会被拒绝。
- 变化解释和贡献分析问题先加载 `dosi-attribution` skill，再用 `attribute_metrics` 和 `attribute_dimensions`。
- 默认工具面不包含原始 SQL 工具。

## 默认工具

| 工具 | 用途 |
|------|------|
| `context_search_tools.search_metrics` | 当主题树无法直接匹配时搜索候选指标 |
| `context_search_tools.list_subject_tree` | 当启动时主题树过大、只能内联部分内容时列出指标主题路径 |
| `semantic_tools.list_models` | 项目有多个语义模型时列出它们 |
| `semantic_tools.list_metrics` | 列出可执行指标 |
| `semantic_tools.get_metric` | 单个指标的定义，以及查询它时能用什么 |
| `semantic_tools.list_datasets` | 列出数据集 |
| `semantic_tools.get_dataset` | 单个数据集的字段和关联 |
| `semantic_tools.query_metrics` | 查询指标值 |
| `semantic_tools.attribute_metrics` | 按公式解释指标变化：每个输入贡献了多少 |
| `semantic_tools.attribute_dimensions` | 按分组解释指标变化：每个分组贡献了多少 |
| `load_skill` | 问题问的是指标为什么变化时，加载 `dosi-attribution` |
| `filesystem_tools.read_file` | 读取相关的项目业务定义或背景 |
| `filesystem_tools.glob` | 定位相关项目文件 |
| `filesystem_tools.grep` | 在项目文件中搜索具体业务关键词 |

`semantic_tools` 下的都是 Dosi 自己的工具，参数和返回内容见 [Dosi 文档](https://dosi.datus.ai/zh/mcp/)。

任何问题在业务范围或解释存在信息缺口时，都可以按需探索文件。AskMetrics 优先复用已提供的知识和指标、数据集描述；上下文充分的简单问数直接查询。归因分析可以参考业务定义或运营记录，但不要求先探索文件。使用项目文档时会引用文件路径，并区分实测贡献与业务假设。

如果 Dosi 无法加载当前模型，AskMetrics 无法回答指标问题。如果上下文搜索不可用，AskMetrics 仍可使用 Dosi 工具，但不会有主题树路由上下文。

## 输出

AskMetrics 返回简洁的 Markdown 报告，包含：

- 解释后的问题和时间范围
- 使用的指标名
- 指标工具返回的结果值
- 执行归因时的归因结论
- 无法通过现有指标回答时的限制说明

它不会返回原始 SQL，也不会编造指标值。

## 配置

当前 datasource 存在可执行指标后，内置 `ask_metrics` subagent 即可使用。你可以覆盖模型和轮数：

```yaml
agent:
  agentic_nodes:
    ask_metrics:
      model: claude
      max_turns: 100
      subject_tree_prompt_limit: 100
```

### 自定义 AskMetrics Agent

使用 `type: ask_metrics` 可以创建具有独立名称、提示词模板或工具 allowlist 的自定义指标问答 agent：

```yaml
agent:
  agentic_nodes:
    sales_metric_qa:
      type: ask_metrics
      model: claude
      max_turns: 100
      prompt_version: "1.0"
      tools: "context_search_tools.search_metrics,semantic_tools.get_metric,semantic_tools.query_metrics"
      subject_tree_prompt_limit: 50
      agent_description: "Answer sales metric questions using the sales semantic layer."
```

如果省略 `system_prompt`，Datus 会先查找与自定义 agent 名称匹配的模板，例如 `sales_metric_qa_system_1.0.j2`，找不到时再回退到内置 `ask_metrics_system` 模板。

`tools` 可以是逗号分隔字符串，也可以是列表。显式白名单会替换默认工具，不会自动追加这三个文件工具。如果已有自定义白名单需要读取项目文件，请在指标工具之外按需加入 `filesystem_tools.read_file`、`filesystem_tools.glob` 和 `filesystem_tools.grep`。自定义 agent 也可以按需选择其他用户可见工具类别。

已有自定义工具列表需要移除 `context_search_tools.get_metrics`。需要指标定义时使用 `semantic_tools.get_metric`；发现候选指标仍可使用 `context_search_tools.search_metrics`。

`skills` 会替换 agent 能按需加载的 skill。设为空字符串就关掉加载工具；`dosi-query` 仍在指令里。

## 不适合使用 AskMetrics 的场景

当任务无法通过现有语义指标回答时，请使用其他 subagent：

| 需求 | 使用 |
|------|------|
| 从 SQL 生成新的 Dosi 指标定义 | [semantic_modeling](semantic_modeling.zh.md) |
| 生成或修复原始表 SQL | [gen_sql](builtin_subagents.zh.md#gen_sql) |
| 探索 schema、样本或参考上下文 | [explore](builtin_subagents.zh.md#explore) |
| 构建可视化报告 artifact | [gen_visual_report](gen_visual_report.zh.md) |
| 在外部 BI 工具中创建 dashboard | 让主 agent 直接使用已安装的 BI plugin |
