# Dosi 语义引擎

!!! info "Dosi 语义层"
    本页介绍 Datus 如何集成其语义层 [Dosi](https://dosi.datus.ai/)。引擎本身（语义契约、查询、归因、血缘、CLI、REST、MCP）请参阅 [Dosi 文档](https://dosi.datus.ai/)；初次接触可先读 [OSI 是什么、为什么用 Dosi](https://dosi.datus.ai/concepts/what-is-osi/)。

Datus Agent 将 `dosi-engine` Python binding 作为锁定依赖内置。语义工具通过 `datus/tools/semantic_tools/dosi/` 中的运行时代码直接调用原生引擎。

## 安装

在 Datus-agent checkout 中运行：

```bash
uv sync --locked
```

锁文件固定了 Agent 和 CI 使用的引擎版本。开发和部署应使用该锁定环境。

## 配置

```yaml
agent:
  services:
    datasources:
      warehouse:
        type: duckdb
        uri: /absolute/path/to/warehouse.db
```

Dosi 是内置语义引擎，无需选择。Agent 递归发现 `subject/semantic_models/<datasource>/` 下的 OSI YAML 或 JSON 文件，跳过单独的指标片段。可用 `semantic_model_path` 为单次请求指定文件。旧的 `agent.services.semantic_layer` 和项目级 `semantic` 配置会被忽略并输出警告。

Apache Ossie ontology 放在项目级、只有一层的 `subject/ontology/` 目录，与把它们绑定到语义模型文件的映射文档放在一起。映射文档用相对路径 `semantic_model_ref.iri` 指定模型，所以一个 ontology 可以映射到多个数据源的模型；每个数据源只加载模型位于自己目录下的那些映射。只有 [`ontology_analyst`](../subagent/ontology_analyst.zh.md) 子代理会加载它们，除非某个数据源没有模型文件、模型全部内联在映射文档里。

## Agent 使用的能力

Datus 的 agent 和 MCP 客户端直接使用 Dosi 自己的工具：列出和查看模型、指标、数据集和概念，查询指标和明细记录，编译、校验和归因。Datus 原样提供它们的名字、参数、说明和返回内容，所以 agent 看到的说明始终和已安装的引擎一致。Datus 负责决定哪个 agent 有哪些工具，把范围限制在授权的数据源和指标内，并通过已配置的连接和 SQL 策略执行 SQL。

怎么使用这些工具也由引擎提供，见 [Dosi 的 skill](../skills/introduction.zh.md#dosi-skills)。`semantic_modeling` 按引擎的建模 skill 工作，并用引擎校验。

Explorer 在 OSI YAML 中读取、修改和删除指标节点，并同步受影响的 Knowledge Base 条目。独立的 Dosi CLI、REST 和 MCP 服务不属于 Agent 集成范围。

每个模型文件对应一个引擎实例，文件变化后运行时会刷新。Dosi 负责 SQL 方言和查询规划；Agent 提供当前数据源连接，并在 Knowledge Base 中维护主题路径。

## 大盘指标查询

IDE 预览使用项目当前的 Semantic Model 编译已保存的指标查询。修改指标或升级模型文件格式后，无需重新生成大盘查询。

已发布大盘使用随制品保存的模型快照编译查询，项目模型的后续编辑不会改变其计算口径。Dosi 可以在临时执行目录中升级冻结模型的文件格式，查询仍可正常执行。
