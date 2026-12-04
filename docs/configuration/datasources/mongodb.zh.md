# MongoDB 数据源

Datus 可以发现一个 MongoDB 数据库中的集合并读取文档。执行 SQL 时，适配器会将针对单个集合的只读 `SELECT` 转换为 MongoDB 聚合管道。

## 安装

以下命令包含用于返回 Arrow 和 pandas 结果的 `sql` 扩展依赖。

在运行 Datus 的 Python 环境中执行以下命令。通过官方脚本安装 Datus 的用户可将 `pip` 换成 `datus-pip`，直接装入脚本创建的环境。

```bash
pip install 'datus-mongodb[sql]==0.1.0'
```

## 连接配置

将 `MONGODB_URI` 设为对目标数据库拥有 `read` 角色的账号所用的连接串。在 `conf/agent.yml` 中加入以下配置。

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

## 参数

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `uri` | string | 是 | — | `mongodb://` 或 `mongodb+srv://` 连接串。 |
| `database` | string | 是 | — | 要读取的数据库，也是 JSON schema 文件的顶层键。 |
| `schema_file` | path | 执行 SQL 时 | — | 本地 UTF-8 JSON 文件，按数据库和集合描述 BSON 类型。 |
| `timeout_seconds` | integer | 否 | `30` | 选择可用服务器和执行单次 MongoDB 操作的超时秒数，查询执行和结果读取也受此限制。 |
| `read_only` | boolean | 否 | `true` | 只接受 `true`。 |

## 集合与 BSON schema

集合发现和原生文档读取只需 `uri` 和 `database`。执行 SQL 时，适配器用 `schema_file` 中声明的 BSON 类型将单集合 `SELECT` 翻译为聚合管道。

示例假设 `sales.orders` 的 `_id` 是 ObjectId，`order_no` 是 32 位整数。请按实际 BSON 类型声明需要查询的每个字段。`SELECT DISTINCT *` 会展开为 `properties` 中声明的字段。将 schema 保存为 `sales-schema.json`，并把 `schema_file` 设为该文件的绝对路径。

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

## 验证连接

```bash
datus --config conf/agent.yml --datasource sales
```

运行 `/tables` 列出可见集合，验证元数据访问权限。设置了 `DATUS_TUI=0` 时也可以使用这条命令。在交互式 TUI 的空白聊天输入行按 `Tab`，看到 `sql>` 提示符后执行以下查询。

```sql
SELECT order_no FROM orders ORDER BY order_no LIMIT 5
```

## 故障排查

| 现象 | 处理方法 |
| --- | --- |
| 能列出集合，但 SQL 提示缺少或无法读取 `schema_file` | 将 `schema_file` 指向运行 Datus 的进程可读取的 UTF-8 JSON 文件。 |
| 翻译失败或结果类型与 schema 不符 | 核对 JSON 中的数据库名、集合名、字段名及实际 BSON 类型。 |
| 包含 JOIN 或子查询的语句被拒绝 | 将查询改为直接读取一个集合的单条 `SELECT`。 |

## 参考

- [MongoDB 连接串格式](https://www.mongodb.com/docs/manual/reference/connection-string/)
- [MongoDB 适配器说明](https://github.com/Datus-ai/datus-db-adapters/blob/9457ba4103ab2f8b298f09c2c0d0153f99a981ab/datus-mongodb/README.md)
