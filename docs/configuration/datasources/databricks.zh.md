# Databricks SQL 数据源

连接 Databricks SQL 仓库时，账号需要有权使用该仓库并读取目标表。

## 安装

在 Python 3.12 环境中安装。Python 3.13 及以上环境中，适配器 0.1.0 与 Agent 的 SQLAlchemy 版本要求冲突。

在运行 Datus 的 Python 环境中执行以下命令。通过官方脚本安装 Datus 的用户可将 `pip` 换成 `datus-pip`，直接装入脚本创建的环境。

```bash
pip install datus-databricks==0.1.0
```

## 连接配置

在仓库连接详情中找到工作区主机名和仓库 ID。设置环境变量后，将以下服务主体配置加入 `conf/agent.yml`。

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

## 参数

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `host` | string | 是 | — | 仓库连接详情中的工作区主机名。 |
| `warehouse_id` / `http_path` | string | 至少一项 | — | 仓库 ID 或 HTTP 路径。同时填写时，路径必须与 `/sql/1.0/warehouses/<warehouse_id>` 一致。 |
| `catalog` / `schema` | string | 否 | 会话默认值 | 初始 catalog 和 schema，可分别设置。 |
| `auth_mode` | string | 否 | `oauth_profile` | 决定连接时使用哪组凭据。 |
| `profile` | string | `oauth_profile` | — | 运行 Datus 的系统用户可访问的 Databricks CLI 配置名。 |
| `client_id` / `client_secret` | string | `oauth_m2m` | — | 服务主体的应用 ID 和密钥。 |
| `access_token` | string | `access_token` | — | 个人访问令牌。 |
| `timeout_seconds` | integer | 否 | Agent 中为 `30` | 套接字超时秒数，取正整数。直接使用 Python 适配器时默认为 `120`。 |

## 命名空间与认证

Unity Catalog 按 `catalog.schema.table` 定位表。用 `schema` 表示 catalog 下的命名空间，省略 `database`。

每个数据源只填写所选 `auth_mode` 对应的凭据。示例使用服务主体。交互式登录时，以运行 Datus 的系统用户执行 `databricks auth login --host https://<workspace-host> --profile dev`，再将示例中的认证字段替换为 `auth_mode: oauth_profile` 和 `profile: dev`。使用个人访问令牌时，将认证字段替换为 `auth_mode: access_token` 和 `access_token: ${DATABRICKS_TOKEN}`。

## 验证连接

```bash
datus --config conf/agent.yml --datasource analytics
```

在空输入行按 `Tab` 从聊天模式切换到 SQL 模式，执行 `SELECT current_catalog(), current_schema()` 核对命名空间，再用 `/tables` 查看可见表。

## 故障排查

| 现象 | 处理方法 |
| --- | --- |
| 配置校验提示 `Unexpected database field` | 将 catalog 下的命名空间填入 `schema`，删除 `database`。 |
| 提示找不到 CLI profile 或登录已过期 | 以运行 Datus 的系统用户执行 `databricks auth profiles`，核对工作区和配置名，必要时重新登录。 |
| 仓库冷启动时查询超时 | 先从工作区启动仓库，或在数据源中显式调大 `timeout_seconds`。 |

## 参考

- [Databricks 适配器配置与 CLI 登录](https://github.com/Datus-ai/datus-db-adapters/blob/9457ba4103ab2f8b298f09c2c0d0153f99a981ab/datus-databricks/README.md)
