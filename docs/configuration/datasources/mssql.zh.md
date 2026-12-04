# Microsoft SQL Server 数据源

使用 `type: mssql` 通过 TCP 连接 SQL Server，以 SQL 登录名和密码认证。

## 安装

在运行 Datus 的机器上安装 Microsoft ODBC Driver 18 for SQL Server。

在运行 Datus 的 Python 环境中执行以下命令。通过官方脚本安装 Datus 的用户可将 `pip` 换成 `datus-pip`，直接装入脚本创建的环境。

```bash
pip install datus-mssql==0.1.0
```

## 连接配置

通过环境变量提供服务器地址、SQL 登录名和密码，在 `conf/agent.yml` 中填写目标数据库和 schema。

```yaml
agent:
  services:
    datasources:
      sales:
        type: mssql
        host: ${MSSQL_HOST}
        port: 1433
        username: ${MSSQL_USER}
        password: ${MSSQL_PASSWORD}
        database: Sales
        schema: dbo
```

## 参数

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `host` | string | 是 | — | SQL Server 的 TCP 主机名或地址。 |
| `port` | integer | 否 | `1433` | TCP 端口，范围 1 至 65535。 |
| `username` / `password` | string | 是 | — | SQL 登录名和密码。 |
| `database` | string | 否 | `master` | 登录时连接的数据库。 |
| `schema` | string | 否 | `dbo` | 适配器执行元数据操作时使用的初始 schema。 |
| `trust_server_certificate` | boolean | 否 | `false` | 设为 `true` 会跳过加密连接的服务器证书校验。 |
| `hostname_in_certificate` | string | 否 | 驱动默认值 | 通过别名连接时，指定证书上期望的主机名。 |
| `timeout_seconds` | integer | 否 | `30` | 登录超时秒数，同时作为默认语句超时。 |
| `query_timeout_seconds` | integer | 否 | `timeout_seconds` | 语句超时秒数，取正整数。 |

## 命名空间与 TLS

在 SQL 中用 schema 限定表名，例如 `sales.Orders`。SQL Server 根据数据库用户的默认 schema 解析未限定的表名。

连接默认加密并校验服务器证书。客户端需要信任签发证书的 CA。通过别名连接时，可将 `hostname_in_certificate` 设为证书上的主机名。

## 验证连接

```bash
datus --config conf/agent.yml --datasource sales
```

运行 `/tables` 验证元数据访问权限，设置了 `DATUS_TUI=0` 时也可以使用这条命令。列表可能包含多个 schema 的表。

在交互式 TUI 的空白聊天输入行按 `Tab`，看到 `sql>` 提示符后执行 `SELECT DB_NAME() AS database_name` 核对当前数据库。要验证读权限，可执行 `SELECT TOP (1) * FROM sales.Orders`，将 `sales.Orders` 替换为目标 schema 中的一张已知表。

## 故障排查

| 现象 | 处理方法 |
| --- | --- |
| ODBC 提示找不到驱动 | 在运行 Datus 的客户端检查是否已安装并注册 `ODBC Driver 18 for SQL Server`。 |
| 证书校验失败 | 检查客户端是否信任签发 CA，以及连接使用的主机名是否与证书匹配。 |
| 登录成功但提示对象名无效 | 核对 `DB_NAME()` 的结果，并在 SQL 中写明目标表的 schema。 |

## 参考

- [Microsoft ODBC 驱动下载](https://learn.microsoft.com/zh-cn/sql/connect/odbc/download-odbc-driver-for-sql-server)
- [SQL Server 适配器说明](https://github.com/Datus-ai/datus-db-adapters/blob/9457ba4103ab2f8b298f09c2c0d0153f99a981ab/datus-mssql/README.md)
