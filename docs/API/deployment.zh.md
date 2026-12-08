# API 部署

## 安装

API 服务随主 `datus` 包一起发布,只需安装一次依赖:

```bash
uv sync
```

`datus-api` 控制台脚本会自动注册。

## 启动

### 前台启动（默认）

```bash
export DATUS_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
datus-api --port 8000

# 或通过 uv 运行
uv run datus-api --port 8000
```

### 后台守护进程模式

以守护进程方式在后台运行 API 服务：

```bash
# 后台启动
datus-api --daemon --port 8000

# 查看状态
datus-api --action status

# 停止
datus-api --action stop

# 重启
datus-api --action restart
```

所有守护进程命令也支持 `uv run`，例如 `uv run datus-api --daemon --port 8000`。

默认情况下，PID 文件存储在 `~/.datus/run/datus-agent-api.pid`，守护进程日志写入 `logs/datus-agent-api.log`。可通过参数覆盖：

```bash
datus-api --daemon --pid-file /var/run/datus-api.pid --daemon-log-file /var/log/datus-api.log
```

## CLI 参数

| 参数              | 默认值                  | 说明 |
|-------------------|-------------------------|------|
| `--config`        | (自动解析)              | `agent.yml` 路径 |
| `--datasource`     | `default`               | `agent.services.datasources` 中的数据源键名 |
| `--output-dir`    | `./output`              | 生成产物目录 |
| `--log-level`     | `INFO`                  | `DEBUG` / `INFO` / `WARNING` / `ERROR` / `CRITICAL` |
| `--host`          | `127.0.0.1`             | 监听地址 |
| `--port`          | `8000`                  | 监听端口 |
| `--reload`        | 关闭                    | 文件变更自动重载(仅开发) |
| `--workers`       | `1`                     | uvicorn worker 进程数 |
| `-v`, `--version` | —                       | 打印版本并退出 |
| `--daemon`        | 关闭                    | 以守护进程方式后台运行 |
| `--action`        | `start`                 | 守护进程操作：`start`、`stop`、`restart`、`status` |
| `--pid-file`      | `~/.datus/run/datus-agent-api.pid` | PID 文件路径 |
| `--daemon-log-file` | `logs/datus-agent-api.log` | 守护进程日志文件路径 |

`--reload` 与 `--workers > 1` 互斥，服务会发出告警并退回单 worker 模式。
`--daemon` 与 `--reload` 互斥。

## 环境变量

| 变量                  | 等价参数        | 说明 |
|-----------------------|-----------------|------|
| `DATUS_CONFIG`        | `--config`      | 空字符串触发默认查找 |
| `DATUS_DATASOURCE`     | `--datasource`   | 默认 `default` |
| `DATUS_OUTPUT_DIR`    | `--output-dir`  | 默认 `./output` |
| `DATUS_LOG_LEVEL`     | `--log-level`   | 默认 `INFO` |
| `DATUS_API_TOKEN` | — | 必填，服务端与授权客户端共享的管理令牌 |
| `DATUS_ALLOWED_HOSTS` | — | 允许的额外主机名，以逗号分隔。默认允许 `localhost`、`127.0.0.1`、`[::1]` |
| `DATUS_CORS_ORIGINS` | — | 允许跨域访问的完整来源，以逗号分隔。默认只允许同源 |

启动服务前设置令牌。调用方通过 `X-Datus-API-Token` 请求头发送该令牌，持有者可以读取配置和管理工具。
`datus --web` 使用相同的环境变量，在打开的页面输入令牌即可。页面刷新后需要重新输入。
使用反向代理时，将客户端请求的主机名加入 `DATUS_ALLOWED_HOSTS`，通过 HTTPS 传输令牌。
独立前端还需配置完整来源，例如 `DATUS_CORS_ORIGINS=https://studio.example.com`。

代理终止 TLS 时，请保留公网 `Host`，覆盖客户端传入的 `X-Forwarded-Proto` 为 `https`，并用 Uvicorn 的 `FORWARDED_ALLOW_IPS` 指定可信代理的地址。如果上游仍看到 HTTP，在 `DATUS_CORS_ORIGINS` 中列出浏览器使用的完整 HTTPS 来源，例如 `https://agent.example.com`（非默认端口也要写出）。仅配置主机名可以通过登录 HEAD 检查，但带 Origin 的 POST 仍会被拒绝。

从导出的 `index.html` 点击 **Open live dashboard**，在 `datus --web` 页面输入令牌。服务从当前项目读取该仪表盘并执行实时查询。旧导出也可以直接打开 `http://localhost:8501/?dashboard=<slug>`。离线部署可通过 `--report-dist` 指定可信的渲染器包目录，通过 `--chatbot-dist` 提供本地 React 运行时。

## 配置文件解析优先级

`datus-api` 按以下顺序解析 agent 配置文件:

1. 显式设置的 `--config`(或 `DATUS_CONFIG`)
2. 当前工作目录下的 `./conf/agent.yml`
3. `~/.datus/conf/agent.yml`

与 `datus` CLI 行为一致。使用标准的 `~/.datus` 安装路径时无需指定 `--config`。

## 内置端点

启动后,无论路由是否加载成功,以下端点恒可用:

| 路径                | 说明 |
|---------------------|------|
| `GET /`             | 服务 banner 与版本指针 |
| `GET /health`       | 健康检查(无需鉴权) |
| `GET /docs`         | Swagger UI |
| `GET /openapi.json` | OpenAPI 3 规范 |

## curl 快速上手

```bash
# 1. 启动服务
datus-api --port 8000 &

# 2. 健康检查
curl http://127.0.0.1:8000/health

# 3. 列出 catalog(以用户 alice 身份)
curl -H "X-Datus-API-Token: $DATUS_API_TOKEN" \
  -H 'X-Datus-User-Id: alice' \
  'http://127.0.0.1:8000/api/v1/catalog/list'

# 4. 流式 chat
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/stream \
  -H "X-Datus-API-Token: $DATUS_API_TOKEN" \
  -H 'Content-Type: application/json' \
  -H 'X-Datus-User-Id: alice' \
  -d '{"message": "上周新增用户数是多少?"}'
```

## 生产部署提示

- 建议在 nginx/traefik 等反向代理后运行,由代理终止 TLS。
- 在反向代理上关闭对 SSE 接口的响应缓冲,确保事件不被延迟下发。
- 多 worker 运行时,请在代理层启用粘性会话(sticky session),使 SSE 续传请求落到仍持有任务的那个 worker。
