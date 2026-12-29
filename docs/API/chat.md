# Chat API

The chat endpoints drive the agentic conversation loop. Streaming endpoints return Server-Sent Events; everything
else returns the standard [`Result[T]` envelope](introduction.md#response-envelope).

All endpoints accept the `X-Datus-User-Id` header for per-user session isolation.

## Endpoints

### `POST /api/v1/chat/stream`

Send a chat message and stream the response as Server-Sent Events.

**Body**:

| Field            | Type     | Notes |
|------------------|----------|-------|
| `message`        | string   | Required. User message |
| `session_id`     | string?  | Reuse to continue an existing session |
| `subagent_id`    | string?  | Built-in name (`semantic_modeling`, `gen_sql`, …) or custom subagent id. `semantic_modeling` uses built-in Dosi; unknown subagent names return 404. |
| `model`          | string?  | Per-request model override in `provider/model_id` form (e.g. `openai/gpt-4.1`, `custom/my-model`). Highest priority over server-side `target` and any session default. |
| `plan_mode`      | bool     | Enable plan mode |
| `catalog`/`database`/`db_schema` | string? | Database context |
| `table_paths`/`metric_paths`/`sql_paths`/`knowledge_paths` | string[]? | `@`-reference paths |
| `max_turns`      | int      | Per-request override. If omitted, uses the selected node's configured limit; Chat defaults to `200` when `agentic_nodes.chat.max_turns` is unset. |
| `prompt_language`| string   | `en` (default) or `zh` — selects the prompt template variant |
| `language`       | string?  | Optional response language override (e.g. `en`, `zh`, `ja`). Falls back to `agent.language` from yaml; when neither is set, no language directive is injected and the model chooses its own response language. Controls the natural language every agentic node uses for replies, file comments, sub-agent prompts, and `ask_user` questions. Code/SQL/identifiers stay in their original form. |
| `include_final_answer` | bool | Defaults to `false`. Request a separate `final_answer` event before `end` when a complete answer is available. |
| `stream_response`| bool?   | Stream thinking deltas token-by-token; `null` defers to server `--stream` flag (default `false`) |

**Response**: `text/event-stream`. See [Streaming format](#streaming-format) below.

### `POST /api/v1/chat/resume`

Reconnect to a still-running task and continue consuming events from a cursor.

**Body**:

| Field           | Type | Notes |
|-----------------|------|-------|
| `session_id`    | str  | Required |
| `from_event_id` | int? | Event cursor; omit to auto-resume |

**Response**: `text/event-stream`. If the task is unknown or expired, the response is a JSON `Result[dict]` with
`errorCode = "TASK_NOT_FOUND"`; use `GET /chat/history` to fetch the persisted conversation.

### `POST /api/v1/chat/stop`

Interrupt a running session.

**Body**: `{ "session_id": "..." }`

**Response**: `Result[dict]` with `data = { session_id, stopped: true }`. Returns
`errorCode = "SESSION_NOT_RUNNING"` when the session is not active.

### `POST /api/v1/chat/sessions/{session_id}/compact`

Summarize and compress a session's conversation history.

**Response**: `Result[CompactSessionData]` containing `success`, `new_token_count`, `tokens_saved`,
`compression_ratio`.

The three compaction metrics are `null` until a reliable comparable measurement is available. Summary output tokens are not a measurement of the rewritten request.

### `GET /api/v1/chat/sessions`

List chat sessions for the current user.

**Query parameters**:

| Param | Type | Notes |
|-------|------|-------|
| `subagent_id` | string? | Filter by subagent. Pass `chat` for the default chat agent, or any built-in/custom subagent id. Omit to return sessions for every agent. |
| `offset` | int | Number of sessions to skip. Defaults to `0`; must be `>= 0`. |
| `limit` | int? | Page size; must be `>= 1`. Omit to use the server default (`api.default_session_page_size`, default `50`). Values above `api.max_session_page_size` (default `200`) are clamped down rather than rejected. |

The response is always paginated — omitting `limit` yields the default page, not the full list. Only the
requested page is opened as SQLite, so the dominant per-session cost no longer scales with the user's total
session count; enumerating the session directory and stat-ing each file for the mtime sort still does, at a
far lower cost per session. Use `total_count` (the unpaginated total) with `offset` to page through the rest.

**Response**: `Result[ChatSessionData]` with `total_count` and an array of `{ session_id, user_query,
created_at, last_updated, total_turns, token_count, last_sql_queries, is_active }`.

### `DELETE /api/v1/chat/sessions/{session_id}`

Delete a session by id.

### `GET /api/v1/chat/history?session_id=...`

Return the full conversation messages for a session.

**Response**: `Result[ChatHistoryData]` with `messages: SSEMessagePayload[]`.

### `POST /api/v1/chat/user_interaction`

Submit the user's answer to an interactive prompt raised during the chat.

**Body**:

| Field             | Type     | Notes |
|-------------------|----------|-------|
| `session_id`      | string   | Active session |
| `interaction_key` | string   | Key of the interaction request |
| `input`           | string[] | One element per expected answer |

### `POST /api/v1/chat/insert`

Append a free-text user message to the agent's **pending input queue** while a chat run is still streaming. Unlike `/chat/stop`, this does **not** interrupt the current tool call — the message is delivered to the model right before its next LLM turn, so it steers the run in progress instead of starting a new one. The same queue backs the TUI "Enter while running" experience.

**Body**:

| Field        | Type   | Notes |
|--------------|--------|-------|
| `session_id` | string | Active chat session id |
| `message`    | string | Free-text user message (1–4000 chars after stripping whitespace) |

**Response**: `Result[InsertMessageData]` with `data = { session_id, queued_count }`, where `queued_count` is the number of items in the queue after this push.

**Error codes**:

| `errorCode`             | Meaning |
|-------------------------|---------|
| `SESSION_NOT_RUNNING`   | No active chat task for this session |
| `INVALID_INPUT`         | `message` is empty/whitespace-only after stripping |
| `QUEUE_FULL` | The queue is full. Retry this message when space is available. |
| `QUEUE_UNAVAILABLE`     | The session's agent node has no pending input queue (not a chat-style run) |

**Semantics**:

- At each LLM turn, the agent drains every queued message, appends them as `user` items, and persists them to the session.
- If messages remain after a pass, the task automatically continues for up to 20 more passes. If input remains at the limit, the stream emits an `error` with `error_type=UNPROCESSED_INPUT`, then `end`, without a `final_answer`. Resend the unprocessed messages in a new turn.
- The injected text is also broadcast as a `user_insert` ActionHistory to every connected SSE client (TUI and `/chat/stream` consumers) — see [`user_insert` in MessageData content](#user_insert).
- The queue holds up to **200** pending items. A full queue rejects new inserts and retains every accepted message.

---

## Streaming format

Streaming responses use Server-Sent Events. Each event is encoded as three lines followed by a blank line:

```
id: <sequential int>
event: <event type>
data: <JSON payload>

```

- `id` is monotonically increasing per session, starting at `0`.
- `event` is the event type (see below).
- `data` is a single-line JSON document.
- A heartbeat with `id: -1` and `event: ping` is sent every 10 seconds while the task is idle but still running.

Responses set the headers:

```
Content-Type: text/event-stream; charset=utf-8
Cache-Control: no-cache
Connection: keep-alive
X-Accel-Buffering: no
```

### Event types

Most conversation content arrives in `message` events.

| Event     | When | `data` shape |
|-----------|------|--------------|
| `session` | Once, immediately after the session is created | `SessionData` |
| `title` | Once a generated name has been saved for a new conversation | `{session_id, title}` |
| `message` | Repeatedly, for every action produced by the agent | `MessageData` |
| `error`   | The run failed. An `end` event may follow. | `ErrorData` |
| `ping`    | Every ~10 s while the task is idle but still running | `{}` |
| `final_answer` | Only when requested and a complete answer is available. Blocks are ordered. | `{session_id, run_id, blocks: string[]}` |
| `end`     | The stream ended. Check for a preceding `error`. This event alone does not guarantee a complete answer. | `EndData` |

For a new Chat or Subagent session, the service can name the conversation from the opening
question. The title follows the user's language independently of the response language.
Set `agent.api.title_model` to a model reference for this one auxiliary call. By default it
uses the selected model. The call has no tools or conversation history. If the resolved
title model cannot enforce the 256-token output limit (e.g. Codex), the service skips
the call and leaves the opening question as the label.

Render `display_name` when available and keep `user_query` as the fallback. Apply a
replayed `title` only if there is no name yet. Manual names take precedence. When
`end.title_pending` is true, title generation may finish after the stream closes.
Refresh the session list once after the five-second generation window.

#### `SessionData`

```json
{
  "session_id":     "chat_session_a1b2c3d4",
  "llm_session_id": "sess_7f1c..."
}
```

#### `EndData`

```json
{
  "session_id":     "chat_session_a1b2c3d4",
  "llm_session_id": "sess_7f1c...",
  "total_events":   42,
  "action_count":   7,
  "duration":       8.31
}
```

#### `ErrorData`

```json
{
  "error":          "LLM call timed out",
  "error_type":     "TimeoutError",
  "session_id":     "chat_session_a1b2c3d4",
  "llm_session_id": "sess_7f1c..."
}
```

#### `MessageData`

`MessageData` is the wrapper used by every `message` event:

```json
{
  "type":    "createMessage",
  "payload": {
    "message_id":       "act_0001",
    "role":             "assistant",
    "content":          [ /* one or more content items, see below */ ],
    "depth":            0,
    "parent_action_id": null
  }
}
```

- `type` is `createMessage` for most streamed actions. When [thinking-delta streaming](#thinking-delta-streaming)
  is enabled, `appendMessage` and `updateMessage` are also used. Clients should treat unknown `type` values
  gracefully.
- `role` is `assistant` while streaming. When fetching `GET /chat/history`, user-authored turns appear with
  `role: "user"`.
- `message_id` is the action id; it is **also the `interactionKey`** when the content describes a user interaction
  (see below).
- `depth` indicates the nesting level of the action: `0` for the main agent, `1` for a sub-agent invoked via the
  `task()` tool. Clients can use this to visually group or indent sub-agent events.
- `parent_action_id` is the action id of the parent `task()` tool call that spawned this sub-agent action. It is
  `null` for main-agent actions (`depth=0`). Together with `depth`, it allows the frontend to build a hierarchical
  tree of agent activities.

### Content item types

Each entry of `content[]` is `{ "type": <kind>, "payload": <kind-specific> }`. The agent can emit any of the
following kinds:

#### `markdown`

Plain text/markdown chunk produced by the assistant (or surfaced from a tool).

```json
{
  "type": "markdown",
  "payload": { "content": "Here are the top 5 customers..." }
}
```

#### `thinking`

Intermediate reasoning emitted by the LLM. Many UIs render this in a collapsed "thinking" block.

```json
{
  "type": "thinking",
  "payload": { "content": "Need to join orders with customers on customer_id..." }
}
```

#### `code`

A code block, typically generated SQL. `codeType` indicates the language.

```json
{
  "type": "code",
  "payload": {
    "codeType": "sql",
    "content":  "SELECT customer_id, SUM(amount) FROM orders GROUP BY 1"
  }
}
```

#### `call-tool`

Emitted when the agent starts calling a tool. Use `callToolId` to correlate with the matching `call-tool-result`.

```json
{
  "type": "call-tool",
  "payload": {
    "callToolId": "tool_call_8f2e",
    "toolName":   "execute_sql",
    "toolParams": { "sql": "SELECT 1" }
  }
}
```

#### `call-tool-result`

Emitted when a tool finishes. `callToolId` matches the prior `call-tool`. `result` is the raw tool output, and
`shortDesc` is a brief human-readable summary when available.

```json
{
  "type": "call-tool-result",
  "payload": {
    "callToolId": "tool_call_8f2e",
    "toolName":   "execute_sql",
    "duration":   0.42,
    "shortDesc":  "5 rows returned",
    "result":     { "columns": ["customer_id", "total"], "rows": [["c1", 1234], ...] }
  }
}
```

#### `error`

Emitted when an action fails (the overall task may still continue). Distinct from the top-level `error` event,
which terminates the stream.

```json
{
  "type": "error",
  "payload": { "content": "execute_sql failed: relation \"orderz\" does not exist" }
}
```

#### `user-interaction`

Emitted when the agent needs the user to make a decision before continuing. The stream pauses until the answer is
posted back via [`POST /chat/user_interaction`](#post-apiv1chatuser_interaction). The `message_id` of the enclosing
`MessageData` is the same value as `payload.interactionKey`; either can be used as `interaction_key` in the reply.

```json
{
  "type": "user-interaction",
  "payload": {
    "interactionKey": "act_0007",
    "actionType":     "choose_table",
    "requests": [
      {
        "content":       "Multiple tables match `customers`. Pick one:",
        "contentType":   "markdown",
        "options": [
          { "key": "1", "title": "sales.customers" },
          { "key": "2", "title": "crm.customers"   }
        ],
        "defaultChoice": "1",
        "allowFreeText": false
      }
    ]
  }
}
```

Notes on `requests`:

- It is an **array**: a single interaction may ask several questions at once. The user must answer all of them
  in order.
- `options` is `null` for free-text questions; otherwise it is a list of `{ key, title }`. The user's reply is
  expected to be the `key` of the chosen option (e.g. `"1"`).
- `allowFreeText: true` means the user may type a custom answer even when `options` is non-empty.
- `contentType` is usually `markdown`.

#### `user_insert` {#user_insert}

Emitted whenever a free-text user message is injected mid-run via [`POST /chat/insert`](#post-apiv1chatinsert) or the TUI's "Enter while running" handler. The enclosing `MessageData.role` is `"user"`, and the event is **always** sent to SSE clients regardless of the `include_user_message` flag — it represents text the client may not yet know about.

```json
{
  "type": "markdown",
  "payload": { "content": "Also include cancelled orders in that query" }
}
```

> The action's `action_type` is `user_insert`, distinguishing it from the initial-request user turn. Clients should render it as a user message and preserve it across verbose/compact toggles and history reprints.

#### `subagent-complete`

Emitted when a sub-agent finishes its delegated task. This event always has `depth >= 1` and a non-null
`parent_action_id`. It acts as a summary marker — clients can use it to collapse sub-agent activity into a
single status line.

```json
{
  "type": "subagent-complete",
  "payload": {
    "subagentType": "gen_sql",
    "toolCount":    5,
    "duration":     3.21
  }
}
```

| Field          | Type   | Description |
|----------------|--------|-------------|
| `subagentType` | string | Name of the sub-agent that ran (e.g. `explore`, `gen_sql`) |
| `toolCount`    | int    | Number of tool calls the sub-agent made |
| `duration`     | float  | Wall-clock seconds the sub-agent ran |

> The enclosing `MessageData.payload` will carry `depth: 1` and a `parent_action_id` pointing to the `task()` tool
> call that spawned the sub-agent. See [MessageData](#messagedata) for the full payload schema.

### Thinking-delta streaming

The `stream_response` field controls whether LLM thinking content is delivered incrementally (token-by-token) or
as a single complete message.

**Priority**: per-request `stream_response` > server-level `--stream` startup flag > default `false`.

#### When enabled (`stream_response: true`)

Thinking tokens are pushed as they arrive, using three `MessageData.type` values:

1. **First delta** — `createMessage` with a `thinking` content item. This creates the message container on the
   client.
2. **Subsequent deltas** — `appendMessage` with a `thinking` content item containing only the incremental text.
   The client appends the delta to the existing message.
3. **Final response** — When the LLM finishes reasoning, a `response` action arrives. Because earlier deltas
   were streamed for this `message_id`, the event uses `updateMessage` to **replace** all previously streamed
   deltas with the complete thinking + response content.

Example SSE frames:

```
id: 3
event: message
data: {"type":"createMessage","payload":{"message_id":"act_0003","role":"assistant","content":[{"type":"thinking","payload":{"content":"Let me analyze"}}],"depth":0,"parent_action_id":null}}

id: 4
event: message
data: {"type":"appendMessage","payload":{"message_id":"act_0003","role":"assistant","content":[{"type":"thinking","payload":{"content":" the sales data"}}],"depth":0,"parent_action_id":null}}

id: 5
event: message
data: {"type":"appendMessage","payload":{"message_id":"act_0003","role":"assistant","content":[{"type":"thinking","payload":{"content":" by joining orders..."}}],"depth":0,"parent_action_id":null}}

id: 6
event: message
data: {"type":"updateMessage","payload":{"message_id":"act_0003","role":"assistant","content":[{"type":"thinking","payload":{"content":"Let me analyze the sales data by joining orders..."}},{"type":"markdown","payload":{"content":"Here are the top 5 customers:\n"}}],"depth":0,"parent_action_id":null}}
```

#### When disabled (`stream_response: false` or omitted)

Thinking deltas are **not** sent over the wire. The complete thinking content appears only once, inside the
final `createMessage` event alongside the response content.

### A complete frame example

Main agent event (`depth=0`):

```
id: 5
event: message
data: {"type":"createMessage","payload":{"message_id":"act_0005","role":"assistant","content":[{"type":"markdown","payload":{"content":"Here are the top 5 customers:\n"}}],"depth":0,"parent_action_id":null}}
```

Sub-agent event (`depth=1`):

```
id: 12
event: message
data: {"type":"createMessage","payload":{"message_id":"act_0012","role":"assistant","content":[{"type":"call-tool","payload":{"callToolId":"act_0012","toolName":"execute_sql","toolParams":{"sql":"SELECT 1"}}}],"depth":1,"parent_action_id":"act_0006"}}
```

Sub-agent completion:

```
id: 15
event: message
data: {"type":"createMessage","payload":{"message_id":"act_0015","role":"assistant","content":[{"type":"subagent-complete","payload":{"subagentType":"gen_sql","toolCount":5,"duration":3.21}}],"depth":1,"parent_action_id":"act_0006"}}
```

### Resume by cursor

If the client disconnects mid-stream, the conversation continues running on the server and buffered events are
kept for 5 minutes after completion. To resume, call `/chat/resume`:

- With `from_event_id` — replay strictly from that id.
- Without `from_event_id` — the server resumes from just before the last delivered event, so the client can
  safely re-process the last event it may not have fully handled.

### Stop semantics

`POST /chat/stop` interrupts the current tool call cleanly, then cancels the background task. The next event the
client receives is the remaining buffered output followed by the end of the stream.

---

## End-to-end demo

The following walkthrough covers the four most common flows: starting a new conversation, reconnecting after a
network drop, reusing a session for a follow-up turn, and responding to an interaction request.

### 1. Start a new conversation

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/stream \
  -H 'Content-Type: application/json' \
  -H 'X-Datus-User-Id: alice' \
  -d '{ "message": "Show top 5 customers last month" }'
```

The first event you receive is `session`, carrying the `session_id` assigned to this conversation — remember it:

```
id: 0
event: session
data: {"session_id":"chat_session_a1b2c3d4","llm_session_id":"sess_7f1c..."}
```

Subsequent `message` / `action` events stream the assistant's response. The stream ends with an `end` event.

### 2. Resume after disconnect

If the client drops in the middle of a response, the server keeps running the task for a short grace period.
Record the last `id` you successfully processed (e.g. `17`) and reconnect:

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/resume \
  -H 'Content-Type: application/json' \
  -H 'X-Datus-User-Id: alice' \
  -d '{ "session_id": "chat_session_a1b2c3d4", "from_event_id": 18 }'
```

Omit `from_event_id` to let the server auto-resume from just before the last event it delivered. If the task has
already expired, you'll get a JSON `Result` with `errorCode = "TASK_NOT_FOUND"` instead of an SSE stream; in that
case fetch the persisted history via `GET /chat/history`.

### 3. Reuse a session for a follow-up turn

To continue an existing conversation with a new user message, call `/chat/stream` again and pass the same
`session_id`:

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/stream \
  -H 'Content-Type: application/json' \
  -H 'X-Datus-User-Id: alice' \
  -d '{
        "session_id": "chat_session_a1b2c3d4",
        "message":    "Break that down by region"
      }'
```

The assistant reuses the full conversation context. You can list all active sessions with
`GET /chat/sessions` and fetch messages for any of them with `GET /chat/history?session_id=...`.

### 4. Respond to an interaction request

Occasionally the agent needs a user decision mid-flight (e.g. disambiguating a table). It emits a `message` event
whose `content[]` contains a `user-interaction` item. The stream then pauses until the answer arrives.

Example — assume you received:

```
id: 23
event: message
data: {"type":"createMessage","payload":{"message_id":"act_0007","role":"assistant","content":[{"type":"user-interaction","payload":{"interactionKey":"act_0007","actionType":"choose_table","requests":[{"content":"Multiple tables match `customers`. Pick one:","contentType":"markdown","options":[{"key":"1","title":"sales.customers"},{"key":"2","title":"crm.customers"}],"defaultChoice":"1","allowFreeText":false}]}}]}}
```

Read `payload.interactionKey` (= `"act_0007"`) and present the `requests[0].content` plus its `options` to the
user. When the user picks `sales.customers`, post their `key`:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat/user_interaction \
  -H 'Content-Type: application/json' \
  -H 'X-Datus-User-Id: alice' \
  -d '{
        "session_id":      "chat_session_a1b2c3d4",
        "interaction_key": "act_0007",
        "input":           ["1"]
      }'
```

As soon as the answer is accepted, the stream resumes and eventually emits an `end` event. `input` is a list so
multi-question prompts (one entry per `requests[]` item) can be answered in a single call. For free-text answers,
send the typed string instead of an option key.

---

## JavaScript client

```js
const resp = await fetch("/api/v1/chat/stream", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "X-Datus-User-Id": "alice",
  },
  body: JSON.stringify({ message: "Top 5 customers last month" }),
});

const reader = resp.body.getReader();
const decoder = new TextDecoder();
let buf = "";
let lastId = -1;

while (true) {
  const { value, done } = await reader.read();
  if (done) break;
  buf += decoder.decode(value, { stream: true });

  let sep;
  while ((sep = buf.indexOf("\n\n")) !== -1) {
    const frame = buf.slice(0, sep);
    buf = buf.slice(sep + 2);

    const lines = frame.split("\n");
    const id    = parseInt(lines.find(l => l.startsWith("id: "))?.slice(4)    ?? "-1", 10);
    const event =          lines.find(l => l.startsWith("event: "))?.slice(7) ?? "";
    const data  = JSON.parse(lines.find(l => l.startsWith("data: "))?.slice(6) ?? "{}");

    if (id >= 0) lastId = id;
    handleEvent(event, data);
  }
}
```

## Python client

```python
import json, httpx

async def stream_chat(message: str, user_id: str = "alice"):
    headers = {"X-Datus-User-Id": user_id}
    payload = {"message": message}
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream(
            "POST",
            "http://127.0.0.1:8000/api/v1/chat/stream",
            json=payload,
            headers=headers,
        ) as resp:
            event = {}
            async for line in resp.aiter_lines():
                if line == "":
                    if event:
                        yield event
                        event = {}
                    continue
                key, _, value = line.partition(": ")
                if key == "data":
                    event["data"] = json.loads(value)
                else:
                    event[key] = value
```

### Completed-turn resource lifetime

After persistence and turn callbacks complete, the server releases the agent
node and keeps only replay events and session metadata. The five-minute replay
TTL starts at completion, including for turns that run longer than five minutes.
An expiry timer removes completed entries even with no subsequent requests;
expired entries are also rejected on lookup. Already-connected consumers can
finish reading the task they hold.

Embedded hosts can configure `ChatTaskManager(completed_task_ttl=300,
max_completed_tasks=None, max_completed_bytes=None)`. The optional count and
serialized-event-byte caps evict older completed entries and can shorten their
replay window; they are disabled by default. The byte cap measures serialized
event payloads, not total Python/native memory. Persisted history is unaffected.

`DatusServiceCache(max_size=128, idle_ttl=None, sweep_interval=30)` retains the
existing default project capacity. Its sweeper re-enforces capacity after active
work drains without requiring another insertion. Optional idle eviction is
disabled by default; enabling it can discard replay data along with the project
service. Requests and SSE responses retain their service until they finish.
Service shutdown closes exclusively owned CLI/datasource managers and leaves
shared storage/model registries under their respective owners.

Requests using an older configuration generation also protect the project's
shared task manager from idle/capacity eviction. Application shutdown stops
chat producers before waiting for SSE consumers and database workers to drain;
it rejects new turn registrations, including requests still loading session
metadata when shutdown begins. Native SQL and table metadata cancellation wait
for their worker to finish before releasing the request. Catalogue queries keep
their 30-second response timeout: a tracked background worker retains a separate
service borrow until native execution finishes, including after a timeout or
client cancellation. Server shutdown can still wait for native workers to drain.
Replay caps remove turns in completion order even when the same session completes
again.

A terminal SSE frame can arrive before node cleanup finishes. A new turn for the
same session waits for that cleanup before loading session metadata and starting;
cancelling the new request does not cancel the preceding turn's cleanup. A turn
that is still running retains the existing single-active-turn behavior.

Cancellation or shutdown during node construction waits for the native constructor
and closes its returned node before finishing task cleanup.
