# Context Compaction

As a chat session grows, its history eventually approaches the model's context window limit. Datus manages this automatically with two complementary compaction passes configured under `agent.compact`, so you can keep working in one long session without manually clearing it as often.

| | Minor compact | Major compact |
|---|---|---|
| What it does | Archives old tool I/O to disk | Summarizes the whole session |
| Driven by | A rule (user-turn count at turn start; tool-output age mid-turn) | The LLM (a summarization call) |
| Execution | Synchronous, but fast (local, no LLM call) | Synchronous, blocks the run loop |
| Touches recent turns | No (turn start) / only this turn's older tool outputs (mid-turn) | Keeps recent user text alongside a summary |
| Recoverable | Yes (archive files) | Yes (full-history JSONL) |

Automatic compaction uses one check **before every model request**, including the first request of a turn and retries. The check includes queued user messages before deciding whether to archive or summarize. The first request can archive older user turns; later requests can archive older tool results. The `mid_turn_enabled` switches control later requests only.

## Minor compact

**What triggers it** — At the start of each user turn, if the session has more than `keep_recent_user_turns` user turns (default 4), minor compact runs. Its gate — the user-turn count — only changes between turns, so it is evaluated once per turn. It is synchronous but, being a purely local, rule-based archive with no LLM call, finishes quickly and barely delays the agent.

**What it does** — For every turn *older* than the kept window, any tool output longer than `archive_threshold` characters (default 1000) is moved out of the live conversation and written to an on-disk archive. A short inline preview (`archive_preview_chars`, default 1000; 2× for error outputs) is left behind with a `[DATUS_ARCHIVED]` marker.

**Resulting behavior**

- The most recent `keep_recent_user_turns` turns keep their full tool I/O — the active part of the conversation is never degraded at turn start.
- Older bulky outputs shrink to a preview plus a pointer; the model can still `read_file` the archive to recover the full content when it needs the detail.
- Because it only archives (never summarizes), nothing is lost and no LLM call is spent. It is cheap and fast, and runs often.

## Major compact

**What triggers it** — Before each request, Datus works out its input size and reserves room for the reply. When that budget reaches `major.token_threshold` of the context window (default `0.9`), Datus first tries any eligible archive pass, then summarizes if needed. The size is the input and output the provider reported for the previous call, also one of an earlier turn, plus an estimate of what was added since. Without such a report, as in a new session, after a compaction or after a switch of model, the full messages, system instruction and tool definitions are estimated. `/compact` triggers summarization manually regardless of the estimate.

**What it keeps** — Both automatic compaction and manual `/compact` keep recent user text in chronological order before the summary. Datus selects whole messages from newest to oldest and stops when the next one would exceed `major.user_message_max_chars` (default 10,000 characters). Tool results, injected context and synthetic resume instructions are excluded. During a running turn, the original request and any live updates are kept in full outside this limit.

Datus saves the pre-compaction history as JSONL and appends its path and any available pagination references to the summary. The agent continues from the summary and user messages, using the original tool for further pages. It should retrieve only relevant excerpts from the archive when a specific missing detail blocks progress.

**Resulting behavior**

- It is **synchronous and blocking**: the loop waits for the summary before issuing the next model call, because that call must see the compacted history rather than the over-limit one.
- The CLI shows a `Compacting context…` hint followed by a summary panel. The API and print streams emit a `compact_summary` Markdown message.
- A major compact spends one extra LLM call (the summarization), so it is rarer and only triggers near the context limit.

## Mid-turn compaction

A single user request can drive dozens of tool calls, and the context can fill up long before the turn ends. Datus therefore re-evaluates the occupancy **before every model call** of a running turn — at the point where the previous round's tool results have all been appended and no tool is still running — and rewrites the history the model is about to receive. The very next model call already uses the compacted context; the turn continues without any user interaction.

**Two stages, cheapest first**

1. **Archive stage (minor)** — at `minor.mid_turn_token_threshold` (default `0.75`): the tool outputs of the turn in progress that are older than the most recent `keep_recent_tool_results` (default 5) are moved to the on-disk archive, exactly like the turn-start minor pass does for older turns. Outputs whose marker (path + preview) would not be shorter than the text are left alone. No LLM call. If this brings the estimate back under the major threshold, nothing else happens.
2. **Summary stage (major)** — if the estimate is still at or above `major.token_threshold`: the (archived) transcript is summarized and the history is rebuilt as

   ```
   [user]      recent earlier messages within the character limit
   [user]      your original request for this turn (verbatim)
   [user]      any message you typed while the turn was running (verbatim)
   [assistant] the summary, available result references and JSONL path
   [user]      a short instruction to continue from the summary without asking or repeating work
   ```

   The final instruction tells the model to resume the task. The CLI and API hide this synthetic message from the displayed history.

**What you will notice**

- The status bar shows zero context usage immediately after the rewrite until the next model response supplies an actual input-token count, and the `Compacting context…` hint / summary panel appear mid-turn.
- Later calls of the same turn keep the compacted view and append new tool rounds after it. The pre-compaction tool outputs are never sent again, but the full transcript is in the JSONL dump and archived outputs are in the archive directory.
- Pressing ESC to cancel after a mid-turn compaction rolls the session back to the compacted view (the request plus summary), not to an empty session.
- The session file is rewritten to match the compacted view, so a later `resume` starts from it.

**Safety limits** — Mid-turn compaction gives up for the rest of the turn after three consecutive failures (for example a failing summary call) or when the compacted view is itself still above the threshold; the turn then continues uncompacted. A summary failure never discards the result of the archive stage. Either stage can be switched off independently with its `mid_turn_enabled` flag without affecting turn-start compaction.

## Auto vs. manual

- **Automatic** — Both passes run on their own during a session; you don't need to do anything. Major fires near the context limit, minor as the turn count grows or as a long turn accumulates tool output.
- **Manual `/compact`** — Always runs a **major** pass immediately, regardless of current usage. Useful before starting a big new task when you want a clean, summarized starting point.

## Parameters

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `compact.major.enabled` | bool | `true` | Enable the LLM-driven full-history summarization pass. |
| `compact.major.token_threshold` | float | `0.9` | Fraction of the context window at which a major compact runs (turn start and mid-turn). |
| `compact.major.user_message_max_chars` | int | `10000` | Maximum characters of earlier user text to retain. Set to `0` to keep only the active turn's user messages alongside the summary. |
| `compact.major.mid_turn_enabled` | bool | `true` | Allow the summary stage to run in the middle of a turn. |
| `compact.minor.enabled` | bool | `true` | Enable the rule-based archiving pass. |
| `compact.minor.keep_recent_user_turns` | int | `4` | Turn start: keep the original tool I/O of the most recent N user turns intact; older turns are eligible for archiving. |
| `compact.minor.archive_threshold` | int | `1000` | Tool outputs longer than this many characters are offloaded to disk. |
| `compact.minor.archive_preview_chars` | int | `1000` | Inline preview length kept in the archive marker (error outputs get a 2× preview). |
| `compact.minor.mid_turn_enabled` | bool | `true` | Allow the archive stage to run in the middle of a turn. |
| `compact.minor.mid_turn_token_threshold` | float | `0.75` | Mid-turn: estimated occupancy at which the archive stage runs. |
| `compact.minor.keep_recent_tool_results` | int | `5` | Mid-turn: the most recent N tool outputs of the running turn are never archived. |

```yaml title="agent.yml"
agent:
  compact:
    major:
      enabled: true
      token_threshold: 0.9
      user_message_max_chars: 10000
      mid_turn_enabled: true
    minor:
      enabled: true
      keep_recent_user_turns: 4
      archive_threshold: 1000
      archive_preview_chars: 1000
      mid_turn_enabled: true
      mid_turn_token_threshold: 0.75
      keep_recent_tool_results: 5
```

To disable automatic compaction entirely, set both `major.enabled` and `minor.enabled` to `false`. You can still run `/compact` manually even when `major.enabled` is `false`.

## Notes

- Legacy snapshots without an explicit measurement-validity flag are treated as unknown after upgrade; they may contain pre-upgrade estimates.
- Displayed context usage is the latest model response's input-token count, including cached input. `context_usage_ratio` is that count divided by the model's current context window. Cumulative input/output consumption is separate and is not reduced by compaction.
- A rewrite invalidates the old measurement in memory and durable session state. Resume also shows zero until another model response supplies a measurement. Request-size estimates are internal to the automatic check and are never displayed or stored as measured occupancy.
- The compact API returns `null` for `new_token_count`, `tokens_saved` and `compression_ratio`: a summary's output-token count does not measure the rewritten request. The summary panel's token count describes only the summarization output.
- The estimate counts one token for each Chinese, Japanese or Korean character, digit and symbol, and one for every three letters or spaces, for every model. It is meant to be high, and is no guarantee against context overflow. If a request still cannot fit, provider error handling remains applicable.
- Rewriting a cached prefix can reduce cache reuse on the next request. This is why the archive stage waits for 75% rather than running continuously.
- Models whose context window is unknown skip token-based triggers. First-request history archiving and manual `/compact` remain available.
- Minor compact reads its turn-start eligibility from the session's user-turn count, so it keeps working correctly after a resume.
- Archived tool I/O and the full-history JSONL live under the session's data directory; see [Storage](storage.md) for paths.
