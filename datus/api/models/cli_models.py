"""Pydantic models for CLI Command Type API endpoints."""

from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from datus.api.models.message_contents import ChatMessageContent
from datus.schemas.artifact_manifest import ARTIFACT_SLUG_PATTERN
from datus.utils.time_utils import now_utc_iso


# SQL Execution models
class ExecuteSQLInput(BaseModel):
    """Input model for SQL execution."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "datasource": "prod_warehouse",
                "database_name": "sales_db",
                "sql_query": "SELECT * FROM users WHERE status = 'active'",
                "result_format": "csv",
                "system": False,
                "execute_task_id": "caller-generated-task-id",
            }
        }
    )

    # Which connection profile to run against. A project can bind several, and
    # the dotted table names in the SQL carry no datasource level — so the
    # editor tab's datasource has to travel with the statement or it silently
    # runs on the project's default warehouse instead.
    datasource: Optional[str] = Field(None, description="Datasource to execute against; null means the current one")
    database_name: Optional[str] = Field(None, description="Database name")
    catalog_name: Optional[str] = Field(None, description="Target catalog for a schema selection")
    schema_name: Optional[str] = Field(None, description="Target schema; an empty string clears the selection")
    sql_query: str = Field(..., description="SQL query to execute")
    result_format: str = Field("arrow", description="Result format (arrow, csv, json)")
    system: bool = Field(False, description="Whether this is a system command")
    execute_task_id: Optional[str] = Field(
        None,
        description=(
            "Caller-supplied task ID used to identify this execution so it can later be "
            "cancelled via /sql/stop_execute. Returned unchanged in ExecuteSQLData. "
            "If omitted, the server generates one."
        ),
    )


class ExecuteSQLData(BaseModel):
    """Data for SQL execution result."""

    execute_task_id: str = Field(..., description="Task ID for this SQL execution, can be used to stop it")
    sql_query: str = Field(..., description="Executed SQL query")
    row_count: Optional[int] = Field(None, description="Number of rows returned")
    sql_return: Optional[str] = Field(None, description="SQL result data")
    result_format: str = Field(..., description="Result format")
    execution_time: float = Field(..., description="Execution time in seconds")
    executed_at: str = Field(..., description="Execution timestamp")
    columns: Optional[List[str]] = Field(None, description="Column names")


class StopExecuteSQLInput(BaseModel):
    """Input model for stopping a SQL execution."""

    execute_task_id: str = Field(..., description="Task ID of the SQL execution to stop")


class StopExecuteSQLData(BaseModel):
    """Data for stop SQL execution result."""

    execute_task_id: str = Field(..., description="Task ID of the stopped SQL execution")
    stopped: bool = Field(..., description="Whether the execution was successfully stopped")


# Context Commands models
class ExecuteContextInput(BaseModel):
    """Input model for context commands."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "context_type": "tables",
                "datasource": "prod_warehouse",
                "database_name": "sales_db",
                "schema_name": "public",
                "args": "",
            }
        }
    )

    context_type: str = Field(..., description="Type of context command")
    database_name: Optional[str] = Field(None, description="Database name")
    schema_name: Optional[str] = Field(None, description="Schema name")
    args: str = Field("", description="Context command arguments")


class TableInfo(BaseModel):
    """Information about a database table."""

    table_name: str = Field(..., description="Table name")
    table_type: str = Field(..., description="Table type")
    row_count: Optional[int] = Field(None, description="Number of rows")
    columns_count: Optional[int] = Field(None, description="Number of columns")


class ContextResultData(BaseModel):
    """Generic context result data."""

    tables: Optional[List[TableInfo]] = Field(None, description="Tables information")
    total_count: Optional[int] = Field(None, description="Total count")
    context_info: Optional[Dict[str, Any]] = Field(None, description="Context information")
    output: Optional[Any] = Field(None, description="Context command output")


class ExecuteContextData(BaseModel):
    """Data for context execution result."""

    context_type: str = Field(..., description="Context type")
    database_name: Optional[str] = Field(None, description="Database name")
    schema_name: Optional[str] = Field(None, description="Schema name")
    result: ContextResultData = Field(..., description="Context result")


class ChatInput(BaseModel):
    """Enhanced input model for chat commands with ChatAgenticNode support."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "message": "Show me total sales for last month",
                "session_id": "session_123",
                "model": "openai/gpt-4.1",
                "catalog": "main",
                "database": "sales_db",
                "db_schema": "public",
                "stream_response": True,
                "plan_mode": False,
                "subagent_id": None,
                "max_turns": 200,
            }
        }
    )

    artifact_slug: Optional[str] = Field(
        default=None,
        pattern=ARTIFACT_SLUG_PATTERN,
        description="Edit target when invoking a visual report or dashboard generator.",
    )

    # Core message fields
    message: str = Field(default="", description="Legacy text message; messages takes precedence")
    messages: Optional[List[ChatMessageContent]] = Field(default=None, min_length=1, max_length=20)

    @model_validator(mode="after")
    def validate_message(self):
        if self.messages is not None:
            self.message = "\n\n".join(part.payload.content for part in self.messages if part.type == "markdown")
            if not self.message.strip() and not any(part.type != "markdown" for part in self.messages):
                raise ValueError("messages must contain text or an attachment")
        elif not self.message.strip():
            raise ValueError("message or messages is required")
        return self

    session_id: Optional[str] = Field(None, description="Session ID")
    origin: Optional[str] = Field(
        default=None,
        description=(
            "Who started this run. 'orchestrator' means an external orchestrator "
            "dispatched it rather than a person typing, and the agent is given the "
            "submit_task_result tool so it can declare a structured outcome the "
            "caller can act on. Leave unset for ordinary chat."
        ),
    )
    model: Optional[str] = Field(
        default=None,
        description=(
            "Per-request model override in 'provider/model_id' format "
            "(e.g. 'openai/gpt-4.1', 'custom/my-model'). "
            "Takes highest priority over all other model config."
        ),
    )
    plan_mode: bool = Field(False, description="Whether in plan mode")
    source: Optional[str] = Field(None, description="chat source, web/vscode")
    interactive: Optional[bool] = Field(
        default=None,
        description="Override server default for ask_user interactive tool. None = use server default.",
    )

    # Database context fields
    datasource: Optional[str] = Field(
        None,
        description="Datasource (connection profile) override; selects which configured datasource to use",
    )
    catalog: Optional[str] = Field(
        None, description="Catalog; omit/null to inherit, empty to clear; changes reset database/schema"
    )
    database: Optional[str] = Field(
        None, description="Database; omit/null to inherit, empty to clear; changes reset schema"
    )
    db_schema: Optional[str] = Field(None, description="Schema; omit/null to inherit, empty to use the engine default")

    # Chat configuration
    max_turns: int = Field(default=200, description="Maximum conversation turns per interaction")
    workspace_root: Optional[str] = Field(None, description="Root directory path for filesystem MCP server")

    # Context references (parsed from @ symbols)
    table_paths: Optional[List[str]] = Field(default=None, description="Table path identifiers for @Table references")
    metric_paths: Optional[List[str]] = Field(
        default=None, description="Metric path identifiers for @Metrics references"
    )
    sql_paths: Optional[List[str]] = Field(default=None, description="SQL path identifiers for @Sql references")
    knowledge_paths: Optional[List[str]] = Field(
        default=None, description="Knowledge path identifiers for @Knowledge references"
    )

    # Response control
    stream_response: Optional[bool] = Field(
        None, description="Whether to stream response; None means use server default"
    )

    # Legacy fields for backward compatibility
    context_id: Optional[str] = Field(None, description="Context ID (legacy)")


class ActionInfo(BaseModel):
    """Action execution information."""

    action_id: str = Field(..., description="Action ID")
    role: str = Field(..., description="Action role (user/assistant/tool)")
    function_name: Optional[str] = Field(None, description="Function name if tool action")
    status: str = Field(..., description="Action status")
    output: Optional[Dict[str, Any]] = Field(None, description="Action output")
    timestamp: str = Field(..., description="Action timestamp")


class SessionInfo(BaseModel):
    """Chat session information."""

    session_id: Optional[str] = Field(None, description="Session ID")
    token_count: int = Field(0, description="Total tokens used")
    action_count: int = Field(0, description="Total actions performed")
    conversation_count: int = Field(0, description="Total conversations")


class ExtractedData(BaseModel):
    """Extracted structured data from chat response."""

    sql: Optional[str] = Field(None, description="Extracted SQL query")
    clean_output: Optional[str] = Field(None, description="Clean text output")
    raw_response: Optional[str] = Field(None, description="Raw AI response")
    context_references: Dict[str, List[str]] = Field(default_factory=dict, description="Referenced context items")


class ChatData(BaseModel):
    """Enhanced data for chat result."""

    # Basic response fields
    message_id: str = Field(..., description="Message ID")
    user_message: str = Field(..., description="User message")
    response: str = Field(..., description="AI response")
    session_id: Optional[str] = Field(None, description="Session ID")
    timestamp: str = Field(..., description="Response timestamp")

    # Enhanced fields from ChatAgenticNode
    sql: Optional[str] = Field(None, description="Generated or referenced SQL query")
    tokens_used: int = Field(0, description="Tokens used in this interaction")
    node_type: str = Field(default="chat", description="Node type used (chat/gen_sql)")

    # Execution details
    actions: List[ActionInfo] = Field(default_factory=list, description="Execution actions performed")
    session_info: Optional[SessionInfo] = Field(None, description="Session statistics")
    extracted_data: Optional[ExtractedData] = Field(None, description="Extracted structured data")

    # Context information
    database_context: Dict[str, Optional[str]] = Field(default_factory=dict, description="Database context used")
    context_updated: bool = Field(False, description="Whether SQL context was updated")

    # Execution metadata
    execution_time: Optional[float] = Field(None, description="Total execution time in seconds")


# Chat Session Management models
class RenameSessionInput(BaseModel):
    """User-defined label, separate from the first question."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    display_name: str = Field(..., min_length=1, max_length=64, pattern=r"^[^\r\n\x00]+$")


class ChatSessionItemInfo(BaseModel):
    """Chat session item information."""

    user_query: Optional[str] = Field(None, description="First user message in the session")
    display_name: Optional[str] = Field(None, description="Custom session name")
    session_id: str = Field(..., description="Session ID")
    created_at: str = Field(..., description="Session creation time")
    last_updated: str = Field(..., description="Last update time")
    total_turns: int = Field(0, description="Total conversation turns")
    token_count: int = Field(0, description="Total tokens used")
    last_sql_queries: List[str] = Field(default_factory=list, description="Recent SQL queries")
    is_active: bool = Field(False, description="Whether session is currently active")


class ChatSessionData(BaseModel):
    """Chat session summary data."""

    sessions: List[ChatSessionItemInfo] = Field(default_factory=list, description="Chat session items")
    total_count: int = Field(0, description="Total session count")


class CompactSessionInput(BaseModel):
    """Input for session compaction."""

    session_id: str = Field(..., description="Session ID to compact")


class CompactSessionData(BaseModel):
    """Session compaction result data."""

    session_id: str = Field(..., description="Session ID")
    success: bool = Field(..., description="Whether compaction succeeded")
    new_token_count: Optional[int] = Field(None, description="Token count after compaction")
    tokens_saved: Optional[int] = Field(None, description="Tokens saved by compaction")
    compression_ratio: Optional[str] = Field(None, description="Compression ratio achieved")
    error: Optional[str] = Field(None, description="Error message if failed")


# Streaming Chat models
class StreamChatInput(ChatInput):
    """Input for streaming chat via /chat/stream."""

    include_final_answer: bool = Field(False, description="Emit the final top-level text separately before end")

    subagent_id: Optional[str] = Field(default=None, description="Subagent ID (builtin name or DB SubAgent id)")
    prompt_version: Optional[str] = Field(default=None, description="Prompt version")
    prompt_language: str = Field(default="en", description="Prompt language")
    language: Optional[str] = Field(
        default=None,
        description=(
            "Response language override for all agentic node outputs (e.g. 'en', 'zh'). "
            "Falls back to agent.language from yaml when unset."
        ),
    )
    source_session_id: Optional[str] = Field(
        default=None,
        description="Source session to seed the agent with (currently used by feedback agent to copy history).",
    )
    permission_mode: Optional[Literal["normal", "auto", "dangerous"]] = Field(
        default=None,
        description=(
            "Per-request permission profile override. When set, the chat node's PermissionManager "
            "is switched to this profile for the duration of the request without mutating shared "
            "AgentConfig state — required so concurrent SaaS users don't pollute each other's "
            "profile. None falls back to ``agent_config.active_profile_name``."
        ),
    )


class FeedbackChatInput(ChatInput):
    """Input for /chat/feedback — reaction-triggered feedback agent.

    ``message`` is server-rendered from the reaction fields via
    :func:`datus.utils.feedback_prompt.build_reaction_feedback_prompt`, so callers
    can leave it empty.
    """

    message: str = Field(default="", description="Leave empty; server derives it from reaction fields")
    source_session_id: str = Field(..., description="Session that produced the message being reacted to")
    reaction_emoji: str = Field(..., description="Normalized emoji name (e.g. 'thumbsup')")
    reference_msg: str = Field(..., description="Text of the bot message the user reacted to")
    reaction_msg: Optional[str] = Field(default=None, description="Optional free-text comment attached to the reaction")

    @model_validator(mode="after")
    def validate_message(self):
        # Feedback uses the server-rendered reaction prompt, not caller message parts.
        return self

    @field_validator("source_session_id", "reaction_emoji", "reference_msg")
    @classmethod
    def _reject_blank_required_field(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Feedback field must not be empty or whitespace-only")
        return stripped


class UserInteractionInput(BaseModel):
    """Input for user interaction submission."""

    session_id: str = Field(..., description="Session ID for the active chat task")
    interaction_key: str = Field(..., description="Interaction key (action_id) for the interaction request")
    input: List[List[str]] = Field(
        ...,
        description="List of user answers, one per request. Single-select: ['key'], multi-select: ['key1', 'key2'].",
    )

    @field_validator("input", mode="before")
    @classmethod
    def normalize_input(cls, v):
        """Accept legacy List[str] format and normalize to List[List[str]]."""
        if isinstance(v, list) and v and isinstance(v[0], str):
            return [[item] for item in v]
        return v


class StreamChatChunk(BaseModel):
    """Individual chunk in streaming chat response."""

    type: str = Field(..., description="Chunk type (action/response/error/complete)")
    data: Dict[str, Any] = Field(..., description="Chunk data")
    timestamp: str = Field(..., description="Chunk timestamp")


# Internal Commands models
class InternalCommandInput(BaseModel):
    """Input model for internal commands."""

    model_config = ConfigDict(json_schema_extra={"example": {"command": "show", "args": "tables"}})

    command: str = Field(..., description="Internal command")
    args: str = Field("", description="Command arguments")


class InternalCommandResultData(BaseModel):
    """Internal command result data."""

    command_output: str = Field(..., description="Command output")
    action_taken: str = Field(..., description="Action taken")
    context_changed: bool = Field(False, description="Whether context changed")
    data: Optional[Any] = Field(None, description="Additional data")


class InternalCommandData(BaseModel):
    """Data for internal command result."""

    command: str = Field(..., description="Command executed")
    args: str = Field(..., description="Command arguments")
    result: InternalCommandResultData = Field(..., description="Command result")


# SSE (Server-Sent Events) Models for Streaming Chat


class SSEDataType(str, Enum):
    """SSE data types for message operations."""

    CREATE_MESSAGE = "createMessage"
    APPEND_MESSAGE = "appendMessage"
    UPDATE_MESSAGE = "updateMessage"


class MessageRole(str, Enum):
    """Message roles."""

    USER = "user"
    ASSISTANT = "assistant"


class ContentType(str, Enum):
    """Content types for messages."""

    MARKDOWN = "markdown"
    CODE = "code"
    CSV = "csv"


# Message Content Types
class IMessageContentPayload(BaseModel):
    """Base interface for message content payload."""

    pass


class ICsvPayload(IMessageContentPayload):
    """CSV content payload."""

    content: str = Field(..., description="CSV content")


class IMarkdownPayload(IMessageContentPayload):
    """Markdown content payload."""

    content: str = Field(..., description="Markdown content")


class ICodePayload(IMessageContentPayload):
    """Code content payload."""

    code_type: str = Field(..., description="Code type (json, xml, sql, etc.)")
    content: str = Field(..., description="Code content")


class IArtifactPayload(IMessageContentPayload):
    """Artifact card content payload.

    Emitted as a single ``IMessageContent(type='artifact')`` after a
    ``gen_visual_report`` / ``gen_visual_dashboard`` subagent run finishes
    successfully. The frontend renders a clickable card from this payload
    that opens the artifact viewer without an extra round-trip — every
    field that the card needs to render is included here.

    ``mode`` reuses the backend artifact-tools vocabulary (``'new'`` when
    the generator created the artifact, ``'edit'`` when it used an existing slug) so there is no mapping layer between the
    NodeResult and the wire payload.
    """

    slug: str = Field(..., description="Stable artifact identifier, doubles as the on-disk directory name.")
    kind: Literal["report", "dashboard"] = Field(..., description="Which artifact viewer to open.")
    mode: Optional[Literal["new", "edit"]] = Field(
        default=None,
        description="Whether this run created a fresh artifact or edited an existing one.",
    )
    name: Optional[str] = Field(default=None, description="Display name from manifest.json.")
    description: Optional[str] = Field(default=None, description="Short description from manifest.json.")
    created_at: Optional[str] = Field(
        default=None,
        description="ISO-8601 UTC timestamp from manifest.json.",
    )
    preview_summary: Optional[str] = Field(
        default=None,
        description="Truncated LLM final response (~200 chars) for the card subtitle.",
    )


class IMessageContent(BaseModel):
    """Message content with type and payload."""

    type: str = Field(..., description="Content type (markdown, code, csv, etc.)")
    payload: Dict[str, Any] = Field(..., description="Content payload")


# Message Operation Payloads
class ICreateMessagePayload(BaseModel):
    """Payload for creating a new message."""

    message_id: int = Field(..., description="Message ID")
    role: str = Field(..., description="Message role (user, assistant)")


class IUpdateMessagePayload(BaseModel):
    """Payload for updating a complete message."""

    message_id: int = Field(..., description="Message ID")
    payload: Dict[str, List[IMessageContent]] = Field(..., description="Complete message payload")


# SSE Event Data Models
class AtContextData(BaseModel):
    """@-referenced context attached to a user message (path identifiers only).

    Mirrors the request's ``*_paths`` fields. Populated by the history API for
    user messages so the front-end can re-render the referenced tables /
    metrics / SQL / knowledge as read-only chips. Empty lists when a turn
    carried no references of that kind.
    """

    table_paths: List[str] = Field(default_factory=list, description="@Table path identifiers")
    metric_paths: List[str] = Field(default_factory=list, description="@Metrics path identifiers")
    sql_paths: List[str] = Field(default_factory=list, description="@Sql path identifiers")
    knowledge_paths: List[str] = Field(default_factory=list, description="@Knowledge path identifiers")


class SSEMessagePayload(BaseModel):
    """Payload for SSE message events."""

    message_id: str = Field(..., description="Message ID")
    role: str = Field(..., description="Message role (user, assistant)")
    content: List[IMessageContent] = Field(default_factory=list, description="Message content list")
    depth: int = Field(default=0, description="Nesting depth (0=main, 1=sub-agent)")
    parent_action_id: Optional[str] = Field(default=None, description="Parent action ID for sub-agent grouping")
    at_context: Optional[AtContextData] = Field(
        default=None, description="@-referenced context for a user message (history replay only)"
    )


class SSEMessageData(BaseModel):
    """Data structure for SSE message events (createMessage, appendMessage, updateMessage)."""

    type: SSEDataType = Field(..., description="Message operation type")
    payload: SSEMessagePayload = Field(..., description="Message payload")


class SSESessionData(BaseModel):
    """Data structure for SSE session events."""

    session_id: str = Field(..., description="Service session ID")
    llm_session_id: Optional[str] = Field(None, description="LLM session ID")

    run_id: Optional[str] = Field(None, description="Identity of this running turn, for live permission changes")
    execution_context: Optional[Dict[str, str]] = Field(None, description="Resolved non-secret execution coordinates")


class SSETitleData(BaseModel):
    """Newly persisted conversation name, independent of the transcript."""

    session_id: str
    title: str


class SSEFinalAnswerData(BaseModel):
    """Ordered final text blocks for consumers that do not render the transcript."""

    session_id: str
    run_id: str
    blocks: list[str] = Field(min_length=1)


class SSEEndData(BaseModel):
    """Data structure for SSE end events."""

    session_id: str = Field(..., description="Service session ID")
    llm_session_id: Optional[str] = Field(None, description="LLM session ID")
    title_pending: bool = Field(False, description="A title may be saved after the stream closes")
    total_events: int = Field(..., description="Total events sent")
    action_count: int = Field(..., description="Total actions performed")
    duration: float = Field(..., description="Duration in seconds")
    requests: int = Field(0, description="Number of LLM calls in this turn")
    input_tokens: int = Field(0, description="Turn input tokens")
    output_tokens: int = Field(0, description="Turn output tokens")
    total_tokens: int = Field(0, description="Turn total tokens")
    cached_tokens: int = Field(0, description="Cache hit tokens")
    cache_write_tokens: int = Field(0, description="Input tokens written to cache")
    session_total_tokens: int = Field(0, description="Current context window usage (last model call input_tokens)")
    context_length: int = Field(0, description="Model max context window")


class SSEPingData(BaseModel):
    """Data structure for SSE ping events."""

    pass


class SSEErrorData(BaseModel):
    """Data structure for SSE error events."""

    error: str = Field(..., description="Error message")
    error_type: str = Field(..., description="Error type name")
    session_id: Optional[str] = Field(None, description="Service session ID")
    llm_session_id: Optional[str] = Field(None, description="LLM session ID")


class SSEUsageDelta(BaseModel):
    """Per-LLM-call token-usage delta (this call only)."""

    requests: int = Field(0, description="LLM calls contributed by this update (typically 1)")
    input_tokens: int = Field(0, description="Input tokens used by this LLM call")
    output_tokens: int = Field(0, description="Output tokens produced by this LLM call")
    total_tokens: int = Field(0, description="Total tokens (input + output + reasoning)")
    cached_tokens: int = Field(0, description="Cached input tokens credited to this call")
    cache_write_tokens: int = Field(0, description="Input tokens written to cache by this call")
    reasoning_tokens: int = Field(0, description="Reasoning tokens spent on this call")


class SSEUsageData(BaseModel):
    """Data structure for mid-turn ``event: usage`` SSE events.

    Emitted by :class:`TokenUsageHook` once per LLM call inside a user turn.
    The end-of-turn ``event: end`` still carries the consolidated totals
    (see :class:`SSEEndData`); this event lets the front-end render token
    usage incrementally instead of jumping only when the whole turn ends.
    """

    session_id: str = Field(..., description="Service session ID")
    llm_session_id: Optional[str] = Field(None, description="LLM session ID")
    depth: int = Field(0, description="Agent depth: 0 = main agent, >0 = sub-agent (spawned via task())")
    parent_action_id: Optional[str] = Field(
        None, description="For sub-agent usage (depth>0), the parent task() call id it belongs to"
    )
    requests: int = Field(0, description="Turn-cumulative LLM call count")
    input_tokens: int = Field(0, description="Turn-cumulative input tokens")
    output_tokens: int = Field(0, description="Turn-cumulative output tokens")
    total_tokens: int = Field(0, description="Turn-cumulative total tokens")
    cached_tokens: int = Field(0, description="Turn-cumulative cache-hit tokens")
    cache_write_tokens: int = Field(0, description="Turn-cumulative cache-write tokens")
    reasoning_tokens: int = Field(0, description="Turn-cumulative reasoning tokens")
    last_call_input_tokens: int = Field(0, description="Most recent call's input window size")
    context_length: int = Field(0, description="Model max context window")
    delta: SSEUsageDelta = Field(default_factory=SSEUsageDelta, description="This LLM call's contribution")


# Union type for SSE event data
SSEEventData = Union[
    SSEMessageData,
    SSEFinalAnswerData,
    SSESessionData,
    SSETitleData,
    SSEEndData,
    SSEPingData,
    SSEErrorData,
    SSEUsageData,
]


# SSE Event Structure
class SSEEvent(BaseModel):
    """Server-Sent Event with proper ID and event type."""

    id: int = Field(..., description="Sequential event ID")
    event: str = Field(
        ...,
        description="Event type (start, thinking, action, message, response, error, ping, end)",
    )
    data: SSEEventData = Field(..., description="Event payload")
    timestamp: str = Field(default_factory=now_utc_iso)


class ChatHistoryData(BaseModel):
    """Chat history data."""

    display_name: Optional[str] = Field(None, description="Custom session name")
    messages: List[SSEMessagePayload] = Field(default_factory=list, description="chat history messages")

    execution_context: Optional[Dict[str, str]] = Field(None, description="Last effective database context")


class ChatHistoryTurn(BaseModel):
    """A user-turn anchor in the full session (one-based index)."""

    message_id: str
    index: int
    text: str = ""


class ChatHistoryPageData(ChatHistoryData):
    """A bounded window of complete user turns, oldest to newest."""

    last_call_input_tokens: int = Field(0, description="Last measured input occupancy, zero when invalidated")
    context_length: int = Field(0, description="Window at measurement time, if known")
    last_call_model: str = Field("", description="Model that reported this measurement")
    has_more: bool = False
    next_cursor: Optional[str] = None
    total_turns: int = 0
    turns: List[ChatHistoryTurn] = Field(default_factory=list)
