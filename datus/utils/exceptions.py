# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import re
import sys
import traceback
from enum import Enum
from typing import Any, Dict, Optional

from datus.utils.loggings import get_log_manager, get_logger

logger = get_logger(__name__)


class ErrorCode(Enum):
    """Error codes with descriptions for Datus exceptions."""

    # Common errors
    COMMON_UNKNOWN = ("100000", "Unknown error occurred")
    COMMON_FIELD_INVALID = (
        "100001",
        "Unexcepted value of {field_name}, excepted value: {except_values}, your value: {your_value}",
    )
    COMMON_FILE_NOT_FOUND = ("100011", "{config_name} file not found: {file_name}")
    COMMON_FIELD_REQUIRED = ("100003", "Missing required field: {field_name}")
    COMMON_UNSUPPORTED = ("100004", "Unsupported value `{your_value}` for field `{field_name}`")
    COMMON_ENV = ("100005", "The environment variable {env_var} is not set")
    COMMON_CONFIG_ERROR = ("100006", "Configuration error: {config_error}")
    COMMON_MISSING_DEPENDENCY = ("100007", "Missing node dependency")
    COMMON_VALIDATION_FAILED = ("100008", "Data validation failed")
    COMMON_JSON_PARSE_ERROR = ("100009", "JSON parsing error in file '{file_path}': {error_detail}")
    COMMON_TEMPLATE_NOT_FOUND = ("100010", "Template not found: '{template_name}' with version '{version}'")

    # Node execution errors
    NODE_EXECUTION_FAILED = ("200001", "Node execution failed")
    NODE_NO_SQL_CONTEXT = (
        "200002",
        "No SQL context available. Please run a SQL generation node first. "
        "An agent that answers in text, such as ask_metrics, leaves no SQL and no rows for the nodes after it.",
    )

    # Model errors
    MODEL_REQUEST_FAILED = ("300001", "LLM request failed")
    # Covers BOTH a rejected request (provider HTTP 400) and an unusable
    # response (unparseable / empty model output), so the description must not
    # name either one — the caller's ``error_detail`` says which it was.
    MODEL_INVALID_RESPONSE = ("300002", "Invalid request or unusable model response")
    MODEL_TIMEOUT = ("300003", "Model request timeout")

    # API errors following Anthropic/OpenAI standards
    MODEL_AUTHENTICATION_ERROR = ("300011", "Authentication failed - check your API key (HTTP 401)")
    MODEL_PERMISSION_ERROR = ("300012", "API key lacks required permissions (HTTP 403)")
    MODEL_NOT_FOUND = ("300013", "Requested resource not found (HTTP 404)")
    MODEL_REQUEST_TOO_LARGE = ("300014", "Request exceeds size limit (HTTP 413)")
    MODEL_RATE_LIMIT = ("300015", "Rate limit exceeded - please wait before retrying (HTTP 429)")
    MODEL_API_ERROR = ("300016", "Unexpected API internal error (HTTP 500)")
    MODEL_OVERLOADED = ("300017", "API temporarily overloaded - please try again later (HTTP 529)")
    MODEL_CONNECTION_ERROR = ("300018", "Connection error - check your network connection")
    MODEL_EMBEDDING_ERROR = ("300019", "Embedding Model error")
    MODEL_QUOTA_EXCEEDED = ("300020", "Usage quota exceeded - please check your billing plan")
    MODEL_TIMEOUT_ERROR = ("300021", "Request timeout - the API took too long to respond")
    MODEL_MAX_TURNS_EXCEEDED = ("300022", "Maximum turns ({max_turns}) exceeded - agent execution stopped")
    MODEL_ILLEGAL_FORMAT_RESPONSE = (
        "300023",
        "Model returned response in illegal format. Response: '{response_preview}' (length: {response_length})",
    )
    MODEL_SSL_CERT_ERROR = (
        "300024",
        "TLS certificate verification failed for the model endpoint. If it uses a private or "
        "self-signed CA, set `ssl_verify: <path-to-ca.pem>` on the model in agent.yml (or export "
        "SSL_CERT_FILE=<path-to-ca.pem>). Avoid `ssl_verify: false`, which disables verification. "
        "See docs/configuration/agent.md (Private or self-signed certificates).",
    )
    MODEL_NOT_CONFIGURED = (
        "300025",
        "Unknown custom model `{model_name}`. Available: {available_models}",
    )
    # Distinct from MODEL_NOT_CONFIGURED: nothing is selected at all, rather
    # than a selection naming a model that doesn't exist. A UI host branches on
    # this to offer "add a model" instead of "pick another one".
    MODEL_NOT_SELECTED = (
        "300026",
        "No active LLM model configured",
    )

    # OAuth authentication errors
    OAUTH_NOT_AUTHENTICATED = ("300030", "Not authenticated. Please run OAuth login first.")
    OAUTH_AUTH_FAILED = ("300031", "OAuth authorization failed: {error_detail}")
    OAUTH_NO_REFRESH_TOKEN = ("300032", "No refresh token available. Please re-authenticate.")
    OAUTH_TIMEOUT = ("300033", "OAuth authentication timed out")

    # Claude subscription token errors
    CLAUDE_SUBSCRIPTION_TOKEN_NOT_FOUND = (
        "300034",
        "Claude subscription token not found. Run 'claude setup-token' or set CLAUDE_CODE_OAUTH_TOKEN.",
    )
    CLAUDE_SUBSCRIPTION_TOKEN_EXPIRED = (
        "300035",
        "Claude subscription token has expired. Run 'claude setup-token' to get a fresh token.",
    )
    CLAUDE_SUBSCRIPTION_AUTH_FAILED = (
        "300036",
        "Claude subscription token rejected (HTTP 401) but token is not expired. "
        "Possible causes: token revoked, Claude Max subscription inactive, or token corrupted. "
        "Run 'claude setup-token' to get a fresh token.",
    )

    # Tool errors
    TOOL_EXECUTION_FAILED = ("400001", "Tool execution failed")
    TOOL_INVALID_INPUT = ("400002", "Invalid tool input")
    BASH_SANDBOX_UNAVAILABLE = ("400003", "OS sandbox unavailable")

    # Validation errors (ValidationHook for table-producing subagents)
    VALIDATION_BLOCKING_FAILURE = (
        "400010",
        "Deliverable validation failed: {failures}",
    )
    VALIDATION_OUTPUT_MALFORMED = (
        "400011",
        "Validator skill '{skill_name}' returned malformed output: {reason}",
    )
    VALIDATION_RUNNER_ERROR = (
        "400012",
        "Validation infrastructure error while running skill '{skill_name}': {error_message}",
    )
    SKILL_FRONTMATTER_INVALID = (
        "400020",
        "Skill at {location}: invalid frontmatter — {error_message}",
    )

    # Plugin store errors
    PLUGIN_STORE_ERROR = ("400030", "Plugin store error: {error_message}")

    # Read refused by a policy plugin, as opposed to a malformed request.
    # Distinct from TOOL_INVALID_INPUT so a caller can tell "you may not see
    # this" from "your query is wrong" — the two want different UI, and only
    # one of them is worth a retry button.
    POLICY_DENIED = ("400040", "Policy denied the read: {error_message}")
    PACKAGE_BUILD_ERROR = ("400031", "Package build error: {error_message}")

    # Storage errors - Vector Database Operations
    STORAGE_FAILED = ("410000", "Vector database operation failed: {error_message}")
    STORAGE_CONNECTION_FAILED = ("410001", "Failed to connect to vector database at path: {storage_path}")
    STORAGE_TABLE_OPERATION_FAILED = (
        "410002",
        "Vector database table operation failed: {operation} on collection '{table_name}' failed with {error_message}",
    )
    STORAGE_SAVE_FAILED = ("410003", "Failed to save data to vector database: {error_message}")
    STORAGE_SEARCH_FAILED = (
        "410004",
        (
            "Vector database search operation failed: {error_message}. "
            "Query vector: '{query}', Filter: '{where_clause}', Limit: {top_n}"
        ),
    )
    STORAGE_INDEX_FAILED = ("410005", "Vector database index operation failed: {error_message}")
    STORAGE_ENTRY_NOT_FOUND = ("410006", "Storage entry not found: {entry_id}")
    STORAGE_INVALID_ARGUMENT = ("410007", "Invalid storage argument: {error_message}")

    # Database errors
    DB_FAILED = ("500000", "Database operation failed. Error details: {error_message}")
    # Database errors - Connection (common SQLAlchemy exceptions)
    DB_CONNECTION_FAILED = ("500001", "Failed to establish connection to database. Error details: {error_message}")
    DB_CONNECTION_TIMEOUT = ("500002", "Connection to database timed out. Error details: {error_message}")
    DB_AUTHENTICATION_FAILED = (
        "500003",
        "Authentication failed for database. Please check your credentials. Error details: {error_message}",
    )
    DB_PERMISSION_DENIED = (
        "500004",
        "Permission denied when performing '{operation}' on database. Error details: {error_message}",
    )
    DB_FILE_LOCKED = ("500012", "The data source is currently in use by another process. Try again in a moment.")

    # Database errors - Query Execution (SQLAlchemy + Snowflake specific)
    DB_EXECUTION_SYNTAX_ERROR = (
        "500005",
        "Invalid SQL syntax in query. Error details: {error_message}",
    )
    DB_EXECUTION_ERROR = (
        "500006",
        "Failed to execute query on database. Error details: {error_message}",
    )
    DB_EXECUTION_TIMEOUT = (
        "500007",
        "Query execution timed out on database. Error details: {error_message}",
    )
    DB_QUERY_METADATA_FAILED = (
        "500008",
        "Failed to retrieve metadata for query. Error details: {error_message}",
    )

    # Database errors - Constraints (SQLAlchemy IntegrityError)
    DB_CONSTRAINT_VIOLATION = (
        "500011",
        "Database constraint violation occurred. Error details: {error_message}",
    )

    # Database errors - Transaction (SQLAlchemy transaction issues)
    DB_TRANSACTION_FAILED = ("500009", "Database transaction failed. Error details: {error_message}")

    DB_TABLE_NOT_EXISTS = ("500010", "Table {table_name} does not exist.")

    # Dosi storage synchronization
    DOSI_SYNC_FAILED = ("600004", "Failed to sync from Dosi: {error_message}")
    SEMANTIC_MODEL_BOOTSTRAP_FAILED = (
        "600005",
        "Failed to create prerequisite OSI semantic model: {error_message}",
    )

    def __init__(self, code: str, desc: str):
        self.code = code
        self.desc = desc


class DatusException(Exception):
    """Datus agent exception with error code."""

    def __init__(self, code: ErrorCode, message=None, message_args=None, *args):
        self.code = code
        self.message_args = message_args or {}
        #: The message on its own. ``message`` prefixes it with the code, which
        #: is right for a log and wrong for anything a person reads — a policy
        #: refusal already explains itself and does not need "error_code=" in
        #: front of it.
        self.detail = self.build_detail(message, message_args)
        self.message = self.build_msg(message, message_args)
        super().__init__(self.message, *args)

    def __str__(self):
        return self.message

    @staticmethod
    def _desc_placeholders(template: str) -> set[str]:
        """Root names of the ``{...}`` fields in ``template``.

        ``{detail}`` -> ``detail``; ``{err.args[0]}`` -> ``err``, so a nested
        accessor still counts its argument as consumed.
        """
        from string import Formatter

        names: set[str] = set()
        for _, field_name, _, _ in Formatter().parse(template):
            if field_name:
                names.add(re.split(r"[.\[]", field_name, maxsplit=1)[0])
        return names

    def build_msg(self, message: Optional[str] = None, message_args: Optional[Dict[str, Any]] = None) -> str:
        return f"error_code={self.code.code}, error_message={self.build_detail(message, message_args)}"

    def build_detail(self, message: Optional[str] = None, message_args: Optional[Dict[str, Any]] = None) -> str:
        """The message without the ``error_code=`` prefix."""
        if message:
            final_message = message
        elif message_args:
            try:
                formatted = self.code.desc.format(**message_args)
            except (KeyError, IndexError):
                final_message = f"{self.code.desc} (args={message_args})"
            else:
                # Args the description has no placeholder for used to be
                # dropped without a trace: ``"...(HTTP 400)".format(
                # error_detail=<real cause>)`` returns the template unchanged,
                # so the only diagnostic the caller passed never reached the
                # log. Append whatever the template did not consume.
                unused = {k: v for k, v in message_args.items() if k not in self._desc_placeholders(self.code.desc)}
                if unused:
                    detail = ", ".join(f"{k}={v}" for k, v in unused.items())
                    final_message = f"{formatted} ({detail})"
                else:
                    final_message = formatted
        else:
            final_message = self.code.desc
        return final_message


class ToolScopeDenied(DatusException):
    """A concrete tool invocation is outside the agent's resource scope."""

    def __init__(self, message: str):
        super().__init__(ErrorCode.COMMON_CONFIG_ERROR, message=message)


class InvalidToolArgument(DatusException):
    """An invalid model-supplied argument detected before tool execution."""

    def __init__(self, name: str, requirement: str):
        super().__init__(
            ErrorCode.COMMON_VALIDATION_FAILED,
            message=f"Tool argument '{name}' must be {requirement}.",
        )


def setup_exception_handler(console_logger=None, prefix_wrap_func=None):
    """Setup global exception handler for Datus

    Args:
        console_logger (function, optional): If provided, print exception message to console.
    """

    def global_exception_handler(type, value, tb):
        if issubclass(type, (SystemExit, KeyboardInterrupt, GeneratorExit)):
            # Do not catch these exceptions, let the program exit or respond to the interrupt
            sys.__excepthook__(type, value, traceback)
            return

        # Print exception
        format_ex = "\n".join(traceback.format_exception(type, value, tb))
        log_prefix = (
            "Execution failed" if type == DatusException or issubclass(type, DatusException) else "Unexpected failed"
        )
        log_manager = get_log_manager()
        if log_manager.debug:
            logger.error(f"{log_prefix}: {format_ex}")
            if console_logger:
                console_log(console_logger, log_prefix, format_ex, prefix_wrap_func)
        else:
            if console_logger:
                # print exception trace to file
                logger.error(f"{log_prefix}: {format_ex}")
                console_log(
                    console_logger,
                    log_prefix,
                    str(value) if not hasattr(value, "message") else value.message,
                    prefix_wrap_func,
                )
            else:
                # print exception trace to file
                with log_manager.temporary_output("file"):
                    logger.error(f"{log_prefix}: {format_ex}")
                # print exception message to console
                with log_manager.temporary_output("console"):
                    message = str(value) if not hasattr(value, "message") else value.message
                    logger.error(f"{log_prefix}: {message}")

    def console_log(console_logger, log_prefix, error_msg: str, prefix_wrap_func=None):
        if prefix_wrap_func:
            console_logger(f"{prefix_wrap_func(log_prefix)}: {error_msg}")
        else:
            console_logger(f"{log_prefix}: {error_msg}")

    sys.excepthook = global_exception_handler
