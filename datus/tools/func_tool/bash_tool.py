# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
General-purpose bash execution tool.

Provides pattern-based command filtering (Claude Code conventions) and
subprocess-based execution. Decoupled from the Skill system: any caller
(Skill, agentic node, MCP server, ...) can instantiate ``BashTool`` by
supplying ``workspace_root`` and an optional ``allowed_patterns`` list.
Skill-specific context (``SKILL_NAME`` / ``SKILL_DIR`` env vars, etc.) is
injected by the caller through ``extra_env``.
"""

import errno
import fnmatch
import hashlib
import os
import posixpath
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import uuid
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Optional

from agents import Tool

from datus.tools.func_tool import bash_sandbox
from datus.tools.func_tool.base import FuncToolResult, trans_to_function_tool
from datus.tools.permission.bash_rules import contains_shell_metachars, split_pipeline
from datus.tools.registry.contracts import tool_contract
from datus.utils.loggings import get_logger
from datus.utils.tool_archive import build_archived_marker, is_archived_output, make_single_line_preview

logger = get_logger(__name__)

DEFAULT_TIMEOUT = 60
# Upper bound for a per-call ``timeout`` the model may request, so a bad or
# runaway value can't hang the agent indefinitely.
MAX_BASH_TIMEOUT = 600
MAX_OUTPUT_SIZE = 50000
# Output larger than this is offloaded to a file under the session data dir and
# replaced with a ``[DATUS_ARCHIVED]`` preview marker, so a huge command output
# neither buffers in memory nor pollutes the model context. Only applies when an
# ``output_dir_provider`` is wired (agentic-node sessions); otherwise the tool
# falls back to the in-memory ``MAX_OUTPUT_SIZE`` truncation.
BASH_ARCHIVE_THRESHOLD = 8000
# Single-line preview length carried inline in the archive marker.
BASH_ARCHIVE_PREVIEW_CHARS = 1000


@dataclass(frozen=True)
class BashExecutionContext:
    """Per-invocation subprocess overrides produced after permission checks.

    ``command`` is the internal command actually handed to Bash; callers and
    logs continue to use the original command.  ``env`` is merged only into
    this child process, never into process-global ``os.environ``.
    """

    command: str
    env: Dict[str, str]
    sandbox_read_dirs: List[str]


class BashTool:
    """Execute shell commands with optional pattern-based restrictions.

    Pattern syntax (Claude Code compatible):
    - ``"python:*"`` allows any python command
    - ``"python:scripts/*.py"`` allows only scripts in ``scripts/``
    - ``"sh:*.sh"`` allows shell scripts
    - ``"*"`` matches any command (use for "no whitelist" mode where
      permission control happens at the ``PermissionManager`` layer)

    ``allowed_patterns`` semantics:
    - ``None`` or ``[]``: no commands are allowed; ``available_tools()``
      returns an empty list, so the tool is effectively hidden. This is
      the safe default and matches the legacy SkillBashTool behavior for
      skills without ``allowed_commands``.
    - non-empty list: commands are filtered through ``_is_command_allowed``.

    Execution model:
    - Commands run through a real shell (``bash -c``) so pipelines and other
      shell syntax work. Permission control (deny/ask/allow, per-segment
      pipeline judging, safety ceiling for ``&&``/``$()``/redirection) happens
      upstream in ``PermissionHooks`` + ``bash_rules`` — the execution layer
      trusts an approved command. A hardening prefix (``shopt -u extglob``) is
      prepended.
    - When no ``bash`` is found (e.g. Windows without Git Bash), it falls back
      to the legacy ``shell=False`` single-argv path (``shlex.split``); pipes
      and shell operators are then NOT interpreted.

    Security features:
    - Pattern-based filtering (``allowed_patterns``; per-segment for pipelines)
    - Working directory locked to ``workspace_root``
    - Timeout enforcement with process-group kill (no orphaned pipeline stages)
    - Output size limiting
    """

    permission_category: str = "bash_tools"

    def __init__(
        self,
        workspace_root: str,
        allowed_patterns: Optional[List[str]] = None,
        timeout: int = DEFAULT_TIMEOUT,
        extra_env: Optional[Dict[str, str]] = None,
        identity: Optional[str] = None,
        output_dir_provider: Optional[Callable[[], Optional[Path]]] = None,
        sandbox_settings: Optional[bash_sandbox.SandboxSettings] = None,
        sandbox_read_dirs: Optional[List[str]] = None,
        execution_context_provider: Optional[Callable[[str], Optional[BashExecutionContext]]] = None,
        session_tmp_dir_provider: Optional[Callable[[], Optional[Path]]] = None,
    ):
        """Initialize the bash tool.

        Args:
            workspace_root: Working directory for command execution.
            allowed_patterns: Optional list of allowed command patterns.
                ``None`` or empty list disables the tool entirely.
            timeout: Maximum execution time in seconds.
            extra_env: Additional environment variables to inject into the
                child process (merged on top of ``os.environ``). Use this
                to carry caller-specific context (e.g. ``SKILL_NAME``).
            identity: Optional label used in log messages so multiple
                BashTool instances can be distinguished.
            output_dir_provider: Optional zero-arg callable returning the
                directory where oversized command output is offloaded (the
                session data dir). Resolved lazily per call so the session id
                need not exist at construction time. When ``None`` (or it
                returns ``None``), output is captured in memory and truncated
                at :data:`MAX_OUTPUT_SIZE` — the general-purpose fallback used
                by MCP / standalone callers and tests.
            session_tmp_dir_provider: Resolve the current session's private local
                scratch directory at invocation time, only for sandboxed calls.
            sandbox_settings: Optional OS-sandbox settings SHARED with
                ``AgentConfig`` — ``enabled`` is re-read on every call so
                ``/sandbox on|off`` takes effect immediately. ``None`` means
                the sandbox machinery is never engaged (legacy behavior).
            sandbox_read_dirs: Extra read-only roots for the sandbox policy
                beyond the built-in defaults (e.g. the datus home so skills
                and templates stay readable).
            execution_context_provider: Optional request-scoped callback run
                after the original command passes pattern/permission checks.
                It may return an internal command, child-only environment
                values and validated per-call sandbox read roots.
        """
        self.workspace_root = Path(workspace_root).resolve()
        self.allowed_patterns = list(allowed_patterns) if allowed_patterns else []
        self.timeout = timeout
        self.extra_env = dict(extra_env) if extra_env else {}
        self.identity = identity
        self._output_dir_provider = output_dir_provider
        self.session_tmp_dir_provider = session_tmp_dir_provider
        self.sandbox_settings = sandbox_settings
        self.sandbox_read_dirs = list(sandbox_read_dirs) if sandbox_read_dirs else []
        self.execution_context_provider = execution_context_provider
        # Monotonic per-instance counter zero-padded into archive filenames so a
        # directory listing sorts in command-invocation order. Paired with a
        # per-instance random token so a recreated/resumed BashTool (which
        # restarts the counter at 0 against the same reused offload dir) never
        # overwrites an earlier instance's archive — stale ``[DATUS_ARCHIVED]``
        # markers would otherwise point at the wrong payload.
        self._bash_output_lock = threading.Lock()
        self._bash_output_seq = 0
        self._bash_output_token = uuid.uuid4().hex[:8]
        self._tool_context: Any = None

        logger.debug(
            "BashTool created (identity=%s) workspace=%s patterns=%s",
            self.identity,
            self.workspace_root,
            self.allowed_patterns,
        )

    def set_tool_context(self, ctx: Any) -> None:
        """Set tool context (called by framework before tool invocation)."""
        self._tool_context = ctx

    @tool_contract(access="restricted", direct_call=False)
    def bash(self, command: str, timeout: Optional[int] = None) -> FuncToolResult:
        """Run a shell command and return its output.

        The command runs through a real shell (bash), so pipelines and shell
        syntax (``|``, ``&&``, redirection) work. It runs in a FIXED working
        directory and each call is STATELESS: ``cd`` does NOT persist to the
        next call, and shell state (variables, functions) is not carried over —
        use absolute paths instead of relying on ``cd``. Commands cannot read
        stdin (it is closed), so interactive prompts / ``read`` return EOF
        immediately rather than hanging.

        Use ``python`` for Python checks: it uses the same interpreter as Datus,
        including its installed packages. ``python3`` resolves through PATH and
        may use a different environment.

        Prefer the dedicated tools when they fit — they are safer (scoped to
        the project via the filesystem policy) and produce cleaner, reviewable
        results:
          * read a file  -> ``read_file`` (not ``cat``/``head``/``tail``)
          * search text  -> ``grep`` (not raw ``grep``/``rg`` in bash)
          * find files   -> ``glob`` (not ``find``/``ls``)
        Use bash for things those tools cannot do (pipelines, running programs,
        git, package managers, etc.).

        Args:
            command: The shell command to execute (e.g. "cat log | grep err").
            timeout: Optional per-command timeout in SECONDS (capped at
                ``MAX_BASH_TIMEOUT``). Defaults to the tool's configured
                timeout. Raise it for a known slow command.

        Returns:
            FuncToolResult with stdout on success, error message on failure.
        """
        if not command or not command.strip():
            return FuncToolResult(success=0, error="Empty command provided")

        command = command.strip()

        if not self._is_command_allowed(command):
            logger.warning("Command not allowed (identity=%s): %s", self.identity, command)
            return FuncToolResult(
                success=0,
                error=f"Command not allowed. Allowed patterns: {', '.join(self.allowed_patterns) or '(none)'}",
            )

        # A runtime toggle applies to the next invocation, never halfway through this one.
        sandbox_settings = deepcopy(self.sandbox_settings)
        sandbox_active = sandbox_settings is not None and sandbox_settings.enabled
        if sandbox_active and not bash_sandbox.is_available():
            # Fail closed: with the sandbox switched on, running unprotected
            # would silently drop the guarantee the user asked for.
            logger.warning("Sandbox enabled but unavailable (identity=%s); command rejected", self.identity)
            return FuncToolResult(
                success=0,
                error=(
                    "Sandbox is enabled but no OS sandbox mechanism is available: "
                    f"{bash_sandbox.unavailable_reason()}. The command was NOT executed. "
                    "Install the missing mechanism or disable the sandbox (/sandbox off)."
                ),
            )

        execution_context: Optional[BashExecutionContext] = None
        if self.execution_context_provider is not None:
            try:
                execution_context = self.execution_context_provider(command)
            except ValueError as exc:
                return FuncToolResult(success=0, error=str(exc))
            except Exception as exc:  # pragma: no cover - defensive provider boundary
                logger.error("Failed to prepare command runtime context (identity=%s): %s", self.identity, exc)
                return FuncToolResult(success=0, error="Failed to prepare command runtime context")

        effective_timeout = self._resolve_timeout(timeout)
        spawn_command = execution_context.command if execution_context is not None else command
        invocation_env = execution_context.env if execution_context is not None else None
        runtime_read_dirs = execution_context.sandbox_read_dirs if execution_context is not None else []

        try:
            argv = self._build_spawn_argv(spawn_command, sandbox_active=sandbox_active)
        except ValueError as e:
            return FuncToolResult(success=0, error=f"Invalid command syntax: {e}")

        logger.debug("Executing command (identity=%s, timeout=%ss): %s", self.identity, effective_timeout, command)
        output_dir = self._resolve_output_dir()
        policy = None
        if sandbox_active:
            try:
                scratch = self.session_tmp_dir_provider() if self.session_tmp_dir_provider else None
                policy = bash_sandbox.build_policy(
                    sandbox_settings,
                    workspace_root=self.workspace_root,
                    extra_read_dirs=self.sandbox_read_dirs,
                    runtime_read_dirs=runtime_read_dirs,
                    session_tmp_dir=scratch,
                )
                if policy.session_tmp_dir:
                    virtual = bash_sandbox.detect_mechanism() == bash_sandbox.MECHANISM_BWRAP
                    invocation_env = {**(invocation_env or {}), "TMPDIR": "/tmp" if virtual else policy.session_tmp_dir}
                argv = bash_sandbox.wrap_argv(argv, policy)
            except (bash_sandbox.SandboxUnavailableError, OSError) as e:
                return FuncToolResult(success=0, error=f"Sandbox wrapping failed; command NOT executed: {e}")
        try:
            env = self._get_safe_env(invocation_env, strict=sandbox_active and sandbox_settings.is_strict)
            if output_dir is not None:
                return self._execute_with_redirect(argv, command, output_dir, effective_timeout, env, policy)
            return self._execute_in_memory(argv, effective_timeout, env, policy)
        except subprocess.TimeoutExpired:
            logger.error("Command timed out (identity=%s): %s", self.identity, command)
            return FuncToolResult(success=0, error=f"Command timed out after {effective_timeout} seconds")
        except Exception as e:
            logger.error("Command execution failed (identity=%s): %s", self.identity, e)
            return FuncToolResult(success=0, error=f"Command execution failed: {str(e)}")

    def _resolve_timeout(self, timeout: Optional[int]) -> int:
        """Clamp an optional per-call timeout into ``(0, MAX_BASH_TIMEOUT]``.

        Invalid / non-positive values fall back to the instance default so a
        bad model-supplied timeout can't disable the limit or hang the call.
        """
        if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout <= 0:
            return self.timeout
        return min(timeout, MAX_BASH_TIMEOUT)

    # Cached bash path (None when unavailable → legacy single-argv fallback).
    _bash_path_cache: Optional[str] = None
    _bash_path_resolved: bool = False

    @classmethod
    def _resolve_bash(cls) -> Optional[str]:
        if not cls._bash_path_resolved:
            cls._bash_path_cache = shutil.which("bash")
            cls._bash_path_resolved = True
        return cls._bash_path_cache

    def _shell_prefix(self, *, sandbox_active: bool) -> str:
        """Hardening prefix prepended to every ``bash -c`` command.

        - ``shopt -u extglob``: disable extended globs so a malicious filename
          can't expand into something unexpected after permission validation
          (mirrors Claude Code's bashProvider hardening).
        - ``python`` shim: shadow ``python`` with the interpreter datus runs
          under, preserving the legacy ``argv[0]=='python' -> sys.executable``
          rewrite for environments where only ``python3`` exists.
        - ``set +o pipefail``: preserve the documented last-stage pipeline
          status even when the caller exported ``SHELLOPTS=pipefail``.

        Bash's default takes the LAST stage's exit code, matching Claude Code.
        Inherited pipefail would flag ``... | head`` as a failure because the
        upstream stage dies with SIGPIPE (exit 141) when ``head`` closes early.
        An explicit ``set -o pipefail`` in the command can still opt into it.
        """
        parts = [
            "set +o pipefail",
            "shopt -u extglob 2>/dev/null || true",
        ]
        py = sys.executable or shutil.which("python3")
        if py:
            parts.append(f'python() {{ {shlex.quote(py)} "$@"; }}')
        if sandbox_active and (cli := bash_sandbox.trusted_datus_cli()):
            parts.append(f'datus() {{ {shlex.quote(str(cli))} "$@"; }}')
        return "; ".join(parts) + "; "

    def _build_spawn_argv(self, command: str, *, sandbox_active: bool) -> List[str]:
        """Build the argv to spawn for ``command``.

        Real-shell path: ``[bash, -c, <prefix><command>]``. Falls back to the
        legacy ``shell=False`` single-argv (with the ``python`` rewrite) when
        no bash is available — pipes/operators then don't work, which is the
        pre-existing behavior on such platforms.
        """
        bash_path = self._resolve_bash()
        if bash_path:
            return [bash_path, "-c", self._shell_prefix(sandbox_active=sandbox_active) + command]

        # Legacy fallback: no shell interpretation.
        argv = shlex.split(command)
        if argv and argv[0] == "python":
            argv[0] = sys.executable or shutil.which("python3") or "python3"
        return argv

    def _resolve_output_dir(self) -> Optional[Path]:
        """Resolve the archive path without touching it until publication."""
        if self._output_dir_provider is None:
            return None
        try:
            raw = self._output_dir_provider()
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("bash output_dir_provider raised: %s", exc)
            return None
        return Path(raw) if raw else None

    def _execute_with_redirect(
        self,
        argv: List[str],
        command: str,
        output_dir: Path,
        timeout: int,
        env: Dict[str, str],
        policy: Optional[bash_sandbox.SandboxPolicy],
    ) -> FuncToolResult:
        """Capture merged output privately. Only publish a completed oversized result."""
        with self._bash_output_lock:
            seq = self._bash_output_seq
            self._bash_output_seq += 1
        cmd_hash = hashlib.sha256(command.encode("utf-8")).hexdigest()[:8]
        final_path = output_dir / f"{seq:06d}_{self._bash_output_token}_bash_{cmd_hash}.txt"

        error = None
        # TemporaryDirectory cleans up on every exit, including spawn and read failures.
        with tempfile.TemporaryDirectory(prefix="datus_bash_", ignore_cleanup_errors=True) as staging:
            mode = Path(staging).lstat().st_mode
            if not stat.S_ISDIR(mode) or (os.name == "posix" and stat.S_IMODE(mode) != 0o700):
                return FuncToolResult(success=0, error="Unsafe bash staging directory")
            with tempfile.NamedTemporaryFile(dir=staging, suffix=".tmp", delete=False) as fh:
                path = Path(fh.name)
                proc = subprocess.Popen(
                    argv,
                    shell=False,
                    cwd=str(self.workspace_root),
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    env=env,
                    start_new_session=(os.name == "posix"),
                )
                try:
                    returncode = proc.wait(timeout=timeout)
                    if returncode:
                        error = f"Command exited with code {returncode}"
                except subprocess.TimeoutExpired:
                    error = f"Command timed out after {timeout} seconds"
                    logger.error("Command timed out (identity=%s): %s", self.identity, command)
                    self._kill_process_tree(proc)
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:  # pragma: no cover - kill already sent
                        pass
                    returncode = None

            try:
                output = self._result_from_output_file(path, final_path)
            except OSError as exc:
                prefix = f"{error}. " if error else ""
                return FuncToolResult(success=0, error=f"{prefix}Failed to process bash output: {exc}")

        output = self._sandbox_diagnostic(output, policy, returncode)
        if error:
            return FuncToolResult(success=0, error=error, result=output or None)
        return FuncToolResult(success=1, result=output)

    def _result_from_output_file(self, path: Path, final_path: Path) -> str:
        """Read inline output or publish it before handing out its marker."""
        size = path.stat().st_size
        if size == 0:
            return ""
        if size <= BASH_ARCHIVE_THRESHOLD:
            return path.read_text(encoding="utf-8", errors="replace")
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            head = fh.read(BASH_ARCHIVE_PREVIEW_CHARS)
        preview = make_single_line_preview(head, BASH_ARCHIVE_PREVIEW_CHARS)
        self._publish_archive(path, final_path)
        return build_archived_marker(final_path, preview)

    @staticmethod
    def _publish_archive(path: Path, final_path: Path) -> None:
        output_dir = final_path.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(path, final_path)
            return
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise

        # Prefer a sibling outside the glob-visible archive. A mount point or
        # read-only parent requires staging the copy on the destination itself.
        parent = output_dir.parent
        try:
            directory = parent if parent.stat().st_dev == output_dir.stat().st_dev else output_dir
            temp = tempfile.NamedTemporaryFile(dir=directory, prefix="datus_bash_", suffix=".tmp", delete=False)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
                raise
            temp = tempfile.NamedTemporaryFile(dir=output_dir, prefix="datus_bash_", suffix=".tmp", delete=False)
        try:
            with temp, path.open("rb") as source:
                shutil.copyfileobj(source, temp, length=64 * 1024)
                temp.flush()
                os.fsync(temp.fileno())
            os.replace(temp.name, final_path)
        finally:
            BashTool._safe_unlink(Path(temp.name))

    @staticmethod
    def _safe_unlink(path: Path) -> None:
        try:
            path.unlink()
        except OSError:  # pragma: no cover - best effort cleanup
            pass

    @staticmethod
    def _sandbox_diagnostic(
        output: str, policy: Optional[bash_sandbox.SandboxPolicy], returncode: Optional[int]
    ) -> str:
        """Interpret only concrete diagnostics, without probing paths on the host."""
        if not policy or not output or is_archived_output(output):
            return output
        mechanism = bash_sandbox.detect_mechanism()
        if mechanism == bash_sandbox.MECHANISM_SEATBELT:
            if not re.search(r"(?:^|: |\[Errno 1\] )Operation not permitted(?:$|: )", output, re.MULTILINE):
                return output
        elif mechanism == bash_sandbox.MECHANISM_BWRAP and returncode:
            roots = (
                *policy.writable_roots,
                *policy.readable_roots,
                *bash_sandbox._LINUX_SYSTEM_READ_DIRS,
                "/proc",
                "/dev",
                *bash_sandbox._BWRAP_TMPFS_DIRS,
            )
            for line in output.splitlines():
                if line.endswith(": No such file or directory"):
                    operand = line.removesuffix(": No such file or directory").rsplit(": ", 1)[-1]
                    operand = operand.removeprefix("cannot access ")
                elif "[Errno 2] No such file or directory: " in line:
                    operand = line.partition("[Errno 2] No such file or directory: ")[2]
                else:
                    continue
                operand = operand.strip("'\"")
                if not operand.startswith("/"):
                    continue
                missing = PurePosixPath(posixpath.normpath("/" + operand.lstrip("/")))
                if not any(missing.is_relative_to(root) for root in roots):
                    break
            else:
                return output
        else:
            return output
        return (
            f"{output}\n[Bash sandbox] The requested access may be outside the bash sandbox. "
            f"Writable working directory: `{policy.cwd}`. Use `read_file` or `glob` for session archives and skill references."
        )

    def _execute_in_memory(
        self,
        argv: List[str],
        timeout: int,
        env: Dict[str, str],
        policy: Optional[bash_sandbox.SandboxPolicy],
    ) -> FuncToolResult:
        """Fallback path (no offload dir): capture output in memory + truncate."""
        proc = subprocess.Popen(
            argv,
            shell=False,
            cwd=str(self.workspace_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            # Detach the child from the agent's stdin. Without this the child
            # inherits datus's terminal stdin and any command that reads it
            # (``cat``, ``read``, ``python`` awaiting input, an interactive
            # prompt) blocks forever, fighting the TUI's prompt_toolkit for
            # the same TTY and freezing the whole process. DEVNULL delivers
            # an immediate EOF so such commands fail fast instead of hanging.
            stdin=subprocess.DEVNULL,
            # Process group so a timeout kills the whole pipeline, not just bash.
            start_new_session=(os.name == "posix"),
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            self._kill_process_tree(proc)
            stdout, stderr = proc.communicate()
            partial = stdout or ""
            if stderr:
                partial += f"\n[stderr]\n{stderr}"
            return FuncToolResult(
                success=0,
                error=f"Command timed out after {timeout} seconds",
                result=partial or None,
            )

        output = stdout or ""
        if stderr:
            output += f"\n[stderr]\n{stderr}"

        if len(output) > MAX_OUTPUT_SIZE:
            output = output[:MAX_OUTPUT_SIZE] + f"\n... [truncated, total {len(output)} chars]"

        output = self._sandbox_diagnostic(output, policy, proc.returncode)
        if proc.returncode != 0:
            return FuncToolResult(
                success=0,
                error=f"Command exited with code {proc.returncode}",
                result=output,
            )

        return FuncToolResult(success=1, result=output)

    def _kill_process_tree(self, proc: "subprocess.Popen") -> None:
        """Kill a timed-out process and its whole group (all pipeline stages).

        On POSIX the child was started in a new session, so ``killpg`` reaches
        every stage. Falls back to killing just the launcher elsewhere.
        """
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:  # pragma: no cover - already dead
                pass

    def _is_command_allowed(self, command: str) -> bool:
        """Check if a command matches any allowed pattern.

        The ``["*"]`` wildcard (used by AgenticNode, where the real gate is
        ``PermissionManager``) short-circuits to allowed. For a restrictive
        whitelist (skills) a pure pipeline is allowed only if EVERY segment
        matches; any non-pipeline shell construct (``&&``, ``$()``, ...) is
        rejected outright since per-segment matching can't reason about it.
        """
        if not self.allowed_patterns:
            return False
        if "*" in self.allowed_patterns:
            return True

        segments = split_pipeline(command)
        if segments is None:
            # ``||`` / ``|&`` / empty segment / unbalanced quotes — cannot be
            # matched segment-by-segment under a restrictive whitelist.
            return False
        return all(self._segment_allowed(seg) for seg in segments)

    def _segment_allowed(self, segment: str) -> bool:
        """True if a single command segment matches any allowed pattern.

        A segment containing non-pipe shell metacharacters (chaining, command
        substitution, redirection) is rejected — the whitelist speaks about
        one command, not a compound expression. The check runs on the RAW
        segment string (same regex as the permission safety ceiling), so
        unspaced forms (``datus x;rm y``, ``datus $(rm y)``) and quoted
        metacharacters are rejected alike: commands run through a real shell
        where quoting-aware per-token inspection cannot be made safe.
        """
        if contains_shell_metachars(segment):
            return False
        try:
            parts = shlex.split(segment)
        except ValueError:
            return False
        if not parts:
            return False
        # Belt-and-suspenders for the one metacharacter the raw check skips:
        # a stray top-level ``|`` token can't appear (split_pipeline consumed
        # them), but keep rejecting it in case a caller bypasses the split.
        if any(tok in ("|", "&&", "||", ";", "&", "`", "$(", ">", "<") for tok in parts):
            return False
        base_cmd = parts[0]
        return any(self._matches_pattern(segment, base_cmd, pattern) for pattern in self.allowed_patterns)

    def _matches_pattern(self, full_command: str, base_cmd: str, pattern: str) -> bool:
        """Check if a command matches a specific pattern.

        Pattern format: ``"prefix:glob_pattern"``. When ``":"`` is absent the
        whole pattern is treated as the prefix and any arguments match.
        """
        if ":" in pattern:
            prefix, glob_pattern = pattern.split(":", 1)
        else:
            prefix = pattern
            glob_pattern = "*"

        if not fnmatch.fnmatch(base_cmd, prefix):
            return False

        if glob_pattern == "*":
            return True

        # Normalize additional colons in glob_pattern (e.g. "-c:*" -> "-c *")
        glob_pattern_normalized = glob_pattern.replace(":", " ")
        full_pattern = f"{prefix} {glob_pattern_normalized}"
        if fnmatch.fnmatch(full_command, full_pattern):
            return True

        try:
            parts = shlex.split(full_command)
            # Only validate the first positional argument after the executable.
            # Matching against arbitrary later args would let a caller smuggle
            # a disallowed flag/script in (e.g. ``python -c "..." scripts/ok.py``
            # against a ``python:scripts/*.py`` rule).
            if len(parts) > 1 and fnmatch.fnmatch(parts[1], glob_pattern):
                return True
        except ValueError:
            pass

        return False

    def _get_safe_env(self, invocation_env: Optional[Dict[str, str]] = None, *, strict: bool = False) -> dict:
        """Build the environment for command execution.

        Starts from ``os.environ`` and overlays ``self.extra_env`` so callers
        can inject context-specific variables (Skill name/dir, request ID, ...).

        With the sandbox in strict mode the base environment is reduced to
        :data:`bash_sandbox.STRICT_ENV_ALLOWLIST` — the OS sandbox cannot
        stop a command from reading its own inherited environment, so
        process-wide secrets (LLM API keys, DB passwords) must never enter
        it in a multi-tenant deployment. ``extra_env`` still applies: it is
        the caller's deliberate, per-tool injection.
        """
        if strict:
            env = bash_sandbox.strict_env(os.environ)
        else:
            env = os.environ.copy()
        if self.extra_env:
            env.update(self.extra_env)
        if invocation_env:
            env.update(invocation_env)
        return env

    def _temporary_file_guidance(self) -> str:
        warning = (
            "Do not rely on ``/tmp`` to preserve files between calls or make them accessible to ``read_file``. "
            "Save intermediate files you need again in the current writable working directory."
        )
        if not self.sandbox_settings or not self.sandbox_settings.enabled or self.session_tmp_dir_provider is None:
            return warning
        mechanism = bash_sandbox.detect_mechanism()
        if mechanism not in (bash_sandbox.MECHANISM_BWRAP, bash_sandbox.MECHANISM_SEATBELT):
            return warning
        try:
            if self.session_tmp_dir_provider() is None:
                return warning
        except OSError:
            return warning
        seatbelt = mechanism == bash_sandbox.MECHANISM_SEATBELT
        location = "$TMPDIR" if seatbelt else "/tmp"
        guidance = (
            f"Files in ``{location}`` persist across bash calls in the same session and are accessible "
            "via ``read_file``, ``glob``, and ``grep``."
        )
        if seatbelt:
            guidance += " Host ``/tmp`` is separate. Use the expanded ``$TMPDIR`` path with file tools."
        return guidance

    def available_tools(self) -> List[Tool]:
        """Return the tools provided by this class.

        Returns an empty list when no patterns are configured, so callers
        that opt out of bash execution simply omit the tool. Callers that
        want an "unrestricted" tool (gated only by ``PermissionManager``)
        should pass ``allowed_patterns=["*"]``. A restrictive whitelist is
        surfaced in the tool description so the model doesn't waste turns
        probing disallowed commands.
        """
        if not self.allowed_patterns:
            return []
        tool = trans_to_function_tool(self.bash)
        tool.description += f"\n\n{self._temporary_file_guidance()}"
        if "*" not in self.allowed_patterns:
            tool.description = (
                f"{tool.description}\n\nRestricted mode: only commands matching these patterns "
                f"are allowed: {', '.join(self.allowed_patterns)}. Any other command "
                f"(including pipelines mixing in other commands, chaining, command "
                f"substitution or redirection) is rejected."
            )
        return [tool]
