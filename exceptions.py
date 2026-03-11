"""
Application exception hierarchy.

Design notes
────────────
- Every failure mode that the system can distinguish gets its own exception
  type.  Callers catch the specific type they can handle; everything else
  propagates to the top and is logged as an unhandled error.
- All exceptions carry a human-readable message and, where relevant,
  structured context fields so the observability layer can log them without
  string-parsing.
- No swallowing:  every except block either re-raises, wraps, or marks a
  TaskResult as FAILED.  Silent catch-alls are banned.
"""

from __future__ import annotations


class CuaAgentError(Exception):
    """Base class for all application errors."""


# ── Infrastructure errors ──────────────────────────────────────────────────────


class ConfigurationError(CuaAgentError):
    """
    Raised when settings are invalid or required values are absent.

    This is a startup-time error — it should abort the process immediately.
    """


class OllamaUnavailableError(CuaAgentError):
    """
    Raised when the local Ollama server cannot be reached.

    Recovery: ensure `ollama serve` is running and the api_base is correct.
    """

    def __init__(self, api_base: str, cause: Exception | None = None) -> None:
        self.api_base = api_base
        self.cause = cause
        super().__init__(
            f"Ollama server unreachable at {api_base!r}. "
            "Run 'ollama serve' and verify OLLAMA__API_BASE in your .env file."
        )


class DockerUnavailableError(CuaAgentError):
    """
    Raised when Docker is not running or the required image is absent.

    Recovery: start Docker Desktop and run `docker pull trycua/cua-xfce:latest`.
    """

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(
            f"Docker environment could not be initialised: {detail}. "
            "Ensure Docker Desktop is running and the CUA image is pulled."
        )


# ── Agent / task errors ────────────────────────────────────────────────────────


class TaskExecutionError(CuaAgentError):
    """
    Raised when a task fails during agent execution.

    Carries the task index and instruction so logs have full context without
    relying on stack-trace spelunking.
    """

    def __init__(self, task_index: int, instruction: str, cause: Exception) -> None:
        self.task_index = task_index
        self.instruction = instruction
        self.cause = cause
        super().__init__(
            f"Task {task_index} failed: {cause!r} | instruction={instruction!r}"
        )


class BudgetExceededError(CuaAgentError):
    """
    Raised when the agent's max_trajectory_budget is exhausted.

    This is a safety valve, not a logic error.  The session should be
    terminated cleanly and the partial results returned.
    """

    def __init__(self, budget: float, consumed: float) -> None:
        self.budget = budget
        self.consumed = consumed
        super().__init__(
            f"Agent budget exhausted: consumed={consumed:.4f} >= budget={budget:.4f}. "
            "Increase AGENT__MAX_TRAJECTORY_BUDGET or break tasks into smaller units."
        )


class AgentOutputParseError(CuaAgentError):
    """
    Raised when the agent emits output in an unexpected shape.

    This indicates a version mismatch between cua-agent and this codebase,
    or an upstream regression.  It is always a bug, not a user error.
    """

    def __init__(self, raw_output: object) -> None:
        self.raw_output = raw_output
        super().__init__(
            f"Agent emitted unrecognised output structure: {type(raw_output).__name__}. "
            "Check cua-agent version compatibility."
        )
