"""
Task domain models.

These are plain, immutable value objects.  They carry no behaviour — they are
data containers that flow through the system and make state explicit.

Design notes
────────────
- dataclasses with frozen=True: cheap, typed, hashable, no hidden mutation.
- TaskStatus is a StrEnum so it serialises naturally to "completed" in logs.
- TaskResult.duration_seconds is derived, not stored, to avoid clock-skew bugs
  where completed_at < started_at.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class Task:
    """
    A single natural-language instruction to be executed by the agent.

    Attributes
    ──────────
    instruction : str
        The exact string passed to the agent.  Must be non-empty.
    index : int
        1-based position within the task list (for human-readable logging).
    total : int
        Total number of tasks in the session (for progress display).
    """

    instruction: str
    index: int
    total: int

    def __post_init__(self) -> None:
        if not self.instruction.strip():
            raise ValueError("Task instruction must not be blank")
        if self.index < 1:
            raise ValueError(f"Task index must be >= 1, got {self.index}")
        if self.total < 1:
            raise ValueError(f"Task total must be >= 1, got {self.total}")
        if self.index > self.total:
            raise ValueError(f"Task index {self.index} exceeds total {self.total}")

    @property
    def label(self) -> str:
        """Human-readable progress label, e.g. '[2/3]'."""
        return f"[{self.index}/{self.total}]"


@dataclass
class TaskResult:
    """
    Mutable result object updated as a task progresses.

    Starts as RUNNING and transitions to COMPLETED or FAILED.
    The object is intentionally mutable during execution and should be
    treated as read-only by callers once the runner has returned it.

    Attributes
    ──────────
    task            : the originating Task
    status          : final TaskStatus
    started_at      : monotonic clock reading at task start
    completed_at    : monotonic clock reading at task end (None while running)
    error           : exception message if status == FAILED, else None
    output_messages : agent text outputs collected during the run
    """

    task: Task
    status: TaskStatus = field(default=TaskStatus.RUNNING)
    started_at: float = field(default_factory=time.monotonic)
    completed_at: float | None = field(default=None)
    error: str | None = field(default=None)
    output_messages: list[str] = field(default_factory=list)

    @property
    def duration_seconds(self) -> float | None:
        """Wall-clock duration of the task, or None if still running."""
        if self.completed_at is None:
            return None
        return self.completed_at - self.started_at

    def mark_completed(self) -> None:
        """Transition to COMPLETED and stamp the completion time."""
        self.status = TaskStatus.COMPLETED
        self.completed_at = time.monotonic()

    def mark_failed(self, error: str) -> None:
        """Transition to FAILED, record the error, and stamp the completion time."""
        self.status = TaskStatus.FAILED
        self.error = error
        self.completed_at = time.monotonic()

    def add_output(self, text: str) -> None:
        """Append a text chunk emitted by the agent."""
        if text.strip():
            self.output_messages.append(text)

    def to_summary_dict(self) -> dict[str, Any]:
        """Produce a plain dict suitable for structured logging."""
        return {
            "task_index": self.task.index,
            "task_total": self.task.total,
            "instruction": self.task.instruction,
            "status": str(self.status),
            "duration_seconds": round(self.duration_seconds or 0, 3),
            "error": self.error,
            "output_count": len(self.output_messages),
        }


@dataclass
class SessionSummary:
    """
    Aggregate result of a full task session.

    Produced by TaskRunner.run_tasks() and logged / displayed by the CLI.
    """

    results: list[TaskResult]

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def completed(self) -> int:
        return sum(1 for r in self.results if r.status == TaskStatus.COMPLETED)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r.status == TaskStatus.FAILED)

    @property
    def skipped(self) -> int:
        return sum(1 for r in self.results if r.status == TaskStatus.SKIPPED)

    @property
    def succeeded(self) -> bool:
        """True only if every task completed without failure."""
        return self.failed == 0 and self.skipped == 0 and self.completed == self.total

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "completed": self.completed,
            "failed": self.failed,
            "skipped": self.skipped,
            "succeeded": self.succeeded,
            "tasks": [r.to_summary_dict() for r in self.results],
        }
