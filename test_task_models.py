"""
Unit tests for cua_agent.models.task.

Every invariant on Task, TaskResult, and SessionSummary is exercised here.
No external dependencies: these are pure data objects.
"""

from __future__ import annotations

import time

import pytest

from cua_agent.models.task import SessionSummary, Task, TaskResult, TaskStatus


# ── Task ───────────────────────────────────────────────────────────────────────

class TestTask:
    def test_valid_construction(self) -> None:
        t = Task(instruction="Open Firefox", index=1, total=3)
        assert t.instruction == "Open Firefox"
        assert t.label == "[1/3]"

    def test_blank_instruction_rejected(self) -> None:
        with pytest.raises(ValueError, match="instruction must not be blank"):
            Task(instruction="   ", index=1, total=1)

    def test_index_zero_rejected(self) -> None:
        with pytest.raises(ValueError, match="index must be >= 1"):
            Task(instruction="x", index=0, total=1)

    def test_index_exceeds_total_rejected(self) -> None:
        with pytest.raises(ValueError, match="index .* exceeds total"):
            Task(instruction="x", index=5, total=3)

    def test_total_zero_rejected(self) -> None:
        with pytest.raises(ValueError, match="total must be >= 1"):
            Task(instruction="x", index=1, total=0)

    def test_frozen(self) -> None:
        t = Task(instruction="x", index=1, total=1)
        with pytest.raises((AttributeError, TypeError)):
            t.instruction = "y"  # type: ignore[misc]


# ── TaskResult ─────────────────────────────────────────────────────────────────

class TestTaskResult:
    def _make_result(self) -> TaskResult:
        return TaskResult(task=Task(instruction="Do something", index=1, total=2))

    def test_initial_status_is_running(self) -> None:
        r = self._make_result()
        assert r.status == TaskStatus.RUNNING

    def test_mark_completed(self) -> None:
        r = self._make_result()
        r.mark_completed()
        assert r.status == TaskStatus.COMPLETED
        assert r.completed_at is not None
        assert r.duration_seconds is not None
        assert r.duration_seconds >= 0

    def test_mark_failed(self) -> None:
        r = self._make_result()
        r.mark_failed("connection refused")
        assert r.status == TaskStatus.FAILED
        assert r.error == "connection refused"
        assert r.completed_at is not None

    def test_add_output_ignores_blank(self) -> None:
        r = self._make_result()
        r.add_output("   ")
        assert len(r.output_messages) == 0

    def test_add_output_stores_text(self) -> None:
        r = self._make_result()
        r.add_output("I clicked the button")
        assert r.output_messages == ["I clicked the button"]

    def test_duration_none_while_running(self) -> None:
        r = self._make_result()
        assert r.duration_seconds is None

    def test_to_summary_dict_shape(self) -> None:
        r = self._make_result()
        r.mark_completed()
        d = r.to_summary_dict()
        assert d["task_index"] == 1
        assert d["status"] == "completed"
        assert d["error"] is None

    def test_duration_is_non_negative(self) -> None:
        r = self._make_result()
        time.sleep(0.01)
        r.mark_completed()
        assert r.duration_seconds >= 0.0


# ── SessionSummary ─────────────────────────────────────────────────────────────

class TestSessionSummary:
    def _task(self, i: int) -> Task:
        return Task(instruction=f"Task {i}", index=i, total=3)

    def _completed(self, i: int) -> TaskResult:
        r = TaskResult(task=self._task(i))
        r.mark_completed()
        return r

    def _failed(self, i: int) -> TaskResult:
        r = TaskResult(task=self._task(i))
        r.mark_failed("boom")
        return r

    def _skipped(self, i: int) -> TaskResult:
        r = TaskResult(task=self._task(i))
        r.status = TaskStatus.SKIPPED
        return r

    def test_all_completed(self) -> None:
        s = SessionSummary(results=[self._completed(1), self._completed(2), self._completed(3)])
        assert s.succeeded
        assert s.completed == 3
        assert s.failed == 0
        assert s.skipped == 0

    def test_partial_failure(self) -> None:
        s = SessionSummary(results=[self._completed(1), self._failed(2), self._skipped(3)])
        assert not s.succeeded
        assert s.failed == 1
        assert s.skipped == 1

    def test_to_summary_dict_keys(self) -> None:
        s = SessionSummary(results=[self._completed(1)])
        d = s.to_summary_dict()
        assert set(d.keys()) == {"total", "completed", "failed", "skipped", "succeeded", "tasks"}
