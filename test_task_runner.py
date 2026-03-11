"""
Unit tests for cua_agent.core.task_runner.TaskRunner.

The CUA Computer and ComputerAgent are replaced with Mocks so these tests run
without Docker or Ollama.  The focus is on correctness of:
  - task sequencing and history threading
  - output block parsing
  - failure behaviour with abort_on_failure=True / False
  - graceful disconnect in the finally block
  - empty task list rejection
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cua_agent.core.exceptions import TaskExecutionError
from cua_agent.core.task_runner import TaskRunner
from cua_agent.models.task import TaskStatus


# ── Helpers ────────────────────────────────────────────────────────────────────


def _make_agent_output(text: str | None = None, action_type: str | None = None) -> dict[str, Any]:
    """Build a realistic agent output chunk."""
    items: list[dict[str, Any]] = []
    if text:
        items.append({"type": "message", "content": [{"text": text}]})
    if action_type:
        items.append({"type": "computer_call", "action": {"type": action_type}})
    return {"output": items}


def _agent_that_yields(*chunks: dict[str, Any]) -> MagicMock:
    """Build a mock agent whose run() yields the given chunks."""
    agent = MagicMock()

    async def _run(history: list, *, stream: bool = False):
        for chunk in chunks:
            yield chunk

    agent.run = _run
    return agent


def _agent_that_raises(exc: Exception) -> MagicMock:
    """Build a mock agent whose run() raises exc."""
    agent = MagicMock()

    async def _run(history: list, *, stream: bool = False):
        raise exc
        yield  # make it an async generator

    agent.run = _run
    return agent


def _make_computer() -> MagicMock:
    c = MagicMock()
    c.run = AsyncMock()
    c.disconnect = AsyncMock()
    return c


# ── Tests ──────────────────────────────────────────────────────────────────────


class TestTaskRunnerSequencing:
    @pytest.mark.asyncio
    async def test_all_tasks_run_in_order(self) -> None:
        agent = _agent_that_yields(_make_agent_output())
        computer = _make_computer()
        runner = TaskRunner(computer=computer, agent=agent)

        summary = await runner.run_tasks(["Task A", "Task B", "Task C"])

        assert summary.total == 3
        assert summary.completed == 3
        assert summary.failed == 0

    @pytest.mark.asyncio
    async def test_agent_text_output_captured(self) -> None:
        agent = _agent_that_yields(_make_agent_output(text="I opened the browser"))
        computer = _make_computer()
        runner = TaskRunner(computer=computer, agent=agent)

        summary = await runner.run_tasks(["Open browser"])
        result = summary.results[0]

        assert result.output_messages == ["I opened the browser"]

    @pytest.mark.asyncio
    async def test_history_grows_across_tasks(self) -> None:
        """Each task appends to the shared history list."""
        received_histories: list[int] = []
        agent = MagicMock()

        async def _run(history: list, *, stream: bool = False):
            received_histories.append(len(history))
            yield _make_agent_output(text="done")

        agent.run = _run
        computer = _make_computer()
        runner = TaskRunner(computer=computer, agent=agent)

        await runner.run_tasks(["T1", "T2", "T3"])

        # First task: history has 1 entry (user message).
        # Second task: history has grown (user + agent output from task 1 + user).
        assert received_histories[0] == 1
        assert received_histories[1] > received_histories[0]
        assert received_histories[2] > received_histories[1]

    @pytest.mark.asyncio
    async def test_empty_task_list_raises(self) -> None:
        computer = _make_computer()
        agent = MagicMock()
        runner = TaskRunner(computer=computer, agent=agent)

        with pytest.raises(ValueError, match="tasks list must not be empty"):
            await runner.run_tasks([])


class TestTaskRunnerFailureHandling:
    @pytest.mark.asyncio
    async def test_failure_aborts_remaining_by_default(self) -> None:
        computer = _make_computer()
        agent = _agent_that_raises(RuntimeError("model crash"))
        runner = TaskRunner(computer=computer, agent=agent)

        # TaskExecutionError should propagate from the runner on failure
        with pytest.raises(TaskExecutionError):
            await runner.run_tasks(["T1", "T2", "T3"])

    @pytest.mark.asyncio
    async def test_failed_task_is_marked_failed(self) -> None:
        computer = _make_computer()

        call_count = 0

        async def _run(history, *, stream=False):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("first task explodes")
            yield _make_agent_output()

        agent = MagicMock()
        agent.run = _run
        runner = TaskRunner(computer=computer, agent=agent)

        with pytest.raises(TaskExecutionError):
            await runner.run_tasks(["Bad task", "Good task"])

    @pytest.mark.asyncio
    async def test_no_abort_continues_after_failure(self) -> None:
        """With abort_on_failure=False, later tasks must still run and the
        runner must return a SessionSummary rather than raising."""
        computer = _make_computer()
        call_count = 0

        async def _run(history, *, stream=False):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("first task explodes")
            yield _make_agent_output(text="second task succeeded")

        agent = MagicMock()
        agent.run = _run
        runner = TaskRunner(computer=computer, agent=agent)

        # abort_on_failure=False: runner must NOT raise — it returns a summary.
        summary = await runner.run_tasks(["T1", "T2"], abort_on_failure=False)

        assert call_count == 2
        assert summary.failed == 1
        assert summary.completed == 1
        assert not summary.succeeded


class TestTaskRunnerCleanup:
    @pytest.mark.asyncio
    async def test_disconnect_called_on_success(self) -> None:
        computer = _make_computer()
        agent = _agent_that_yields(_make_agent_output())
        runner = TaskRunner(computer=computer, agent=agent)

        await runner.run_tasks(["T1"])

        computer.disconnect.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_disconnect_called_on_failure(self) -> None:
        """Disconnect must run even when a task raises."""
        computer = _make_computer()
        agent = _agent_that_raises(RuntimeError("boom"))
        runner = TaskRunner(computer=computer, agent=agent)

        with pytest.raises(TaskExecutionError):
            await runner.run_tasks(["T1"])

        computer.disconnect.assert_awaited_once()


class TestProcessOutputBlock:
    """
    Unit tests for the static output-parsing helper.
    No Computer or Agent needed.
    """

    def _make_result(self) -> Any:
        from cua_agent.models.task import Task, TaskResult
        return TaskResult(task=Task(instruction="x", index=1, total=1))

    def test_message_block_captured(self) -> None:
        from cua_agent.core.task_runner import TaskRunner
        result = self._make_result()
        item = {"type": "message", "content": [{"text": "Agent did something"}]}
        TaskRunner._process_output_block(item, result, task_index=1)
        assert result.output_messages == ["Agent did something"]

    def test_computer_call_block_not_captured_as_text(self) -> None:
        from cua_agent.core.task_runner import TaskRunner
        result = self._make_result()
        item = {"type": "computer_call", "action": {"type": "left_click"}}
        TaskRunner._process_output_block(item, result, task_index=1)
        assert result.output_messages == []

    def test_unknown_block_type_ignored(self) -> None:
        from cua_agent.core.task_runner import TaskRunner
        result = self._make_result()
        item = {"type": "future_type_unknown", "data": {}}
        TaskRunner._process_output_block(item, result, task_index=1)
        assert result.output_messages == []

    def test_non_dict_item_ignored(self) -> None:
        from cua_agent.core.task_runner import TaskRunner
        result = self._make_result()
        TaskRunner._process_output_block("unexpected string", result, task_index=1)
        assert result.output_messages == []

    def test_blank_text_not_captured(self) -> None:
        from cua_agent.core.task_runner import TaskRunner
        result = self._make_result()
        item = {"type": "message", "content": [{"text": "   "}]}
        TaskRunner._process_output_block(item, result, task_index=1)
        assert result.output_messages == []
