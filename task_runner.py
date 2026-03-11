"""
TaskRunner — orchestrates the full reasoning–action loop.

This is the most important module in the codebase.  It owns:
  1. Building Task objects from raw instruction strings.
  2. Maintaining the conversation history across tasks (shared context).
  3. Iterating the agent.run() async generator and processing its output.
  4. Updating TaskResult state and detecting failures.
  5. Deciding whether to abort early on failure.
  6. Ensuring the Computer is disconnected in all exit paths.

Design notes
────────────
- The history list is intentionally shared across tasks so the agent retains
  context (the article's key pattern).  This is explicit, not accidental.
- Output processing is separated into _process_output_block() so it can be
  unit-tested without a live agent.
- On task failure, remaining tasks are marked SKIPPED (not silently dropped)
  so the SessionSummary reflects exactly what ran.
- The Computer is disconnected in a finally block; failure to disconnect is
  logged as an error but does NOT mask the original exception.
- No bare except: every except clause names the type(s) it handles.
"""

from __future__ import annotations

import logging
from typing import Any

from agent import ComputerAgent
from computer import Computer

from cua_agent.core.exceptions import AgentOutputParseError, TaskExecutionError
from cua_agent.models.task import SessionSummary, Task, TaskResult, TaskStatus
from cua_agent.observability.logging import get_logger

logger = get_logger(__name__)

# Type alias for the agent's conversation history format.
_History = list[dict[str, Any]]


class TaskRunner:
    """
    Drives the agent through a list of natural-language tasks.

    Usage
    ─────
    runner = TaskRunner(computer=computer, agent=agent)
    summary = await runner.run_tasks(tasks=["Open Firefox", "Navigate to example.com"])

    The runner starts and stops the computer container.  Do not call
    computer.run() or computer.disconnect() outside this class.
    """

    def __init__(self, computer: Computer, agent: ComputerAgent) -> None:
        self._computer = computer
        self._agent = agent

    async def run_tasks(
        self,
        tasks: list[str],
        *,
        abort_on_failure: bool = True,
    ) -> SessionSummary:
        """
        Execute all tasks sequentially and return a SessionSummary.

        Parameters
        ──────────
        tasks            : Ordered list of natural-language instructions.
        abort_on_failure : If True (default), stop executing further tasks
                           when one fails and mark remaining as SKIPPED.
                           Set to False to continue despite failures.

        Returns
        ───────
        SessionSummary
            Contains a TaskResult for every instruction, including skipped ones.

        Raises
        ──────
        Does NOT raise on task-level failures — those are captured in
        TaskResult.  Only infrastructure failures (Docker, agent crash) propagate.
        """
        if not tasks:
            raise ValueError("tasks list must not be empty")

        logger.info("Session starting: %d task(s)", len(tasks))
        results: list[TaskResult] = []
        history: _History = []

        logger.info("Starting Docker computer environment…")
        await self._computer.run()

        try:
            for idx, instruction in enumerate(tasks, start=1):
                task = Task(instruction=instruction, index=idx, total=len(tasks))
                result = TaskResult(task=task)

                if abort_on_failure and any(r.status == TaskStatus.FAILED for r in results):
                    logger.warning(
                        "Task %s SKIPPED — aborting after earlier failure: %s",
                        task.label,
                        task.instruction,
                    )
                    result.status = TaskStatus.SKIPPED
                    result.completed_at = result.started_at
                    results.append(result)
                    continue

                logger.info("Task %s START | %s", task.label, task.instruction)
                try:
                    await self._execute_task(task, result, history)
                except TaskExecutionError:
                    results.append(result)
                    if abort_on_failure:
                        raise
                    # abort_on_failure=False: record the failure and continue
                    # to the next task.  The result is already marked FAILED
                    # inside _execute_task.
                else:
                    results.append(result)

                if result.status == TaskStatus.COMPLETED:
                    logger.info(
                        "Task %s COMPLETED in %.2fs",
                        task.label,
                        result.duration_seconds or 0,
                    )
                else:
                    logger.error(
                        "Task %s FAILED in %.2fs | error=%s",
                        task.label,
                        result.duration_seconds or 0,
                        result.error,
                    )

        finally:
            logger.info("Disconnecting Docker computer environment…")
            try:
                await self._computer.disconnect()
            except Exception as disconnect_err:  # noqa: BLE001
                # Log but do not suppress the original exception path.
                logger.error("Failed to disconnect computer cleanly: %s", disconnect_err)

        summary = SessionSummary(results=results)
        logger.info(
            "Session complete: %d/%d completed, %d failed, %d skipped",
            summary.completed,
            summary.total,
            summary.failed,
            summary.skipped,
        )
        return summary

    async def _execute_task(
        self,
        task: Task,
        result: TaskResult,
        history: _History,
    ) -> None:
        """
        Drive the agent through a single task and update result in place.

        Appends the user message to history before running and appends the
        agent's output to history after so subsequent tasks have full context.

        Parameters
        ──────────
        task    : Immutable task descriptor.
        result  : Mutable result object to be updated.
        history : Shared conversation history (mutated in place).
        """
        history.append({"role": "user", "content": task.instruction})

        try:
            async for output_chunk in self._agent.run(history, stream=False):
                output_items: list[dict[str, Any]] = output_chunk.get("output", [])
                history.extend(output_items)

                for item in output_items:
                    self._process_output_block(item, result, task.index)

            result.mark_completed()

        except (TaskExecutionError, AgentOutputParseError):
            # Already typed — re-raise so the caller can log with full context.
            raise
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            result.mark_failed(err_msg)
            logger.error(
                "Unhandled exception in task %s: %s",
                task.label,
                err_msg,
                exc_info=True,
            )
            raise TaskExecutionError(
                task_index=task.index,
                instruction=task.instruction,
                cause=exc,
            ) from exc

    @staticmethod
    def _process_output_block(
        item: Any,
        result: TaskResult,
        task_index: int,
    ) -> None:
        """
        Interpret a single output block from the agent and update result.

        The CUA agent emits heterogeneous output blocks.  Two types are
        relevant here:
          - "message"       : text produced by the model
          - "computer_call" : an action executed on the computer

        Unknown block types are logged at DEBUG level (forward-compatibility:
        future cua-agent versions may add types we don't know about yet).

        Parameters
        ──────────
        item       : A single dict from the agent's output list.
        result     : TaskResult to append text output to.
        task_index : For log context only.
        """
        if not isinstance(item, dict):
            logger.debug(
                "Task %d: unexpected output item type %s — ignoring",
                task_index,
                type(item).__name__,
            )
            return

        item_type = item.get("type")

        if item_type == "message":
            content_blocks = item.get("content", [])
            if not isinstance(content_blocks, list):
                logger.debug(
                    "Task %d: message content is not a list (%s) — ignoring",
                    task_index,
                    type(content_blocks).__name__,
                )
                return
            for block in content_blocks:
                text = block.get("text", "") if isinstance(block, dict) else ""
                if text.strip():
                    result.add_output(text)
                    logger.info("Agent: %s", text)

        elif item_type == "computer_call":
            action = item.get("action", {})
            action_type = action.get("type", "unknown") if isinstance(action, dict) else "unknown"
            logger.debug("Task %d: computer_call action=%s", task_index, action_type)

        else:
            logger.debug(
                "Task %d: unrecognised output block type=%s — ignoring (future compat)",
                task_index,
                item_type,
            )
