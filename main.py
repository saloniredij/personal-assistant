"""
CLI entry point for the CUA agent system.

Responsibilities
────────────────
1. Parse CLI arguments (task list or task file).
2. Load and validate Settings.
3. Configure logging.
4. Apply Ollama env vars to os.environ before any agent imports use them.
5. Build Computer and ComputerAgent via their factories.
6. Run the TaskRunner and print a human-readable summary.
7. Exit with code 0 on success, 1 on partial failure, 2 on startup error.

Design notes
────────────
- All async work is confined to run_session().  main() is sync and calls
  asyncio.run() exactly once.
- SIGINT is handled gracefully: a flag is set, the current task completes
  (or times out), then cleanup runs.  We do not call sys.exit() in a signal
  handler because that can leave the Docker container running.
- Task instructions can be provided inline (--task) or from a plain-text
  file (--task-file), one instruction per line, blank lines skipped.
- sys.exit codes are documented so callers / CI scripts can branch on them.

Exit codes
──────────
0  All tasks completed successfully.
1  One or more tasks failed or were skipped.
2  Startup / configuration error (the session never began).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path
from typing import NoReturn

from cua_agent.config.settings import get_settings
from cua_agent.core.agent_factory import build_agent
from cua_agent.core.computer_factory import build_computer
from cua_agent.core.exceptions import (
    ConfigurationError,
    DockerUnavailableError,
    OllamaUnavailableError,
)
from cua_agent.core.task_runner import TaskRunner
from cua_agent.models.task import SessionSummary
from cua_agent.observability.logging import configure_logging, get_logger

logger = get_logger(__name__)

# ── Argument parsing ───────────────────────────────────────────────────────────


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cua-agent",
        description=(
            "Run a sequence of natural-language tasks on a local AI agent "
            "backed by Ollama and a CUA Docker desktop environment."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
────────
  # Run two tasks inline:
  cua-agent --task "Open a text editor" --task "Write a haiku and save it"

  # Run tasks from a file:
  cua-agent --task-file tasks.txt

  # Keep going even if a task fails:
  cua-agent --task-file tasks.txt --no-abort-on-failure
        """,
    )

    task_group = parser.add_mutually_exclusive_group(required=True)
    task_group.add_argument(
        "--task",
        metavar="INSTRUCTION",
        action="append",
        dest="tasks",
        help="A natural-language task instruction.  Repeat for multiple tasks.",
    )
    task_group.add_argument(
        "--task-file",
        metavar="PATH",
        type=Path,
        help="Path to a plain-text file with one task instruction per line.",
    )

    parser.add_argument(
        "--no-abort-on-failure",
        action="store_true",
        default=False,
        help=(
            "Continue executing remaining tasks even if one fails. "
            "Default behaviour is to stop and mark remaining tasks as SKIPPED."
        ),
    )

    return parser


def load_tasks_from_file(path: Path) -> list[str]:
    if not path.exists():
        raise ConfigurationError(f"Task file not found: {path}")
    if not path.is_file():
        raise ConfigurationError(f"Task file path is not a regular file: {path}")

    lines = path.read_text(encoding="utf-8").splitlines()
    tasks = [line.strip() for line in lines if line.strip()]

    if not tasks:
        raise ConfigurationError(f"Task file {path} contains no non-blank lines")

    return tasks


# ── Session execution ──────────────────────────────────────────────────────────


async def run_session(
    tasks: list[str],
    *,
    abort_on_failure: bool,
) -> SessionSummary:
    """
    Build all components and run the full task session.

    This is the only async function in the entry-point path; everything else
    is sync.
    """
    settings = get_settings()

    computer = build_computer(settings.computer)
    agent = build_agent(
        computer=computer,
        agent_config=settings.agent,
        ollama_config=settings.ollama,
        log_level=settings.to_logging_level(),
    )
    runner = TaskRunner(computer=computer, agent=agent)

    return await runner.run_tasks(tasks, abort_on_failure=abort_on_failure)


# ── Summary display ────────────────────────────────────────────────────────────


def print_summary(summary: SessionSummary) -> None:
    """Print a human-readable session summary to stdout."""
    sep = "─" * 60
    print(f"\n{sep}")
    print(f"  Session complete: {summary.completed}/{summary.total} tasks succeeded")
    print(sep)
    for result in summary.results:
        icon = {"completed": "✅", "failed": "❌", "skipped": "⏭️ "}.get(
            str(result.status), "?"
        )
        dur = f"{result.duration_seconds:.2f}s" if result.duration_seconds is not None else "—"
        print(f"  {icon} [{result.task.index}/{result.task.total}] {result.task.instruction} ({dur})")
        if result.error:
            print(f"       Error: {result.error}")
    print(sep)
    if summary.succeeded:
        print("  🎉 All tasks completed successfully!\n")
    else:
        print(f"  ⚠️  {summary.failed} task(s) failed, {summary.skipped} skipped.\n")


# ── Main ───────────────────────────────────────────────────────────────────────


def _startup_error(message: str) -> NoReturn:
    print(f"\nStartup error: {message}", file=sys.stderr)
    sys.exit(2)


def main() -> None:
    """
    Synchronous entry point wired up in pyproject.toml.

    Controls the process lifecycle:
      - Argument parsing
      - Settings validation
      - Logging configuration
      - Signal handling
      - Async session execution
      - Exit code
    """
    parser = build_arg_parser()
    args = parser.parse_args()

    # ── Load settings first so logging level is driven by config ──────────────
    try:
        settings = get_settings()
    except Exception as exc:  # pydantic ValidationError or ConfigurationError
        _startup_error(str(exc))

    configure_logging(settings.to_logging_level())

    # ── Push Ollama vars into os.environ before any LiteLLM imports ───────────
    settings.apply_to_environment()

    # ── Resolve task list ──────────────────────────────────────────────────────
    try:
        if args.task_file is not None:
            tasks = load_tasks_from_file(args.task_file)
        else:
            tasks = args.tasks  # already a list from action="append"

        if not tasks:
            _startup_error("No tasks provided.  Use --task or --task-file.")

    except ConfigurationError as exc:
        _startup_error(str(exc))

    logger.info(
        "Starting cua-agent | tasks=%d abort_on_failure=%s",
        len(tasks),
        not args.no_abort_on_failure,
    )
    for i, t in enumerate(tasks, 1):
        logger.debug("Task %d: %s", i, t)

    # ── Graceful SIGINT handling ───────────────────────────────────────────────
    _interrupted = False

    def _handle_sigint(sig: int, frame: object) -> None:
        nonlocal _interrupted
        if not _interrupted:
            _interrupted = True
            print("\n\nInterrupted by user — waiting for current task to finish…", file=sys.stderr)
        # Do not call sys.exit() here; let the event loop wind down naturally.

    signal.signal(signal.SIGINT, _handle_sigint)

    # ── Run ───────────────────────────────────────────────────────────────────
    exit_code = 0
    try:
        summary = asyncio.run(
            run_session(
                tasks,
                abort_on_failure=not args.no_abort_on_failure,
            )
        )
        print_summary(summary)
        exit_code = 0 if summary.succeeded else 1

    except (OllamaUnavailableError, DockerUnavailableError) as exc:
        logger.error("Infrastructure error: %s", exc)
        print(f"\nInfrastructure error: {exc}", file=sys.stderr)
        exit_code = 2

    except ConfigurationError as exc:
        logger.error("Configuration error: %s", exc)
        print(f"\nConfiguration error: {exc}", file=sys.stderr)
        exit_code = 2

    except Exception as exc:  # noqa: BLE001
        logger.critical("Unhandled exception at session level", exc_info=True)
        print(f"\nUnexpected error: {exc}", file=sys.stderr)
        exit_code = 2

    finally:
        if _interrupted:
            logger.warning("Process was interrupted by user (SIGINT)")

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
