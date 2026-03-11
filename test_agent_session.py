"""
Integration tests for a full agent session.

These tests require:
  - Docker Desktop running
  - Ollama running at localhost:11434
  - qwen2.5vl model pulled

They are skipped automatically when the infrastructure is absent so they
never block CI on a machine without Docker/Ollama.

To run manually:
    pytest tests/integration/ -v --run-integration
"""

from __future__ import annotations

import os
import socket

import pytest

# ── Infrastructure availability checks ────────────────────────────────────────


def _ollama_reachable() -> bool:
    try:
        s = socket.create_connection(("localhost", 11434), timeout=2)
        s.close()
        return True
    except OSError:
        return False


def _docker_reachable() -> bool:
    import shutil
    import subprocess

    if shutil.which("docker") is None:
        return False
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            timeout=5,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


requires_infrastructure = pytest.mark.skipif(
    not (_ollama_reachable() and _docker_reachable()),
    reason="Integration tests require Ollama and Docker to be running",
)


# ── Tests ──────────────────────────────────────────────────────────────────────


@requires_infrastructure
@pytest.mark.asyncio
async def test_full_session_haiku_task() -> None:
    """
    Smoke test: runs the exact tasks from the Medium article.
    Validates the session completes without error and returns expected shape.
    """
    from cua_agent.cli.main import run_session

    # Apply settings to environment first (normally done by main()).
    from cua_agent.config.settings import get_settings
    settings = get_settings()
    settings.apply_to_environment()

    summary = await run_session(
        tasks=[
            "Open a text editor",
            "Write a haiku about AI agents",
            "Save the file as haiku.txt",
        ],
        abort_on_failure=True,
    )

    assert summary.total == 3
    assert summary.succeeded, (
        f"Session failed: {[r.to_summary_dict() for r in summary.results]}"
    )


@requires_infrastructure
@pytest.mark.asyncio
async def test_single_task_screenshot() -> None:
    """
    Minimal integration test: take a screenshot and return.
    Useful for verifying Docker connectivity without a full workflow.
    """
    from cua_agent.cli.main import run_session
    from cua_agent.config.settings import get_settings

    get_settings().apply_to_environment()

    summary = await run_session(
        tasks=["Take a screenshot of the desktop"],
        abort_on_failure=True,
    )

    assert summary.completed == 1
