"""
AgentFactory — constructs the CUA ComputerAgent.

Responsibilities
────────────────
1. Translate AgentConfig + OllamaConfig into the ComputerAgent(...) call.
2. Ensure the trajectory directory exists and is writable before the agent
   tries to write to it mid-run (fail-fast).
3. Return a single ComputerAgent; the caller owns its lifecycle.

Design notes
────────────
- The factory does NOT run tasks — task execution is the TaskRunner's concern.
- The verbosity level is derived from the application logger, not hardcoded.
- trajectory_dir is created if absent so the agent never fails on a missing
  directory at runtime.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from agent import ComputerAgent  # installed via pip install cua-agent
from computer import Computer

from cua_agent.config.settings import AgentConfig, OllamaConfig
from cua_agent.observability.logging import get_logger

logger = get_logger(__name__)


def _ensure_trajectory_dir(path: str) -> Path:
    """
    Create the trajectory directory if it does not exist.

    Raises
    ──────
    PermissionError
        If the directory cannot be created (e.g. read-only filesystem).
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    if not os.access(p, os.W_OK):
        raise PermissionError(
            f"Trajectory directory {p} exists but is not writable. "
            "Check filesystem permissions or change AGENT__TRAJECTORY_DIR."
        )
    logger.debug("Trajectory directory ready: %s", p.resolve())
    return p


def build_agent(
    computer: Computer,
    agent_config: AgentConfig,
    ollama_config: OllamaConfig,
    log_level: int = logging.INFO,
) -> ComputerAgent:
    """
    Construct a ComputerAgent from validated config and an initialised Computer.

    Parameters
    ──────────
    computer       : A running (or at-least-constructed) Computer instance.
    agent_config   : Agent behavioural parameters.
    ollama_config  : Model selection (used for logging only; env vars must be
                     set before this call via Settings.apply_to_environment()).
    log_level      : Python logging level integer; forwarded to the agent's
                     own verbosity setting.

    Returns
    ───────
    ComputerAgent
        Ready to receive tasks.
    """
    trajectory_dir = _ensure_trajectory_dir(agent_config.trajectory_dir)

    logger.info(
        "Building ComputerAgent: model=%s recent_images=%d budget=%.2f trajectory_dir=%s",
        ollama_config.model,
        agent_config.only_n_most_recent_images,
        agent_config.max_trajectory_budget,
        trajectory_dir,
    )

    return ComputerAgent(
        model=ollama_config.model,
        tools=[computer],
        only_n_most_recent_images=agent_config.only_n_most_recent_images,
        verbosity=log_level,
        trajectory_dir=str(trajectory_dir),
        use_prompt_caching=agent_config.use_prompt_caching,
        max_trajectory_budget=agent_config.max_trajectory_budget,
    )
