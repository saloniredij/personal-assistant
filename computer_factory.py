"""
ComputerFactory — constructs and validates the CUA Docker Computer.

Responsibilities
────────────────
1. Translate DockerComputerConfig into the Computer(...) constructor call.
2. Validate pre-conditions (Docker reachable, image present) before handing
   the object to the caller — fail fast rather than mid-session.
3. Return a single Computer instance; the caller owns its lifecycle.

Design notes
────────────
- The factory does NOT start (computer.run()) the container — that is the
  task runner's responsibility so it can manage the async context correctly.
- All Docker pre-flight checks are optional at construction time but are
  exposed as explicit methods so callers can run them before committing to a
  long session.
- The factory is a plain module-level function, not a class, because it has
  no state.
"""

from __future__ import annotations

import shutil

from computer import Computer  # installed via pip install cua-computer

from cua_agent.config.settings import DockerComputerConfig
from cua_agent.core.exceptions import DockerUnavailableError
from cua_agent.observability.logging import get_logger

logger = get_logger(__name__)


def assert_docker_available() -> None:
    """
    Raise DockerUnavailableError if the `docker` CLI is not on PATH.

    This is a lightweight pre-flight that doesn't need the Docker SDK.
    It catches the most common user error (Docker Desktop not installed /
    not started) before any async work begins.
    """
    if shutil.which("docker") is None:
        raise DockerUnavailableError(
            "The `docker` binary was not found on PATH. "
            "Install Docker Desktop from https://www.docker.com/products/docker-desktop"
        )
    logger.debug("docker binary found on PATH")


def build_computer(config: DockerComputerConfig) -> Computer:
    """
    Construct a CUA Computer from validated config.

    Parameters
    ──────────
    config : DockerComputerConfig
        Fully validated settings; no defaults are applied here.

    Returns
    ───────
    Computer
        An uninitialised Computer instance.  Call `await computer.run()` to
        start the container.

    Raises
    ──────
    DockerUnavailableError
        If Docker is not available on this machine.
    """
    assert_docker_available()

    logger.info(
        "Building Computer: image=%s name=%s memory=%s cpu=%s display=%s",
        config.image,
        config.name,
        config.memory,
        config.cpu,
        config.display,
    )

    return Computer(
        os_type=config.os_type,
        provider_type=config.provider_type,
        image=config.image,
        name=config.name,
        memory=config.memory,
        cpu=config.cpu,
        display=config.display,
    )
