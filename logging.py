"""
Observability — logging configuration.

Design notes
────────────
- One call to configure_logging() at process start; never call basicConfig()
  elsewhere in the codebase.
- Format is structured: level | name | message — easy to grep and parse.
- A separate 'cua_agent' logger hierarchy keeps agent output distinct from
  third-party noise (litellm, docker-sdk, etc.).
- Log level is driven entirely by Settings.log_level — no hard-coded DEBUG
  calls scattered through production code.
"""

from __future__ import annotations

import logging
import sys
from typing import Final

# Module-level logger for this package.  All sub-modules should import their
# own child logger via: logger = get_logger(__name__)
_ROOT_LOGGER_NAME: Final[str] = "cua_agent"

_LOG_FORMAT: Final[str] = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT: Final[str] = "%Y-%m-%dT%H:%M:%S"


def configure_logging(level: int) -> None:
    """
    Configure the root 'cua_agent' logger.

    Must be called exactly once, before any logger.info/debug/error calls.
    Safe to call multiple times in tests (handler deduplication prevents
    double-output).

    Parameters
    ──────────
    level : int
        A Python logging level constant (e.g. logging.INFO, logging.DEBUG).
    """
    root = logging.getLogger(_ROOT_LOGGER_NAME)
    root.setLevel(level)

    # Avoid duplicate handlers if called more than once (e.g. in tests).
    if root.handlers:
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))
    root.addHandler(handler)

    # Suppress noisy upstream loggers unless we're in DEBUG mode.
    if level > logging.DEBUG:
        for noisy in ("litellm", "httpx", "httpcore", "docker", "urllib3"):
            logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """
    Return a child logger under the 'cua_agent' hierarchy.

    Usage in every module:
        from cua_agent.observability.logging import get_logger
        logger = get_logger(__name__)

    Parameters
    ──────────
    name : str
        Typically __name__ of the calling module.
    """
    if name.startswith(_ROOT_LOGGER_NAME):
        return logging.getLogger(name)
    # Normalise external callers so they still sit under our hierarchy.
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{name}")
